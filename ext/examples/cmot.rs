//! A minimal resolution of `F_2[tau]` over the C-motivic Steenrod algebra, for the E_2 page of the C-motivic Adams spectral sequence.
//!
//! ```text
//! cargo run --release --no-default-features --features concurrent,gpu --example cmot -- T FILE > table.txt
//! ```
//!
//! resolves through internal degree (stem + filtration) `T`. The lifted differentials are stored in `FILE`; a run that was stopped, or a run with a
//! larger `T`, continues from there. `CMOT_WORKERS` (default 6) sets how many degrees are computed at once. Without a GPU the products run on one CPU thread, which is much slower.
//!
//! Method: Nassau's algorithm (arXiv:1910.04063) over `A_C / tau`, as in section 7 of that paper: resolve modulo `tau`, then correct the new
//! differentials one power of `tau` at a time. What this program adds:
//!
//! * The motivic weight is a third grading modulo `tau`, compatible with the signatures, so every matrix splits into blocks by weight. The part of
//!   `d^2` divisible by exactly `tau^k` lies in the weight of the generator minus `k`, and is removed by the same algorithm inside that weight.
//! * Everything is written in the classical Milnor basis: `Sq(r_1, r_2, ..)` stands for `tau(E) xi(R)` with `r_j = 2 R_j + E_{j-1}`. A product over
//!   `A_C` is then the classical product, the power of `tau` being the drop in weight, and the product modulo `tau` is the part without a drop. So
//!   only the lifted differentials are stored, and the batched classical multiplication (`milnor_algebra::batch`, on the GPU) computes everything.
//!
//! * Several internal degrees run at once: the bidegree `(s, t)` only needs `(s, t - 1)` and `(s - 1, t)`.
//!
//! The program asserts that the ranks are exact in the zero signature and that `d^2 = 0` over `F_2[tau]`.
//!
//! Output: a line `s t n` for `n` generators in filtration `s` and internal degree `t`, and a line `D s t k j p` for each term `tau^p g_j` in the
//! differential of the `k`-th generator of `(s, t)`, `g_j` the `j`-th of `(s - 1, t)`. Further, `G s t k w` gives the weight of a generator, and
//! `H i s t k j p` says that this differential contains `tau^p Sq^{2^i} g_j`, now with `g_j` the `j`-th generator of `(s - 1, t - 2^i)`: these
//! terms give the products by `h_i` (the connecting map of the extension of trivial modules that `Sq^{2^i}` defines). The Smith normal form of these gives Ext over `F_2[tau]`:
//! see `cmot_table.py`.
use std::{
    collections::{BTreeMap, HashMap},
    io::{BufReader, Read, Seek, SeekFrom, Write},
    sync::Arc,
    time::Instant,
};

use algebra::{
    Algebra, MilnorAlgebra,
    milnor_algebra::batch::{BatchProduct, COL_MAP_DROP, multiply_batch},
};
use fp::{matrix::Matrix, prime::TWO, vector::FpVector};
use maybe_rayon::prelude::*;

type Masks = Vec<u32>;
/// Operations of one degree by (weight, signature), as basis indices.
type OpIndex = HashMap<(i32, u64), Vec<u32>>;

/// Terms of a differential in the block of generator `tg`: `top` indices of full weight, then `low` of smaller weight, at `at` in the file.
struct Block {
    tg: u32,
    top: u32,
    low: u32,
    at: u64,
}
unsafe extern "C" {
    fn mmap(a: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
}
/// The save file, mapped read-only far past its end; only written parts are ever read.
struct Store {
    f: std::fs::File,
    len: std::sync::atomic::AtomicU64,
    lock: std::sync::Mutex<()>,
    map: *const u8,
}
unsafe impl Sync for Store {}
unsafe impl Send for Store {}
impl Store {
    fn terms(&self, b: &Block, low: bool) -> &[u16] {
        let n = b.top as usize + if low { b.low as usize } else { 0 };
        assert!(b.at + 2 * n as u64 <= self.len.load(Acquire) && b.at % 2 == 0);
        // SAFETY: the range lies inside the file, which only grows while this process runs.
        unsafe { std::slice::from_raw_parts(self.map.add(b.at as usize) as *const u16, n) }
    }

    /// Append a record and return its position.
    fn append(&self, x: &[u8]) -> u64 {
        let _l = self.lock.lock().unwrap();
        (&self.f).write_all(x).unwrap();
        self.len.fetch_add(x.len() as u64, Release)
    }
}
/// The generators of one C_s in order of degree. One thread appends while others read.
struct Col {
    p: *mut Gen,
    n: std::sync::atomic::AtomicUsize,
}
const COL: usize = 1 << 18;
unsafe impl Sync for Col {}
unsafe impl Send for Col {}
impl Col {
    fn new() -> Self {
        let mut v = std::mem::ManuallyDrop::new(Vec::with_capacity(COL));
        Self {
            p: v.as_mut_ptr(),
            n: Default::default(),
        }
    }

    /// Only one thread at a time may append: the schedule gives (s, t) to one, after (s, t - 1).
    fn push(&self, g: Gen) {
        let n = self.n.load(Acquire);
        assert!(n < COL);
        // SAFETY: slot n is inside the allocation and not yet visible to readers.
        unsafe { self.p.add(n).write(g) };
        self.n.store(n + 1, Release);
    }
}
impl std::ops::Deref for Col {
    type Target = [Gen];

    fn deref(&self) -> &[Gen] {
        // SAFETY: the first n slots are written and never change.
        unsafe { std::slice::from_raw_parts(self.p, self.n.load(Acquire)) }
    }
}
struct Gen {
    deg: i32,
    w: i32,
    d: Vec<Block>,
}

/// A subalgebra B of A_C/tau by the masks of the r_j, with its signatures in degree order and the operations sorted by signature.
struct Sub {
    slope: i64,
    top: i64,
    dim: u64,
    sigs: Vec<(i32, u64)>,
    ops: Vec<OpIndex>,
}

use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
/// Multiplications on the GPU, and their items (pairs of an operation and a term).
static N: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
struct Alg {
    bits: Vec<Vec<u64>>,
    /// Number of basis elements below each degree.
    start: Vec<u32>,
    a: MilnorAlgebra,
    r: Vec<Vec<[u32; 9]>>,
    w: Vec<Vec<i32>>,
}
fn pack(r: &[u32; 9], m: &[u32]) -> u64 {
    const SH: [u32; 9] = [0, 10, 19, 27, 34, 40, 45, 49, 52];
    m.iter()
        .enumerate()
        .fold(0, |k, (j, &x)| k | ((r[j] & x) as u64) << SH[j])
}
fn weight(r: &[u32; 9]) -> i32 {
    (0..9)
        .map(|j| ((r[j] >> 1) * ((2 << j) - 1) + (r[j] & 1) * ((1 << j) - 1)) as i32)
        .sum()
}

impl Alg {
    fn new(t: i32) -> Self {
        let a = MilnorAlgebra::new(TWO, false);
        a.compute_basis(t);
        a.compute_seqno_tables(t);
        let r: Vec<Vec<[u32; 9]>> = (0..=t)
            .map(|d| {
                (0..a.dimension(d))
                    .map(|i| {
                        let mut v = [0; 9];
                        for (j, x) in a.basis_element_from_index(d, i).p_part.iter().enumerate() {
                            v[j] = x as u32;
                        }
                        v
                    })
                    .collect()
            })
            .collect();
        let w = r.iter().map(|x| x.iter().map(weight).collect()).collect();
        {
            let bits: Vec<Vec<u64>> = (0..=t)
                .map(|d| {
                    (0..a.dimension(d))
                        .map(|i| a.basis_element_from_index(d, i).p_part.bits())
                        .collect()
                })
                .collect();
            let mut start = vec![0u32];
            for d in 0..=t {
                start.push(start[d as usize] + a.dimension(d) as u32);
            }
            Self {
                bits,
                start,
                a,
                r,
                w,
            }
        }
    }

    fn dim(&self, d: i32) -> usize {
        if d < 0 { 0 } else { self.r[d as usize].len() }
    }
}

/// All profiles tau_0..tau_n (or none), h_m <= n + 1 - m, closed under the coproduct.
fn profiles(tmax: i32) -> Vec<Masks> {
    let mut out: Vec<Masks> = vec![vec![]];
    for n in 0..8usize {
        let mut hs: Vec<Vec<u32>> = vec![vec![]];
        for m in 1..=n {
            hs = hs
                .into_iter()
                .flat_map(|h| {
                    (0..=(n + 1 - m) as u32).map(move |x| {
                        let mut g = h.clone();
                        g.push(x);
                        g
                    })
                })
                .collect();
        }
        for h in hs {
            let g = |i: usize| h.get(i - 1).copied().unwrap_or(0) as i64;
            // xi_n = 0 to the 2^h(n): each xi_{n-i}^{2^i} (x) xi_i must vanish to that power.
            if !(2..=2 * n + 2).all(|k| (1..k).all(|i| g(k) >= (g(k - i) - i as i64).min(g(i)))) {
                continue;
            }
            out.push(
                (1..=n + 1)
                    .map(|j| 1 | (((1u32 << g(j)) - 1) << 1))
                    .collect(),
            );
        }
    }
    out.retain(|m| top(m) <= tmax as i64);
    out.sort();
    out.dedup();
    out
}
fn top(m: &[u32]) -> i64 {
    m.iter()
        .enumerate()
        .map(|(j, &x)| x as i64 * ((2 << j) - 1))
        .sum()
}

impl Sub {
    fn new(m: Masks) -> Self {
        let slope = m
            .iter()
            .enumerate()
            .flat_map(|(j, &x)| {
                (0..32)
                    .filter(move |k| x >> k & 1 == 1)
                    .map(move |k| (1i64 << k) * ((2 << j) - 1))
            })
            .max()
            .unwrap_or(0);
        Self {
            slope,
            top: top(&m),
            dim: 1 << m.iter().map(|x| x.count_ones()).sum::<u32>(),
            sigs: vec![],
            ops: vec![],
        }
    }

    fn fill(&mut self, m: &[u32], al: &Alg) {
        let mut sigs = std::collections::BTreeSet::new();
        for rs in al.r.iter() {
            let mut ix = OpIndex::new();
            let d = self.ops.len();
            for (i, r) in rs.iter().enumerate() {
                let k = pack(r, m);
                ix.entry((al.w[d][i], k)).or_default().push(i as u32);
                sigs.insert((
                    m.iter()
                        .enumerate()
                        .map(|(j, &x)| ((r[j] & x) * ((2 << j) - 1)) as i32)
                        .sum::<i32>(),
                    k,
                ));
            }
            self.ops.push(ix);
        }
        self.sigs = sigs.into_iter().collect();
    }
}

#[derive(Clone, Copy)]
struct Row {
    g: u32,
    d: i32,
    i: u32,
}

struct Res {
    al: Alg,
    c: Vec<Col>,
    st: Store,
}
/// A block of a matrix: `rows` rows of `cols` bits, each row starting at a multiple of `words` words.
#[derive(Clone, Default)]
struct Bits {
    rows: usize,
    cols: usize,
    words: usize,
    v: Vec<u64>,
}
impl Bits {
    fn row(&self, i: usize) -> &[u64] {
        &self.v[i * self.words..(i + 1) * self.words]
    }

    fn matrix(&self) -> Matrix {
        Matrix::from_rows(
            TWO,
            (0..self.rows)
                .map(|i| vec_of(self.row(i), self.cols))
                .collect(),
            self.cols,
        )
    }

    fn rank(&self) -> usize {
        if self.rows == 0 || self.cols == 0 {
            0
        } else {
            let mut m = self.matrix();
            m.row_reduce()
        }
    }
}
fn vec_of(w: &[u64], n: usize) -> FpVector {
    let mut x = FpVector::new(TWO, n);
    let b: Vec<u8> = w[..n.div_ceil(64)]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    x.update_from_bytes(&mut &b[..]).unwrap();
    x
}
fn bit(v: &[u64], i: usize) -> bool {
    v[i / 64] >> (i % 64) & 1 == 1
}

static P: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
fn clock<R>(k: usize, f: impl FnOnce() -> R) -> R {
    let t = Instant::now();
    let r = f();
    P[k].fetch_add(
        t.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    r
}

impl Res {
    /// Start of every generator's block in degree `t`, and the dimension.
    fn offsets(&self, s: usize, t: i32) -> (Vec<usize>, usize) {
        let mut o = 0;
        let v = self.c[s]
            .iter()
            .map(|g| {
                let x = o;
                o += self.al.dim(t - g.deg);
                x
            })
            .collect();
        (v, o)
    }

    fn select(&self, s: usize, t: i32, b: &Sub, w: i32, sig: u64, mut f: impl FnMut(Row)) {
        for (g, x) in self.c[s].iter().enumerate() {
            if x.deg > t {
                break;
            }
            let d = t - x.deg;
            if let Some(l) = b.ops[d as usize].get(&(w - x.w, sig)) {
                for &i in l {
                    f(Row { g: g as u32, d, i });
                }
            }
        }
    }

    /// The rows with trivial operation, which are copies of differentials.
    #[cfg(feature = "gpu")]
    fn units(
        &self,
        s: usize,
        chunk: &[(Row, u32)],
        off: &[usize],
        map: Option<&[u32]>,
        low: bool,
        out: &mut Bits,
    ) {
        for (r, o) in chunk.iter().filter(|r| r.0.d == 0) {
            for k in &self.c[s][r.g as usize].d {
                for &i in self.st.terms(k, low) {
                    let c = off[k.tg as usize] + i as usize;
                    let c = map.map_or(c, |m| m[c] as usize);
                    if c != COL_MAP_DROP as usize {
                        out.v[*o as usize * out.words + c / 64] ^= 1 << (c % 64);
                    }
                }
            }
        }
    }

    /// The other rows on the GPU, each list of terms sent once. False if there is too little to do.
    #[cfg(feature = "gpu")]
    fn shared(
        &self,
        s: usize,
        chunk: &[(Row, u32)],
        r0: u32,
        nr: usize,
        off: &[usize],
        map: Option<&[u32]>,
        cols: usize,
        low: bool,
        out: &mut Bits,
    ) -> bool {
        use algebra::milnor_algebra::batch::{SharedProducts, multiply_shared};
        let built = clock(0, || {
            let mut need: Vec<u32> = chunk.iter().filter(|r| r.0.d > 0).map(|r| r.0.g).collect();
            need.sort();
            need.dedup();
            // Per generator: offset, right degree, start and length of each block.
            let mut at = 0u32;
            let mut blocks: HashMap<u32, Vec<(u32, i32, u32, u32)>> = HashMap::new();
            for &g in &need {
                let x = &self.c[s][g as usize];
                let l =
                    x.d.iter()
                        .filter_map(|k| {
                            let n = k.top + if low { k.low } else { 0 };
                            let e = (
                                off[k.tg as usize] as u32,
                                x.deg - self.c[s - 1][k.tg as usize].deg,
                                at,
                                n,
                            );
                            at += n;
                            (n > 0).then_some(e)
                        })
                        .collect();
                blocks.insert(g, l);
            }
            let items: usize = chunk
                .iter()
                .filter(|r| r.0.d > 0)
                .map(|r| blocks[&r.0.g].iter().map(|b| b.3 as usize).sum::<usize>())
                .sum();
            if items <= 300 {
                return None;
            }
            let parts: Vec<Vec<u32>> = need
                .chunks(16)
                .map(|c| c.to_vec())
                .collect::<Vec<_>>()
                .into_maybe_par_iter()
                .map(|c| {
                    let mut v = vec![];
                    for g in c {
                        let x = &self.c[s][g as usize];
                        for k in &x.d {
                            let base =
                                self.al.start[(x.deg - self.c[s - 1][k.tg as usize].deg) as usize];
                            v.extend(self.st.terms(k, low).iter().map(|&i| base + i as u32));
                        }
                    }
                    v
                })
                .collect();
            let lists = parts.concat();
            assert_eq!(lists.len(), at as usize);
            // Products by the number of xi_i that can occur.
            let class = |d: i32| {
                if d < 127 {
                    0
                } else if d < 255 {
                    1
                } else if d < 511 {
                    2
                } else {
                    3
                }
            };
            let parts: Vec<Vec<SharedProducts>> = chunk
                .chunks(4096)
                .collect::<Vec<_>>()
                .into_maybe_par_iter()
                .map(|c| {
                    let mut p: Vec<SharedProducts> = (0..4)
                        .map(|k| SharedProducts {
                            min_degree: [0, 127, 255, 511][k],
                            ..Default::default()
                        })
                        .collect();
                    for (r, o) in c.iter().filter(|r| r.0.d > 0) {
                        let bits = self.al.bits[r.d as usize][r.i as usize];
                        for &(of, sd, at, n) in &blocks[&r.g] {
                            let q = &mut p[class(r.d + sd)];
                            q.r.push(bits);
                            q.list.push(at);
                            q.len.push(n);
                            q.row.push(o - r0);
                            q.offset.push(of);
                        }
                    }
                    p
                })
                .collect();
            let prods: Vec<SharedProducts> = (0..4usize)
                .into_maybe_par_iter()
                .map(|k| {
                    let n = parts.iter().map(|p| p[k].r.len()).sum();
                    let mut q = SharedProducts {
                        min_degree: [0, 127, 255, 511][k],
                        r: Vec::with_capacity(n),
                        list: Vec::with_capacity(n),
                        len: Vec::with_capacity(n),
                        row: Vec::with_capacity(n),
                        offset: Vec::with_capacity(n),
                    };
                    for p in &parts {
                        q.r.extend(&p[k].r);
                        q.list.extend(&p[k].list);
                        q.len.extend(&p[k].len);
                        q.row.extend(&p[k].row);
                        q.offset.extend(&p[k].offset);
                    }
                    q
                })
                .collect();
            Some((lists, prods, items))
        });
        let Some((lists, prods, items)) = built else {
            return false;
        };
        N[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        N[1].fetch_add(items as u64, std::sync::atomic::Ordering::Relaxed);
        let o = clock(1, || {
            multiply_shared(
                &self.al.a,
                self.al.r.len() as i32 - 1,
                cols,
                map,
                nr,
                &lists,
                &prods,
            )
            .expect("GPU multiplication")
        });
        let words = out.words;
        let rows: Vec<&[u32]> = o.iter_rows().collect();
        let dst: Vec<(&mut [u64], &[u32])> = out.v[r0 as usize * words..][..nr * words]
            .chunks_mut(words)
            .zip(rows)
            .collect();
        dst.into_maybe_par_iter().for_each(|(row, l)| {
            for (j, &x) in l.iter().enumerate() {
                row[j / 2] ^= (x as u64) << (32 * (j % 2));
            }
            if cols % 64 != 0 {
                row[words - 1] &= (1 << (cols % 64)) - 1;
            }
        });
        true
    }

    /// Rows `d(row)`, summed into row `out` each, in the columns given by `map` (all columns without one). `low` includes the higher powers of tau.
    fn apply(
        &self,
        s: usize,
        rows: &[(Row, u32)],
        nout: usize,
        off: &[usize],
        map: Option<&[u32]>,
        cols: usize,
        low: bool,
    ) -> Bits {
        let words = cols.div_ceil(64);
        let mut out = Bits {
            rows: nout,
            cols,
            words,
            v: vec![0; nout * words],
        };
        if cols == 0 || rows.is_empty() {
            return out;
        }
        // Chunks of whole output rows (rows are sorted by `out`).
        let maxrows = ((1usize << 30) / (words * 8)).max(1) as u32;
        let mut a = 0;
        while a < rows.len() {
            let r0 = rows[a].1;
            let (mut b, mut n) = (a, 0usize);
            let (mut size, mut seen) = (0usize, std::collections::HashSet::new());
            while b < rows.len()
                && rows[b].1 < r0 + maxrows
                && n < 24_000_000
                && (b == a || size < 1 << 28)
            {
                let g = &self.c[s][rows[b].0.g as usize];
                n += g.d.len();
                if seen.insert(rows[b].0.g) {
                    size +=
                        g.d.iter()
                            .map(|k| k.top as usize + if low { k.low as usize } else { 0 })
                            .sum::<usize>();
                }
                b += 1;
            }
            let chunk = &rows[a..b];
            a = b;
            let nr = (chunk.last().unwrap().1 - r0 + 1) as usize;
            #[cfg(feature = "gpu")]
            if chunk.iter().any(|r| r.0.d > 0)
                && algebra::milnor_algebra::batch::gpu_available()
                && self.shared(s, chunk, r0, nr, off, map, cols, low, &mut out)
            {
                self.units(s, chunk, off, map, low, &mut out);
                continue;
            }
            let (prods, units) = clock(0, || {
                let mut need: Vec<u32> = chunk.iter().map(|r| r.0.g).collect();
                need.sort();
                need.dedup();
                let lists: HashMap<u32, Vec<(usize, i32, Arc<[usize]>)>> = need
                    .into_maybe_par_iter()
                    .map(|g| {
                        let x = &self.c[s][g as usize];
                        let mut l = vec![];
                        for k in &x.d {
                            let sd = x.deg - self.c[s - 1][k.tg as usize].deg;
                            let v: Arc<[usize]> =
                                self.st.terms(k, low).iter().map(|&i| i as usize).collect();
                            if !v.is_empty() {
                                l.push((off[k.tg as usize], sd, v));
                            }
                        }
                        (g, l)
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .collect();
                let parts: Vec<Vec<BatchProduct>> = chunk
                    .chunks(4096)
                    .collect::<Vec<_>>()
                    .into_maybe_par_iter()
                    .map(|c| {
                        c.iter()
                            .filter(|r| r.0.d > 0)
                            .flat_map(|(r, o)| {
                                let row = (o - r0) as usize;
                                let r = *r;
                                lists[&r.g].iter().map(move |(of, sd, v)| BatchProduct {
                                    r_degree: r.d,
                                    r_idx: r.i as usize,
                                    s_degree: *sd,
                                    term_indices: Arc::clone(v),
                                    row,
                                    out_offset: *of,
                                })
                            })
                            .collect()
                    })
                    .collect();
                let units: Vec<(u32, u32)> = chunk
                    .iter()
                    .filter(|r| r.0.d == 0)
                    .map(|r| (r.0.g, r.1))
                    .collect();
                (parts.concat(), units)
            });
            clock(1, || {
                if !prods.is_empty() {
                    let o = multiply_batch(&self.al.a, cols, map, nr, &prods);
                    for (i, l) in o.iter_rows().enumerate() {
                        let row = &mut out.v[(r0 as usize + i) * words..][..words];
                        for (j, &x) in l.iter().enumerate() {
                            row[j / 2] ^= (x as u64) << (32 * (j % 2));
                        }
                        if cols % 64 != 0 {
                            row[words - 1] &= (1 << (cols % 64)) - 1;
                        }
                    }
                }
            });
            for (g, o) in units {
                for k in &self.c[s][g as usize].d {
                    for &i in self.st.terms(k, low) {
                        let c = off[k.tg as usize] + i as usize;
                        let c = map.map_or(c, |m| m[c] as usize);
                        if c != COL_MAP_DROP as usize {
                            out.v[o as usize * words + c / 64] ^= 1 << (c % 64);
                        }
                    }
                }
            }
        }
        out
    }

    /// The matrix of d_s modulo tau on zero signatures, one block per weight.
    fn zero_blocks(&self, s: usize, t: i32, b: &Sub) -> BTreeMap<i32, Bits> {
        let mut rows: BTreeMap<i32, Vec<Row>> = BTreeMap::new();
        self.sorted(s, t, b, |w, r| rows.entry(w).or_default().push(r));
        let (off, dim) = self.offsets(s - 1, t);
        let mut cols: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        self.sorted(s - 1, t, b, |w, r| {
            cols.entry(w)
                .or_default()
                .push(off[r.g as usize] + r.i as usize)
        });
        let mut out: BTreeMap<i32, Bits> = cols
            .iter()
            .map(|(w, c)| {
                (
                    *w,
                    Bits {
                        rows: 0,
                        cols: c.len(),
                        words: c.len().div_ceil(64),
                        v: vec![],
                    },
                )
            })
            .collect();
        // Weights in groups, so that the output of one group stays small.
        let ws: Vec<i32> = rows.keys().copied().collect();
        for grp in ws.chunks(8) {
            let mut map = vec![COL_MAP_DROP; dim];
            let (mut start, mut at) = (HashMap::new(), 0);
            for w in grp {
                if let Some(c) = cols.get(w) {
                    start.insert(*w, at / 64);
                    for (j, &x) in c.iter().enumerate() {
                        map[x] = (at + j) as u32;
                    }
                    at += c.len().next_multiple_of(64);
                }
            }
            let mut list = vec![];
            let mut from = vec![];
            for w in grp {
                from.push(list.len());
                if start.contains_key(w) {
                    for &r in &rows[w] {
                        let k = list.len() as u32;
                        list.push((r, k));
                    }
                }
            }
            let m = self.apply(s, &list, list.len(), &off, Some(&map), at, false);
            for (w, f) in grp.iter().zip(from) {
                let e = out.entry(*w).or_default();
                e.rows = rows[w].len();
                if let Some(&st) = start.get(w) {
                    e.v = (0..e.rows)
                        .flat_map(|i| m.row(f + i)[st..st + e.words].iter().copied())
                        .collect();
                }
            }
        }
        out
    }

    /// All basis elements of zero signature, generators in order.
    fn sorted(&self, s: usize, t: i32, b: &Sub, mut f: impl FnMut(i32, Row)) {
        for (g, x) in self.c[s].iter().enumerate() {
            if x.deg > t {
                break;
            }
            let d = t - x.deg;
            for ((w, k), l) in &b.ops[d as usize] {
                if *k == 0 {
                    for &i in l {
                        f(w + x.w, Row { g: g as u32, d, i });
                    }
                }
            }
        }
    }

    /// Solve `y M = e` for each right hand side; `m` has one row per unknown.
    fn solve(m: &Bits, es: &[Vec<bool>]) -> Vec<Vec<usize>> {
        let n = m.rows;
        let mut tr: Vec<Vec<u64>> = vec![vec![0; (n + es.len()).div_ceil(64)]; m.cols];
        for i in 0..n {
            for (k, &x) in m.row(i).iter().enumerate() {
                let mut x = x;
                while x != 0 {
                    let c = k * 64 + x.trailing_zeros() as usize;
                    tr[c][i / 64] |= 1 << (i % 64);
                    x &= x - 1;
                }
            }
        }
        for (j, e) in es.iter().enumerate() {
            for (c, &x) in e.iter().enumerate() {
                if x {
                    tr[c][(n + j) / 64] |= 1 << ((n + j) % 64);
                }
            }
        }
        let mut a = Matrix::from_rows(
            TWO,
            tr.iter().map(|r| vec_of(r, n + es.len())).collect(),
            n + es.len(),
        );
        a.row_reduce();
        let piv = a.pivots();
        for j in 0..es.len() {
            assert!(piv[n + j] < 0, "no solution");
        }
        (0..es.len())
            .map(|j| {
                (0..n)
                    .filter(|&i| piv[i] >= 0 && a.row(piv[i] as usize).entry(n + j) != 0)
                    .collect()
            })
            .collect()
    }

    /// Kernel vectors of `m` (acting on row vectors) that are independent modulo the rows of `img`.
    fn new_cycles(m: &Bits, img: Option<&Bits>, want: usize) -> Vec<Vec<usize>> {
        let n = m.rows;
        let mut tr: Vec<Vec<u64>> = vec![vec![0; n.div_ceil(64)]; m.cols];
        for i in 0..n {
            for (k, &x) in m.row(i).iter().enumerate() {
                let mut x = x;
                while x != 0 {
                    let c = k * 64 + x.trailing_zeros() as usize;
                    tr[c][i / 64] |= 1 << (i % 64);
                    x &= x - 1;
                }
            }
        }
        let mut a = Matrix::from_rows(TWO, tr.iter().map(|r| vec_of(r, n)).collect(), n);
        a.row_reduce();
        let piv: Vec<isize> = a.pivots().to_vec();
        let empty = Bits {
            rows: 0,
            cols: n,
            words: n.div_ceil(64),
            v: vec![],
        };
        let mut im = img.unwrap_or(&empty).matrix();
        if im.rows() > 0 {
            im.row_reduce();
        }
        let ip: Vec<isize> = if im.rows() > 0 {
            im.pivots().to_vec()
        } else {
            vec![-1; n]
        };
        let mut found: Vec<(usize, FpVector)> = vec![];
        let mut out = vec![];
        for f in (0..n).filter(|&f| m.cols == 0 || piv[f] < 0) {
            if out.len() == want {
                break;
            }
            let mut v = FpVector::new(TWO, n);
            v.set_entry(f, 1);
            if m.cols > 0 {
                for i in 0..n {
                    if piv[i] >= 0 && a.row(piv[i] as usize).entry(f) != 0 {
                        v.set_entry(i, 1);
                    }
                }
            }
            let x: Vec<usize> = v.iter_nonzero().map(|(i, _)| i).collect();
            for i in 0..n {
                if ip[i] >= 0 && v.entry(i) != 0 {
                    v.as_slice_mut().add(im.row(ip[i] as usize), 1);
                }
            }
            for (p, u) in &found {
                if v.entry(*p) != 0 {
                    v.add(u, 1);
                }
            }
            let first = v.iter_nonzero().next().map(|x| x.0);
            if let Some(p) = first {
                found.push((p, v));
                out.push(x);
            }
        }
        assert_eq!(out.len(), want, "new generators");
        out
    }

    /// Complete the classes `xs` (weight, rows of C_{s-1} in degree t) to lifted cycles.
    fn lift(&self, s: usize, t: i32, b: &Sub, xs: &mut [(i32, Vec<Row>)]) {
        if s < 2 {
            return;
        }
        let (off, dim) = self.offsets(s - 2, t);
        let nx = xs.len();
        let all = |ys: &[(usize, Vec<Row>)]| {
            let l: Vec<(Row, u32)> = ys
                .iter()
                .flat_map(|(k, y)| y.iter().map(|&r| (r, *k as u32)))
                .collect();
            clock(5, || self.apply(s - 1, &l, nx, &off, None, dim, true))
        };
        let mut e = all(&xs
            .iter()
            .enumerate()
            .map(|(k, x)| (k, x.1.clone()))
            .collect::<Vec<_>>());
        let wmax = xs.iter().map(|x| x.0).max().unwrap();
        for v in (0..=wmax).rev() {
            // The signatures of this weight that have columns, in order, with their columns.
            let mut list: Vec<(u64, Vec<usize>)> = b
                .sigs
                .iter()
                .map(|x| (x.1, vec![]))
                .collect::<Vec<_>>()
                .into_maybe_par_iter()
                .map(|(sig, mut c)| {
                    self.select(s - 2, t, b, v, sig, |r| {
                        c.push(off[r.g as usize] + r.i as usize)
                    });
                    (sig, c)
                })
                .collect();
            list.retain(|x| !x.1.is_empty());
            let mut at = 0;
            while at < list.len() {
                let (sig, cols) = &list[at];
                let hit = |cols: &[usize], e: &Bits| {
                    (0..nx).any(|k| cols.iter().any(|&c| bit(e.row(k), c)))
                };
                if !hit(cols, &e) {
                    at += 1;
                    continue;
                }
                assert!(
                    v < xs.iter().map(|x| x.0).max().unwrap() || *sig != 0,
                    "not a cycle at ({s}, {t})"
                );
                // A group of signatures whose matrix is built at once.
                let (mut rows, mut spans, mut width, mut to) = (vec![], vec![], 0usize, at);
                while to < list.len() {
                    let r0 = rows.len();
                    self.select(s - 1, t, b, v, list[to].0, |r| rows.push(r));
                    let w = list[to].1.len().next_multiple_of(64);
                    if to > at && rows.len() * (width + w) > 1 << 31 {
                        rows.truncate(r0);
                        break;
                    }
                    spans.push((r0, rows.len(), width / 64, list[to].1.len()));
                    width += w;
                    to += 1;
                }
                let mut map = vec![COL_MAP_DROP; dim];
                let mut loc = Bits {
                    rows: nx,
                    cols: width,
                    words: width / 64,
                    v: vec![0; nx * width / 64],
                };
                for (x, sp) in list[at..to].iter().zip(&spans) {
                    for (j, &c) in x.1.iter().enumerate() {
                        let j = sp.2 * 64 + j;
                        map[c] = j as u32;
                        for k in 0..nx {
                            if bit(e.row(k), c) {
                                loc.v[k * loc.words + j / 64] |= 1 << (j % 64);
                            }
                        }
                    }
                }
                let l: Vec<(Row, u32)> = rows
                    .iter()
                    .enumerate()
                    .map(|(k, &r)| (r, k as u32))
                    .collect();
                let m = clock(4, || {
                    self.apply(s - 1, &l, l.len(), &off, Some(&map), width, false)
                });
                let mut ys: Vec<(usize, Vec<Row>)> = (0..nx).map(|k| (k, vec![])).collect();
                clock(3, || {
                    for &(r0, r1, w0, n) in &spans {
                        let nw = n.div_ceil(64);
                        let hit: Vec<usize> = (0..nx)
                            .filter(|&k| loc.row(k)[w0..w0 + nw].iter().any(|&x| x != 0))
                            .collect();
                        if hit.is_empty() {
                            continue;
                        }
                        let sub = Bits {
                            rows: r1 - r0,
                            cols: n,
                            words: nw,
                            v: (r0..r1)
                                .flat_map(|i| m.row(i)[w0..w0 + nw].iter().copied())
                                .collect(),
                        };
                        let es: Vec<Vec<bool>> = hit
                            .iter()
                            .map(|&k| (0..n).map(|c| bit(&loc.row(k)[w0..], c)).collect())
                            .collect();
                        for (&k, y) in hit.iter().zip(Self::solve(&sub, &es)) {
                            for i in y {
                                for (x, z) in loc.v[k * m.words..(k + 1) * m.words]
                                    .iter_mut()
                                    .zip(m.row(r0 + i))
                                {
                                    *x ^= z;
                                }
                                ys[k].1.push(rows[r0 + i]);
                            }
                        }
                    }
                });
                assert!(loc.v.iter().all(|&x| x == 0), "unsolved at ({s}, {t})");
                // Weight v is the full weight of the class only where it is not yet a cycle modulo tau.
                assert!(ys.iter().all(|(k, y)| y.is_empty() || v <= xs[*k].0));
                let de = all(&ys);
                for (x, y) in e.v.iter_mut().zip(&de.v) {
                    *x ^= y;
                }
                for (k, y) in ys {
                    xs[k].1.extend(y);
                }
                at = to;
            }
        }
        assert!(e.v.iter().all(|&x| x == 0), "d^2 != 0 at ({s}, {t})");
    }

    fn add(&self, s: usize, t: i32, w: i32, rows: &[Row]) {
        let mut by: BTreeMap<u32, (Vec<u16>, Vec<u16>)> = BTreeMap::new();
        for r in rows {
            let e = by.entry(r.g).or_default();
            let x = self.c[s - 1][r.g as usize].w + self.al.w[r.d as usize][r.i as usize];
            assert!(x <= w);
            if x == w {
                e.0.push(r.i as u16)
            } else {
                e.1.push(r.i as u16)
            }
        }
        let mut o: Vec<u8> = vec![];
        for x in [s as u32, t as u32, w as u32, by.len() as u32] {
            o.extend(x.to_le_bytes());
        }
        let mut d = vec![];
        for (tg, (mut a, mut b)) in by {
            a.sort();
            b.sort();
            for x in [tg, a.len() as u32, b.len() as u32] {
                o.extend(x.to_le_bytes());
            }
            d.push(Block {
                tg,
                top: a.len() as u32,
                low: b.len() as u32,
                at: o.len() as u64,
            });
            for x in a.iter().chain(&b) {
                o.extend(x.to_le_bytes());
            }
        }
        let at = self.st.append(&o);
        for b in &mut d {
            b.at += at;
        }
        self.c[s].push(Gen { deg: t, w, d });
    }
}

/// Load the records before the last end-of-degree marker; returns the number of bytes kept and the last finished degree.
fn load(res: &mut Res) -> std::io::Result<i32> {
    let total = res.st.len.load(Acquire);
    let mut f = BufReader::with_capacity(1 << 16, res.st.f.try_clone()?);
    f.seek(SeekFrom::Start(0))?;
    let (mut pos, mut kept, mut done) = (0u64, 0u64, 0);
    let mut pend: Vec<(usize, Gen)> = vec![];
    fn r(f: &mut BufReader<std::fs::File>, pos: &mut u64) -> Option<u32> {
        let mut b = [0; 4];
        f.read_exact(&mut b).ok()?;
        *pos += 4;
        Some(u32::from_le_bytes(b))
    }
    let mut go = || -> Option<()> {
        loop {
            let s = r(&mut f, &mut pos)?;
            let deg = r(&mut f, &mut pos)? as i32;
            if s == u32::MAX {
                if deg == -1 {
                    pend.clear();
                    continue;
                }
                let (now, later): (Vec<_>, Vec<_>) =
                    pend.drain(..).partition(|(_, g)| g.deg <= deg);
                pend = later;
                for (s, g) in now {
                    res.c[s].push(g);
                }
                kept = pos;
                done = deg;
                continue;
            }
            let w = r(&mut f, &mut pos)? as i32;
            let n = r(&mut f, &mut pos)?;
            let mut d = vec![];
            for _ in 0..n {
                let tg = r(&mut f, &mut pos)?;
                let top = r(&mut f, &mut pos)?;
                let low = r(&mut f, &mut pos)?;
                d.push(Block {
                    tg,
                    top,
                    low,
                    at: pos,
                });
                let k = 2 * (top as u64 + low as u64);
                f.seek_relative(k as i64).ok()?;
                pos += k;
                if pos > total {
                    return None;
                }
            }
            pend.push((s as usize, Gen { deg, w, d }));
        }
    };
    go();
    res.st.f.set_len(kept)?;
    res.st.f.seek(SeekFrom::Start(kept))?;
    res.st.len.store(kept, Release);
    // Records of degrees begun but not finished are void from here on.
    if kept > 0 {
        res.st.append(&[255; 8]);
    }
    Ok(done)
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let tm: i32 = a[1].parse()?;
    let start = Instant::now();
    let al = Alg::new(tm);
    assert!((0..=tm).all(|d| al.dim(d) <= 65536));
    let mut subs: Vec<Sub> = profiles(tm)
        .into_iter()
        .map(|m| {
            let mut s = Sub::new(m.clone());
            s.fill(&m, &al);
            s
        })
        .collect();
    subs.sort_by_key(|s| s.dim);
    let mut res = Res {
        al,
        c: (0..=tm as usize + 1).map(|_| Col::new()).collect(),
        st: {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&a[2])?;
            // SAFETY: a fresh shared read-only mapping (PROT_READ, MAP_SHARED | MAP_NORESERVE).
            let map = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    1 << 42,
                    1,
                    0x4001,
                    std::os::fd::AsRawFd::as_raw_fd(&f),
                    0,
                )
            };
            assert!(map as isize != -1, "mmap failed");
            let len = f.metadata()?.len();
            Store {
                f,
                len: len.into(),
                lock: Default::default(),
                map,
            }
        },
    };
    let done = load(&mut res)?;
    if res.c[0].is_empty() {
        res.c[0].push(Gen {
            deg: 0,
            w: 0,
            d: vec![],
        });
        let mut o = vec![];
        for x in [0u32; 4] {
            o.extend(x.to_le_bytes());
        }
        res.st.append(&o);
    }
    eprintln!(
        "set up {:.1} s, {} subalgebras, dim A({tm}) = {}, resuming after {done}",
        start.elapsed().as_secs_f64(),
        subs.len(),
        res.al.dim(tm)
    );
    // Several degrees at once: (s, t) needs (s, t - 1) and (s - 1, t), so degree t follows t - 1 by one step in s.
    let progress = std::sync::Mutex::new(vec![0usize; tm as usize + 1]);
    progress.lock().unwrap()[..=done as usize].fill(usize::MAX);
    let bell = std::sync::Condvar::new();
    let wait = |t: i32, s: usize| {
        let mut g = progress.lock().unwrap();
        while g[t as usize] < s {
            g = bell.wait(g).unwrap();
        }
    };
    let tell = |t: i32, s: usize| {
        progress.lock().unwrap()[t as usize] = s;
        bell.notify_all();
    };
    // A failed check in one worker must end the program, not leave the others waiting.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |x| {
        hook(x);
        std::process::exit(101);
    }));
    let workers: usize = std::env::var("CMOT_WORKERS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(6);
    let next = std::sync::atomic::AtomicI32::new(done + 1);
    let degree = |t: i32| -> anyhow::Result<()> {
        let tt = Instant::now();
        // The zero signature blocks of d_{s-1}, if they were built with the same subalgebra, and their ranks.
        let mut prev: Option<(usize, BTreeMap<i32, Bits>, BTreeMap<i32, usize>)> = None;
        for s in 1..=t as usize {
            wait(t - 1, s);
            let mut xs: Vec<(i32, Vec<Row>)> = vec![];
            let bi = subs
                .iter()
                .enumerate()
                .filter(|(_, b)| t as i64 >= b.slope * (s as i64 + 1) + b.top)
                .map(|x| x.0)
                .max_by_key(|&i| subs[i].dim)
                .unwrap();
            let b = &subs[bi];
            if s == 1 {
                if (t as u32).is_power_of_two() {
                    let i = (0..res.al.dim(t))
                        .find(|&i| res.al.r[t as usize][i][0] == t as u32)
                        .unwrap();
                    xs.push((
                        res.al.w[t as usize][i],
                        vec![Row {
                            g: 0,
                            d: t,
                            i: i as u32,
                        }],
                    ));
                }
                prev = None;
            } else {
                let (m, mr) = match prev.take() {
                    Some((i, m, r)) if i == bi => (m, r),
                    _ => {
                        let m = clock(2, || res.zero_blocks(s - 1, t, b));
                        let r = clock(6, || ranks(&m));
                        (m, r)
                    }
                };
                let n = clock(2, || res.zero_blocks(s, t, b));
                let mut nr = clock(6, || ranks(&n));
                let mut n = n;
                for (w, mb) in &m {
                    let (r1, r2) = (mr[w], nr.get(w).copied().unwrap_or(0));
                    assert!(mb.rows >= r1 + r2, "not exact at ({s}, {t}), weight {w}");
                    let new = mb.rows - r1 - r2;
                    if new == 0 {
                        continue;
                    }
                    let mut rows = vec![];
                    let mut l: Vec<(i32, Row)> = vec![];
                    res.sorted(s - 1, t, b, |x, r| {
                        if x == *w {
                            l.push((x, r))
                        }
                    });
                    rows.extend(l.into_iter().map(|x| x.1));
                    for v in clock(7, || {
                        Res::new_cycles(mb, n.get(w).filter(|x| x.rows > 0), new)
                    }) {
                        // The new generator is a row of d_s of zero signature.
                        let e = n.entry(*w).or_default();
                        if e.cols == 0 {
                            e.cols = mb.rows;
                            e.words = mb.rows.div_ceil(64);
                        }
                        let mut line = vec![0u64; e.words];
                        for &i in &v {
                            line[i / 64] |= 1 << (i % 64);
                        }
                        e.v.extend(line);
                        e.rows += 1;
                        *nr.entry(*w).or_default() += 1;
                        xs.push((*w, v.into_iter().map(|i| rows[i]).collect()));
                    }
                }
                prev = Some((bi, n, nr));
            }
            if xs.is_empty() {
                tell(t, s);
                continue;
            }
            res.lift(s, t, b, &mut xs);
            for (w, x) in &xs {
                res.add(s, t, *w, x);
            }
            tell(t, s);
        }
        res.st.f.sync_data()?;
        let mut o = u32::MAX.to_le_bytes().to_vec();
        o.extend((t as u32).to_le_bytes());
        res.st.append(&o);
        res.st.f.sync_data()?;
        tell(t, usize::MAX);
        if t % 5 == 0 || t == tm || t > 120 {
            let n: usize = res.c.iter().map(|c| c.len()).sum();
            let terms: usize = res
                .c
                .iter()
                .flat_map(|c| c.iter())
                .flat_map(|g| &g.d)
                .map(|b| b.top as usize + b.low as usize)
                .sum();
            eprintln!(
                "t {t}: {:.2} s, total {:.1} s, {n} generators, {terms} terms, clocks \
                 extract/products/zero/solve/build/apply/rank/cycles {:?}, calls/items {:?}",
                tt.elapsed().as_secs_f64(),
                start.elapsed().as_secs_f64(),
                P.iter()
                    .map(|x| x.load(std::sync::atomic::Ordering::Relaxed) / 100_000)
                    .map(|x| x as f64 / 10.)
                    .collect::<Vec<_>>(),
                N.iter()
                    .map(|x| x.load(std::sync::atomic::Ordering::Relaxed))
                    .collect::<Vec<_>>()
            );
        }
        Ok(())
    };
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| {
                loop {
                    let t = next.fetch_add(1, AcqRel);
                    if t > tm {
                        break;
                    }
                    degree(t).unwrap();
                }
            });
        }
    });
    let first: Vec<HashMap<i32, usize>> = res
        .c
        .iter()
        .map(|c| {
            let mut m = HashMap::new();
            for (i, g) in c.iter().enumerate() {
                m.entry(g.deg).or_insert(i);
            }
            m
        })
        .collect();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for (s, c) in res.c.iter().enumerate() {
        let mut n: BTreeMap<i32, usize> = BTreeMap::new();
        for (i, g) in c.iter().enumerate() {
            let k = i - first[s][&g.deg];
            *n.entry(g.deg).or_default() += 1;
            writeln!(out, "G {s} {} {k} {}", g.deg, g.w)?;
            for b in &g.d {
                let y = &res.c[s - 1][b.tg as usize];
                let (d, j) = (g.deg - y.deg, b.tg as usize - first[s - 1][&y.deg]);
                if d == 0 {
                    writeln!(out, "D {s} {} {k} {j} {}", g.deg, g.w - y.w)?;
                } else if d & (d - 1) == 0 {
                    // Sq(2^i) is the first basis element of its degree.
                    let terms = res.st.terms(b, true);
                    if (b.top > 0 && terms[0] == 0) || (b.low > 0 && terms[b.top as usize] == 0) {
                        let p = g.w - y.w - if d == 1 { 0 } else { d / 2 };
                        writeln!(out, "H {} {s} {} {k} {j} {p}", d.trailing_zeros(), g.deg)?;
                    }
                }
            }
        }
        for (t, n) in n {
            writeln!(out, "{s} {t} {n}")?;
        }
    }
    out.flush()?;
    eprintln!(
        "{}",
        std::fs::read_to_string("/proc/self/status")?
            .lines()
            .find(|l| l.starts_with("VmHWM"))
            .unwrap_or("")
    );
    Ok(())
}
fn ranks(m: &BTreeMap<i32, Bits>) -> BTreeMap<i32, usize> {
    m.iter()
        .collect::<Vec<_>>()
        .into_maybe_par_iter()
        .map(|(w, b)| (*w, b.rank()))
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}
