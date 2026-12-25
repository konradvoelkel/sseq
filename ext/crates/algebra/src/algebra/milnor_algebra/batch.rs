//! Many Milnor products at once, at the prime 2.
//!
//! Building a matrix of a map out of a free module multiplies the same few operations into many
//! elements, and the results land in known places of known rows. A [`BatchProduct`] records one
//! such product `Sq(R) · s`, where `s` is a sum of basis elements, together with where its result
//! goes; [`multiply_batch`] evaluates a list of them into row-major `u32` limbs.
//!
//! With the `gpu` feature, large batches run on an NVIDIA GPU (the `cuda` module), and
//! [`cpu_multiply_batch`] is the reference the device is checked against bit for bit.
//!
//! Only the classical algebra at `p = 2` with trivial profile is supported: the terms are ranked
//! with [`SeqnoTables`](super::SeqnoTables), which exist exactly there.

use std::{
    ops::{Range, RangeInclusive},
    sync::Arc,
};

use maybe_rayon::prelude::*;

use super::{MilnorAlgebra, PPart, antidiagonal};
use crate::algebra::Algebra;

/// Marks a column of a `col_map` that the output does not keep.
pub const COL_MAP_DROP: u32 = u32::MAX;

/// One product `Sq(R) · s` and where its result lands.
///
/// `R` is basis element `r_idx` of degree `r_degree`, and `s` is the sum of the basis elements
/// `term_indices` of degree `s_degree`. The product, of degree `r_degree + s_degree`, is added
/// into row `row` with its basis element `i` at column `out_offset + i`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BatchProduct {
    pub r_degree: i32,
    pub r_idx: usize,
    pub s_degree: i32,
    /// Shared, because one list usually serves many products: it depends only on the element
    /// being multiplied, not on the operation or the row.
    pub term_indices: Arc<[usize]>,
    pub row: usize,
    pub out_offset: usize,
}

/// One block of output limbs, row-major.
///
/// A trait so that a backend can hand over its own buffer (for instance page-locked memory the
/// device wrote into) without copying it.
pub trait LimbBlock: Send + Sync {
    fn limbs(&self) -> &[u32];
}

impl LimbBlock for Vec<u32> {
    fn limbs(&self) -> &[u32] {
        self
    }
}

/// The result of [`multiply_batch`]: rows of `num_limbs` little-endian `u32` limbs, bit `i` of a
/// row being column `i`, stored as consecutive blocks of whole rows.
pub struct BatchOutput {
    blocks: Vec<Box<dyn LimbBlock>>,
    num_limbs: usize,
}

impl BatchOutput {
    /// Wrap blocks of whole rows, in row order.
    pub fn from_blocks(blocks: Vec<Box<dyn LimbBlock>>, num_limbs: usize) -> Self {
        debug_assert!(
            blocks
                .iter()
                .all(|b| b.limbs().len().is_multiple_of(num_limbs))
        );
        Self { blocks, num_limbs }
    }

    /// Wrap row-major limbs.
    pub fn from_limbs(limbs: Vec<u32>, num_limbs: usize) -> Self {
        Self::from_blocks(vec![Box::new(limbs)], num_limbs)
    }

    pub fn num_limbs(&self) -> usize {
        self.num_limbs
    }

    pub fn rows(&self) -> usize {
        self.blocks.iter().map(|b| b.limbs().len()).sum::<usize>() / self.num_limbs
    }

    /// The rows, in order.
    pub fn iter_rows(&self) -> impl Iterator<Item = &[u32]> {
        let n = self.num_limbs;
        self.blocks
            .iter()
            .flat_map(move |b| b.limbs().chunks_exact(n))
    }
}

impl PartialEq for BatchOutput {
    fn eq(&self, other: &Self) -> bool {
        self.num_limbs == other.num_limbs && self.iter_rows().eq(other.iter_rows())
    }
}

impl Eq for BatchOutput {}

impl std::fmt::Debug for BatchOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchOutput")
            .field("rows", &self.rows())
            .field("num_limbs", &self.num_limbs)
            .finish()
    }
}

/// The limbs per row of an output `num_cols` wide. At least one, so that every row has a place.
pub(super) fn num_limbs(num_cols: usize) -> usize {
    num_cols.div_ceil(32).max(1)
}

/// Where the term of basis index `idx` of a product with column offset `out_offset` lands, if it
/// is kept.
///
/// Without a `col_map` this is `out_offset + idx`. With one, the output is in masked coordinates:
/// `col_map[out_offset + idx]` is the masked column of each full column, or [`COL_MAP_DROP`]. A
/// column at or past `num_limbs * 32` is dropped either way, which is how an output narrower than
/// its target degree keeps only a prefix. The device kernel applies the same rule.
#[inline]
pub(super) fn output_bit(
    out_offset: usize,
    idx: usize,
    col_map: Option<&[u32]>,
    num_limbs: usize,
) -> Option<usize> {
    let mut bit = out_offset + idx;
    if let Some(map) = col_map {
        bit = match map.get(bit) {
            Some(&m) if m != COL_MAP_DROP => m as usize,
            _ => return None,
        };
    }
    (bit / 32 < num_limbs).then_some(bit)
}

/// Whether [`multiply_batch`] supports `algebra`.
pub fn batch_applicable(algebra: &MilnorAlgebra) -> bool {
    algebra.seqno_applicable()
}

/// Whether [`multiply_batch`] can run batches on a GPU: built with the `gpu` feature, and a
/// device was found. Opens the device on first use.
pub fn gpu_available() -> bool {
    #[cfg(feature = "gpu")]
    return super::cuda::available();
    #[cfg(not(feature = "gpu"))]
    false
}

/// Kernel launches so far, process-wide (always 0 without the `gpu` feature). For tests, which
/// check that a batch they compare against [`cpu_multiply_batch`] actually ran on the device.
pub fn gpu_launches() -> u64 {
    #[cfg(feature = "gpu")]
    return super::cuda::LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "gpu"))]
    0
}

/// Batches that failed on the GPU and were recomputed on the CPU so far, process-wide. The result
/// is right either way, so this is how a test notices a device that is not doing the work.
pub fn gpu_failures() -> u64 {
    #[cfg(feature = "gpu")]
    return super::cuda::FAILURES.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "gpu"))]
    0
}

/// Evaluate `products` into `num_rows` rows of `num_cols` columns, on the CPU.
///
/// See [`multiply_batch`] for the requirements.
pub fn cpu_multiply_batch(
    algebra: &MilnorAlgebra,
    num_cols: usize,
    col_map: Option<&[u32]>,
    num_rows: usize,
    products: &[BatchProduct],
) -> BatchOutput {
    let num_limbs = num_limbs(num_cols);
    let mut limbs = vec![0u32; num_rows * num_limbs];
    if products.is_empty() {
        return BatchOutput::from_limbs(limbs, num_limbs);
    }
    let tables = algebra.seqno_tables();
    for prod in products {
        let degree = prod.r_degree + prod.s_degree;
        if algebra.dimension(degree) == 0 {
            continue;
        }
        let r = algebra
            .basis_element_from_index(prod.r_degree, prod.r_idx)
            .p_part;
        let row = &mut limbs[prod.row * num_limbs..][..num_limbs];
        for &ti in prod.term_indices.iter() {
            let s = algebra.basis_element_from_index(prod.s_degree, ti).p_part;
            antidiagonal::for_each_term(degree, r, s, |t: PPart| {
                let idx = tables.rank(t, degree);
                if let Some(bit) = output_bit(prod.out_offset, idx, col_map, num_limbs) {
                    row[bit / 32] ^= 1 << (bit % 32);
                }
            });
        }
    }
    BatchOutput::from_limbs(limbs, num_limbs)
}

/// Evaluate `products` into `num_rows` rows of `num_cols` columns.
///
/// Each product is added (mod 2) into its row; see [`BatchProduct`]. With `col_map`, a term lands
/// in column `col_map[out_offset + idx]`, or nowhere if that is [`COL_MAP_DROP`] or past the end of
/// the map; `num_cols` is then the masked width. Terms landing at or past `num_cols` rounded up to
/// a multiple of 32 are dropped.
///
/// The algebra must satisfy [`batch_applicable`], every product's `row` must be below `num_rows`,
/// and the basis and the seqno tables of the algebra must be computed through every product's
/// degree.
///
/// With the `gpu` feature a large batch runs on the GPU when one is available, and the result is
/// the same bit for bit. A failure on the device is reported and the batch is computed on the CPU
/// instead.
pub fn multiply_batch(
    algebra: &MilnorAlgebra,
    num_cols: usize,
    col_map: Option<&[u32]>,
    num_rows: usize,
    products: &[BatchProduct],
) -> BatchOutput {
    #[cfg(feature = "gpu")]
    if let Some(result) =
        super::cuda::multiply_batch(algebra, num_cols, col_map, num_rows, products)
    {
        match result {
            Ok(out) => return out,
            Err(e) => super::cuda::report_failure(&e),
        }
    }
    cpu_multiply_batch(algebra, num_cols, col_map, num_rows, products)
}

/// Walk widths the kernel is instantiated for: `multiply_antidiag_6` to `_10`.
pub(super) const WIDTHS: RangeInclusive<usize> = 6..=PPart::MAX_LEN;

/// The walk width of a product of `degree`: the number of $\xi_i$ that can occur, at least the
/// smallest of [`WIDTHS`].
pub(super) fn width_for_degree(degree: i32) -> usize {
    let mut n = 0;
    while n < PPart::MAX_LEN && (1i64 << (n + 1)) - 1 <= i64::from(degree) {
        n += 1;
    }
    n.max(*WIDTHS.start())
}

/// The number of basis elements below each degree up to `max_degree`, followed by their total.
///
/// Adding entry `d` to the index of a basis element of degree `d` numbers the basis through all
/// degrees, which is how [`multiply_shared`] names its terms.
pub fn basis_starts(algebra: &MilnorAlgebra, max_degree: i32) -> Vec<u32> {
    let mut start = 0u32;
    let mut starts = vec![0];
    for degree in 0..=max_degree {
        start = u32::try_from(algebra.dimension(degree))
            .ok()
            .and_then(|dim| start.checked_add(dim))
            .expect("the basis has 2^32 elements");
        starts.push(start);
    }
    starts
}

/// One product `Sq(R) · s` for [`SharedProducts::push`], where `s` is a range of a list of terms.
#[derive(Clone, Debug)]
pub struct SharedProduct<'a> {
    pub r: PPart,
    /// The degree of all terms of `s`.
    pub s_degree: i32,
    /// The place of `s` in the list of terms.
    pub terms: Range<u32>,
    /// The rows the product is added to. It is computed once, however many there are. A row that
    /// occurs twice gets it twice, which is not at all.
    pub rows: &'a [u32],
    /// The column of basis element 0 of the degree of the product.
    pub out_offset: u32,
}

/// Products `Sq(R) · s` whose right factors are ranges of one list of terms, for
/// [`multiply_shared`].
///
/// This describes the same thing as a list of [`BatchProduct`]s, for batches in which each `s` is
/// multiplied by many operations: a product takes a few words, whatever the length of `s`.
#[derive(Clone, Debug, Default)]
pub struct SharedProducts {
    /// The products by walk width, starting from the first of [`WIDTHS`].
    pub(super) by_width: [ProductArrays; *WIDTHS.end() - *WIDTHS.start() + 1],
    /// The largest degree of a product.
    pub(super) max_degree: i32,
    /// The least length of the list of terms, and the least number of rows, that the products fit.
    terms_end: u32,
    rows_end: u32,
}

/// Products of one walk width, as the parallel arrays the device reads.
#[derive(Clone, Debug, Default)]
pub(super) struct ProductArrays {
    /// `R`, as [`PPart::bits`].
    pub(super) r: Vec<u64>,
    /// Where the terms of `s` start in the list, and how many there are.
    pub(super) term_start: Vec<u32>,
    pub(super) term_count: Vec<u32>,
    /// The rows of all products, one after the other, and where those of each product end.
    pub(super) rows: Vec<u32>,
    pub(super) row_ends: Vec<u32>,
    pub(super) out_offset: Vec<u32>,
}

impl ProductArrays {
    /// Append the products of all `parts`, in order. Each part is freed once it is copied.
    fn concat(parts: Vec<Self>) -> Self {
        let n = parts.iter().map(|p| p.r.len()).sum();
        let mut all = Self {
            r: Vec::with_capacity(n),
            term_start: Vec::with_capacity(n),
            term_count: Vec::with_capacity(n),
            rows: Vec::with_capacity(parts.iter().map(|p| p.rows.len()).sum()),
            row_ends: Vec::with_capacity(n),
            out_offset: Vec::with_capacity(n),
        };
        for part in parts {
            all.r.extend(part.r);
            all.term_start.extend(part.term_start);
            all.term_count.extend(part.term_count);
            let before = all.rows.len() as u32;
            all.rows.extend(part.rows);
            all.row_ends
                .extend(part.row_ends.into_iter().map(|end| before + end));
            all.out_offset.extend(part.out_offset);
        }
        all
    }

    /// The rows of product `i`.
    pub(super) fn rows_of(&self, i: usize) -> &[u32] {
        let start = if i == 0 { 0 } else { self.row_ends[i - 1] };
        &self.rows[start as usize..self.row_ends[i] as usize]
    }
}

impl SharedProducts {
    /// No products.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a product to the batch.
    pub fn push(&mut self, product: SharedProduct) {
        let SharedProduct {
            r,
            s_degree,
            terms,
            rows,
            out_offset,
        } = product;
        let Some(&last_row) = rows.iter().max() else {
            return;
        };
        let degree = s_degree
            + r.iter()
                .enumerate()
                .fold(0, |d, (i, e)| d + e as i32 * ((2 << i) - 1));
        let group = &mut self.by_width[width_for_degree(degree) - WIDTHS.start()];
        group.r.push(r.bits());
        group.term_start.push(terms.start);
        group.term_count.push(terms.len() as u32);
        group.rows.extend(rows);
        group
            .row_ends
            .push(u32::try_from(group.rows.len()).expect("the batch has 2^32 rows"));
        group.out_offset.push(out_offset);
        self.max_degree = self.max_degree.max(degree);
        self.terms_end = self.terms_end.max(terms.end);
        self.rows_end = self.rows_end.max(last_row + 1);
    }

    /// The products of all `parts`, which can be collected in parallel.
    pub fn concat(parts: Vec<Self>) -> Self {
        let mut all = Self::new();
        let mut by_width: Vec<Vec<ProductArrays>> = WIDTHS.map(|_| vec![]).collect();
        for part in parts {
            all.max_degree = all.max_degree.max(part.max_degree);
            all.terms_end = all.terms_end.max(part.terms_end);
            all.rows_end = all.rows_end.max(part.rows_end);
            for (group, arrays) in by_width.iter_mut().zip(part.by_width) {
                group.push(arrays);
            }
        }
        let by_width: Vec<ProductArrays> = by_width
            .into_maybe_par_iter()
            .map(ProductArrays::concat)
            .collect();
        all.by_width = by_width.try_into().expect("one group per walk width");
        all
    }

    /// The number of (product, term) pairs.
    pub fn num_terms(&self) -> usize {
        self.by_width
            .iter()
            .flat_map(|group| &group.term_count)
            .map(|&n| n as usize)
            .sum()
    }
}

/// Evaluate `products` into `num_rows` rows of `num_cols` columns, on the CPU.
///
/// See [`multiply_shared`] for the requirements.
pub fn cpu_multiply_shared(
    algebra: &MilnorAlgebra,
    num_cols: usize,
    col_map: Option<&[u32]>,
    num_rows: usize,
    terms: &[u32],
    products: &SharedProducts,
) -> BatchOutput {
    let num_limbs = num_limbs(num_cols);
    let mut limbs = vec![0u32; num_rows * num_limbs];
    if products.num_terms() == 0 {
        return BatchOutput::from_limbs(limbs, num_limbs);
    }
    let tables = algebra.seqno_tables();
    let starts = basis_starts(algebra, products.max_degree);
    for group in &products.by_width {
        for (i, &r) in group.r.iter().enumerate() {
            let list = &terms[group.term_start[i] as usize..][..group.term_count[i] as usize];
            let Some(&first) = list.first() else {
                continue;
            };
            let s_degree = starts.partition_point(|&start| start <= first) - 1;
            let basis = algebra.ppart_table(s_degree as i32);
            let r = PPart::from_bits(r);
            let degree = s_degree as i32
                + tables
                    .xi()
                    .iter()
                    .zip(r.iter())
                    .map(|(&xi, e)| xi * e as i32)
                    .sum::<i32>();
            let mut bits = vec![];
            for &term in list {
                let s = basis[(term - starts[s_degree]) as usize];
                antidiagonal::for_each_term(degree, r, s, |t: PPart| {
                    let idx = tables.rank(t, degree);
                    let offset = group.out_offset[i] as usize;
                    bits.extend(output_bit(offset, idx, col_map, num_limbs));
                });
            }
            for &row in group.rows_of(i) {
                let row = &mut limbs[row as usize * num_limbs..][..num_limbs];
                for &bit in &bits {
                    row[bit / 32] ^= 1 << (bit % 32);
                }
            }
        }
    }
    BatchOutput::from_limbs(limbs, num_limbs)
}

/// [`multiply_batch`] for products that share their right factors.
///
/// `terms` holds basis elements numbered as [`basis_starts`] says, and `products` names ranges of
/// it, each within one degree. On the GPU every list is then uploaded once, and the kernel finds
/// the term of an item by itself, where [`multiply_batch`] writes out the terms of every product.
///
/// # Panics
///
/// If a product names terms past the end of the list, or a row at or past `num_rows`, or if a term
/// has a larger degree than all products. It is not checked that the terms of a product have the
/// degree it says; if they do not, the output is wrong or the device fails.
pub fn multiply_shared(
    algebra: &MilnorAlgebra,
    num_cols: usize,
    col_map: Option<&[u32]>,
    num_rows: usize,
    terms: &[u32],
    products: &SharedProducts,
) -> BatchOutput {
    // The kernel does not check this.
    assert!(products.terms_end as usize <= terms.len());
    assert!(products.rows_end as usize <= num_rows);
    if let Some(&last_term) = terms.iter().max() {
        let num_elements = basis_starts(algebra, products.max_degree).last().copied();
        assert!(Some(last_term) < num_elements, "a term is not in the basis");
    }
    #[cfg(feature = "gpu")]
    if let Some(result) =
        super::cuda::multiply_shared(algebra, num_cols, col_map, num_rows, terms, products)
    {
        match result {
            Ok(out) => return out,
            Err(e) => super::cuda::report_failure(&e),
        }
    }
    cpu_multiply_shared(algebra, num_cols, col_map, num_rows, terms, products)
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashMap;

    use fp::{prime::TWO, vector::FpVector};

    use super::*;

    /// A small deterministic generator (xorshift64*), so the tests need no `rand`.
    pub(crate) struct TestRng(u64);

    impl TestRng {
        pub(crate) fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
        }

        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        /// Uniform in `lo..=hi`.
        pub(crate) fn range(&mut self, lo: usize, hi: usize) -> usize {
            lo + (self.next() % (hi - lo + 1) as u64) as usize
        }

        /// True with probability `p`.
        pub(crate) fn chance(&mut self, p: f64) -> bool {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
        }
    }

    /// A random batch: products of random operations into random sums, `num_rows` rows of
    /// several blocks each, through degree `max_degree`. Returns the products and the width.
    pub(crate) fn random_batch(
        algebra: &MilnorAlgebra,
        rng: &mut TestRng,
        max_degree: i32,
        num_rows: usize,
        blocks_per_row: usize,
    ) -> (Vec<BatchProduct>, usize) {
        let mut products = Vec::new();
        let mut width = 0;
        for row in 0..num_rows {
            let out_degree = rng.range(max_degree as usize / 2, max_degree as usize) as i32;
            let block = algebra.dimension(out_degree);
            for b in 0..blocks_per_row {
                let r_degree = rng.range(1, out_degree as usize) as i32;
                let s_degree = out_degree - r_degree;
                let r_dim = algebra.dimension(r_degree);
                let s_dim = algebra.dimension(s_degree);
                if r_dim == 0 || s_dim == 0 {
                    continue;
                }
                let terms: Vec<usize> = (0..s_dim).filter(|_| rng.chance(0.5)).collect();
                if terms.is_empty() {
                    continue;
                }
                products.push(BatchProduct {
                    r_degree,
                    r_idx: rng.range(0, r_dim - 1),
                    s_degree,
                    term_indices: terms.into(),
                    row,
                    out_offset: b * block,
                });
            }
            width = width.max(blocks_per_row * block);
        }
        (products, width)
    }

    /// `products` with shared lists: equal lists of one degree are stored once.
    pub(crate) fn share(
        algebra: &MilnorAlgebra,
        max_degree: i32,
        products: &[BatchProduct],
    ) -> (Vec<u32>, SharedProducts) {
        let starts = basis_starts(algebra, max_degree);
        let mut terms = Vec::new();
        let mut lists = HashMap::new();
        let mut shared = SharedProducts::new();
        for p in products {
            let list = lists
                .entry((p.s_degree, Arc::clone(&p.term_indices)))
                .or_insert_with(|| {
                    let from = terms.len() as u32;
                    let start = starts[p.s_degree as usize];
                    terms.extend(p.term_indices.iter().map(|&i| start + i as u32));
                    from..terms.len() as u32
                });
            shared.push(SharedProduct {
                r: algebra.basis_element_from_index(p.r_degree, p.r_idx).p_part,
                s_degree: p.s_degree,
                terms: list.clone(),
                rows: &[p.row as u32],
                out_offset: p.out_offset as u32,
            });
        }
        (terms, shared)
    }

    /// `products`, followed by other operations of the same degrees on the same lists.
    pub(crate) fn repeat_lists(
        algebra: &MilnorAlgebra,
        rng: &mut TestRng,
        products: &[BatchProduct],
    ) -> Vec<BatchProduct> {
        let mut all = products.to_vec();
        for p in products {
            all.push(BatchProduct {
                r_idx: rng.range(0, algebra.dimension(p.r_degree) - 1),
                ..p.clone()
            });
        }
        all
    }

    pub(crate) fn algebra(max_degree: i32) -> MilnorAlgebra {
        let algebra = MilnorAlgebra::new(TWO, false);
        algebra.compute_basis(max_degree);
        algebra.compute_seqno_tables(max_degree);
        algebra
    }

    /// The batch against one multiplication per term.
    #[test]
    fn cpu_batch_matches_multiply() {
        let max_degree = 80;
        let algebra = algebra(max_degree);
        let mut rng = TestRng::new(0);
        let (products, width) = random_batch(&algebra, &mut rng, max_degree, 24, 3);
        let out = cpu_multiply_batch(&algebra, width, None, 24, &products);

        let mut want = vec![FpVector::new(TWO, width); 24];
        for p in &products {
            let degree = p.r_degree + p.s_degree;
            let mut s = FpVector::new(TWO, algebra.dimension(p.s_degree));
            for &i in p.term_indices.iter() {
                s.set_entry(i, 1);
            }
            let mut prod = FpVector::new(TWO, algebra.dimension(degree));
            for (i, _) in s.iter_nonzero() {
                algebra.multiply_basis_elements(
                    prod.as_slice_mut(),
                    1,
                    p.r_degree,
                    p.r_idx,
                    p.s_degree,
                    i,
                );
            }
            for (i, c) in prod.iter_nonzero() {
                want[p.row].add_basis_element(p.out_offset + i, c);
            }
        }
        for (row, (got, want)) in out.iter_rows().zip(&want).enumerate() {
            let got: Vec<usize> = (0..width)
                .filter(|&c| got[c / 32] >> (c % 32) & 1 == 1)
                .collect();
            let want: Vec<usize> = want.iter_nonzero().map(|(i, _)| i).collect();
            assert_eq!(got, want, "row {row}");
        }
    }

    /// A `col_map` gathers the columns of the full output.
    #[test]
    fn cpu_batch_col_map_gathers() {
        let max_degree = 60;
        let algebra = algebra(max_degree);
        let mut rng = TestRng::new(1);
        let (products, width) = random_batch(&algebra, &mut rng, max_degree, 16, 2);
        let full = cpu_multiply_batch(&algebra, width, None, 16, &products);

        let kept: Vec<usize> = (0..width).filter(|_| rng.chance(0.3)).collect();
        let mut map = vec![COL_MAP_DROP; width];
        for (j, &c) in kept.iter().enumerate() {
            map[c] = j as u32;
        }
        let masked = cpu_multiply_batch(&algebra, kept.len(), Some(&map), 16, &products);
        for (f, m) in full.iter_rows().zip(masked.iter_rows()) {
            for (j, &c) in kept.iter().enumerate() {
                assert_eq!(f[c / 32] >> (c % 32) & 1, m[j / 32] >> (j % 32) & 1);
            }
        }
    }
    /// A range past the end of the list never reaches the kernel.
    #[test]
    #[should_panic(expected = "terms_end")]
    fn shared_ranges_are_checked() {
        let mut shared = SharedProducts::new();
        shared.push(SharedProduct {
            r: PPart::try_from_slice(&[4]).unwrap(),
            s_degree: 16,
            terms: 0..2,
            rows: &[0],
            out_offset: 0,
        });
        multiply_shared(&algebra(20), 100, None, 1, &[0], &shared);
    }

    /// Nor does a term that is no basis element.
    #[test]
    #[should_panic(expected = "not in the basis")]
    fn shared_terms_are_checked() {
        let mut shared = SharedProducts::new();
        shared.push(SharedProduct {
            r: PPart::try_from_slice(&[4]).unwrap(),
            s_degree: 16,
            terms: 0..1,
            rows: &[0],
            out_offset: 0,
        });
        multiply_shared(&algebra(20), 100, None, 1, &[1 << 20], &shared);
    }

    /// Shared lists give the same output as one list per product, in one piece or concatenated.
    #[test]
    fn cpu_shared_matches_batch() {
        let max_degree = 140;
        let algebra = algebra(max_degree);
        let mut rng = TestRng::new(2);
        let (products, width) = random_batch(&algebra, &mut rng, max_degree, 16, 2);
        let products = repeat_lists(&algebra, &mut rng, &products);
        let map: Vec<u32> = (0..width as u32)
            .map(|c| if c % 3 == 0 { c / 3 } else { COL_MAP_DROP })
            .collect();
        let (terms, shared) = share(&algebra, max_degree, &products);
        assert!(terms.len() < shared.num_terms());

        for (num_cols, col_map) in [(width, None), (width.div_ceil(3), Some(&map[..]))] {
            let want = cpu_multiply_batch(&algebra, num_cols, col_map, 16, &products);
            let got = cpu_multiply_shared(&algebra, num_cols, col_map, 16, &terms, &shared);
            assert_eq!(got, want);
            let parts = vec![shared.clone(), SharedProducts::new(), shared.clone()];
            let twice = SharedProducts::concat(parts);
            assert_eq!(twice.num_terms(), 2 * shared.num_terms());
            let got = cpu_multiply_shared(&algebra, num_cols, col_map, 16, &terms, &twice);
            assert!(got.iter_rows().flatten().all(|&limb| limb == 0));
        }
    }

    /// [`share`], with one product for all of `products` that differ only in their rows.
    pub(crate) fn merge_rows(
        algebra: &MilnorAlgebra,
        max_degree: i32,
        products: &[BatchProduct],
    ) -> (Vec<u32>, SharedProducts) {
        let starts = basis_starts(algebra, max_degree);
        let mut rows: HashMap<_, Vec<u32>> = HashMap::new();
        for p in products {
            rows.entry((
                p.r_degree,
                p.r_idx,
                p.s_degree,
                &p.term_indices,
                p.out_offset,
            ))
            .or_default()
            .push(p.row as u32);
        }
        assert!(rows.len() < products.len());
        let mut terms = vec![];
        let mut merged = SharedProducts::new();
        for ((r_degree, r_idx, s_degree, indices, out_offset), rows) in &rows {
            let from = terms.len() as u32;
            terms.extend(
                indices
                    .iter()
                    .map(|&i| starts[*s_degree as usize] + i as u32),
            );
            merged.push(SharedProduct {
                r: algebra.basis_element_from_index(*r_degree, *r_idx).p_part,
                s_degree: *s_degree,
                terms: from..terms.len() as u32,
                rows,
                out_offset: *out_offset as u32,
            });
        }
        (terms, merged)
    }

    /// `products`, each also in other rows, for some of them in one row twice.
    pub(crate) fn copy_to_rows(products: &[BatchProduct], num_rows: usize) -> Vec<BatchProduct> {
        let mut all = products.to_vec();
        for (k, p) in products.iter().enumerate() {
            for shift in [5, 9, 5 * (k % 2)] {
                let row = (p.row + shift) % num_rows;
                all.push(BatchProduct { row, ..p.clone() });
            }
        }
        all
    }

    /// Products that differ only in their rows, sent once with the list of rows, give the same
    /// output as one product per row, also when a row occurs twice.
    #[test]
    fn cpu_rows_share_products() {
        let max_degree = 120;
        let algebra = algebra(max_degree);
        let mut rng = TestRng::new(3);
        let (products, width) = random_batch(&algebra, &mut rng, max_degree, 16, 2);
        let copies = copy_to_rows(&products, 16);
        let (terms, merged) = merge_rows(&algebra, max_degree, &copies);
        let want = cpu_multiply_batch(&algebra, width, None, 16, &copies);
        let got = cpu_multiply_shared(&algebra, width, None, 16, &terms, &merged);
        assert_eq!(got, want);
    }
}
