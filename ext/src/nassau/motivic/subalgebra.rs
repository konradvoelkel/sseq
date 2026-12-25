//! The subalgebras of $A_C/\tau$ for Nassau's algorithm.

use std::{collections::BTreeSet, ops::Range, sync::OnceLock};

use algebra::milnor_algebra::PPart;

use super::operations::{Operations, xi_degree};

/// A sub-Hopf-algebra `B` of $A_C/\tau$ and the signatures it defines.
///
/// `B` is dual to a quotient $E(\tau_0, \dots, \tau_n) \otimes
/// \mathbb{F}_2[\xi_m] / \xi_m^{2^{h_m}}$. In the classical notation its basis consists of the
/// $Sq(R)$ whose bits lie in a mask, and the signature of $Sq(R)$ is what the mask keeps of $R$.
///
/// There are hundreds of these, of which a resolution uses few, so the list of the operations by
/// signature is made when it is first needed.
pub(super) struct Subalgebra {
    /// The masks of $r_1, r_2, \dots$.
    masks: Vec<u32>,
    /// The slope of the vanishing line of `Ext` over `B`: the largest degree of a single bit.
    slope: i64,
    /// The largest degree of an operation in `B`.
    top_degree: i64,
    dimension: u64,
    signatures: OnceLock<Signatures>,
}

/// The basis of $A_C$ sorted by the signatures of a [`Subalgebra`].
pub(super) struct Signatures {
    /// The signatures that occur, as masked [`PPart::bits`], in order of degree.
    pub(super) all: Vec<u64>,
    degrees: Vec<SortedBasis>,
}

/// The basis elements of one degree, sorted by weight, signature and index.
struct SortedBasis {
    /// The indices, which fit in a `u16` up to [`MAX_DEGREE`](super::MAX_DEGREE).
    indices: Vec<u16>,
    /// The signature of each run of elements that agree in weight and signature.
    signatures: Vec<u64>,
    /// Where each run starts in `indices`, and the end of the last.
    starts: Vec<u32>,
    /// The first run of each weight, and the number of runs.
    weights: Vec<u32>,
}

impl Subalgebra {
    /// All subalgebras that apply in some degree up to `max_degree`, in order of dimension.
    pub(super) fn all(max_degree: i32) -> Vec<Self> {
        let mut masks = profiles(max_degree);
        // The order among subalgebras of one dimension decides which of them is used.
        masks.sort_by_key(|m| m.iter().map(|x| x.count_ones()).sum::<u32>());
        masks.into_iter().map(Self::new).collect()
    }

    /// The subalgebra with the given masks of $r_1, r_2, \dots$.
    fn new(masks: Vec<u32>) -> Self {
        Self {
            slope: masks
                .iter()
                .enumerate()
                .filter(|(_, m)| **m != 0)
                .map(|(j, m)| i64::from(xi_degree(j)) << m.ilog2())
                .max()
                .unwrap_or(0),
            top_degree: top_degree(&masks),
            dimension: 1 << masks.iter().map(|m| m.count_ones()).sum::<u32>(),
            signatures: OnceLock::new(),
            masks,
        }
    }

    /// The position in `all` of the largest subalgebra whose vanishing line lies below `(s, t)`.
    pub(super) fn best(all: &[Self], s: usize, t: i32) -> usize {
        all.iter()
            .enumerate()
            .filter(|(_, b)| i64::from(t) >= b.slope * (s as i64 + 1) + b.top_degree)
            .max_by_key(|(_, b)| b.dimension)
            .expect("the trivial subalgebra always applies")
            .0
    }

    /// The signatures of `operations`, which must be the same in each call.
    pub(super) fn signatures(&self, operations: &Operations) -> &Signatures {
        self.signatures
            .get_or_init(|| Signatures::new(&self.masks, operations))
    }
}

impl Signatures {
    fn new(masks: &[u32], operations: &Operations) -> Self {
        let mask = masks
            .iter()
            .enumerate()
            .fold(0, |bits, (j, &m)| bits | u64::from(m) << PPart::shift(j));
        let mut all = BTreeSet::new();
        let degrees = (0..=operations.max_degree())
            .map(|d| {
                let basis = operations.basis(d);
                let sorted = SortedBasis::new(
                    basis
                        .iter()
                        .zip(0..)
                        .map(|(r, i)| (operations.weight(d, i), r.bits() & mask, i as u16))
                        .collect(),
                );
                for &start in &sorted.starts[..sorted.signatures.len()] {
                    let r = basis[usize::from(sorted.indices[start as usize])];
                    let part = r.iter().zip(masks).enumerate();
                    let degree: i32 = part.map(|(j, (e, &m))| (e & m) as i32 * xi_degree(j)).sum();
                    all.insert((degree, r.bits() & mask));
                }
                sorted
            })
            .collect();
        Self {
            all: all.into_iter().map(|(_, signature)| signature).collect(),
            degrees,
        }
    }

    /// The operations of the given degree, weight and signature, in order.
    pub(super) fn operations(&self, degree: i32, weight: i32, signature: u64) -> &[u16] {
        let basis = &self.degrees[degree as usize];
        let runs = basis.runs(weight);
        match basis.signatures[runs.clone()].binary_search(&signature) {
            Ok(i) => basis.run(runs.start + i),
            Err(_) => &[],
        }
    }

    /// The operations of the given degree and signature zero, by weight.
    pub(super) fn zero_signature(&self, degree: i32) -> impl Iterator<Item = (i32, &[u16])> {
        let basis = &self.degrees[degree as usize];
        (0..basis.weights.len() as i32 - 1).filter_map(|weight| {
            // Zero is the first signature, if it occurs.
            let first = basis.runs(weight).next()?;
            (basis.signatures[first] == 0).then(|| (weight, basis.run(first)))
        })
    }
}

impl SortedBasis {
    /// Sort the given weights, signatures and indices.
    fn new(mut elements: Vec<(i32, u64, u16)>) -> Self {
        elements.sort_unstable();
        let mut sorted = Self {
            indices: elements.iter().map(|&(.., index)| index).collect(),
            signatures: vec![],
            starts: vec![],
            weights: vec![],
        };
        let mut start = 0;
        for run in elements.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
            let (weight, signature, _) = run[0];
            let first = sorted.signatures.len() as u32;
            let num_weights = sorted.weights.len().max(weight as usize + 1);
            sorted.weights.resize(num_weights, first);
            sorted.signatures.push(signature);
            sorted.starts.push(start);
            start += run.len() as u32;
        }
        sorted.starts.push(start);
        sorted.weights.push(sorted.signatures.len() as u32);
        sorted.signatures.shrink_to_fit();
        sorted.starts.shrink_to_fit();
        sorted
    }

    /// The runs of the given weight.
    fn runs(&self, weight: i32) -> Range<usize> {
        match usize::try_from(weight) {
            Ok(w) if w + 1 < self.weights.len() => {
                self.weights[w] as usize..self.weights[w + 1] as usize
            }
            _ => 0..0,
        }
    }

    /// The indices in a run.
    fn run(&self, i: usize) -> &[u16] {
        &self.indices[self.starts[i] as usize..self.starts[i + 1] as usize]
    }
}

/// The largest degree of an operation inside the given masks.
fn top_degree(masks: &[u32]) -> i64 {
    masks
        .iter()
        .enumerate()
        .map(|(j, &m)| i64::from(m) * i64::from(xi_degree(j)))
        .sum()
}

/// The masks of $r_1, r_2, \dots$ for the trivial subalgebra and for all those with $\tau_0, \dots,
/// \tau_n$ and $h_m \le n + 1 - m$ whose top degree is at most `max_degree`, sorted.
fn profiles(max_degree: i32) -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<u32>> = vec![vec![]];
    for n in 0.. {
        if top_degree(&vec![1; n + 1]) > i64::from(max_degree) {
            break;
        }
        let mut heights: Vec<Vec<u32>> = vec![vec![]];
        for m in 1..=n {
            heights = heights
                .iter()
                .flat_map(|h| (0..=(n + 1 - m) as u32).map(move |x| [h, &[x][..]].concat()))
                .collect();
        }
        out.extend(
            heights
                .iter()
                .filter(|h| is_closed(h))
                .map(|h| {
                    (0..=n)
                        .map(|j| 1 | ((1 << h.get(j).unwrap_or(&0)) - 1) << 1)
                        .collect()
                })
                .filter(|m: &Vec<u32>| top_degree(m) <= i64::from(max_degree)),
        );
    }
    out.sort();
    out
}

/// Whether the ideal generated by the $\xi_m^{2^{h_m}}$ is a Hopf ideal: in the coproduct of
/// $\xi_k$, some factor of each $\xi_{k-i}^{2^i} \otimes \xi_i$ must vanish to the power
/// $2^{h_k}$.
fn is_closed(heights: &[u32]) -> bool {
    let h = |m: usize| i64::from(heights.get(m - 1).copied().unwrap_or(0));
    (2..=2 * heights.len() + 2).all(|k| (1..k).all(|i| h(k) >= (h(k - i) - i as i64).min(h(i))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Those of the $A(n)$ are closed, and some others are not.
    #[test]
    fn closed_profiles() {
        assert!(is_closed(&[]));
        assert!(is_closed(&[1]));
        assert!(is_closed(&[2, 1]));
        assert!(is_closed(&[3, 2, 1]));
        // xi_2 has the summand xi_1^2 (x) xi_1.
        assert!(!is_closed(&[2, 0]));
        assert!(is_closed(&[1, 0]));
    }

    /// Each basis element is listed once.
    #[test]
    fn signatures_partition_the_basis() {
        let operations = Operations::new(40);
        for b in Subalgebra::all(operations.max_degree()) {
            let signatures = b.signatures(&operations);
            assert_eq!(signatures.all[0], 0);
            for d in 0..=operations.max_degree() {
                let mut all: Vec<u16> = vec![];
                // No operation has a weight larger than its degree.
                for weight in -1..=d + 1 {
                    let mut zero = signatures.zero_signature(d).filter(|x| x.0 == weight);
                    let zero = zero.next().map_or(&[][..], |x| x.1);
                    assert_eq!(signatures.operations(d, weight, 0), zero);
                    for &signature in &signatures.all {
                        let list = signatures.operations(d, weight, signature);
                        assert!(list.is_sorted());
                        for &i in list {
                            assert_eq!(operations.weight(d, i.into()), weight);
                        }
                        all.extend(list);
                    }
                }
                all.sort_unstable();
                assert!(all.into_iter().eq(0..operations.dimension(d) as u16));
            }
        }
    }

    /// Every element of `B` is a signature, and the one of top degree comes last.
    #[test]
    fn all_signatures_occur() {
        let operations = Operations::new(40);
        for b in Subalgebra::all(operations.max_degree()) {
            let signatures = &b.signatures(&operations).all;
            assert_eq!(signatures.len() as u64, b.dimension);
            let mask = signatures.iter().fold(0, |mask, s| mask | s);
            assert_eq!(b.dimension, 1 << mask.count_ones());
            assert_eq!(signatures.last(), Some(&mask));
            let top = operations.basis(b.top_degree as i32);
            assert!(top.iter().any(|r| r.bits() == mask));
        }
    }
}
