//! The subalgebras of $A_C/\tau$ for Nassau's algorithm.

use std::collections::BTreeSet;

use algebra::milnor_algebra::PPart;
use rustc_hash::FxHashMap;

use super::operations::{Operations, xi_degree};

/// A sub-Hopf-algebra `B` of $A_C/\tau$ and the signatures it defines.
///
/// `B` is dual to a quotient $E(\tau_0, \dots, \tau_n) \otimes
/// \mathbb{F}_2[\xi_m] / \xi_m^{2^{h_m}}$. In the classical notation its basis consists of the
/// $Sq(R)$ whose bits lie in a mask, and the signature of $Sq(R)$ is what the mask keeps of $R$.
pub(super) struct Subalgebra {
    /// The slope of the vanishing line of `Ext` over `B`: the largest degree of a single bit.
    slope: i64,
    /// The largest degree of an operation in `B`.
    top_degree: i64,
    dimension: u64,
    /// The signatures that occur, as masked [`PPart::bits`], in order of degree.
    pub(super) signatures: Vec<u64>,
    /// Per degree, the basis elements of $A_C$ by weight and signature.
    operations: Vec<FxHashMap<(i32, u64), Vec<u32>>>,
}

impl Subalgebra {
    /// All subalgebras that apply in some degree up to that of `operations`, in order of
    /// dimension.
    pub(super) fn all(operations: &Operations) -> Vec<Self> {
        let mut masks = profiles(operations.max_degree());
        // The order among subalgebras of one dimension decides which of them is used.
        masks.sort_by_key(|m| m.iter().map(|x| x.count_ones()).sum::<u32>());
        masks.iter().map(|m| Self::new(m, operations)).collect()
    }

    /// The subalgebra with the given masks of $r_1, r_2, \dots$.
    fn new(masks: &[u32], operations: &Operations) -> Self {
        let mask = masks
            .iter()
            .enumerate()
            .fold(0, |bits, (j, &m)| bits | u64::from(m) << PPart::shift(j));
        let mut signatures = BTreeSet::new();
        let by_signature = (0..=operations.max_degree())
            .map(|d| {
                let mut in_degree: FxHashMap<_, Vec<u32>> = FxHashMap::default();
                for (i, r) in operations.basis(d).iter().enumerate() {
                    let i = i as u32;
                    let signature = r.bits() & mask;
                    in_degree
                        .entry((operations.weight(d, i), signature))
                        .or_default()
                        .push(i);
                    let part = r.iter().zip(masks).enumerate();
                    let degree: i32 = part.map(|(j, (e, &m))| (e & m) as i32 * xi_degree(j)).sum();
                    signatures.insert((degree, signature));
                }
                in_degree
            })
            .collect();
        Self {
            slope: masks
                .iter()
                .enumerate()
                .filter(|(_, m)| **m != 0)
                .map(|(j, m)| i64::from(xi_degree(j)) << m.ilog2())
                .max()
                .unwrap_or(0),
            top_degree: top_degree(masks),
            dimension: 1 << mask.count_ones(),
            signatures: signatures.into_iter().map(|(_, s)| s).collect(),
            operations: by_signature,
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

    /// The operations of the given degree, weight and signature.
    pub(super) fn with_signature(&self, degree: i32, weight: i32, signature: u64) -> &[u32] {
        self.operations[degree as usize]
            .get(&(weight, signature))
            .map_or(&[], Vec::as_slice)
    }

    /// The operations of the given degree and signature zero, by weight.
    pub(super) fn zero_signature(&self, degree: i32) -> impl Iterator<Item = (i32, &[u32])> {
        self.operations[degree as usize]
            .iter()
            .filter(|((_, signature), _)| *signature == 0)
            .map(|((weight, _), list)| (*weight, list.as_slice()))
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

    /// The profiles found among all small ones, including those of the $A(n)$.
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
        for b in Subalgebra::all(&operations) {
            assert_eq!(b.signatures[0], 0);
            for d in 0..=operations.max_degree() {
                let mut all: Vec<u32> = b.operations[d as usize]
                    .values()
                    .flatten()
                    .copied()
                    .collect();
                all.sort();
                assert!(all.into_iter().eq(0..operations.dimension(d) as u32));
            }
        }
    }

    /// Every element of `B` is a signature, and the one of top degree comes last.
    #[test]
    fn all_signatures_occur() {
        let operations = Operations::new(40);
        for b in Subalgebra::all(&operations) {
            assert_eq!(b.signatures.len() as u64, b.dimension);
            let mask = b.signatures.iter().fold(0, |mask, s| mask | s);
            assert_eq!(b.dimension, 1 << mask.count_ones());
            assert_eq!(b.signatures.last(), Some(&mask));
            let top = operations.basis(b.top_degree as i32);
            assert!(top.iter().any(|r| r.bits() == mask));
        }
    }
}
