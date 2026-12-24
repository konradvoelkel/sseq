//! The lift of differentials from $A_C/\tau$ to $A_C$.

use std::ops::Range;

use algebra::milnor_algebra::batch::COL_MAP_DROP;
use maybe_rayon::prelude::*;

use super::{
    BLOCK_ALIGNMENT, BasisElement, NewGenerator, Resolution, bit_matrix::BitMatrix, numbered,
    products::Columns, store::Terms, subalgebra::Signatures,
};

/// The entries the matrices of a [`Group`] may have together.
const GROUP_ENTRIES: usize = 1 << 31;

/// The part of the target of one weight and signature: the signature and its columns.
type SignatureColumns = (u64, Vec<usize>);

/// Consecutive signatures of one weight whose matrices are computed together.
struct Group {
    /// The basis elements of all signatures, which are the rows.
    elements: Vec<BasisElement>,
    /// Each signature, in order.
    blocks: Vec<GroupBlock>,
    /// The number of columns.
    width: usize,
}

/// One signature of a [`Group`].
struct GroupBlock {
    rows: Range<usize>,
    /// The first column, a multiple of [`BLOCK_ALIGNMENT`], and the number of them.
    first_column: usize,
    num_columns: usize,
}

impl Resolution {
    /// Complete the differentials of `new`, generators of $C_s$ in degree `t`, which are given in
    /// signature zero, to cycles over $A_C$.
    ///
    /// $d^2$ is cleared weight by weight from the top. In one weight only the terms without a
    /// power of $\tau$ matter, so this is Algorithm 3 of Nassau's paper over $A_C/\tau$: the
    /// signatures are cleared in order, and a correction in one changes only later ones and lower
    /// weights.
    pub(super) fn lift(
        &self,
        s: usize,
        t: i32,
        by_signature: &Signatures,
        new: &mut [NewGenerator],
    ) {
        let Some(max_weight) = new.iter().map(|g| g.weight).max() else {
            return;
        };
        if s < 2 {
            return;
        }
        let (offsets, dimension) = self.offsets(s - 2, t);
        let all = Columns {
            offsets: &offsets,
            map: None,
            len: dimension,
        };
        let given: Vec<_> = new.iter().map(|g| g.differential.clone()).collect();
        let mut error = self.lifted_sums(s - 1, &given, &all);

        for weight in (0..=max_weight).rev() {
            let signatures = self.signature_columns(s - 2, t, by_signature, weight, &offsets);
            let mut next = 0;
            while next < signatures.len() {
                let (signature, columns) = &signatures[next];
                let is_hit = |row| columns.iter().any(|&column| error.entry(row, column));
                if !(0..new.len()).any(is_hit) {
                    next += 1;
                    continue;
                }
                assert!(
                    weight < max_weight || *signature != 0,
                    "a new generator does not map to a cycle over A_C/tau at ({s}, {t})"
                );
                let group = self.group(s - 1, t, by_signature, weight, &signatures[next..]);
                let signatures = &signatures[next..next + group.blocks.len()];
                let corrections = self.corrections(s - 1, &group, signatures, &offsets, &error);
                error.add(&self.lifted_sums(s - 1, &corrections, &all));
                for (generator, correction) in new.iter_mut().zip(corrections) {
                    assert!(correction.is_empty() || weight <= generator.weight);
                    generator.differential.extend(correction);
                }
                next += group.blocks.len();
            }
        }
        assert!(error.is_zero(), "d^2 != 0 over A_C at ({s}, {t})");
    }

    /// The lifted differentials of the given sums of basis elements of $C_s$, as rows.
    fn lifted_sums(&self, s: usize, sums: &[Vec<BasisElement>], columns: &Columns) -> BitMatrix {
        let rows: Vec<(BasisElement, u32)> = (0..)
            .zip(sums)
            .flat_map(|(row, sum)| sum.iter().map(move |&element| (element, row)))
            .collect();
        self.differential_matrix(s, &rows, sums.len(), columns, Terms::Lifted)
    }

    /// The signatures that occur in the given weight of $C_s$ in degree `t`, in order.
    fn signature_columns(
        &self,
        s: usize,
        t: i32,
        by_signature: &Signatures,
        weight: i32,
        offsets: &[usize],
    ) -> Vec<SignatureColumns> {
        let mut signatures: Vec<SignatureColumns> = by_signature
            .all
            .clone()
            .into_maybe_par_iter()
            .map(|signature| {
                let columns = self
                    .with_signature(s, t, by_signature, weight, signature)
                    .map(|element| offsets[element.generator as usize] + element.index as usize)
                    .collect();
                (signature, columns)
            })
            .collect();
        signatures.retain(|(_, columns)| !columns.is_empty());
        signatures
    }

    /// As many of the first `signatures` as fit into one matrix, but at least one, with the basis
    /// elements of $C_s$ in degree `t` that have them.
    fn group(
        &self,
        s: usize,
        t: i32,
        by_signature: &Signatures,
        weight: i32,
        signatures: &[SignatureColumns],
    ) -> Group {
        let mut group = Group {
            elements: vec![],
            blocks: vec![],
            width: 0,
        };
        for (signature, columns) in signatures {
            let first = group.elements.len();
            let elements = self.with_signature(s, t, by_signature, weight, *signature);
            group.elements.extend(elements);
            let width = group.width + columns.len().next_multiple_of(BLOCK_ALIGNMENT);
            if !group.blocks.is_empty() && group.elements.len() * width > GROUP_ENTRIES {
                group.elements.truncate(first);
                break;
            }
            group.blocks.push(GroupBlock {
                rows: first..group.elements.len(),
                first_column: group.width,
                num_columns: columns.len(),
            });
            group.width = width;
        }
        group
    }

    /// For each row of `error`, a sum of elements of `group` whose differential over $A_C/\tau$
    /// agrees with it in the given signatures, which are those of the group.
    fn corrections(
        &self,
        s: usize,
        group: &Group,
        signatures: &[SignatureColumns],
        offsets: &[usize],
        error: &BitMatrix,
    ) -> Vec<Vec<BasisElement>> {
        let mut map = vec![COL_MAP_DROP; error.columns()];
        let mut error_in_group = BitMatrix::new(error.rows(), group.width);
        for ((_, columns), block) in signatures.iter().zip(&group.blocks) {
            for (&column, j) in columns.iter().zip(block.first_column..) {
                map[column] = j as u32;
                for k in (0..error.rows()).filter(|&k| error.entry(k, column)) {
                    error_in_group.flip(k, j);
                }
            }
        }
        let columns = Columns {
            offsets,
            map: Some(&map),
            len: group.width,
        };
        let rows = numbered(group.elements.clone());
        let matrix = self.differential_matrix(s, &rows, rows.len(), &columns, Terms::ModTau);

        let mut corrections = vec![vec![]; error.rows()];
        for block in &group.blocks {
            let first_word = block.first_column / BLOCK_ALIGNMENT;
            let targets = error_in_group.block(0..error.rows(), first_word, block.num_columns);
            let hit: Vec<usize> = (0..targets.rows())
                .filter(|&k| targets.row(k).iter().any(|&word| word != 0))
                .collect();
            if hit.is_empty() {
                continue;
            }
            let mut hit_targets = BitMatrix::new(hit.len(), block.num_columns);
            for (i, &k) in hit.iter().enumerate() {
                hit_targets.row_mut(i).copy_from_slice(targets.row(k));
            }
            let solutions = matrix
                .block(block.rows.clone(), first_word, block.num_columns)
                .solve(&hit_targets)
                .expect("the resolution is exact in lower degrees");
            for (&k, solution) in hit.iter().zip(solutions) {
                for i in solution {
                    let row = block.rows.start + i;
                    for (x, y) in error_in_group.row_mut(k).iter_mut().zip(matrix.row(row)) {
                        *x ^= y;
                    }
                    corrections[k].push(group.elements[row]);
                }
            }
        }
        assert!(error_in_group.is_zero(), "a signature was not cleared");
        corrections
    }
}
