//! Matrices of the lifted differentials, built from batches of Milnor products.

use std::{collections::HashSet, ops::Range};

use algebra::milnor_algebra::batch::{
    COL_MAP_DROP, SharedProduct, SharedProducts, multiply_shared,
};
use maybe_rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::{BasisElement, Resolution, bit_matrix::BitMatrix, store::Terms};

/// The bytes of output one batch may have.
const BATCH_OUTPUT_BYTES: usize = 1 << 30;

/// The products one batch may have.
const BATCH_PRODUCTS: usize = 24_000_000;

/// The terms of differentials one batch may send to the device.
const BATCH_TERMS: usize = 1 << 28;

/// The rows whose products one task collects.
const ROWS_PER_TASK: usize = 4096;

/// The generators whose terms one task collects.
const GENERATORS_PER_TASK: usize = 16;

/// The columns of a matrix of a differential.
pub(super) struct Columns<'a> {
    /// Where the basis elements on each generator of the target start.
    pub(super) offsets: &'a [usize],
    /// The column of each basis element, or [`COL_MAP_DROP`]. Without one, all are columns.
    pub(super) map: Option<&'a [u32]>,
    /// The number of columns.
    pub(super) len: usize,
}

impl Columns<'_> {
    /// The column of the generator `target` times the operation `index`, if it has one.
    fn column(&self, target: u32, index: u16) -> Option<usize> {
        let column = self.offsets[target as usize] + index as usize;
        match self.map {
            None => Some(column),
            Some(map) => (map[column] != COL_MAP_DROP).then(|| map[column] as usize),
        }
    }
}

/// A block of the differential of a generator, as [`multiply_shared`] takes it.
struct SharedBlock {
    offset: u32,
    /// The degree of the operations in the block.
    degree: i32,
    /// The place of the terms in the shared list.
    terms: Range<u32>,
}

impl Resolution {
    /// The matrix with `num_rows` rows in which each pair in `rows`, a basis element of $C_s$ and
    /// a row, adds the differential of the element to the row. `rows` is sorted by row.
    pub(super) fn differential_matrix(
        &self,
        s: usize,
        rows: &[(BasisElement, u32)],
        num_rows: usize,
        columns: &Columns,
        terms: Terms,
    ) -> BitMatrix {
        let mut matrix = BitMatrix::new(num_rows, columns.len);
        if columns.len == 0 {
            return matrix;
        }
        let mut start = 0;
        while start < rows.len() {
            let end = self.batch_end(s, rows, start, matrix.stride(), terms);
            self.add_batch(s, &rows[start..end], columns, terms, &mut matrix);
            start = end;
        }
        matrix
    }

    /// The end of the batch of `rows` that begins at `start` and contains at least one of them.
    fn batch_end(
        &self,
        s: usize,
        rows: &[(BasisElement, u32)],
        start: usize,
        stride: usize,
        terms: Terms,
    ) -> usize {
        let max_rows = (BATCH_OUTPUT_BYTES / (stride * size_of::<u64>())).max(1);
        let row_end = rows[start].1 as usize + max_rows;
        let (mut num_products, mut num_terms) = (0, 0);
        let mut seen = HashSet::new();
        let mut end = start;
        while end < rows.len()
            && (rows[end].1 as usize) < row_end
            && num_products < BATCH_PRODUCTS
            && (end == start || num_terms < BATCH_TERMS)
        {
            let generator = rows[end].0.generator;
            let differential = &self.generators[s][generator as usize].differential;
            num_products += differential.len();
            if seen.insert(generator) {
                num_terms += differential.iter().map(|b| b.len(terms)).sum::<usize>();
            }
            end += 1;
        }
        end
    }

    /// Add one batch of rows to `matrix`.
    fn add_batch(
        &self,
        s: usize,
        rows: &[(BasisElement, u32)],
        columns: &Columns,
        terms: Terms,
        matrix: &mut BitMatrix,
    ) {
        let first_row = rows[0].1;
        let num_rows = (rows[rows.len() - 1].1 - first_row + 1) as usize;

        let (list, products) = self.collect_products(s, rows, first_row, columns, terms);
        if products.num_terms() > 0 {
            let output = multiply_shared(
                &self.operations.algebra,
                columns.len,
                columns.map,
                num_rows,
                &list,
                &products,
            );
            let limbs: Vec<&[u32]> = output.iter_rows().collect();
            let stride = matrix.stride();
            // The output may have entries past the last column, up to the end of a limb.
            let last_word = u64::MAX >> (columns.len.wrapping_neg() % 64);
            let out: Vec<(&mut [u64], &[u32])> = matrix
                .rows_from_mut(first_row as usize)
                .chunks_mut(stride)
                .zip(limbs)
                .collect();
            out.into_maybe_par_iter().for_each(|(row, limbs)| {
                for (j, &limb) in limbs.iter().enumerate() {
                    row[j / 2] ^= u64::from(limb) << (32 * (j % 2));
                }
                row[stride - 1] &= last_word;
            });
        }

        // The rows without an operation are copies of differentials.
        for (element, row) in rows.iter().filter(|(element, _)| element.degree == 0) {
            for block in &self.generators[s][element.generator as usize].differential {
                for &term in self.store.terms(block, terms) {
                    if let Some(column) = columns.column(block.target, term) {
                        matrix.flip(*row as usize, column);
                    }
                }
            }
        }
    }

    /// The products of a batch, in rows counted from `first_row`, and their list of terms.
    fn collect_products(
        &self,
        s: usize,
        rows: &[(BasisElement, u32)],
        first_row: u32,
        columns: &Columns,
        terms: Terms,
    ) -> (Vec<u32>, SharedProducts) {
        let with_operation = |rows: &[(BasisElement, u32)]| {
            let rows = rows.iter().copied();
            rows.filter(|(element, _)| element.degree > 0)
                .collect::<Vec<_>>()
        };
        let mut needed: Vec<u32> = with_operation(rows)
            .iter()
            .map(|(element, _)| element.generator)
            .collect();
        needed.sort_unstable();
        needed.dedup();

        let mut end = 0;
        let mut blocks: FxHashMap<u32, Vec<SharedBlock>> = FxHashMap::default();
        for &g in &needed {
            let generator = &self.generators[s][g as usize];
            let shared = generator
                .differential
                .iter()
                .filter(|block| block.len(terms) > 0)
                .map(|block| {
                    let start = end;
                    end += block.len(terms) as u32;
                    SharedBlock {
                        offset: columns.offsets[block.target as usize] as u32,
                        degree: generator.degree - self.degree(s - 1, block.target),
                        terms: start..end,
                    }
                })
                .collect();
            blocks.insert(g, shared);
        }

        // One list from the start: these are among the largest allocations of a batch.
        let mut list = vec![0; end as usize];
        let mut rest = &mut list[..];
        let mut tasks = vec![];
        for chunk in needed.chunks(GENERATORS_PER_TASK) {
            let len = chunk.iter().flat_map(|g| &blocks[g]).map(|b| b.terms.len());
            let (part, after) = rest.split_at_mut(len.sum());
            tasks.push((chunk, part));
            rest = after;
        }
        tasks.into_maybe_par_iter().for_each(|(chunk, part)| {
            let mut out = part.iter_mut();
            for &g in chunk {
                let generator = &self.generators[s][g as usize];
                for block in &generator.differential {
                    let degree = generator.degree - self.degree(s - 1, block.target);
                    let start = self.operations.starts[degree as usize];
                    for (&term, x) in self.store.terms(block, terms).iter().zip(&mut out) {
                        *x = start + u32::from(term);
                    }
                }
            }
        });

        let elements = rows_by_element(rows, first_row);
        let products: Vec<SharedProducts> = elements
            .chunks(ROWS_PER_TASK)
            .collect::<Vec<_>>()
            .into_maybe_par_iter()
            .map(|chunk| {
                let mut products = SharedProducts::new();
                for (element, rows) in chunk {
                    let r = self.operations.basis(element.degree)[element.index as usize];
                    for block in &blocks[&element.generator] {
                        products.push(SharedProduct {
                            r,
                            s_degree: block.degree,
                            terms: block.terms.clone(),
                            rows,
                            out_offset: block.offset,
                        });
                    }
                }
                products
            })
            .collect();
        (list, SharedProducts::concat(products))
    }
}

/// The elements with an operation among `rows`, each once, with the rows it is added to, counted
/// from `first_row`. A row that would get an element twice gets nothing, and an element left
/// with no row is dropped.
///
/// The same element is often added to many rows: the corrections of the generators of one
/// bidegree have much in common. Its products are then computed once.
fn rows_by_element(rows: &[(BasisElement, u32)], first_row: u32) -> Vec<(BasisElement, Vec<u32>)> {
    let mut position: FxHashMap<(u32, i32, u32), usize> = FxHashMap::default();
    let mut elements: Vec<(BasisElement, Vec<u32>)> = vec![];
    for &(element, row) in rows.iter().filter(|(element, _)| element.degree > 0) {
        let key = (element.generator, element.degree, element.index);
        let i = *position.entry(key).or_insert_with(|| {
            elements.push((element, vec![]));
            elements.len() - 1
        });
        elements[i].1.push(row - first_row);
    }
    for (_, rows) in &mut elements {
        rows.sort_unstable();
        let mut kept = Vec::with_capacity(rows.len());
        for &row in rows.iter() {
            if kept.last() == Some(&row) {
                kept.pop();
            } else {
                kept.push(row);
            }
        }
        *rows = kept;
    }
    elements.retain(|(_, rows)| !rows.is_empty());
    elements
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(generator: u32, index: u32) -> BasisElement {
        BasisElement {
            generator,
            degree: 3,
            index,
        }
    }

    /// Rows are gathered per element, pairs in one row cancel, and copies are left out.
    #[test]
    fn rows_are_gathered() {
        let unit = BasisElement {
            generator: 0,
            degree: 0,
            index: 0,
        };
        let rows = [
            (element(0, 1), 10),
            (unit, 10),
            (element(1, 0), 11),
            (element(0, 1), 11),
            (element(1, 0), 11),
            (element(0, 1), 12),
            (element(0, 1), 12),
            (element(0, 1), 12),
        ];
        let gathered = rows_by_element(&rows, 10);
        let pairs: Vec<_> = gathered
            .iter()
            .map(|(e, rows)| ((e.generator, e.index), rows.clone()))
            .collect();
        assert_eq!(pairs, [((0, 1), vec![0, 1, 2])]);
    }
}
