//! Dense matrices over $\mathbb{F}_2$ whose rows can be read and written as words.

use fp::{matrix::Matrix, prime::TWO, vector::FpVector};

/// A matrix over $\mathbb{F}_2$, in the layout of [`Matrix::from_data`].
///
/// [`Matrix`] does not give out its limbs, which the output of the batched multiplication is
/// written to and which blocks of columns are cut from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BitMatrix {
    rows: usize,
    columns: usize,
    /// The words of one row.
    stride: usize,
    words: Vec<u64>,
}

impl BitMatrix {
    /// The zero matrix.
    pub(super) fn new(rows: usize, columns: usize) -> Self {
        let stride = columns.div_ceil(64);
        Self {
            rows,
            columns,
            stride,
            words: vec![0; rows * stride],
        }
    }

    /// The number of rows.
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns.
    pub(super) fn columns(&self) -> usize {
        self.columns
    }

    /// The number of words of one row.
    pub(super) fn stride(&self) -> usize {
        self.stride
    }

    /// The words of row `i`.
    pub(super) fn row(&self, i: usize) -> &[u64] {
        &self.words[i * self.stride..][..self.stride]
    }

    /// The words of row `i`.
    pub(super) fn row_mut(&mut self, i: usize) -> &mut [u64] {
        &mut self.words[i * self.stride..][..self.stride]
    }

    /// The words of the rows from `first` on.
    pub(super) fn rows_from_mut(&mut self, first: usize) -> &mut [u64] {
        &mut self.words[first * self.stride..]
    }

    /// The entry in row `i` and column `j`.
    pub(super) fn entry(&self, i: usize, j: usize) -> bool {
        self.row(i)[j / 64] >> (j % 64) & 1 == 1
    }

    /// Add 1 to the entry in row `i` and column `j`.
    pub(super) fn flip(&mut self, i: usize, j: usize) {
        self.row_mut(i)[j / 64] ^= 1 << (j % 64);
    }

    /// Add `other`, a matrix of the same shape.
    pub(super) fn add(&mut self, other: &Self) {
        debug_assert_eq!((self.rows, self.columns), (other.rows, other.columns));
        for (x, y) in self.words.iter_mut().zip(&other.words) {
            *x ^= y;
        }
    }

    /// Add a row with ones in the given columns.
    pub(super) fn push_row(&mut self, ones: &[usize]) {
        self.words.resize(self.words.len() + self.stride, 0);
        self.rows += 1;
        for &j in ones {
            self.flip(self.rows - 1, j);
        }
    }

    /// Whether every entry is zero.
    pub(super) fn is_zero(&self) -> bool {
        self.words.iter().all(|&x| x == 0)
    }

    /// The given rows, in the `columns` columns from that of word `first_word` on.
    pub(super) fn block(
        &self,
        rows: std::ops::Range<usize>,
        first_word: usize,
        columns: usize,
    ) -> Self {
        let stride = columns.div_ceil(64);
        Self {
            rows: rows.len(),
            columns,
            stride,
            words: rows
                .flat_map(|i| self.row(i)[first_word..][..stride].iter().copied())
                .collect(),
        }
    }

    /// The transpose, with `extra` zero columns appended.
    fn transpose(&self, extra: usize) -> Self {
        let mut transpose = Self::new(self.columns, self.rows + extra);
        for i in 0..self.rows {
            for (k, &word) in self.row(i).iter().enumerate() {
                let mut word = word;
                while word != 0 {
                    let j = k * 64 + word.trailing_zeros() as usize;
                    transpose.flip(j, i);
                    word &= word - 1;
                }
            }
        }
        transpose
    }

    /// The reduced row echelon form.
    fn into_reduced(self) -> Matrix {
        let mut matrix = Matrix::from_data(TWO, self.rows, self.columns, self.words);
        matrix.row_reduce();
        matrix
    }

    /// The dimension of the span of the rows.
    pub(super) fn rank(&self) -> usize {
        if self.rows == 0 || self.columns == 0 {
            return 0;
        }
        Matrix::from_data(TWO, self.rows, self.columns, self.words.clone()).row_reduce()
    }

    /// For each row `e` of `targets`, the rows of `self` whose sum is `e`, or `None` if some
    /// target is no such sum.
    pub(super) fn solve(&self, targets: &Self) -> Option<Vec<Vec<usize>>> {
        let n = self.rows;
        let mut system = self.transpose(targets.rows);
        for k in 0..targets.rows {
            for j in (0..self.columns).filter(|&j| targets.entry(k, j)) {
                system.flip(j, n + k);
            }
        }
        let system = system.into_reduced();
        let pivots = system.pivots();
        if pivots[n..].iter().any(|&p| p >= 0) {
            return None;
        }
        let solution = |k| {
            (0..n)
                .filter(|&i| pivots[i] >= 0 && system.row(pivots[i] as usize).entry(n + k) != 0)
                .collect()
        };
        Some((0..targets.rows).map(solution).collect())
    }

    /// The first `count` elements of a basis of the left kernel that are independent modulo the
    /// rows of `boundaries`, each as the rows of `self` it adds up. Fewer if there are not as many.
    pub(super) fn new_cycles(&self, boundaries: &Self, count: usize) -> Vec<Vec<usize>> {
        let n = self.rows;
        let kernel = (self.columns > 0).then(|| self.transpose(0).into_reduced());
        let boundaries = (boundaries.rows > 0).then(|| boundaries.clone().into_reduced());

        // The new cycles modulo `boundaries` and each other, with their first nonzero entries.
        let mut reduced: Vec<(usize, FpVector)> = vec![];
        let mut cycles = vec![];
        for free in 0..n {
            if cycles.len() == count {
                break;
            }
            let mut v = FpVector::new(TWO, n);
            v.set_entry(free, 1);
            if let Some(kernel) = &kernel {
                let pivots = kernel.pivots();
                if pivots[free] >= 0 {
                    continue;
                }
                for i in (0..n).filter(|&i| pivots[i] >= 0) {
                    if kernel.row(pivots[i] as usize).entry(free) != 0 {
                        v.set_entry(i, 1);
                    }
                }
            }
            let cycle = v.iter_nonzero().map(|(i, _)| i).collect();
            if let Some(boundaries) = &boundaries {
                for (i, &pivot) in boundaries.pivots().iter().enumerate() {
                    if pivot >= 0 && v.entry(i) != 0 {
                        v.as_slice_mut().add(boundaries.row(pivot as usize), 1);
                    }
                }
            }
            for (i, w) in &reduced {
                if v.entry(*i) != 0 {
                    v.add(w, 1);
                }
            }
            if let Some((first, _)) = v.iter_nonzero().next() {
                reduced.push((first, v));
                cycles.push(cycle);
            }
        }
        cycles
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The matrix with ones in the given columns of each row.
    fn matrix(columns: usize, rows: &[&[usize]]) -> BitMatrix {
        let mut m = BitMatrix::new(0, columns);
        for row in rows {
            m.push_row(row);
        }
        m
    }

    /// The sum of the given rows.
    fn sum(m: &BitMatrix, rows: &[usize]) -> BitMatrix {
        let mut out = BitMatrix::new(1, m.columns());
        for &i in rows {
            out.add(&m.block(i..i + 1, 0, m.columns()));
        }
        out
    }

    #[test]
    fn solves_across_words() {
        let m = matrix(130, &[&[0, 64], &[64, 129], &[0, 129], &[5]]);
        assert_eq!(m.rank(), 3);
        let targets = matrix(130, &[&[0, 129], &[5, 64, 129]]);
        let solutions = m.solve(&targets).unwrap();
        for (k, solution) in solutions.iter().enumerate() {
            assert_eq!(sum(&m, solution), targets.block(k..k + 1, 0, 130));
        }
        assert_eq!(m.solve(&matrix(130, &[&[0]])), None);
    }

    #[test]
    fn cycles_modulo_boundaries() {
        // The kernel is spanned by the sums of rows {0, 1}, {2} and {3, 4}.
        let m = matrix(70, &[&[69], &[69], &[], &[1, 3], &[1, 3]]);
        let none = BitMatrix::new(0, 5);
        let cycles = m.new_cycles(&none, 3);
        assert_eq!(cycles.len(), 3);
        assert!(cycles.iter().all(|c| sum(&m, c).is_zero()));
        // One of them is the sum of a boundary and another.
        let boundaries = matrix(5, &[&[0, 1, 2]]);
        assert_eq!(m.new_cycles(&boundaries, 3).len(), 2);
        assert_eq!(m.new_cycles(&boundaries, 1).len(), 1);
    }

    /// Without columns everything is a cycle.
    #[test]
    fn cycles_without_columns() {
        let m = matrix(0, &[&[], &[]]);
        assert_eq!(m.new_cycles(&matrix(2, &[&[0, 1]]), 2), vec![vec![0]]);
    }
}
