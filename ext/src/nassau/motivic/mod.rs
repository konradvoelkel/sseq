//! The C-motivic resolution of $\mathbb{F}_2[\tau]$, by Nassau's algorithm.

use std::{collections::BTreeMap, fs::File, ops::ControlFlow};

use algebra::{MilnorAlgebra, milnor_algebra::batch::COL_MAP_DROP};
use anyhow::Context;
use maybe_rayon::prelude::*;
use once::OnceVec;
use rustc_hash::FxHashMap;
use sseq::coordinates::{Bidegree, BidegreeGenerator};

mod bit_matrix;
mod cohomology;
mod lift;
mod operations;
mod products;
mod progress;
mod store;
mod subalgebra;
mod tables;
mod yoneda;

use bit_matrix::BitMatrix;
pub use cohomology::{Class, Cochain};
use operations::Operations;
use products::Columns;
use progress::Progress;
use store::{Generator, NewBlock, Store, Terms};
use subalgebra::{Signatures, Subalgebra};
pub use tables::{Ring, Tables};
pub use yoneda::{ChainMap, MasseyProduct, Multiplier};

/// The columns of a matrix split by weight start at multiples of this, the bits of a word, so
/// that blocks can be cut from it without shifting.
const BLOCK_ALIGNMENT: usize = u64::BITS as usize;

/// The largest degree in which the basis elements of $A_C$ can be numbered by a `u16`, as the save
/// file does.
pub const MAX_DEGREE: i32 = 280;

/// The most weights whose blocks are computed in one matrix.
const WEIGHTS_PER_MATRIX: usize = 8;

/// The entries a matrix with several blocks on its diagonal may have.
///
/// All entries outside the blocks are zero, so without a bound most of the memory is wasted.
const MATRIX_ENTRIES: usize = 1 << 31;

/// A minimal resolution of $\mathbb{F}_2[\tau]$ over the C-motivic Steenrod algebra $A_C$.
///
/// This resolves over $A_C/\tau$ by [Nassau's algorithm](https://arxiv.org/abs/1910.04063) and
/// lifts the differential of each new generator to $A_C$ at once, as in section 7 of that paper:
/// the parts of $d^2$ divisible by $\tau, \tau^2, \dots$ are removed one after the other, by the
/// same algorithm. Two things make it fast.
///
/// - The weight is a third grading of the resolution over $A_C/\tau$ that is compatible with
///   signatures, so every matrix splits into blocks by weight. The part of $d^2$ divisible by
///   exactly $\tau^k$ lies $k$ below the weight of the generator, and is removed inside that
///   weight.
/// - The products over $A_C$ and over $A_C/\tau$ are both read off the classical Milnor products,
///   which [`multiply_shared`](algebra::milnor_algebra::batch::multiply_shared) computes in
///   batches, on a GPU if there is one. So only the lifted differentials are stored.
///
/// They are kept in a file, from which a later resolution, to the same or a larger degree, goes on.
pub struct Resolution {
    operations: Operations,
    subalgebras: Vec<Subalgebra>,
    /// The generators of each $C_s$, in order of degree.
    generators: Vec<OnceVec<Generator>>,
    store: Store,
    /// The largest degree that was complete in the file.
    loaded_degree: i32,
}

/// A basis element of $C_s$ in some degree: an operation on a generator.
#[derive(Clone, Copy, Debug)]
struct BasisElement {
    /// The generator, by its position in $C_s$.
    generator: u32,
    /// The operation, by degree and index.
    degree: i32,
    index: u32,
}

/// A new generator before its differential is stored.
struct NewGenerator {
    weight: i32,
    /// The terms of the differential.
    differential: Vec<BasisElement>,
}

/// The differential out of $C_s$ over $A_C/\tau$ on signature zero, by weight.
struct ZeroSignature {
    /// The position of the subalgebra that defines the signature.
    subalgebra: usize,
    blocks: BTreeMap<i32, WeightBlock>,
}

/// One block of [`ZeroSignature`].
#[derive(Default)]
struct WeightBlock {
    matrix: BitMatrix,
    rank: usize,
}

/// A term of a differential whose operation is $1$ or some $Sq^{2^i}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndecomposableTerm {
    /// The generator of the target the operation acts on.
    pub target: BidegreeGenerator,
    /// `None` for the operation $1$, and `Some(i)` for $Sq^{2^i}$.
    pub square: Option<u32>,
    /// The exponent of $\tau$.
    pub tau_exponent: i32,
}

impl Resolution {
    /// Resolve through internal degree `max_degree`, computing up to `num_degrees` degrees at once.
    ///
    /// `file` must be open for reading and writing, and is either empty or from an earlier
    /// resolution, whose complete degrees are loaded. While the resolution exists nothing else
    /// may change it, including through a clone of `file`, which the lock on the file does not
    /// keep out.
    ///
    /// # Errors
    ///
    /// If `max_degree` is not between 0 and [`MAX_DEGREE`], or the file is in use, cannot be read
    /// or written, is not the file of a resolution or goes beyond `max_degree`. The degrees that
    /// were completed stay in the file.
    pub fn compute(max_degree: i32, file: File, num_degrees: usize) -> anyhow::Result<Self> {
        let resolution = Self::load(max_degree, file)?;
        resolution.compute_degrees(num_degrees)?;
        Ok(resolution)
    }

    /// The resolution with the degrees that are complete in `file`.
    fn load(max_degree: i32, file: File) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (0..=MAX_DEGREE).contains(&max_degree),
            "the degree must be between 0 and {MAX_DEGREE}"
        );
        let (store, stored, loaded_degree) = Store::open(file)?;
        anyhow::ensure!(
            loaded_degree <= max_degree,
            "the save file already reaches degree {loaded_degree}; ask for at least that"
        );
        // A generator of $C_s$ has degree at least `s`.
        let generators: Vec<OnceVec<Generator>> =
            (0..=max_degree).map(|_| OnceVec::new()).collect();
        for (s, generator) in stored {
            anyhow::ensure!(
                s < generators.len(),
                "the save file has a generator in filtration {s}"
            );
            generators[s].push(generator);
        }
        if generators[0].is_empty() {
            generators[0].push(store.push_generator(0, 0, 0, std::iter::empty())?);
        }
        let operations = Operations::new(max_degree);
        Ok(Self {
            subalgebras: Subalgebra::all(max_degree),
            operations,
            generators,
            store,
            loaded_degree,
        })
    }

    /// The largest internal degree this resolves through.
    pub fn max_degree(&self) -> i32 {
        self.operations.max_degree()
    }

    /// The largest internal degree that was complete in the file.
    pub fn loaded_degree(&self) -> i32 {
        self.loaded_degree
    }

    /// The generators of $C_s$ in order of degree, and their motivic weights.
    pub fn generators(&self, s: i32) -> impl Iterator<Item = (BidegreeGenerator, i32)> {
        let s = usize::try_from(s).unwrap_or(usize::MAX);
        let generators = self.generators.get(s).into_iter().flat_map(OnceVec::iter);
        (0..)
            .zip(generators)
            .map(move |(i, g)| (self.bidegree_generator(s, i), g.weight))
    }

    /// The terms $\tau^p g'$ and $\tau^p Sq^{2^i} g'$ of the differential of `g`.
    ///
    /// The first kind is the differential of $\mathrm{Hom}_{A_C}(C_\bullet, \mathbb{F}_2[\tau])$,
    /// whose cohomology is `Ext`, and the second gives the products by the $h_i$ on it.
    ///
    /// # Panics
    ///
    /// If `g` is not one of [`Self::generators`].
    pub fn indecomposable_terms(
        &self,
        g: BidegreeGenerator,
    ) -> impl Iterator<Item = IndecomposableTerm> {
        let s = g.s() as usize;
        let first = self.generators[s].partition_point(|h| h.degree < g.t());
        let generator = &self.generators[s][first + g.idx()];
        assert_eq!(generator.degree, g.t(), "there is no generator {g}");
        generator.differential.iter().filter_map(move |block| {
            let target = &self.generators[s - 1][block.target as usize];
            let degree = generator.degree - target.degree;
            if degree > 0 && !(degree as u32).is_power_of_two() {
                return None;
            }
            let (operation, weight) = if degree == 0 {
                (0, 0)
            } else {
                let index = square(&self.operations.algebra, degree);
                (index, self.operations.weight(degree, index))
            };
            let terms = self.store.terms(block, Terms::Lifted);
            let (mod_tau, multiples) = terms.split_at(block.len(Terms::ModTau));
            let operation = &(operation as u16);
            // Both parts are sorted.
            (mod_tau.binary_search(operation).is_ok() || multiples.binary_search(operation).is_ok())
                .then(|| IndecomposableTerm {
                    target: self.bidegree_generator(s - 1, block.target),
                    square: (degree > 0).then(|| degree.ilog2()),
                    tau_exponent: generator.weight - target.weight - weight,
                })
        })
    }

    /// The generator at position `i` of $C_s$, by its index in its bidegree.
    fn bidegree_generator(&self, s: usize, i: u32) -> BidegreeGenerator {
        let degree = self.degree(s, i);
        let first = self.generators[s].partition_point(|g| g.degree < degree);
        BidegreeGenerator::new(Bidegree::s_t(s as i32, degree), i as usize - first)
    }

    /// The internal degree of the generator at position `i` of $C_s$.
    fn degree(&self, s: usize, i: u32) -> i32 {
        self.generators[s][i as usize].degree
    }

    /// Compute every degree that is not loaded, up to `num_degrees` of them at once.
    ///
    /// The bidegree `(s, t)` needs `(s, t - 1)` and `(s - 1, t)`, so each degree can follow the
    /// one before it at a distance of one `s`. Without the `concurrent` feature they are computed
    /// one after the other.
    ///
    /// This must be called only once, since it adds to the generators.
    fn compute_degrees(&self, num_degrees: usize) -> anyhow::Result<()> {
        let num_threads = if cfg!(feature = "concurrent") {
            let num_left = (self.max_degree() - self.loaded_degree) as usize;
            num_degrees.min(num_left).max(1)
        } else {
            1
        };
        let progress = Progress::new(self.loaded_degree, self.max_degree());
        // These threads mostly wait for each other, so they must not come from the thread pool.
        std::thread::scope(|scope| {
            let mut threads = vec![];
            for _ in 0..num_threads {
                let worker = progress.worker();
                let thread = std::thread::Builder::new()
                    .spawn_scoped(scope, || worker.run(|t| self.compute_degree(t, &progress)))
                    .context("starting a thread")?;
                threads.push(thread);
            }
            threads.into_iter().try_for_each(|thread| {
                thread
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
        })
    }

    /// Compute the generators of internal degree `t`, in step with the thread that computes
    /// `t - 1`. Breaks off if that one failed.
    #[tracing::instrument(skip(self, progress))]
    fn compute_degree(&self, t: i32, progress: &Progress) -> anyhow::Result<ControlFlow<()>> {
        let mut previous = None;
        for s in 1..=t as usize {
            if progress.wait_for(t - 1, s).is_break() {
                return Ok(ControlFlow::Break(()));
            }
            let position = Subalgebra::best(&self.subalgebras, s, t);
            let mut new = if s == 1 {
                self.first_generators(t)
            } else {
                let (new, differential) = self.resolve_mod_tau(s, t, position, previous.take());
                previous = Some(differential);
                new
            };
            self.lift(s, t, self.signatures(position), &mut new);
            for generator in new {
                let generator = self.store_generator(s, t, generator)?;
                self.generators[s].push(generator);
            }
            progress.finish_step(t, s);
        }
        self.store.finish_degree(t)?;
        progress.finish_degree(t);
        tracing::info!(
            t,
            generators = self.generators.iter().map(OnceVec::len).sum::<usize>(),
            "finished degree"
        );
        Ok(ControlFlow::Continue(()))
    }

    /// The generators of $C_1$ in degree `t`: one that maps to $Sq^t$ if `t` is a power of 2.
    fn first_generators(&self, t: i32) -> Vec<NewGenerator> {
        if !(t as u32).is_power_of_two() {
            return vec![];
        }
        let index = square(&self.operations.algebra, t);
        vec![NewGenerator {
            weight: self.operations.weight(t, index),
            differential: vec![BasisElement {
                generator: 0,
                degree: t,
                index,
            }],
        }]
    }

    /// The new generators of $C_s$ in degree `t`, for `s > 1`, with the part of signature zero of
    /// their differentials over $A_C/\tau$, and the differential on that signature with them.
    ///
    /// `previous` is what this returned for `s - 1`.
    fn resolve_mod_tau(
        &self,
        s: usize,
        t: i32,
        subalgebra: usize,
        previous: Option<ZeroSignature>,
    ) -> (Vec<NewGenerator>, ZeroSignature) {
        let target = match previous {
            Some(previous) if previous.subalgebra == subalgebra => previous,
            _ => self.zero_signature(s - 1, t, subalgebra),
        };
        let mut source = self.zero_signature(s, t, subalgebra);
        let mut new = vec![];
        for (&weight, WeightBlock { matrix, rank }) in &target.blocks {
            let boundaries = source.blocks.entry(weight).or_default();
            let known = rank + boundaries.rank;
            assert!(
                matrix.rows() >= known,
                "d^2 != 0 over A_C/tau at ({s}, {t}) in weight {weight}"
            );
            let count = matrix.rows() - known;
            if count == 0 {
                continue;
            }
            if boundaries.matrix.columns() == 0 {
                boundaries.matrix = BitMatrix::new(0, matrix.rows());
            }
            let cycles = matrix.new_cycles(&boundaries.matrix, count);
            assert_eq!(cycles.len(), count, "too few cycles at ({s}, {t})");

            let mut elements = vec![];
            self.for_each_of_signature_zero(s - 1, t, subalgebra, |w, element| {
                if w == weight {
                    elements.push(element);
                }
            });
            for cycle in cycles {
                boundaries.matrix.push_row(&cycle);
                boundaries.rank += 1;
                new.push(NewGenerator {
                    weight,
                    differential: cycle.into_iter().map(|i| elements[i]).collect(),
                });
            }
        }
        (new, source)
    }

    /// The differential $C_s \to C_{s-1}$ over $A_C/\tau$ in degree `t`, on signature zero.
    fn zero_signature(&self, s: usize, t: i32, subalgebra: usize) -> ZeroSignature {
        let mut rows: BTreeMap<i32, Vec<BasisElement>> = BTreeMap::new();
        self.for_each_of_signature_zero(s, t, subalgebra, |weight, element| {
            rows.entry(weight).or_default().push(element);
        });
        let (offsets, dimension) = self.offsets(s - 1, t);
        let mut columns: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        self.for_each_of_signature_zero(s - 1, t, subalgebra, |weight, element| {
            columns
                .entry(weight)
                .or_default()
                .push(offsets[element.generator as usize] + element.index as usize);
        });

        let mut matrices: BTreeMap<i32, BitMatrix> = columns
            .iter()
            .map(|(&weight, columns)| (weight, BitMatrix::new(0, columns.len())))
            .collect();
        let mut rows = rows.iter().peekable();
        while rows.peek().is_some() {
            let mut map = vec![COL_MAP_DROP; dimension];
            let mut elements = vec![];
            let mut width = 0;
            // The weight, first row, number of rows and first column of each block.
            let mut blocks = vec![];
            while let Some(&(&weight, elements_of_weight)) = rows.peek() {
                let num_rows = elements_of_weight.len();
                let Some(columns) = columns.get(&weight) else {
                    matrices.insert(weight, BitMatrix::new(num_rows, 0));
                    rows.next();
                    continue;
                };
                let next_width = width + columns.len().next_multiple_of(BLOCK_ALIGNMENT);
                let entries = (elements.len() + num_rows) * next_width;
                if blocks.len() == WEIGHTS_PER_MATRIX
                    || (!blocks.is_empty() && entries > MATRIX_ENTRIES)
                {
                    break;
                }
                blocks.push((weight, elements.len(), num_rows, width));
                for (j, &column) in columns.iter().enumerate() {
                    map[column] = (width + j) as u32;
                }
                width = next_width;
                elements.extend(elements_of_weight);
                rows.next();
            }
            let columns = Columns {
                offsets: &offsets,
                map: Some(&map),
                len: width,
            };
            let rows = numbered(elements);
            let matrix = self.differential_matrix(s, &rows, rows.len(), &columns, Terms::ModTau);
            for (weight, first, num_rows, first_column) in blocks {
                let block = matrices.get_mut(&weight).expect("the weight has columns");
                *block = matrix.block(
                    first..first + num_rows,
                    first_column / BLOCK_ALIGNMENT,
                    block.columns(),
                );
            }
        }
        let blocks: Vec<(i32, WeightBlock)> = matrices
            .into_iter()
            .collect::<Vec<_>>()
            .into_maybe_par_iter()
            .map(|(weight, matrix)| {
                let rank = matrix.rank();
                (weight, WeightBlock { matrix, rank })
            })
            .collect();
        ZeroSignature {
            subalgebra,
            blocks: blocks.into_iter().collect(),
        }
    }

    /// Call `f` on the basis elements of $C_s$ in degree `t` that have signature zero, with their
    /// weights. Those of one weight come in order.
    fn for_each_of_signature_zero(
        &self,
        s: usize,
        t: i32,
        subalgebra: usize,
        mut f: impl FnMut(i32, BasisElement),
    ) {
        let signatures = self.signatures(subalgebra);
        for (i, generator) in self.generators_through(s, t) {
            let degree = t - generator.degree;
            for (weight, list) in signatures.zero_signature(degree) {
                for &index in list {
                    let element = BasisElement {
                        generator: i,
                        degree,
                        index: index.into(),
                    };
                    f(weight + generator.weight, element);
                }
            }
        }
    }

    /// The basis elements of $C_s$ in degree `t` of the given weight and signature, in order.
    fn with_signature(
        &self,
        s: usize,
        t: i32,
        signatures: &Signatures,
        weight: i32,
        signature: u64,
    ) -> impl Iterator<Item = BasisElement> {
        self.generators_through(s, t).flat_map(move |(i, g)| {
            let degree = t - g.degree;
            let list = signatures.operations(degree, weight - g.weight, signature);
            list.iter().map(move |&index| BasisElement {
                generator: i,
                degree,
                index: index.into(),
            })
        })
    }

    /// The operations by the signatures of the subalgebra at the given position.
    fn signatures(&self, subalgebra: usize) -> &Signatures {
        self.subalgebras[subalgebra].signatures(&self.operations)
    }

    /// The generators of $C_s$ of degree at most `t`, with their positions.
    fn generators_through(&self, s: usize, t: i32) -> impl Iterator<Item = (u32, &Generator)> {
        (0..)
            .zip(self.generators[s].iter())
            .take_while(move |(_, g)| g.degree <= t)
    }

    /// The generators of $C_s$ of degree `min_t` to `max_t`, with their positions.
    fn generators_between(
        &self,
        s: usize,
        min_t: i32,
        max_t: i32,
    ) -> impl Iterator<Item = (u32, &Generator)> {
        let generators = &self.generators[s];
        let first = generators.partition_point(|g| g.degree < min_t);
        (first..generators.len())
            .map(|i| (i as u32, &generators[i]))
            .take_while(move |(_, g)| g.degree <= max_t)
    }

    /// Where the basis elements on each generator of $C_s$ start in degree `t`, and the dimension.
    fn offsets(&self, s: usize, t: i32) -> (Vec<usize>, usize) {
        let mut dimension = 0;
        let offsets = self
            .generators_through(s, t)
            .map(|(_, g)| {
                let start = dimension;
                dimension += self.operations.dimension(t - g.degree);
                start
            })
            .collect();
        (offsets, dimension)
    }

    /// Store a new generator with its lifted differential.
    fn store_generator(
        &self,
        s: usize,
        t: i32,
        generator: NewGenerator,
    ) -> anyhow::Result<Generator> {
        let mut blocks: FxHashMap<u32, NewBlock> = FxHashMap::default();
        for element in &generator.differential {
            let weight = self.generators[s - 1][element.generator as usize].weight
                + self.operations.weight(element.degree, element.index);
            assert!(weight <= generator.weight, "a negative power of tau");
            let block = blocks.entry(element.generator).or_default();
            let list = if weight == generator.weight {
                &mut block.mod_tau
            } else {
                &mut block.multiples
            };
            list.push(element.index as u16);
        }
        let mut blocks: Vec<(u32, NewBlock)> = blocks.into_iter().collect();
        blocks.sort_unstable_by_key(|(target, _)| *target);
        for (_, block) in &mut blocks {
            block.mod_tau.sort_unstable();
            block.multiples.sort_unstable();
        }
        self.store
            .push_generator(s, t, generator.weight, blocks.into_iter())
    }
}

/// The index of $Sq^d$ in the Milnor basis, for `d > 0`.
fn square(algebra: &MilnorAlgebra, d: i32) -> u32 {
    algebra.beps_pn(0, d as u32).1 as u32
}

/// `elements`, each in a row of its own.
fn numbered(elements: Vec<BasisElement>) -> Vec<(BasisElement, u32)> {
    elements.into_iter().zip(0..).collect()
}

#[cfg(test)]
mod tests;
