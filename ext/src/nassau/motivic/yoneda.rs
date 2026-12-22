//! Products and Massey products in `Ext` over $A_C$ and $A_C/\tau$, from chain maps.

use std::{
    collections::HashMap,
    ops::RangeInclusive,
    sync::{Arc, Mutex},
};

use algebra::Algebra;
use fp::{prime::TWO, vector::FpVector};
use rustc_hash::{FxHashMap, FxHashSet};
use sseq::coordinates::Bidegree;

use super::{
    BasisElement, Resolution,
    cohomology::{Class, Cochain, Echelon},
    numbered,
    products::Columns,
    square,
    store::Terms,
};

/// A sum of basis elements of some $C_k$ in one degree, without repetitions.
type Element = Vec<BasisElement>;

/// The values of a map on generators, by position. It is zero on those that are missing.
type Values = FxHashMap<u32, Element>;

/// A map of degree $(s, t)$ from the resolution to itself: its values on the generators of
/// $C_{s + k}$, which are in $C_k$, for each `k`.
///
/// Powers of $\tau$ are left out, since they follow from the weights.
type Map = Vec<Values>;

/// The matrix of the differential from one degree of $C_k$, in echelon form.
struct Solver {
    /// The basis of $C_k$ in this degree and its weights, in order of weight.
    elements: Vec<BasisElement>,
    weights: Vec<i32>,
    /// Sums of images by their first column, each with the basis elements it is the image of.
    pivots: FxHashMap<usize, (Vec<u64>, Vec<u32>)>,
}

impl Solver {
    /// Subtract images from `x` until its first column is not that of a pivot, and return the
    /// basis elements used with that column.
    fn reduce(&self, x: &mut [u64]) -> (Option<usize>, FxHashSet<u32>) {
        let mut used = FxHashSet::default();
        loop {
            let column = first_column(x);
            let Some((image, sources)) = column.and_then(|column| self.pivots.get(&column)) else {
                return (column, used);
            };
            x.iter_mut().zip(image).for_each(|(a, b)| *a ^= b);
            sources.iter().for_each(|&i| toggle(&mut used, i));
        }
    }

    /// An element of the given weight whose differential is the cycle `x` of that weight.
    ///
    /// Modulo $\tau$ the images are homogeneous, so each basis element used has just this weight.
    fn solve(&self, mut x: Vec<u64>, weight: i32, terms: Terms) -> Element {
        let (rest, used) = self.reduce(&mut x);
        assert_eq!(rest, None, "the resolution is exact");
        used.into_iter()
            .map(|i| {
                // The pivots were found in order of weight, so those of at most this weight span
                // every boundary of this weight.
                let power = weight - self.weights[i as usize];
                assert!(power >= 0, "a negative power of tau");
                assert!(terms == Terms::Lifted || power == 0, "a multiple of tau");
                self.elements[i as usize]
            })
            .collect()
    }
}

/// Add an element to a set, or remove it if it is there.
fn toggle(set: &mut FxHashSet<u32>, i: u32) {
    if !set.remove(&i) {
        set.insert(i);
    }
}

/// The first bit that is set.
fn first_column(x: &[u64]) -> Option<usize> {
    let word = x.iter().position(|&word| word != 0)?;
    Some(u64::BITS as usize * word + x[word].trailing_zeros() as usize)
}

/// The chain map of a cocycle, for products with classes up to some degree.
pub struct ChainMap {
    class: Cochain,
    bound: Bidegree,
    map: Map,
}

impl ChainMap {
    /// The cocycle.
    pub fn class(&self) -> &Cochain {
        &self.class
    }

    /// Whether this is known on everything a cochain of degree `degree` is composed with.
    fn reaches(&self, degree: Bidegree) -> bool {
        degree.s() <= self.bound.s() && degree.t() <= self.bound.t()
    }
}

/// A Massey product: a coset in `Ext`, in one degree and weight.
#[derive(Clone, Debug)]
pub struct MasseyProduct {
    /// A cocycle that represents an element.
    pub representative: Cochain,
    /// Cocycles for a basis of the indeterminacy $a \cdot Ext + Ext \cdot c$ over $\mathbb{F}_2$.
    pub indeterminacy: Vec<Cochain>,
}

/// Computes products and Massey products on a resolution, for the sphere or the cofiber of $\tau$.
///
/// The product $x y$ is $x$ after the chain map of $y$, for which that map is needed only in
/// filtrations and internal degrees up to those of $x$. So the equations to solve are in the
/// degrees of the smaller factor, whatever the degree of $y$. This is an idea of Weinan Lin. The
/// matrices of these equations are kept, for any number of threads to use.
pub struct Multiplier<'a> {
    resolution: &'a Resolution,
    /// Whether this computes over $A_C$ or over $A_C/\tau$.
    terms: Terms,
    /// By filtration and internal degree.
    solvers: Mutex<HashMap<(usize, i32), Arc<Solver>>>,
}

impl<'a> Multiplier<'a> {
    /// For `Ext` over $A_C$, the $E_2$ page for the sphere.
    pub fn new(resolution: &'a Resolution) -> Self {
        Self::with_terms(resolution, Terms::Lifted)
    }

    /// For `Ext` over $A_C/\tau$, the $E_2$ page for the cofiber of $\tau$.
    ///
    /// Its classes are the cochains with [`Resolution::is_mod_tau`].
    pub fn for_cofiber(resolution: &'a Resolution) -> Self {
        Self::with_terms(resolution, Terms::ModTau)
    }

    fn with_terms(resolution: &'a Resolution, terms: Terms) -> Self {
        Self {
            resolution,
            terms,
            solvers: Mutex::default(),
        }
    }

    /// Whether `x` is a cocycle of the complex this computes with.
    pub fn is_cocycle(&self, x: &Cochain) -> bool {
        match self.terms {
            Terms::ModTau => self.resolution.is_mod_tau(x),
            Terms::Lifted => self.resolution.coboundary(x).is_zero(),
        }
    }

    /// A cochain whose coboundary is `x`, or `None` if `x` is not zero in `Ext`.
    pub fn cobound(&self, x: &Cochain) -> Option<Cochain> {
        match self.terms {
            Terms::ModTau => x.is_zero().then(|| Cochain {
                degree: x.degree - Bidegree::s_t(1, 0),
                ..x.clone()
            }),
            Terms::Lifted => self.resolution.cobound(x),
        }
    }

    /// The solver for the differential from $C_k$ in internal degree `t`.
    fn solver(&self, k: usize, t: i32) -> Arc<Solver> {
        if let Some(solver) = self.solvers.lock().unwrap().get(&(k, t)) {
            return Arc::clone(solver);
        }
        // Not under the lock: this runs in the thread pool, where waiting for it could deadlock.
        // Two threads may build the same one.
        let solver = Arc::new(self.build_solver(k, t));
        let mut solvers = self.solvers.lock().unwrap();
        Arc::clone(solvers.entry((k, t)).or_insert(solver))
    }

    /// The basis of $C_k$ in internal degree `t`, with the weights.
    fn basis(&self, k: usize, t: i32) -> Vec<(i32, BasisElement)> {
        let r = self.resolution;
        r.generators_through(k, t)
            .flat_map(|(generator, g)| {
                let degree = t - g.degree;
                (0..r.operations.dimension(degree) as u32).map(move |index| {
                    let element = BasisElement {
                        generator,
                        degree,
                        index,
                    };
                    (g.weight + r.operations.weight(degree, index), element)
                })
            })
            .collect()
    }

    /// Bring the matrix of the differential from $C_k$ in internal degree `t` to echelon form.
    fn build_solver(&self, k: usize, t: i32) -> Solver {
        let r = self.resolution;
        let mut basis = self.basis(k, t);
        basis.sort_by_key(|&(weight, _)| weight);
        let (weights, elements): (Vec<i32>, Vec<BasisElement>) = basis.into_iter().unzip();

        let (offsets, len) = r.offsets(k - 1, t);
        let columns = Columns {
            offsets: &offsets,
            map: None,
            len,
        };
        let target = match self.terms {
            Terms::ModTau => self.basis(k - 1, t),
            Terms::Lifted => vec![],
        };
        let rows = numbered(elements.clone());
        let matrix = r.differential_matrix(k, &rows, rows.len(), &columns, self.terms);
        let mut solver = Solver {
            elements,
            weights,
            pivots: FxHashMap::default(),
        };
        for i in 0..rows.len() {
            let mut image = matrix.row(i).to_vec();
            if self.terms == Terms::ModTau {
                // The products are those over $A_C$, whose multiples of $\tau$ have less weight.
                let weight = solver.weights[i];
                for (column, (target_weight, _)) in target.iter().enumerate() {
                    if *target_weight != weight {
                        image[column / 64] &= !(1 << (column % 64));
                    }
                }
            }
            if let (Some(column), mut sources) = solver.reduce(&mut image) {
                sources.insert(i as u32);
                let sources = sources.into_iter().collect();
                solver.pivots.insert(column, (image, sources));
            }
        }
        solver
    }

    /// Add the image of `x` under a map with these values to `out`, a vector over the basis of the
    /// target.
    fn apply(&self, values: &Values, x: &[BasisElement], offsets: &[usize], out: &mut [u64]) {
        let operations = &self.resolution.operations;
        let algebra = &operations.algebra;
        for a in x {
            for b in values.get(&a.generator).into_iter().flatten() {
                let degree = a.degree + b.degree;
                let mut product = FpVector::new(TWO, algebra.dimension(degree));
                algebra.multiply_basis_elements(
                    product.as_slice_mut(),
                    1,
                    a.degree,
                    a.index as usize,
                    b.degree,
                    b.index as usize,
                );
                let weight =
                    operations.weight(a.degree, a.index) + operations.weight(b.degree, b.index);
                for (i, _) in product.iter_nonzero() {
                    let has_tau = operations.weight(degree, i as u32) != weight;
                    if has_tau && self.terms == Terms::ModTau {
                        continue;
                    }
                    let column = offsets[b.generator as usize] + i;
                    out[column / 64] ^= 1 << (column % 64);
                }
            }
        }
    }

    /// The terms of the differential of a generator of $C_s$ on which a map with these values is
    /// not zero.
    ///
    /// `support` contains the positions that have a value.
    fn differential(
        &self,
        s: usize,
        position: u32,
        values: &Values,
        support: &RangeInclusive<u32>,
    ) -> Element {
        let r = self.resolution;
        let g = &r.generators[s][position as usize];
        // The blocks are in order of their targets.
        let first = g
            .differential
            .partition_point(|block| block.target < *support.start());
        g.differential[first..]
            .iter()
            .take_while(|block| block.target <= *support.end())
            .filter(|block| values.contains_key(&block.target))
            .flat_map(|block| {
                let degree = g.degree - r.degree(s - 1, block.target);
                let terms = r.store.terms(block, self.terms);
                terms.iter().map(move |&index| BasisElement {
                    generator: block.target,
                    degree,
                    index: index.into(),
                })
            })
            .collect()
    }

    /// Extend a cochain to a map $F$ with $d F = F d + E$, up to `bound` in the target.
    ///
    /// `add_error(k, i, offsets, out)` adds $E$ of the generator at position `i` of the source of
    /// $C_k$ to `out`, a vector over the basis of $C_{k-1}$.
    fn extend(
        &self,
        start: &Cochain,
        bound: Bidegree,
        add_error: impl Fn(usize, u32, &[usize], &mut [u64]),
    ) -> Map {
        let r = self.resolution;
        let one = BasisElement {
            generator: 0,
            degree: 0,
            index: 0,
        };
        let on_generators = start.positions.iter().map(|&i| (i, vec![one])).collect();
        let mut map: Map = vec![on_generators];
        let max_t = (start.degree.t() + bound.t()).min(r.max_degree());
        for k in 1..=bound.s() as usize {
            let mut values = Values::default();
            let min = map[k - 1].keys().min().copied().unwrap_or(1);
            let max = map[k - 1].keys().max().copied().unwrap_or(0);
            let support = min..=max;
            let s = (start.degree.s() + k as i32) as usize;
            if s < r.generators.len() {
                // In smaller degrees the target is zero.
                let min_t = start.degree.t() + k as i32;
                for (i, g) in r.generators_between(s, min_t, max_t) {
                    let t = g.degree - start.degree.t();
                    let (offsets, dimension) = r.offsets(k - 1, t);
                    let mut x = vec![0; dimension.div_ceil(64)];
                    let boundary = self.differential(s, i, &map[k - 1], &support);
                    self.apply(&map[k - 1], &boundary, &offsets, &mut x);
                    add_error(k, i, &offsets, &mut x);
                    if x.iter().any(|&word| word != 0) {
                        let weight = g.weight - start.weight;
                        values.insert(i, self.solver(k, t).solve(x, weight, self.terms));
                    }
                }
            }
            map.push(values);
        }
        map
    }

    /// The chain map of a cocycle, for products with cochains of filtration and internal degree up
    /// to those of `bound`.
    ///
    /// # Panics
    ///
    /// If `class` is not a cocycle.
    pub fn chain_map(&self, class: &Cochain, bound: Bidegree) -> ChainMap {
        assert!(self.is_cocycle(class), "only cocycles have a chain map");
        ChainMap {
            class: class.clone(),
            bound,
            map: self.extend(class, bound, |_, _, _, _| {}),
        }
    }

    /// The cochain `x` after a map that extends `start`.
    fn compose(&self, x: &Cochain, map: &Map, start: &Cochain) -> Cochain {
        let degree = start.degree + x.degree;
        assert!(
            degree.t() <= self.resolution.max_degree(),
            "the product is beyond the resolution"
        );
        let values = usize::try_from(x.degree.s()).ok().and_then(|k| map.get(k));
        let is_hit = |i: &u32| {
            let value = values
                .and_then(|values| values.get(i))
                .into_iter()
                .flatten();
            let on_x = |e: &&BasisElement| {
                e.degree == 0 && x.positions.binary_search(&e.generator).is_ok()
            };
            value.filter(on_x).count() % 2 == 1
        };
        Cochain {
            degree,
            weight: start.weight + x.weight,
            positions: self.resolution.positions(degree).filter(is_hit).collect(),
        }
    }

    /// A cocycle for the product of the cocycle `x` with the class of a chain map.
    ///
    /// It can be a coboundary, which [`Self::cobound`] tells.
    ///
    /// # Panics
    ///
    /// If the chain map does not reach the degree of `x`, or the resolution that of the product.
    pub fn product(&self, x: &Cochain, y: &ChainMap) -> Cochain {
        assert!(y.reaches(x.degree), "the chain map ends too early");
        debug_assert!(self.is_cocycle(x), "only cocycles have products");
        self.compose(x, &y.map, &y.class)
    }

    /// The product of the cocycle `x` with $h_i$, for any `i`.
    ///
    /// This needs no chain map, since the terms $Sq^{2^i}$ of the differentials give it.
    ///
    /// # Panics
    ///
    /// If the product is beyond the resolution.
    pub fn times_h(&self, x: &Cochain, i: u32) -> Cochain {
        let r = self.resolution;
        let square_degree = 1 << i;
        let degree = x.degree + Bidegree::s_t(1, square_degree);
        assert!(
            degree.t() <= r.max_degree(),
            "the product is beyond the resolution"
        );
        let square = square(&r.operations.algebra, square_degree);
        let weight = x.weight + r.operations.weight(square_degree, square);
        let square = &(square as u16);
        let is_hit = |&position: &u32| {
            let g = &r.generators[degree.s() as usize][position as usize];
            if self.terms == Terms::ModTau && g.weight != weight {
                return false;
            }
            let has_square = |target: &&u32| {
                let block = g.differential.binary_search_by_key(target, |b| &b.target);
                block.is_ok_and(|block| {
                    let block = &g.differential[block];
                    let terms = r.store.terms(block, Terms::Lifted);
                    let (mod_tau, multiples) = terms.split_at(block.len(Terms::ModTau));
                    mod_tau.binary_search(square).is_ok() || multiples.binary_search(square).is_ok()
                })
            };
            x.positions.iter().filter(has_square).count() % 2 == 1
        };
        Cochain {
            degree,
            weight,
            positions: r.positions(degree).filter(is_hit).collect(),
        }
    }

    /// The Massey product $\langle a, b, c \rangle$ of a cocycle and the classes of two chain
    /// maps, or `None` if $a b$ or $b c$ is not zero in `Ext`.
    ///
    /// With $\delta u = a b$, $\delta v = b c$ and $H$ the homotopy from $\varphi_b \varphi_c$ to
    /// zero that extends $v$, it contains $a H + u \varphi_c$.
    ///
    /// # Panics
    ///
    /// If the chain map of `b` does not reach the degree of `a`, that of `c` not the sum of the
    /// degrees of `a` and `b`, or the resolution not the degree of the product.
    pub fn massey_product(&self, a: &Cochain, b: &ChainMap, c: &ChainMap) -> Option<MasseyProduct> {
        assert!(
            c.reaches(a.degree + b.class.degree),
            "the chain map ends too early"
        );
        let u = self.cobound(&self.product(a, b))?;
        let v = self.cobound(&self.product(&b.class, c))?;
        let homotopy = self.extend(&v, a.degree, |k, i, offsets, out| {
            let middle = b.class.degree.s() as usize + k - 1;
            if let Some(x) = c.map[middle].get(&i) {
                self.apply(&b.map[k - 1], x, offsets, out);
            }
        });
        let mut representative = self.compose(a, &homotopy, &v);
        representative.add(&self.compose(&u, &c.map, &c.class));
        assert!(self.is_cocycle(&representative));

        let left = self.elements(v.degree, v.weight);
        let left = left
            .iter()
            .map(|y| self.product(a, &self.chain_map(y, a.degree)));
        let right = self.elements(u.degree, u.weight);
        let right = right.iter().map(|x| self.product(x, c));
        let mut known = self.zero(&representative);
        let indeterminacy = left.chain(right).filter(|x| known.insert(x)).collect();
        Some(MasseyProduct {
            representative,
            indeterminacy,
        })
    }

    /// The cochains of the degree and weight of `x` that are zero in `Ext`.
    fn zero(&self, x: &Cochain) -> Echelon<'a> {
        match self.terms {
            Terms::ModTau => Echelon::new(self.resolution, x.degree.s()),
            Terms::Lifted => self.resolution.coboundaries(x.degree, x.weight),
        }
    }

    /// Cocycles that span `Ext` in one degree and weight over $\mathbb{F}_2$.
    fn elements(&self, degree: Bidegree, weight: i32) -> Vec<Cochain> {
        let r = self.resolution;
        match self.terms {
            Terms::ModTau => r
                .cofiber_classes(degree)
                .filter(|class| class.weight == weight)
                .collect(),
            Terms::Lifted => {
                let multiple = |class: Class| {
                    let power = u32::try_from(class.cocycle.weight - weight).ok()?;
                    let is_zero = class.torsion.is_some_and(|torsion| torsion <= power);
                    (!is_zero).then(|| class.cocycle.times_tau(power))
                };
                r.classes(degree).into_iter().filter_map(multiple).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests;
