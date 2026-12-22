//! Products and Massey products in `Ext` over $A_C$, from chain maps of the resolution.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use algebra::Algebra;
use fp::{prime::TWO, vector::FpVector};
use rustc_hash::{FxHashMap, FxHashSet};
use sseq::coordinates::Bidegree;

use super::{
    BasisElement, Resolution, cohomology::Cochain, numbered, products::Columns, store::Terms,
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
    fn solve(&self, mut x: Vec<u64>, weight: i32) -> Element {
        let (rest, used) = self.reduce(&mut x);
        assert_eq!(rest, None, "the resolution is exact");
        used.into_iter()
            .map(|i| {
                // The pivots were found in order of weight, so those of at most this weight span
                // every boundary of this weight.
                assert!(
                    self.weights[i as usize] <= weight,
                    "a negative power of tau"
                );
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

/// Computes products and Massey products on a resolution.
///
/// The product $x y$ is $x$ after the chain map of $y$, for which that map is needed only in
/// filtrations and internal degrees up to those of $x$. So the equations to solve are in the
/// degrees of the smaller factor, whatever the degree of $y$. This is an idea of Weinan Lin. The
/// matrices of these equations are kept, for any number of threads to use.
pub struct Multiplier<'a> {
    resolution: &'a Resolution,
    /// By filtration and internal degree.
    solvers: Mutex<HashMap<(usize, i32), Arc<Solver>>>,
}

impl<'a> Multiplier<'a> {
    pub fn new(resolution: &'a Resolution) -> Self {
        Self {
            resolution,
            solvers: Mutex::default(),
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

    /// Bring the matrix of the differential from $C_k$ in internal degree `t` to echelon form.
    fn build_solver(&self, k: usize, t: i32) -> Solver {
        let r = self.resolution;
        let mut basis: Vec<(i32, BasisElement)> = r
            .generators_through(k, t)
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
            .collect();
        basis.sort_by_key(|&(weight, _)| weight);
        let (weights, elements): (Vec<i32>, Vec<BasisElement>) = basis.into_iter().unzip();

        let (offsets, len) = r.offsets(k - 1, t);
        let columns = Columns {
            offsets: &offsets,
            map: None,
            len,
        };
        let rows = numbered(elements.clone());
        let matrix = r.differential_matrix(k, &rows, rows.len(), &columns, Terms::Lifted);
        let mut solver = Solver {
            elements,
            weights,
            pivots: FxHashMap::default(),
        };
        for i in 0..rows.len() {
            let mut image = matrix.row(i).to_vec();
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
        let algebra = &self.resolution.operations.algebra;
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
                for (i, _) in product.iter_nonzero() {
                    let column = offsets[b.generator as usize] + i;
                    out[column / 64] ^= 1 << (column % 64);
                }
            }
        }
    }

    /// The terms of the differential of a generator of $C_s$ on which a map with these values is
    /// not zero.
    fn differential(&self, s: usize, position: u32, values: &Values) -> Element {
        let r = self.resolution;
        let g = &r.generators[s][position as usize];
        g.differential
            .iter()
            .filter(|block| values.contains_key(&block.target))
            .flat_map(|block| {
                let degree = g.degree - r.degree(s - 1, block.target);
                let terms = r.store.terms(block, Terms::Lifted);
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
            let s = (start.degree.s() + k as i32) as usize;
            if s < r.generators.len() {
                for (i, g) in r.generators_through(s, max_t) {
                    let t = g.degree - start.degree.t();
                    if t < k as i32 {
                        // This part of $C_k$ is zero.
                        continue;
                    }
                    let (offsets, dimension) = r.offsets(k - 1, t);
                    let mut x = vec![0; dimension.div_ceil(64)];
                    let boundary = self.differential(s, i, &map[k - 1]);
                    self.apply(&map[k - 1], &boundary, &offsets, &mut x);
                    add_error(k, i, &offsets, &mut x);
                    if x.iter().any(|&word| word != 0) {
                        let weight = g.weight - start.weight;
                        values.insert(i, self.solver(k, t).solve(x, weight));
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
        assert!(
            self.resolution.coboundary(class).is_zero(),
            "only cocycles have a chain map"
        );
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
    /// It can be a coboundary, which [`Resolution::cobound`] tells.
    ///
    /// # Panics
    ///
    /// If the chain map does not reach the degree of `x`, or the resolution that of the product.
    pub fn product(&self, x: &Cochain, y: &ChainMap) -> Cochain {
        assert!(y.reaches(x.degree), "the chain map ends too early");
        self.compose(x, &y.map, &y.class)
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
        let r = self.resolution;
        let u = r.cobound(&self.product(a, b))?;
        let v = r.cobound(&self.product(&b.class, c))?;
        let homotopy = self.extend(&v, a.degree, |k, i, offsets, out| {
            let middle = b.class.degree.s() as usize + k - 1;
            if let Some(x) = c.map[middle].get(&i) {
                self.apply(&b.map[k - 1], x, offsets, out);
            }
        });
        let mut representative = self.compose(a, &homotopy, &v);
        representative.add(&self.compose(&u, &c.map, &c.class));
        assert!(r.coboundary(&representative).is_zero());

        let left = self.elements(v.degree, v.weight);
        let left = left.map(|y| self.product(a, &self.chain_map(&y, a.degree)));
        let right = self
            .elements(u.degree, u.weight)
            .map(|x| self.product(&x, c));
        let mut known = r.coboundaries(representative.degree, representative.weight);
        let indeterminacy = left.chain(right).filter(|x| known.insert(x)).collect();
        Some(MasseyProduct {
            representative,
            indeterminacy,
        })
    }

    /// Cocycles that span `Ext` in one degree and weight over $\mathbb{F}_2$.
    fn elements(&self, degree: Bidegree, weight: i32) -> impl Iterator<Item = Cochain> {
        let classes = self.resolution.classes(degree).into_iter();
        classes.filter_map(move |class| {
            let power = u32::try_from(class.cocycle.weight - weight).ok()?;
            let is_zero = class.torsion.is_some_and(|torsion| torsion <= power);
            (!is_zero).then(|| class.cocycle.times_tau(power))
        })
    }
}

#[cfg(test)]
mod tests;
