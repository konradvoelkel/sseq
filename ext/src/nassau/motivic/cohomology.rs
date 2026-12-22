//! Cochains with values in $\mathbb{F}_2[\tau]$, and `Ext` for the sphere and the cofiber of $\tau$.

use std::{cmp::Reverse, ops::Range};

use rustc_hash::FxHashMap;
use sseq::coordinates::{Bidegree, BidegreeGenerator};

use super::Resolution;

/// A homogeneous element of $\mathrm{Hom}_{A_C}(C_s, \mathbb{F}_2[\tau])$: the sum of
/// $\tau^{w(g) - w} g^*$ over some generators $g$ of one bidegree, where $w$ is its weight.
///
/// Weights are those of motivic homotopy, so multiplication by $\tau$ lowers them by one.
///
/// Those with $w(g) = w$ for every $g$ are also the elements of `Ext` over $A_C/\tau$, the $E_2$
/// page for the cofiber of $\tau$, since the resolution is minimal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cochain {
    pub(super) degree: Bidegree,
    pub(super) weight: i32,
    /// The generators, by their positions in $C_s$, in order.
    pub(super) positions: Vec<u32>,
}

impl Cochain {
    /// The filtration and internal degree.
    pub fn degree(&self) -> Bidegree {
        self.degree
    }

    /// The motivic weight.
    pub fn weight(&self) -> i32 {
        self.weight
    }

    /// Whether this is the zero cochain. A coboundary is zero only in `Ext`.
    pub fn is_zero(&self) -> bool {
        self.positions.is_empty()
    }

    /// The product with $\tau^{power}$.
    pub fn times_tau(&self, power: u32) -> Self {
        Self {
            weight: self.weight - power as i32,
            ..self.clone()
        }
    }

    /// Add a cochain of the same degree and weight.
    pub(super) fn add(&mut self, other: &Self) {
        assert_eq!(
            (self.degree, self.weight),
            (other.degree, other.weight),
            "only cochains of the same degree and weight have a sum"
        );
        add(&mut self.positions, &other.positions);
    }
}

/// A generator of a cyclic summand of `Ext`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Class {
    /// A cocycle that represents it.
    pub cocycle: Cochain,
    /// The power of $\tau$ that kills it, or `None` if the summand is free.
    pub torsion: Option<u32>,
}

/// Add a sum of generators to another, both given by the positions in order.
fn add(sum: &mut Vec<u32>, other: &[u32]) {
    for i in other {
        match sum.binary_search(i) {
            Ok(k) => {
                sum.remove(k);
            }
            Err(k) => sum.insert(k, *i),
        }
    }
}

/// Cochains of one degree in echelon form.
///
/// The leading generator of a cochain is one of least weight, so a sum of cochains over
/// $\mathbb{F}_2[\tau]$ whose leading generators differ is divisible by no more powers of $\tau$
/// than its summands.
pub(super) struct Echelon<'a> {
    resolution: &'a Resolution,
    s: usize,
    /// The rows by leading generator, each with what it is the image of.
    rows: FxHashMap<u32, (Vec<u32>, Vec<u32>)>,
}

impl<'a> Echelon<'a> {
    /// The zero subspace of the cochains of filtration `s`.
    pub(super) fn new(resolution: &'a Resolution, s: i32) -> Self {
        Self {
            resolution,
            s: usize::try_from(s).unwrap_or(0),
            rows: FxHashMap::default(),
        }
    }

    /// The leading generator of a cochain that is not zero.
    fn leading(&self, positions: &[u32]) -> Option<u32> {
        let weight = |i: u32| self.resolution.generators[self.s][i as usize].weight;
        positions
            .iter()
            .copied()
            .max_by_key(|&i| (Reverse(weight(i)), i))
    }

    /// Subtract rows until the leading generator is not that of a row, and the same combination of
    /// their sources from `source`.
    fn reduce(&self, positions: &mut Vec<u32>, source: &mut Vec<u32>) {
        while let Some((row, row_source)) = self.leading(positions).and_then(|i| self.rows.get(&i))
        {
            add(positions, row);
            add(source, row_source);
        }
    }

    /// Add a row, and return whether it is independent of the others.
    pub(super) fn insert(&mut self, x: &Cochain) -> bool {
        self.insert_image(x.positions.clone(), vec![]).is_none()
    }

    /// Add a row that is the image of `source`. If it depends on the others, this returns the sum
    /// of sources that goes to zero.
    fn insert_image(&mut self, mut positions: Vec<u32>, mut source: Vec<u32>) -> Option<Vec<u32>> {
        self.reduce(&mut positions, &mut source);
        match self.leading(&positions) {
            None => Some(source),
            Some(leading) => {
                self.rows.insert(leading, (positions, source));
                None
            }
        }
    }
}

impl Resolution {
    /// The cochain of the given weight on some generators of a bidegree, given by their indices.
    ///
    /// # Errors
    ///
    /// If there is no such generator, or one has a smaller weight.
    pub fn cochain(
        &self,
        degree: Bidegree,
        weight: i32,
        indices: &[usize],
    ) -> anyhow::Result<Cochain> {
        let range = self.positions(degree);
        let mut positions = vec![];
        for &index in indices {
            anyhow::ensure!(
                index < range.len(),
                "there is no generator {index} in {degree}"
            );
            let position = range.start + index as u32;
            let g = &self.generators[degree.s() as usize][position as usize];
            anyhow::ensure!(
                g.weight >= weight,
                "generator {index} in {degree} has weight {}, less than {weight}",
                g.weight
            );
            add(&mut positions, &[position]);
        }
        Ok(Cochain {
            degree,
            weight,
            positions,
        })
    }

    /// The class $\tau$ in filtration 0.
    pub fn tau(&self) -> Cochain {
        Cochain {
            degree: Bidegree::zero(),
            weight: -1,
            positions: vec![0],
        }
    }

    /// The generators a cochain is a sum of, with the powers of $\tau$ on them.
    pub fn support(&self, x: &Cochain) -> impl Iterator<Item = (BidegreeGenerator, u32)> {
        let s = x.degree.s() as usize;
        x.positions.iter().map(move |&i| {
            let power = self.generators[s][i as usize].weight - x.weight;
            (self.bidegree_generator(s, i), power as u32)
        })
    }

    /// The positions of the generators of a bidegree, which may be any.
    pub(super) fn positions(&self, degree: Bidegree) -> Range<u32> {
        let s = usize::try_from(degree.s()).unwrap_or(usize::MAX);
        let Some(generators) = self.generators.get(s) else {
            return 0..0;
        };
        let first = generators.partition_point(|g| g.degree < degree.t());
        let last = generators.partition_point(|g| g.degree <= degree.t());
        first as u32..last as u32
    }

    /// The coboundary.
    pub fn coboundary(&self, x: &Cochain) -> Cochain {
        let degree = x.degree + Bidegree::s_t(1, 0);
        let s = degree.s() as usize;
        // The differential of a generator has a target of its own degree at most once, with
        // operation 1.
        let is_hit = |&i: &u32| {
            let blocks = self.generators[s][i as usize].differential.iter();
            let on_x = |target| x.positions.binary_search(target).is_ok();
            blocks.filter(|block| on_x(&block.target)).count() % 2 == 1
        };
        Cochain {
            degree,
            weight: x.weight,
            positions: self.positions(degree).filter(is_hit).collect(),
        }
    }

    /// The coboundaries of the cochains of degree `degree` whose generators have weight at least
    /// `min_weight`, and a basis of the cocycles among them.
    ///
    /// The generators are taken in order of falling weight, so each cocycle is a sum of one
    /// generator, a different one for each, and others of at least its weight.
    fn eliminate(&self, degree: Bidegree, min_weight: i32) -> (Echelon<'_>, Vec<Cochain>) {
        let target = degree + Bidegree::s_t(1, 0);
        let mut images = Echelon::new(self, target.s());
        let mut cocycles = vec![];
        let weight = |i: u32| self.generators[degree.s() as usize][i as usize].weight;
        let mut generators: Vec<u32> = self
            .positions(degree)
            .filter(|&i| weight(i) >= min_weight)
            .collect();
        generators.sort_by_key(|&i| (Reverse(weight(i)), i));
        for i in generators {
            let one = Cochain {
                degree,
                weight: weight(i),
                positions: vec![i],
            };
            let image = self.coboundary(&one).positions;
            if let Some(positions) = images.insert_image(image, vec![i]) {
                cocycles.push(Cochain { positions, ..one });
            }
        }
        (images, cocycles)
    }

    /// The coboundaries of the given degree and weight.
    pub(super) fn coboundaries(&self, degree: Bidegree, weight: i32) -> Echelon<'_> {
        self.eliminate(degree - Bidegree::s_t(1, 0), weight).0
    }

    /// Whether no generator of `x` has a power of $\tau$ on it, so that it is a class of the cofiber
    /// of $\tau$.
    pub fn is_mod_tau(&self, x: &Cochain) -> bool {
        self.support(x).all(|(_, power)| power == 0)
    }

    /// The image of a cocycle in `Ext` for the cofiber of $\tau$.
    ///
    /// Its kernel is the image of [`Cochain::times_tau`].
    pub fn restrict_to_cofiber(&self, x: &Cochain) -> Cochain {
        let generators = &self.generators[x.degree.s() as usize];
        let mut out = x.clone();
        out.positions
            .retain(|&i| generators[i as usize].weight == x.weight);
        out
    }

    /// The image of a class of the cofiber of $\tau$ under the boundary map to `Ext` for the
    /// sphere, of filtration one higher, stem one lower and weight one higher.
    ///
    /// It is $\delta(x) / \tau$. Its kernel is the image of [`Self::restrict_to_cofiber`], and its
    /// image is what $\tau$ kills.
    ///
    /// # Panics
    ///
    /// If `x` is not a class of the cofiber.
    pub fn cofiber_boundary(&self, x: &Cochain) -> Cochain {
        assert!(self.is_mod_tau(x), "not a class of the cofiber of tau");
        let mut out = self.coboundary(x);
        // The resolution is minimal, so its differential is zero modulo $\tau$ on generators.
        out.weight += 1;
        out
    }

    /// A cochain whose coboundary is `x`, or `None` if `x` is not zero in `Ext`.
    pub fn cobound(&self, x: &Cochain) -> Option<Cochain> {
        let (mut rest, mut positions) = (x.positions.clone(), vec![]);
        self.coboundaries(x.degree, x.weight)
            .reduce(&mut rest, &mut positions);
        rest.is_empty().then_some(Cochain {
            degree: x.degree - Bidegree::s_t(1, 0),
            weight: x.weight,
            positions,
        })
    }

    /// The class of a cocycle as a sum of multiples of `classes`, the [`Self::classes`] of its
    /// bidegree: the index and the power of $\tau$ of each term.
    ///
    /// # Panics
    ///
    /// If `x` is not a cocycle.
    pub fn express(&self, x: &Cochain, classes: &[Class]) -> Vec<(usize, u32)> {
        let echelon = Echelon::new(self, x.degree.s());
        let leading: Vec<Option<u32>> = classes
            .iter()
            .map(|class| echelon.leading(&class.cocycle.positions))
            .collect();
        let mut rest = x.positions.clone();
        let mut terms = vec![];
        while let Some(i) = echelon.leading(&rest) {
            let index = leading.iter().position(|&j| j == Some(i));
            let index = index.expect("only cocycles have a class");
            let Class { cocycle, torsion } = &classes[index];
            let power = (cocycle.weight - x.weight) as u32;
            if torsion.is_none_or(|torsion| power < torsion) {
                terms.push((index, power));
            }
            add(&mut rest, &cocycle.positions);
        }
        terms.sort_unstable();
        terms
    }

    /// A basis of `Ext` for the cofiber of $\tau$ in a bidegree: its generators.
    pub fn cofiber_classes(&self, degree: Bidegree) -> impl Iterator<Item = Cochain> {
        self.positions(degree).map(move |i| Cochain {
            degree,
            weight: self.generators[degree.s() as usize][i as usize].weight,
            positions: vec![i],
        })
    }

    /// Generators of the cyclic summands of `Ext` in a bidegree, in order of falling weight.
    ///
    /// Setting $\tau = 1$ turns the cochains into a filtered complex over $\mathbb{F}_2$, and the
    /// decomposition is its barcode.
    pub fn classes(&self, degree: Bidegree) -> Vec<Class> {
        let (_, cocycles) = self.eliminate(degree, i32::MIN);
        let boundaries = self.coboundaries(degree, i32::MIN);
        cocycles
            .into_iter()
            .map(|cocycle| {
                let leading = boundaries.leading(&cocycle.positions);
                match leading.and_then(|i| boundaries.rows.get(&i)) {
                    None => Class {
                        cocycle,
                        torsion: None,
                    },
                    Some((positions, source)) => {
                        // Sources have their least weight on the generator of that weight.
                        let s = degree.s() as usize - 1;
                        let weights = source
                            .iter()
                            .map(|&i| self.generators[s][i as usize].weight);
                        let source_weight = weights.min().expect("the row is an image");
                        Class {
                            torsion: Some((cocycle.weight - source_weight) as u32),
                            cocycle: Cochain {
                                positions: positions.clone(),
                                ..cocycle
                            },
                        }
                    }
                }
            })
            .collect()
    }
}
