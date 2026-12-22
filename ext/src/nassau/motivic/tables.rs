//! Tables of `Ext` for the sphere and the cofiber of $\tau$, for other programs to read.

use std::{collections::HashMap, io::Write};

use itertools::Itertools;
use maybe_rayon::prelude::*;
use sseq::coordinates::Bidegree;

use super::{Class, Cochain, Multiplier, Resolution, cohomology::Echelon};

/// A class whose products with all others are in the tables.
struct Factor {
    name: String,
    class: Cochain,
    /// `Some(i)` for $h_i$.
    h: Option<u32>,
}

/// One of the two rings, with its factors.
struct Side<'a> {
    multiplier: Multiplier<'a>,
    factors: Vec<Factor>,
}

/// Writes the tables of a resolution. Their format is described in `CMOT-TABLES.md`.
pub struct Tables<'a> {
    resolution: &'a Resolution,
    /// The classes of the sphere, by bidegree. Those without classes are left out.
    classes: HashMap<Bidegree, Vec<Class>>,
    names: HashMap<(Bidegree, usize), String>,
    sphere: Side<'a>,
    cofiber: Side<'a>,
}

/// The place of a class in the order of the tables: its bidegree and index.
type Place = (Bidegree, usize);

/// Which of the two rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ring {
    Sphere,
    CofiberOfTau,
}

impl<'a> Tables<'a> {
    /// Prepare the tables. The factors are all $h_i$ and the indecomposable classes of both rings
    /// of internal degree at most `factor_degree`.
    ///
    /// `names` has the names of classes of the sphere, by bidegree and index.
    pub fn new(
        resolution: &'a Resolution,
        factor_degree: i32,
        names: HashMap<(Bidegree, usize), String>,
    ) -> Self {
        let bidegrees: Vec<Bidegree> = bidegrees(resolution.max_degree()).collect();
        let classes = bidegrees
            .into_maybe_par_iter()
            .map(|b| (b, resolution.classes(b)))
            .filter(|(_, classes)| !classes.is_empty())
            .collect();
        let mut tables = Self {
            resolution,
            classes,
            names,
            sphere: Side {
                multiplier: Multiplier::new(resolution),
                factors: vec![],
            },
            cofiber: Side {
                multiplier: Multiplier::for_cofiber(resolution),
                factors: vec![],
            },
        };
        let factor_degree = factor_degree.min(resolution.max_degree());
        tables.sphere.factors = tables.sphere_factors(factor_degree);
        tables.cofiber.factors = tables.cofiber_factors(factor_degree);
        tables
    }

    fn side(&self, ring: Ring) -> &Side<'a> {
        match ring {
            Ring::Sphere => &self.sphere,
            Ring::CofiberOfTau => &self.cofiber,
        }
    }

    /// The classes of the sphere in a bidegree.
    fn classes(&self, b: Bidegree) -> &[Class] {
        self.classes.get(&b).map_or(&[], Vec::as_slice)
    }

    /// The $h_i$ and the other indecomposable classes of the sphere through a degree.
    fn sphere_factors(&self, max_t: i32) -> Vec<Factor> {
        let mut factors: Vec<Factor> = (0..)
            .take_while(|i| 1 << i <= self.resolution.max_degree())
            .map(|i| Factor {
                name: format!("h{i}"),
                class: self.classes(Bidegree::s_t(1, 1 << i))[0].cocycle.clone(),
                h: Some(i),
            })
            .collect();
        let multiplier = &self.sphere.multiplier;
        let small = bidegrees(max_t).filter(|b| b.s() > 0);
        let products = products(
            multiplier,
            small
                .clone()
                .flat_map(|b| self.classes(b))
                .map(|class| &class.cocycle),
            max_t,
        );
        for b in small.filter(|b| b.s() > 1) {
            let mut new: Vec<&Cochain> = vec![];
            for (index, Class { cocycle, .. }) in self.classes(b).iter().enumerate() {
                // What the weight allows of the decomposables and the coboundaries.
                let mut known = self.resolution.coboundaries(b, cocycle.weight);
                let others = products
                    .get(&b)
                    .into_iter()
                    .flatten()
                    .chain(new.iter().copied());
                for x in others.filter(|x| x.weight >= cocycle.weight) {
                    known.insert(x);
                }
                if known.insert(cocycle) {
                    new.push(cocycle);
                    let name = self.names.get(&(b, index)).cloned();
                    factors.push(Factor {
                        name: name.unwrap_or_else(|| format!("s{}_{}_{index}", b.n(), b.s())),
                        class: cocycle.clone(),
                        h: None,
                    });
                }
            }
        }
        factors
    }

    /// The images of the factors of the sphere, and the classes of the cofiber through a degree
    /// that are indecomposable together with them.
    fn cofiber_factors(&self, max_t: i32) -> Vec<Factor> {
        let r = self.resolution;
        let restrict = |factor: &Factor| Factor {
            name: factor.name.clone(),
            class: r.restrict_to_cofiber(&factor.class),
            h: factor.h,
        };
        let mut factors: Vec<Factor> = self.sphere.factors.iter().map(restrict).collect();
        let small = bidegrees(max_t).filter(|b| b.s() > 0);
        let classes: Vec<Cochain> = small.clone().flat_map(|b| r.cofiber_classes(b)).collect();
        let products = products(&self.cofiber.multiplier, classes.iter(), max_t);
        for b in small {
            let mut known = Echelon::new(r, b.s());
            let images = factors.iter().map(|factor| &factor.class);
            let images = images.filter(|x| x.degree == b);
            for x in products.get(&b).into_iter().flatten().chain(images) {
                known.insert(x);
            }
            for (index, class) in r.cofiber_classes(b).enumerate() {
                if known.insert(&class) {
                    factors.push(Factor {
                        name: format!("c{}_{}_{index}", b.n(), b.s()),
                        class,
                        h: None,
                    });
                }
            }
        }
        factors
    }

    /// A class as a sum of the classes in the table of its ring, or `-` if it is zero.
    fn sum(&self, ring: Ring, x: &Cochain) -> String {
        let sum = match ring {
            Ring::CofiberOfTau => self.resolution.support(x).map(|(g, _)| g.idx()).join("+"),
            Ring::Sphere => self
                .resolution
                .express(x, self.classes(x.degree))
                .into_iter()
                .map(|(index, power)| term(index, power))
                .join("+"),
        };
        if sum.is_empty() { "-".to_owned() } else { sum }
    }

    /// What a class of the sphere is determined modulo: a basis for the elements of its degree and
    /// weight that are multiples of other classes and that the same power of $\tau$ kills.
    ///
    /// Adding any of them to the class gives another generator of a cyclic summand, in a
    /// decomposition with the same weights and torsion.
    fn ambiguity(&self, (b, index): Place) -> String {
        let classes = self.classes(b);
        let Class { cocycle, torsion } = &classes[index];
        let multiple = |(i, other): (usize, &Class)| {
            let power = u32::try_from(other.cocycle.weight - cocycle.weight).ok()?;
            if i == index || other.torsion.is_some_and(|other| other <= power) {
                return None;
            }
            // The power of $\tau$ that kills the multiple must not be larger than that for the class.
            let is_killed = match (torsion, other.torsion) {
                (None, _) => true,
                (Some(_), None) => false,
                (Some(torsion), Some(other)) => other - power <= *torsion,
            };
            is_killed.then(|| term(i, power))
        };
        let multiples = classes.iter().enumerate().filter_map(multiple).join(" ");
        if multiples.is_empty() {
            "-".to_owned()
        } else {
            multiples
        }
    }

    /// The classes of a ring in the order of the tables, by stem, filtration and index.
    fn all(&self, ring: Ring) -> Vec<(Place, Cochain)> {
        let mut bidegrees: Vec<Bidegree> = bidegrees(self.resolution.max_degree()).collect();
        bidegrees.sort_unstable_by_key(|b| (b.n(), b.s()));
        let in_bidegree = |b: Bidegree| -> Vec<Cochain> {
            match ring {
                Ring::Sphere => {
                    let classes = self.classes(b).iter();
                    classes.map(|class| class.cocycle.clone()).collect()
                }
                Ring::CofiberOfTau => self.resolution.cofiber_classes(b).collect(),
            }
        };
        bidegrees
            .into_iter()
            .flat_map(|b| {
                let numbered = in_bidegree(b).into_iter().enumerate();
                numbered.map(move |(index, x)| ((b, index), x))
            })
            .collect()
    }

    /// Write the classes of the sphere, and return the number of rows.
    pub fn write_sphere(&self, out: &mut impl Write) -> std::io::Result<usize> {
        writeln!(out, "stem,filtration,weight,index,tau_torsion,name,modulo")?;
        let all = self.all(Ring::Sphere);
        for (place, x) in &all {
            let torsion = self.classes(place.0)[place.1].torsion;
            let torsion = torsion.map_or("free".to_owned(), |n| n.to_string());
            let name = self.names.get(place).map_or("", String::as_str);
            let modulo = self.ambiguity(*place);
            writeln!(out, "{},{torsion},{name},{modulo}", key(place, x))?;
        }
        Ok(all.len())
    }

    /// Write the classes of the cofiber, and return the number of rows.
    pub fn write_cofiber(&self, out: &mut impl Write) -> std::io::Result<usize> {
        writeln!(out, "stem,filtration,weight,index")?;
        let all = self.all(Ring::CofiberOfTau);
        for (place, x) in &all {
            writeln!(out, "{}", key(place, x))?;
        }
        Ok(all.len())
    }

    /// Write the map out of a ring: from the sphere to the cofiber, or the boundary map from the
    /// cofiber to the sphere. This returns the number of rows.
    pub fn write_map(&self, from: Ring, out: &mut impl Write) -> std::io::Result<usize> {
        writeln!(out, "stem,filtration,weight,index,image")?;
        let row = |(place, x): (Place, Cochain)| {
            let image = match from {
                Ring::Sphere => {
                    self.sum(Ring::CofiberOfTau, &self.resolution.restrict_to_cofiber(&x))
                }
                Ring::CofiberOfTau => self.sum(Ring::Sphere, &self.resolution.cofiber_boundary(&x)),
            };
            format!("{},{image}\n", key(&place, &x))
        };
        write_rows(out, self.all(from), row)
    }

    /// Write the factors of both rings, and return the number of rows.
    pub fn write_factors(&self, out: &mut impl Write) -> std::io::Result<usize> {
        writeln!(out, "ring,factor,stem,filtration,weight,class")?;
        let mut num_rows = 0;
        for (ring, letter) in [(Ring::Sphere, 'S'), (Ring::CofiberOfTau, 'C')] {
            for Factor { name, class, .. } in &self.side(ring).factors {
                let (b, weight) = (class.degree, class.weight);
                let sum = self.sum(ring, class);
                writeln!(out, "{letter},{name},{},{},{weight},{sum}", b.n(), b.s())?;
                num_rows += 1;
            }
        }
        Ok(num_rows)
    }

    /// Write the products of the factors with all classes of a ring, and return the number of rows.
    ///
    /// A `?` is a product beyond the resolution.
    pub fn write_products(&self, ring: Ring, out: &mut impl Write) -> std::io::Result<usize> {
        let Side {
            multiplier,
            factors,
        } = self.side(ring);
        let names = factors.iter().map(|factor| &factor.name).join(",");
        writeln!(out, "stem,filtration,weight,index,{names}")?;
        let max_t = self.resolution.max_degree();
        let row = |(place, x): (Place, Cochain)| {
            let is_known = |factor: &&Factor| place.0.t() + factor.class.degree.t() <= max_t;
            let others = factors
                .iter()
                .filter(is_known)
                .filter(|factor| factor.h.is_none());
            let bound = others.fold(Bidegree::zero(), |bound, factor| {
                let b = factor.class.degree;
                Bidegree::s_t(bound.s().max(b.s()), bound.t().max(b.t()))
            });
            let map = multiplier.chain_map(&x, bound);
            let product = |factor: &Factor| {
                if !is_known(&factor) {
                    return "?".to_owned();
                }
                let product = match factor.h {
                    Some(i) => multiplier.times_h(&x, i),
                    None => multiplier.product(&factor.class, &map),
                };
                self.sum(ring, &product)
            };
            format!(
                "{},{}\n",
                key(&place, &x),
                factors.iter().map(product).join(",")
            )
        };
        write_rows(out, self.all(ring), row)
    }
}

/// The bidegrees through internal degree `max_t` that can have generators, by internal degree.
fn bidegrees(max_t: i32) -> impl Iterator<Item = Bidegree> + Clone {
    (0..=max_t).flat_map(|t| (0..=t).map(move |s| Bidegree::s_t(s, t)))
}

/// A multiple of a class of the sphere by a power of $\tau$.
fn term(index: usize, power: u32) -> String {
    match power {
        0 => index.to_string(),
        _ => format!("tau^{power}*{index}"),
    }
}

/// The first columns of the row of a class.
fn key(&(b, index): &Place, x: &Cochain) -> String {
    format!("{},{},{},{index}", b.n(), b.s(), x.weight)
}

/// Compute rows in parallel and write them in order. This returns their number.
fn write_rows(
    out: &mut impl Write,
    classes: Vec<(Place, Cochain)>,
    row: impl Fn((Place, Cochain)) -> String + Send + Sync,
) -> std::io::Result<usize> {
    let num_rows = classes.len();
    let rows: Vec<String> = classes.into_maybe_par_iter().map(row).collect();
    rows.iter()
        .try_for_each(|row| out.write_all(row.as_bytes()))?;
    Ok(num_rows)
}

/// The products of any two of the classes through degree `max_t`, by bidegree.
fn products<'a>(
    multiplier: &Multiplier,
    classes: impl Iterator<Item = &'a Cochain>,
    max_t: i32,
) -> HashMap<Bidegree, Vec<Cochain>> {
    let classes: Vec<&Cochain> = classes.collect();
    let products: Vec<Vec<Cochain>> = classes
        .clone()
        .into_maybe_par_iter()
        .map(|y| {
            let left = max_t - y.degree.t();
            let map = multiplier.chain_map(y, Bidegree::s_t(left, left));
            let fits = |x: &&&Cochain| x.degree.t() <= left;
            let factors = classes.iter().filter(fits);
            factors.map(|x| multiplier.product(x, &map)).collect()
        })
        .collect();
    products
        .into_iter()
        .flatten()
        .into_group_map_by(|x| x.degree)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines that a function writes.
    fn lines(write: impl Fn(&mut Vec<u8>) -> std::io::Result<usize>) -> Vec<String> {
        let mut out = vec![];
        let num_rows = write(&mut out).unwrap();
        let lines: Vec<String> = String::from_utf8(out).unwrap().lines().map_into().collect();
        assert_eq!(lines.len(), num_rows + 1);
        lines
    }

    /// The tables through degree 13, in the format `CMOT-TABLES.md` describes.
    #[test]
    fn small_tables() {
        let resolution = Resolution::compute(13, tempfile::tempfile().unwrap(), 3).unwrap();
        let names = HashMap::from([((Bidegree::n_s(8, 3), 0), "c0".to_owned())]);
        let tables = Tables::new(&resolution, 13, names);

        // $h_0$ to $h_3$ and $c_0$, and in the cofiber a class over $h_1^4$.
        let factors = lines(|out| tables.write_factors(out));
        assert_eq!(
            factors,
            [
                "ring,factor,stem,filtration,weight,class",
                "S,h0,0,1,0,0",
                "S,h1,1,1,1,0",
                "S,h2,3,1,2,0",
                "S,h3,7,1,4,0",
                "S,c0,8,3,5,0",
                "C,h0,0,1,0,0",
                "C,h1,1,1,1,0",
                "C,h2,3,1,2,0",
                "C,h3,7,1,4,0",
                "C,c0,8,3,5,0",
                "C,c5_3_0,5,3,3,0",
            ]
        );

        let sphere = lines(|out| tables.write_sphere(out));
        assert_eq!(
            sphere[0],
            "stem,filtration,weight,index,tau_torsion,name,modulo"
        );
        assert!(sphere.contains(&"4,4,4,0,1,,-".to_owned()));
        assert!(sphere.contains(&"8,3,5,0,free,c0,-".to_owned()));
        let cofiber = lines(|out| tables.write_cofiber(out));
        assert!(cofiber.contains(&"5,3,3,0".to_owned()));
        let i = lines(|out| tables.write_map(Ring::Sphere, out));
        assert!(i.contains(&"4,4,4,0,0".to_owned()));
        let p = lines(|out| tables.write_map(Ring::CofiberOfTau, out));
        assert!(p.contains(&"5,3,3,0,0".to_owned()));
        assert!(p.contains(&"4,4,4,0,-".to_owned()));

        // $h_0 \cdot h_0 h_2 = \tau h_1^3$, and this is zero in the cofiber.
        let products = lines(|out| tables.write_products(Ring::Sphere, out));
        assert_eq!(products[0], "stem,filtration,weight,index,h0,h1,h2,h3,c0");
        assert!(products.contains(&"3,2,2,0,tau^1*0,-,-,-,?".to_owned()));
        let products = lines(|out| tables.write_products(Ring::CofiberOfTau, out));
        assert!(products.contains(&"3,2,2,0,-,-,-,-,?,-".to_owned()));
    }
}
