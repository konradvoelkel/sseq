//! Products and Massey products in `Ext` over the C-motivic Steenrod algebra, for the sphere and the
//! cofiber of $\tau$.
//!
//! # Usage
//! ```text
//! cargo run --release --no-default-features --features concurrent --example cmot_products -- T FILE < QUESTIONS
//! ```
//!
//! `FILE` is a save file of the example `cmot`, and `T` the internal degree to resolve through, at
//! least that of the file. A line is a definition or a question.
//!
//! - `C x s t w i,j,...` gives the name `x` to the sum of the generators `i`, `j`, ... of
//!   `(s, t)`, each times the power of $\tau$ that makes its weight `w`. It must be a cocycle.
//!   `tau` is a name from the start.
//! - `G x s t i,j,...` gives the name `x` to the class of the cofiber of $\tau$ that is the sum of
//!   these generators, which must have the same weight.
//! - `E s t` asks for the classes of the sphere in `(s, t)`.
//! - `P x y` asks for the product of two named classes.
//! - `M x y z` asks for the Massey product of three named classes.
//! - `I x` asks for the image of a class of the sphere in the cofiber.
//! - `D x` asks for the image of a class of the cofiber under the boundary map to the sphere.
//!
//! Products are those of the cofiber if one of the classes is of the cofiber. The others are then
//! replaced by their images.
//!
//! Generators are numbered as in the output of `cmot`.
//!
//! # Output
//! Every question is repeated with ` = ` and the answer. A cocycle is given by its
//! generators as `i,j,...`, or `-` if it is zero in `Ext`.
//!
//! - For `E` these are the summands of `Ext`, each as `w generators torsion`, separated by ` + `,
//!   where `torsion` is the power of $\tau$ that kills it, or `free`.
//! - For `P`, `I` and `D` it is `s t w generators`.
//! - For `M` it is the same for one element, followed by ` + generators` for each element of a
//!   basis of the indeterminacy, or `undefined` if one of the two products is not zero.

#[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
fn main() -> anyhow::Result<()> {
    use std::{collections::HashMap, fs::OpenOptions, io::Read};

    use anyhow::Context;
    use ext::nassau::motivic::{ChainMap, Cochain, Multiplier, Resolution};
    use itertools::Itertools;
    use maybe_rayon::prelude::*;
    use sseq::coordinates::Bidegree;

    const USAGE: &str = "usage: cmot_products T FILE < QUESTIONS";

    /// A class with a name.
    struct Named {
        cocycle: Cochain,
        /// Whether it is a class of the cofiber of $\tau$.
        of_cofiber: bool,
    }

    /// The two rings: the one for the sphere and the one for the cofiber of $\tau$.
    struct Rings<'a> {
        resolution: &'a Resolution,
        sphere: Multiplier<'a>,
        cofiber: Multiplier<'a>,
        classes: HashMap<&'a str, Named>,
    }

    impl Rings<'_> {
        fn multiplier(&self, of_cofiber: bool) -> &Multiplier<'_> {
            if of_cofiber {
                &self.cofiber
            } else {
                &self.sphere
            }
        }

        /// Whether a product of these classes is one of the cofiber.
        fn is_of_cofiber(&self, names: &[&str]) -> bool {
            names.iter().any(|name| self.classes[name].of_cofiber)
        }

        /// The class of this name, or its image in the cofiber.
        fn class(&self, name: &str, of_cofiber: bool) -> Cochain {
            let class = &self.classes[name];
            if of_cofiber && !class.of_cofiber {
                self.resolution.restrict_to_cofiber(&class.cocycle)
            } else {
                class.cocycle.clone()
            }
        }

        /// The generators of a cocycle by their indices, or `-` if it is zero in `Ext`.
        fn generators(&self, x: &Cochain, of_cofiber: bool) -> String {
            if self.multiplier(of_cofiber).cobound(x).is_some() {
                return "-".to_owned();
            }
            self.resolution.support(x).map(|(g, _)| g.idx()).join(",")
        }

        /// A cocycle with its degree and weight.
        fn cocycle(&self, x: &Cochain, of_cofiber: bool) -> String {
            let (s, t) = (x.degree().s(), x.degree().t());
            format!("{s} {t} {} {}", x.weight(), self.generators(x, of_cofiber))
        }
    }

    fn max(a: Bidegree, b: Bidegree) -> Bidegree {
        Bidegree::s_t(a.s().max(b.s()), a.t().max(b.t()))
    }

    ext::utils::init_logging()?;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let [max_degree, path] = args.as_slice() else {
        anyhow::bail!(USAGE);
    };
    let max_degree: i32 = max_degree.parse().context(USAGE)?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .with_context(|| format!("opening {path}"))?;
    let resolution = Resolution::compute(max_degree, file, 1)?;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let tau = Named {
        cocycle: resolution.tau(),
        of_cofiber: false,
    };
    let mut rings = Rings {
        resolution: &resolution,
        sphere: Multiplier::new(&resolution),
        cofiber: Multiplier::for_cofiber(&resolution),
        classes: HashMap::from([("tau", tau)]),
    };
    let mut questions: Vec<Vec<&str>> = vec![];
    for line in input.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let define = |s: &str, t: &str, weight: Option<&str>, indices: &str| {
            let indices: Vec<usize> = indices.split(',').map(str::parse).try_collect()?;
            let degree = Bidegree::s_t(s.parse()?, t.parse()?);
            let weight = match weight {
                Some(weight) => weight.parse()?,
                None => {
                    let mut generators = resolution.cofiber_classes(degree);
                    let first = generators.nth(indices[0]);
                    first.context("there is no such generator")?.weight()
                }
            };
            resolution.cochain(degree, weight, &indices)
        };
        match words.as_slice() {
            [] => {}
            ["C", name, s, t, weight, indices] => {
                let cocycle = define(s, t, Some(weight), indices);
                let cocycle = cocycle.with_context(|| format!("in `{line}`"))?;
                let is_cocycle = rings.sphere.is_cocycle(&cocycle);
                anyhow::ensure!(is_cocycle, "not a cocycle: `{line}`");
                let of_cofiber = false;
                rings.classes.insert(
                    name,
                    Named {
                        cocycle,
                        of_cofiber,
                    },
                );
            }
            ["G", name, s, t, indices] => {
                let cocycle = define(s, t, None, indices);
                let cocycle = cocycle.with_context(|| format!("in `{line}`"))?;
                let is_cocycle = rings.cofiber.is_cocycle(&cocycle);
                anyhow::ensure!(is_cocycle, "generators of different weights: `{line}`");
                let of_cofiber = true;
                rings.classes.insert(
                    name,
                    Named {
                        cocycle,
                        of_cofiber,
                    },
                );
            }
            ["E", s, t] => {
                let is_degree = s.parse::<i32>().is_ok() && t.parse::<i32>().is_ok();
                anyhow::ensure!(is_degree, "not a bidegree: `{line}`");
                questions.push(words);
            }
            [kind @ ("P" | "M" | "I" | "D"), names @ ..]
                if names.len()
                    == match *kind {
                        "P" => 2,
                        "M" => 3,
                        _ => 1,
                    } =>
            {
                let mut degree = Bidegree::zero();
                for name in names {
                    let class = rings.classes.get(name);
                    let class = class.with_context(|| format!("no class {name} in `{line}`"))?;
                    degree = degree + class.cocycle.degree();
                }
                anyhow::ensure!(
                    degree.t() <= max_degree,
                    "beyond degree {max_degree}: `{line}`"
                );
                match *kind {
                    "I" if rings.is_of_cofiber(names) => {
                        anyhow::bail!("not a class of the sphere: `{line}`")
                    }
                    "D" if !rings.is_of_cofiber(names) => {
                        anyhow::bail!("not a class of the cofiber: `{line}`")
                    }
                    _ => questions.push(words),
                }
            }
            _ => anyhow::bail!("not a question: `{line}`"),
        }
    }
    let rings = rings;

    // How far the chain map of each last and each middle entry is needed, in each ring.
    let mut last: HashMap<(&str, bool), Bidegree> = HashMap::new();
    let mut middle: HashMap<(&str, bool), Bidegree> = HashMap::new();
    let require = |bounds: &mut HashMap<_, _>, entry, degree| {
        let bound = bounds.entry(entry).or_insert(degree);
        *bound = max(*bound, degree);
    };
    let degree = |name: &str| rings.classes[name].cocycle.degree();
    // The last entry of a question about a product.
    let last_entry = |words: &[&'_ str]| -> Option<usize> {
        matches!(words[0], "P" | "M").then(|| words.len() - 1)
    };
    for words in &questions {
        let of_cofiber = last_entry(words).is_some() && rings.is_of_cofiber(&words[1..]);
        match words.as_slice() {
            ["P", x, y] => require(&mut last, (*y, of_cofiber), degree(x)),
            ["M", x, y, z] => {
                require(&mut last, (*z, of_cofiber), degree(x) + degree(y));
                require(&mut middle, (*y, of_cofiber), degree(x));
            }
            _ => {}
        }
    }
    let chain_map = |(name, of_cofiber): (&str, bool), bound| {
        let class = rings.class(name, of_cofiber);
        rings.multiplier(of_cofiber).chain_map(&class, bound)
    };
    let middle: HashMap<(&str, bool), ChainMap> = middle
        .into_maybe_par_iter()
        .map(|(entry, bound)| (entry, chain_map(entry, bound)))
        .collect();

    let answer = |words: &[&str], last: Option<(&ChainMap, bool)>| -> anyhow::Result<String> {
        Ok(match (words, last) {
            (["E", s, t], _) => {
                let classes = resolution.classes(Bidegree::s_t(s.parse()?, t.parse()?));
                let summands = classes.iter().map(|class| {
                    let torsion = class.torsion.map_or("free".to_owned(), |n| n.to_string());
                    let x = &class.cocycle;
                    format!("{} {} {torsion}", x.weight(), rings.generators(x, false))
                });
                summands.collect_vec().join(" + ")
            }
            (["I", x], _) => rings.cocycle(&rings.class(x, true), true),
            (["D", x], _) => {
                rings.cocycle(&resolution.cofiber_boundary(&rings.class(x, true)), false)
            }
            (["P", x, _], Some((y, of_cofiber))) => {
                let multiplier = rings.multiplier(of_cofiber);
                let product = multiplier.product(&rings.class(x, of_cofiber), y);
                rings.cocycle(&product, of_cofiber)
            }
            (["M", x, y, _], Some((z, of_cofiber))) => {
                let multiplier = rings.multiplier(of_cofiber);
                let x = rings.class(x, of_cofiber);
                match multiplier.massey_product(&x, &middle[&(*y, of_cofiber)], z) {
                    None => "undefined".to_owned(),
                    Some(bracket) => {
                        let mut out = rings.cocycle(&bracket.representative, of_cofiber);
                        for x in &bracket.indeterminacy {
                            out += " + ";
                            out += &rings.generators(x, of_cofiber);
                        }
                        out
                    }
                }
            }
            _ => unreachable!("the questions were checked"),
        })
    };

    // Each map of a last entry can be large, so it is dropped after its questions.
    let mut by_last: HashMap<Option<(&str, bool)>, Vec<usize>> = HashMap::new();
    for (i, words) in questions.iter().enumerate() {
        let entry = last_entry(words).map(|k| (words[k], rings.is_of_cofiber(&words[1..])));
        by_last.entry(entry).or_default().push(i);
    }
    let by_last: Vec<_> = by_last.into_iter().collect();
    let answers: Vec<Vec<(usize, String)>> = by_last
        .into_maybe_par_iter()
        .map(|(entry, list)| {
            let map = entry.map(|entry| (chain_map(entry, last[&entry]), entry.1));
            let map = map.as_ref().map(|(map, of_cofiber)| (map, *of_cofiber));
            let answers = list.into_iter().map(|i| {
                let answer = answer(&questions[i], map)
                    .with_context(|| format!("in `{}`", questions[i].join(" ")))?;
                Ok((i, answer))
            });
            answers.collect::<anyhow::Result<_>>()
        })
        .collect::<anyhow::Result<_>>()?;
    let mut answers = answers.concat();
    answers.sort_unstable_by_key(|(i, _)| *i);
    for (i, answer) in answers {
        println!("{} = {answer}", questions[i].join(" "));
    }
    Ok(())
}

/// The save file is mapped into a large part of the address space and read in place.
#[cfg(not(all(unix, target_endian = "little", target_pointer_width = "64")))]
fn main() {
    eprintln!("This example needs a 64-bit little-endian Unix system");
}
