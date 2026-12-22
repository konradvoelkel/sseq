//! Products and Massey products in `Ext` over the C-motivic Steenrod algebra.
//!
//! # Usage
//! ```text
//! cargo run --release --no-default-features --features concurrent --example cmot_products -- T FILE < QUESTIONS
//! ```
//!
//! `FILE` is a save file of the example `cmot`, and `T` the internal degree to resolve through, at
//! least that of the file. There are four kinds of questions, one per line.
//!
//! - `C x s t w i,j,...` gives the name `x` to the sum of the generators `i`, `j`, ... of
//!   `(s, t)`, each times the power of $\tau$ that makes its weight `w`. It must be a cocycle.
//!   `tau` is a name from the start.
//! - `E s t` asks for the classes in `(s, t)`.
//! - `P x y` asks for the product of two named classes.
//! - `M x y z` asks for the Massey product of three named classes.
//!
//! Generators are numbered as in the output of `cmot`.
//!
//! # Output
//! Every question except `C` is repeated with ` = ` and the answer. A cocycle is given by its
//! generators as `i,j,...`, or `-` if it is zero in `Ext`.
//!
//! - For `E` these are the summands of `Ext`, each as `w generators torsion`, separated by ` + `,
//!   where `torsion` is the power of $\tau$ that kills it, or `free`.
//! - For `P` it is `s t w generators`.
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

    /// The generators of a cocycle by their indices, or `-` if it is zero in `Ext`.
    fn generators(resolution: &Resolution, x: &Cochain) -> String {
        if resolution.cobound(x).is_some() {
            return "-".to_owned();
        }
        resolution.support(x).map(|(g, _)| g.idx()).join(",")
    }

    /// A cocycle with its degree and weight.
    fn cocycle(resolution: &Resolution, x: &Cochain) -> String {
        let (s, t) = (x.degree().s(), x.degree().t());
        format!("{s} {t} {} {}", x.weight(), generators(resolution, x))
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
    let mut classes = HashMap::from([("tau", resolution.tau())]);
    let mut questions: Vec<Vec<&str>> = vec![];
    for line in input.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            [] => {}
            ["C", name, s, t, weight, indices] => {
                let parse = || -> anyhow::Result<Cochain> {
                    let indices: Vec<usize> = indices.split(',').map(str::parse).try_collect()?;
                    let degree = Bidegree::s_t(s.parse()?, t.parse()?);
                    resolution.cochain(degree, weight.parse()?, &indices)
                };
                let x = parse().with_context(|| format!("in `{line}`"))?;
                let is_cocycle = resolution.coboundary(&x).is_zero();
                anyhow::ensure!(is_cocycle, "not a cocycle: `{line}`");
                classes.insert(name, x);
            }
            ["E", _, _] => questions.push(words),
            ["P", names @ ..] | ["M", names @ ..]
                if names.len() == if words[0] == "P" { 2 } else { 3 } =>
            {
                let mut degree = Bidegree::zero();
                for name in names {
                    let class = classes.get(name);
                    let class = class.with_context(|| format!("no class {name} in `{line}`"))?;
                    degree = degree + class.degree();
                }
                anyhow::ensure!(
                    degree.t() <= max_degree,
                    "beyond degree {max_degree}: `{line}`"
                );
                questions.push(words);
            }
            _ => anyhow::bail!("not a question: `{line}`"),
        }
    }

    // How far the chain map of each last and each middle entry is needed.
    let mut last: HashMap<&str, Bidegree> = HashMap::new();
    let mut middle: HashMap<&str, Bidegree> = HashMap::new();
    let require = |bounds: &mut HashMap<_, _>, name, degree| {
        let bound = bounds.entry(name).or_insert(degree);
        *bound = max(*bound, degree);
    };
    for words in &questions {
        match words.as_slice() {
            ["P", x, y] => require(&mut last, *y, classes[x].degree()),
            ["M", x, y, z] => {
                require(&mut last, *z, classes[x].degree() + classes[y].degree());
                require(&mut middle, *y, classes[x].degree());
            }
            _ => {}
        }
    }
    let multiplier = Multiplier::new(&resolution);
    let chain_map = |(name, bound)| (name, multiplier.chain_map(&classes[name], bound));
    let middle: HashMap<&str, ChainMap> = middle.into_maybe_par_iter().map(chain_map).collect();

    let answer = |words: &[&str], last: Option<&ChainMap>| -> anyhow::Result<String> {
        Ok(match (words, last) {
            (["E", s, t], _) => {
                let classes = resolution.classes(Bidegree::s_t(s.parse()?, t.parse()?));
                let summands = classes.iter().map(|class| {
                    let torsion = class.torsion.map_or("free".to_owned(), |n| n.to_string());
                    let x = &class.cocycle;
                    format!("{} {} {torsion}", x.weight(), generators(&resolution, x))
                });
                summands.collect_vec().join(" + ")
            }
            (["P", x, _], Some(y)) => cocycle(&resolution, &multiplier.product(&classes[x], y)),
            (["M", x, y, _], Some(z)) => {
                match multiplier.massey_product(&classes[x], &middle[y], z) {
                    None => "undefined".to_owned(),
                    Some(bracket) => {
                        let mut out = cocycle(&resolution, &bracket.representative);
                        for x in &bracket.indeterminacy {
                            out += " + ";
                            out += &generators(&resolution, x);
                        }
                        out
                    }
                }
            }
            _ => unreachable!("the questions were checked"),
        })
    };

    // Each map of a last entry can be large, so it is dropped after its questions.
    let mut by_last: HashMap<Option<&str>, Vec<usize>> = HashMap::new();
    for (i, words) in questions.iter().enumerate() {
        let last = (words[0] != "E").then(|| words[words.len() - 1]);
        by_last.entry(last).or_default().push(i);
    }
    let by_last: Vec<_> = by_last.into_iter().collect();
    let answers: Vec<Vec<(usize, String)>> = by_last
        .into_maybe_par_iter()
        .map(|(name, list)| {
            let map = name.map(|name| multiplier.chain_map(&classes[name], last[name]));
            let answers = list.into_iter().map(|i| {
                let answer = answer(&questions[i], map.as_ref())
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
