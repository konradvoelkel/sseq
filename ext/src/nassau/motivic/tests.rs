use std::{
    collections::HashMap,
    io::{Read, Seek},
};

use algebra::Algebra;

use super::*;
use crate::{
    chain_complex::{ChainComplex, FreeChainComplex},
    utils::construct_standard,
};

/// Resolve through `max_degree`, continuing `file`.
fn resolve(max_degree: i32, file: &File) -> Resolution {
    Resolution::compute(max_degree, file.try_clone().unwrap(), 3).unwrap()
}

/// The generators and their indecomposable terms.
fn summary(resolution: &Resolution) -> Vec<(BidegreeGenerator, i32, Vec<IndecomposableTerm>)> {
    (0..=resolution.max_degree())
        .flat_map(|s| resolution.generators(s))
        .map(|(g, weight)| (g, weight, resolution.indecomposable_terms(g).collect()))
        .collect()
}

/// The number of generators in each bidegree, which is `Ext` over $A_C/\tau$.
fn num_gens(resolution: &Resolution) -> HashMap<Bidegree, usize> {
    let mut num_gens = HashMap::new();
    for (g, ..) in summary(resolution) {
        *num_gens.entry(g.degree()).or_default() += 1;
    }
    num_gens
}

/// The rank of the differential of $\mathrm{Hom}_{A_C}(C_\bullet, \mathbb{F}_2[\tau])$ at
/// $\tau = 1$ into each bidegree.
fn ranks(resolution: &Resolution) -> HashMap<Bidegree, usize> {
    let num_gens = num_gens(resolution);
    let mut matrices: HashMap<Bidegree, BitMatrix> = HashMap::new();
    for (g, _, terms) in summary(resolution) {
        let below = g.degree() - Bidegree::s_t(1, 0);
        let columns = num_gens.get(&below).copied().unwrap_or(0);
        let ones: Vec<usize> = terms
            .iter()
            .filter(|term| term.square.is_none())
            .map(|term| term.target.idx())
            .collect();
        matrices
            .entry(g.degree())
            .or_insert_with(|| BitMatrix::new(0, columns))
            .push_row(&ones);
    }
    matrices.iter().map(|(&b, m)| (b, m.rank())).collect()
}

/// Modulo $\tau$ this is the resolution of the standard algorithm over $A_C/\tau$, and at $\tau = 1$
/// it computes classical `Ext`.
#[test]
fn agrees_with_standard_resolutions() {
    let max = 40;
    let resolution = resolve(max, &tempfile::tempfile().unwrap());
    let num_gens = num_gens(&resolution);
    let ranks = ranks(&resolution);
    let mod_tau = construct_standard::<false, _, _>("Ctau", None).unwrap();
    let classical = construct_standard::<false, _, _>("S_2", None).unwrap();
    mod_tau.compute_through_bidegree(Bidegree::s_t(max, max));
    classical.compute_through_bidegree(Bidegree::s_t(max, max));

    for t in 0..=max {
        for s in 0..=t {
            let b = Bidegree::s_t(s, t);
            let above = Bidegree::s_t(s + 1, t);
            let dimension = num_gens.get(&b).copied().unwrap_or(0);
            let rank = |b| ranks.get(&b).copied().unwrap_or(0);
            assert_eq!(dimension, mod_tau.number_of_gens_in_bidegree(b), "at {b}");
            assert_eq!(
                dimension - rank(b) - rank(above),
                classical.number_of_gens_in_bidegree(b),
                "at {b} with tau = 1"
            );
        }
    }
}

/// $h_1^4$, the generator in stem 4 and filtration 4, has weight 4 and is killed by $\tau$: its
/// differential contains $\tau$ times a generator, whose coboundary it so is.
#[test]
fn tau_h_1_to_the_4() {
    let resolution = resolve(10, &tempfile::tempfile().unwrap());
    let in_stem_4: Vec<_> = resolution
        .generators(4)
        .filter(|(g, _)| g.n() == 4)
        .collect();
    let [(g, weight)] = in_stem_4[..] else {
        panic!("expected one generator");
    };
    assert_eq!(weight, 4);
    let tau_exponents: Vec<i32> = resolution
        .indecomposable_terms(g)
        .filter(|term| term.square.is_none())
        .map(|term| term.tau_exponent)
        .collect();
    assert_eq!(tau_exponents, vec![1]);
}

/// The dimensions of `Ext` do not depend on whether the computation was interrupted, nor the
/// resolution on how many degrees are computed at once.
#[test]
fn resumes() {
    let whole = resolve(30, &tempfile::tempfile().unwrap());

    let mut file = tempfile::tempfile().unwrap();
    resolve(12, &file);
    // As if the process had been killed while writing a record.
    let len = file.metadata().unwrap().len();
    std::io::Write::write_all(&mut file, &[1, 0, 0, 0, 13]).unwrap();
    assert!(file.metadata().unwrap().len() > len);
    let resumed = Resolution::compute(30, file.try_clone().unwrap(), 1).unwrap();
    assert_eq!(resumed.loaded_degree(), 12);
    assert_eq!(summary(&resumed), summary(&whole));
    drop(resumed);

    // Everything is loaded.
    let loaded = Resolution::compute(30, file, 1).unwrap();
    assert_eq!(loaded.loaded_degree(), 30);
    assert_eq!(summary(&loaded), summary(&whole));
}

/// One degree at a time, two resolutions write the same file.
#[test]
fn files_are_reproducible() {
    let contents = || {
        let mut file = tempfile::tempfile().unwrap();
        Resolution::compute(20, file.try_clone().unwrap(), 1).unwrap();
        let mut contents = vec![];
        file.rewind().unwrap();
        file.read_to_end(&mut contents).unwrap();
        contents
    };
    assert_eq!(contents(), contents());
}

/// The smallest degrees, and every degree out of range.
#[test]
fn extreme_degrees() {
    for (max_degree, num_gens) in [(0, 1), (1, 2), (2, 4)] {
        let file = tempfile::tempfile().unwrap();
        for _ in 0..2 {
            let resolution = resolve(max_degree, &file);
            assert_eq!(summary(&resolution).len(), num_gens, "through {max_degree}");
            assert_eq!(resolution.generators(-1).count(), 0);
            assert_eq!(resolution.generators(max_degree + 1).count(), 0);
        }
    }
    for max_degree in [i32::MIN, -1, MAX_DEGREE + 1, i32::MAX] {
        let file = tempfile::tempfile().unwrap();
        assert!(Resolution::compute(max_degree, file, 1).is_err());
    }
}

/// A file that goes further than asked is not cut off.
#[test]
fn longer_files_are_kept() {
    let file = tempfile::tempfile().unwrap();
    resolve(12, &file);
    assert!(Resolution::compute(10, file.try_clone().unwrap(), 1).is_err());
    assert_eq!(resolve(12, &file).loaded_degree(), 12);
}

#[test]
fn max_degree_is_the_last_with_16_bits() {
    let algebra = MilnorAlgebra::new(fp::prime::TWO, false);
    algebra.compute_basis(MAX_DEGREE + 1);
    assert!(algebra.dimension(MAX_DEGREE) <= 1 << u16::BITS);
    assert!(algebra.dimension(MAX_DEGREE + 1) > 1 << u16::BITS);
}
