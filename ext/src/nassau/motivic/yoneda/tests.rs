use sseq::coordinates::BidegreeGenerator;

use super::*;
use crate::{chain_complex::ChainComplex, ext_algebra::ExtAlgebra, utils::construct_standard};

/// The classes and products of a resolution of its own.
struct Ring {
    resolution: Resolution,
}

impl Ring {
    fn new(max_degree: i32) -> Self {
        let file = tempfile::tempfile().unwrap();
        Self {
            resolution: Resolution::compute(max_degree, file, 3).unwrap(),
        }
    }

    /// The only class of a stem and filtration.
    fn class(&self, n: i32, s: i32) -> Cochain {
        let mut classes = self.resolution.classes(Bidegree::n_s(n, s));
        assert_eq!(classes.len(), 1, "in stem {n} and filtration {s}");
        classes.remove(0).cocycle
    }

    fn product(&self, x: &Cochain, y: &Cochain) -> Cochain {
        let multiplier = Multiplier::new(&self.resolution);
        multiplier.product(x, &multiplier.chain_map(y, x.degree()))
    }

    fn power(&self, x: &Cochain, n: usize) -> Cochain {
        (1..n).fold(x.clone(), |power, _| self.product(x, &power))
    }

    fn massey(&self, a: &Cochain, b: &Cochain, c: &Cochain) -> Option<MasseyProduct> {
        let multiplier = Multiplier::new(&self.resolution);
        let b = multiplier.chain_map(b, a.degree());
        let c = multiplier.chain_map(c, a.degree() + b.class().degree());
        multiplier.massey_product(a, &b, &c)
    }

    fn is_zero(&self, x: &Cochain) -> bool {
        self.resolution.cobound(x).is_some()
    }

    /// Whether two cocycles agree in `Ext`.
    fn agree(&self, x: &Cochain, y: &Cochain) -> bool {
        let mut sum = x.clone();
        sum.add(y);
        self.is_zero(&sum)
    }

    /// Assert that a Massey product is defined, contains `x` and has no indeterminacy.
    #[track_caller]
    fn assert_is(&self, bracket: Option<MasseyProduct>, x: &Cochain) {
        let bracket = bracket.expect("the bracket is defined");
        assert!(self.agree(&bracket.representative, x));
        assert!(bracket.indeterminacy.is_empty());
    }
}

/// $\tau h_1^4 = 0$, but no smaller multiple.
#[test]
fn h_1_towers() {
    let ring = Ring::new(20);
    let h1 = ring.class(1, 1);
    for n in 1..=8 {
        let classes = ring.resolution.classes(Bidegree::n_s(n, n));
        let torsion: Vec<_> = classes.iter().map(|class| class.torsion).collect();
        assert_eq!(torsion, [(n >= 4).then_some(1)]);
        assert!(ring.agree(&classes[0].cocycle, &ring.power(&h1, n as usize)));
    }
}

/// $h_0 h_1 = 0$, $h_0^2 h_2 = \tau h_1^3$ and $h_1^2 h_3 = h_2^3$.
#[test]
fn relations() {
    let ring = Ring::new(24);
    let [h0, h1, h2, h3] = [0, 1, 3, 7].map(|n| ring.class(n, 1));
    let p = |x: &Cochain, y: &Cochain| ring.product(x, y);

    assert!(ring.is_zero(&p(&h0, &h1)));
    let (x, y) = (p(&p(&h0, &h0), &h2), ring.power(&h1, 3));
    assert_eq!(x.weight() + 1, y.weight());
    assert!(ring.agree(&x, &y.times_tau(1)));
    assert!(!ring.is_zero(&x));
    assert!(ring.agree(&p(&p(&h1, &h1), &h3), &ring.power(&h2, 3)));
}

/// $d_0 \cdot h_0^2 h_4 = 0$, but one of the cocycles for it is not zero.
#[test]
fn coboundaries_are_zero() {
    let ring = Ring::new(36);
    let (d0, x) = (ring.class(14, 4), ring.class(15, 3));
    let products = [ring.product(&d0, &x), ring.product(&x, &d0)];
    assert!(products.iter().any(|product| !product.is_zero()));
    for product in products {
        let u = ring
            .resolution
            .cobound(&product)
            .expect("the product is zero");
        assert_eq!(ring.resolution.coboundary(&u), product);
    }
}

/// Representatives for generators of `Ext` for the sphere in positive degrees up to `max_t`.
fn sphere_classes(resolution: &Resolution, max_t: i32) -> Vec<Cochain> {
    bidegrees(max_t)
        .flat_map(|b| resolution.classes(b))
        .map(|class| class.cocycle)
        .collect()
}

/// A basis of `Ext` for the cofiber of $\tau$ in positive degrees up to `max_t`.
fn cofiber_classes(resolution: &Resolution, max_t: i32) -> Vec<Cochain> {
    bidegrees(max_t)
        .flat_map(|b| resolution.cofiber_classes(b))
        .collect()
}

/// The bidegrees of positive degree up to `max_t` in which there can be generators.
fn bidegrees(max_t: i32) -> impl Iterator<Item = Bidegree> {
    (1..=max_t).flat_map(|t| (1..=t).map(move |s| Bidegree::s_t(s, t)))
}

/// The chain maps of all classes, for products with cochains of degree up to `max_t`.
fn chain_maps(multiplier: &Multiplier, classes: &[Cochain], max_t: i32) -> Vec<ChainMap> {
    let bound = Bidegree::s_t(max_t, max_t);
    let map = |x| multiplier.chain_map(x, bound);
    classes.iter().map(map).collect()
}

/// Whether two cocycles of the same degree and weight agree in `Ext`.
fn agree(multiplier: &Multiplier, x: &Cochain, y: &Cochain) -> bool {
    let mut sum = x.clone();
    sum.add(y);
    multiplier.cobound(&sum).is_some()
}

/// Assert that the products of classes are commutative, and those of small ones associative,
/// though the two sides come from different maps.
fn assert_ring(multiplier: &Multiplier, classes: &[Cochain]) {
    let maps = chain_maps(multiplier, classes, 18);
    let mut num_nonzero = 0;
    for fx in &maps {
        for fy in &maps {
            let xy = multiplier.product(fx.class(), fy);
            assert!(agree(multiplier, &xy, &multiplier.product(fy.class(), fx)));
            num_nonzero += usize::from(multiplier.cobound(&xy).is_none());
        }
    }
    assert!(num_nonzero > 100);

    let small = maps.iter().filter(|x| x.class().degree().t() <= 9);
    for x in small.clone().map(ChainMap::class) {
        for fy in small.clone() {
            let xy = multiplier.product(x, fy);
            for fz in small.clone() {
                let yz = multiplier.chain_map(&multiplier.product(fy.class(), fz), x.degree());
                let left = multiplier.product(&xy, fz);
                assert!(agree(multiplier, &left, &multiplier.product(x, &yz)));
            }
        }
    }
}

#[test]
fn ext_of_the_sphere_is_a_ring() {
    let Ring { resolution } = Ring::new(36);
    assert_ring(
        &Multiplier::new(&resolution),
        &sphere_classes(&resolution, 18),
    );
}

#[test]
fn ext_of_the_cofiber_is_a_ring() {
    let Ring { resolution } = Ring::new(36);
    assert_ring(
        &Multiplier::for_cofiber(&resolution),
        &cofiber_classes(&resolution, 18),
    );
}

/// The two maps and $\tau$ form a long exact sequence.
#[test]
fn cofiber_sequence_is_exact() {
    let Ring { resolution: r } = Ring::new(40);
    let tau = r.tau();
    let multiplier = Multiplier::new(&r);
    for b in bidegrees(40) {
        let mut restrictions = Echelon::new(&r, b.s());
        let classes = r.classes(b);
        for class in &classes {
            let image = r.restrict_to_cofiber(&class.cocycle);
            // A summand is not divisible by $\tau$.
            assert!(restrictions.insert(&image));
            assert!(r.cofiber_boundary(&image).weight() > class.cocycle.weight());
            assert!(r.cobound(&r.cofiber_boundary(&image)).is_some());
        }

        // Each torsion summand above has one nonzero element that $\tau$ kills.
        let above = b + Bidegree::s_t(1, 0);
        let num_killed = r
            .classes(above)
            .iter()
            .filter(|class| class.torsion.is_some())
            .count();
        let mut boundaries: HashMap<i32, Echelon> = HashMap::new();
        let mut rank = 0;
        for x in r.cofiber_classes(b) {
            let y = r.cofiber_boundary(&x);
            assert!(multiplier.is_cocycle(&y));
            assert!(r.cobound(&y.times_tau(1)).is_some());
            assert_eq!(
                multiplier.product(&tau, &multiplier.chain_map(&y, tau.degree())),
                y.times_tau(1)
            );
            let known = boundaries
                .entry(y.weight())
                .or_insert_with(|| r.coboundaries(above, y.weight()));
            rank += usize::from(known.insert(&y));
        }
        assert_eq!(rank, num_killed);
        assert_eq!(rank + classes.len(), r.cofiber_classes(b).count());
    }
}

/// The restriction $i$ is a map of rings and the boundary map $p$ one of modules:
/// $p(x \cdot i(y)) = p(x) \cdot y$. So $i p$ is a derivation.
#[test]
fn maps_of_the_cofiber_are_linear() {
    let Ring { resolution: r } = Ring::new(36);
    let sphere = Multiplier::new(&r);
    let cofiber = Multiplier::for_cofiber(&r);
    let over_sphere = chain_maps(&sphere, &sphere_classes(&r, 17), 18);
    let over_cofiber = chain_maps(&cofiber, &cofiber_classes(&r, 17), 18);

    let mut num_nonzero = 0;
    for fy in &over_sphere {
        let restricted = r.restrict_to_cofiber(fy.class());
        let restricted = cofiber.chain_map(&restricted, Bidegree::s_t(18, 18));
        for x in &over_sphere {
            let product = r.restrict_to_cofiber(&sphere.product(x.class(), fy));
            let x = r.restrict_to_cofiber(x.class());
            assert_eq!(cofiber.product(&x, &restricted), product);
        }
        for x in &over_cofiber {
            let left = r.cofiber_boundary(&cofiber.product(x.class(), &restricted));
            let right = sphere.product(&r.cofiber_boundary(x.class()), fy);
            assert!(agree(&sphere, &left, &right));
            num_nonzero += usize::from(r.cobound(&left).is_none());
        }
    }
    assert!(num_nonzero > 20);

    let derivation = |x: &Cochain| r.restrict_to_cofiber(&r.cofiber_boundary(x));
    for fx in &over_cofiber {
        for fy in &over_cofiber {
            let (x, y) = (fx.class(), fy.class());
            let mut sum = cofiber.product(&derivation(x), fy);
            sum.add(&cofiber.product(&derivation(y), fx));
            assert_eq!(derivation(&cofiber.product(x, fy)), sum);
        }
    }
}

/// Multiplication by a class that is alone in its bidegree has the same rank as by the standard
/// algorithm over $A_C/\tau$, whose bases are others.
#[test]
fn cofiber_products_agree_with_the_standard_algorithm() {
    let max = 36;
    let Ring { resolution: r } = Ring::new(max);
    let cofiber = Multiplier::for_cofiber(&r);
    let standard = construct_standard::<false, _, _>("Ctau", None).unwrap();
    standard.compute_through_bidegree(Bidegree::s_t(max, max));
    let algebra = ExtAlgebra::new(Arc::new(standard));

    let mut num_nonzero = 0;
    for degree in bidegrees(18) {
        let Some(x) = r.cofiber_classes(degree).next() else {
            continue;
        };
        if algebra.dimension(degree) != 1 {
            continue;
        }
        let other_x = algebra.generator(BidegreeGenerator::new(degree, 0));
        algebra
            .generator_product_map(BidegreeGenerator::new(degree, 0))
            .extend(Bidegree::s_t(max, max));
        for b in bidegrees(max - degree.t()) {
            let mut products: HashMap<i32, Echelon> = HashMap::new();
            let mut rank = 0;
            for y in r.cofiber_classes(b) {
                let product = cofiber.product(&x, &cofiber.chain_map(&y, degree));
                rank += usize::from(
                    products
                        .entry(product.weight())
                        .or_insert_with(|| Echelon::new(&r, (degree + b).s()))
                        .insert(&product),
                );
            }
            let mut matrix = algebra
                .multiply_into(&other_x, b)
                .expect("the resolution reaches the product");
            assert_eq!(matrix.row_reduce(), rank, "{degree} times {b}");
            num_nonzero += usize::from(rank > 0);
        }
    }
    assert!(num_nonzero > 100);
}

/// The products by $h_i$ that the differentials give are those of the chain maps.
#[test]
fn products_by_h_i() {
    let Ring { resolution: r } = Ring::new(36);
    let mut num_nonzero = 0;
    for (multiplier, classes) in [
        (Multiplier::new(&r), sphere_classes(&r, 28)),
        (Multiplier::for_cofiber(&r), cofiber_classes(&r, 28)),
    ] {
        for i in 0..5 {
            let h = r.cofiber_classes(Bidegree::s_t(1, 1 << i)).next().unwrap();
            for x in classes.iter().filter(|x| x.degree().t() + (1 << i) <= 36) {
                let product = multiplier.product(&h, &multiplier.chain_map(x, h.degree()));
                assert!(agree(&multiplier, &multiplier.times_h(x, i), &product));
                num_nonzero += usize::from(multiplier.cobound(&product).is_none());
            }
        }
    }
    assert!(num_nonzero > 100);
}

/// A cocycle is the sum of classes that [`Resolution::express`] gives.
#[test]
fn cocycles_are_sums_of_classes() {
    let Ring { resolution: r } = Ring::new(36);
    let multiplier = Multiplier::new(&r);
    let maps = chain_maps(&multiplier, &sphere_classes(&r, 18), 18);
    for x in &maps {
        for y in &maps {
            let product = multiplier.product(x.class(), y);
            let classes = r.classes(product.degree());
            let mut rest = product.clone();
            for (index, power) in r.express(&product, &classes) {
                let Class { cocycle, torsion } = &classes[index];
                assert!(torsion.is_none_or(|torsion| power < torsion));
                rest.add(&cocycle.times_tau(power));
            }
            assert!(r.cobound(&rest).is_some());
        }
    }
}

/// Brackets from table 16 of Isaksen's [Stable stems](https://arxiv.org/abs/1407.8418).
#[test]
fn massey_products() {
    let ring = Ring::new(32);
    let [h0, h1, h2, h3] = [0, 1, 3, 7].map(|n| ring.class(n, 1));
    let p = |x: &Cochain, y: &Cochain| ring.product(x, y);
    let c0 = ring.class(8, 3);
    let d0 = ring.class(14, 4);
    let tau = ring.resolution.tau();
    let h1_4 = ring.power(&h1, 4);

    let h1_squared = p(&h1, &h1).times_tau(1);
    ring.assert_is(ring.massey(&h0, &h1, &h0), &h1_squared);
    ring.assert_is(ring.massey(&h1, &h0, &h1), &p(&h0, &h2));
    ring.assert_is(ring.massey(&h1, &h2, &h1), &p(&h2, &h2));
    ring.assert_is(ring.massey(&h1, &h2, &p(&h0, &h2)), &c0);
    ring.assert_is(ring.massey(&h0, &c0, &h0), &p(&h1, &c0).times_tau(1));
    ring.assert_is(ring.massey(&h2, &h3, &h2), &p(&h3, &h3));
    ring.assert_is(ring.massey(&p(&h0, &h2), &h2, &c0), &p(&h1, &d0));
    ring.assert_is(
        ring.massey(&h3, &ring.power(&h0, 4), &h1),
        &ring.class(9, 5),
    );

    // The bracket with an entry $\tau$, whose products vanish only as $\tau h_1^4 = 0$ does.
    let bracket = ring.massey(&tau, &h1_4, &h3).unwrap();
    assert!(ring.is_zero(&bracket.representative));
    let c0_h1_squared = p(&p(&h1, &h1), &c0);
    let bracket = ring.massey(&c0_h1_squared, &tau, &h1_4).unwrap();
    assert!(ring.is_zero(&bracket.representative));
}

/// $\langle h_0, h_0, h_1 \rangle$ is not defined since $h_0^2$ is not zero.
#[test]
fn undefined_massey_product() {
    let ring = Ring::new(10);
    let (h0, h1) = (ring.class(0, 1), ring.class(1, 1));
    assert!(ring.massey(&h0, &h0, &h1).is_none());
    assert!(ring.massey(&h1, &h0, &h0).is_none());
}

/// Assert that $\langle a, b, c \rangle = \langle c, b, a \rangle$ as cosets, though the two sides
/// come from different maps.
fn assert_symmetric(multiplier: &Multiplier, classes: &[Cochain]) {
    let maps = chain_maps(multiplier, classes, 24);
    let (mut num_defined, mut num_ambiguous) = (0, 0);
    for (i, a) in maps.iter().enumerate() {
        for b in &maps {
            for c in &maps[i..] {
                let Some(left) = multiplier.massey_product(a.class(), b, c) else {
                    continue;
                };
                let right = multiplier.massey_product(c.class(), b, a);
                let right = right.expect("the products commute");
                assert_eq!(left.indeterminacy.len(), right.indeterminacy.len());
                let mut coset = multiplier.zero(&left.representative);
                for y in &left.indeterminacy {
                    assert!(coset.insert(y));
                }
                assert!(right.indeterminacy.iter().all(|y| !coset.insert(y)));
                let mut difference = left.representative;
                difference.add(&right.representative);
                assert!(!coset.insert(&difference));
                num_defined += 1;
                num_ambiguous += usize::from(!left.indeterminacy.is_empty());
            }
        }
    }
    assert!(num_defined > 100 && num_ambiguous > 0);
}

#[test]
fn massey_products_are_symmetric() {
    let Ring { resolution } = Ring::new(36);
    assert_symmetric(
        &Multiplier::new(&resolution),
        &sphere_classes(&resolution, 12),
    );
}

#[test]
fn massey_products_of_the_cofiber_are_symmetric() {
    let Ring { resolution } = Ring::new(36);
    assert_symmetric(
        &Multiplier::for_cofiber(&resolution),
        &cofiber_classes(&resolution, 12),
    );
}

/// $i \langle a, b, c \rangle \subseteq \langle i(a), i(b), i(c) \rangle$.
#[test]
fn massey_products_restrict_to_the_cofiber() {
    let Ring { resolution: r } = Ring::new(36);
    let sphere = Multiplier::new(&r);
    let cofiber = Multiplier::for_cofiber(&r);
    let maps = chain_maps(&sphere, &sphere_classes(&r, 12), 24);
    let restricted: Vec<Cochain> = maps
        .iter()
        .map(|x| r.restrict_to_cofiber(x.class()))
        .collect();
    let restricted = chain_maps(&cofiber, &restricted, 24);
    let mut num_nonzero = 0;
    for (a, ia) in maps.iter().zip(&restricted) {
        for (b, ib) in maps.iter().zip(&restricted) {
            for (c, ic) in maps.iter().zip(&restricted) {
                let Some(bracket) = sphere.massey_product(a.class(), b, c) else {
                    continue;
                };
                let image = cofiber.massey_product(ia.class(), ib, ic);
                let image = image.expect("the restriction is multiplicative");
                let mut coset = cofiber.zero(&image.representative);
                for y in &image.indeterminacy {
                    coset.insert(y);
                }
                let mut difference = r.restrict_to_cofiber(&bracket.representative);
                num_nonzero += usize::from(!difference.is_zero());
                difference.add(&image.representative);
                assert!(!coset.insert(&difference));
            }
        }
    }
    assert!(num_nonzero > 20);
}

#[test]
#[should_panic(expected = "only cocycles have a chain map")]
fn multiples_of_tau_are_no_classes_of_the_cofiber() {
    let ring = Ring::new(4);
    let x = ring.class(1, 1).times_tau(1);
    Multiplier::for_cofiber(&ring.resolution).chain_map(&x, Bidegree::zero());
}

#[test]
#[should_panic(expected = "only cocycles have a chain map")]
fn chain_map_of_no_cocycle() {
    let ring = Ring::new(10);
    // The coboundary of the generator in stem 5 and filtration 3 is $\tau h_1^4$.
    let x = ring
        .resolution
        .cochain(Bidegree::n_s(5, 3), 3, &[0])
        .unwrap();
    Multiplier::new(&ring.resolution).chain_map(&x, Bidegree::zero());
}

#[test]
#[should_panic(expected = "the product is beyond the resolution")]
fn product_beyond_the_resolution() {
    let ring = Ring::new(10);
    let h3 = ring.class(7, 1);
    ring.product(&h3, &h3);
}

#[test]
fn wrong_cochains_are_refused() {
    let ring = Ring::new(4);
    let h1 = Bidegree::n_s(1, 1);
    assert!(ring.resolution.cochain(h1, 1, &[0]).is_ok());
    assert!(ring.resolution.cochain(h1, 2, &[0]).is_err());
    assert!(ring.resolution.cochain(h1, 1, &[1]).is_err());
    assert!(
        ring.resolution
            .cochain(Bidegree::n_s(50, 1), 1, &[0])
            .is_err()
    );
}
