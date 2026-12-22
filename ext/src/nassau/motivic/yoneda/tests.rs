use super::*;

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

/// The product is commutative and associative, though the two sides come from different maps.
#[test]
fn commutative_and_associative() {
    let ring = Ring::new(36);
    let r = &ring.resolution;
    let multiplier = Multiplier::new(r);
    let classes: Vec<Cochain> = (1..=18)
        .flat_map(|t| (1..=t).flat_map(move |s| r.classes(Bidegree::s_t(s, t))))
        .map(|class| class.cocycle)
        .collect();
    let bound = Bidegree::s_t(18, 18);
    let maps: Vec<ChainMap> = classes
        .iter()
        .map(|x| multiplier.chain_map(x, bound))
        .collect();
    let mut num_nonzero = 0;
    for (x, fx) in classes.iter().zip(&maps) {
        for (y, fy) in classes.iter().zip(&maps) {
            let xy = multiplier.product(x, fy);
            assert!(ring.agree(&xy, &multiplier.product(y, fx)));
            num_nonzero += usize::from(!ring.is_zero(&xy));
        }
    }
    assert!(num_nonzero > 100);

    let small = classes
        .iter()
        .zip(&maps)
        .filter(|(x, _)| x.degree().t() <= 9);
    for (x, _) in small.clone() {
        for (y, fy) in small.clone() {
            let xy = multiplier.product(x, fy);
            for (_, fz) in small.clone() {
                let yz = multiplier.chain_map(&multiplier.product(y, fz), x.degree());
                let left = multiplier.product(&xy, fz);
                assert!(ring.agree(&left, &multiplier.product(x, &yz)));
            }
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

/// $\langle a, b, c \rangle = \langle c, b, a \rangle$ as cosets, though the two sides come from
/// different maps.
#[test]
fn massey_products_are_symmetric() {
    let ring = Ring::new(36);
    let r = &ring.resolution;
    let multiplier = Multiplier::new(r);
    let maps: Vec<ChainMap> = (1..=12)
        .flat_map(|t| (1..=t).flat_map(move |s| r.classes(Bidegree::s_t(s, t))))
        .map(|class| multiplier.chain_map(&class.cocycle, Bidegree::s_t(24, 24)))
        .collect();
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
                let x = &left.representative;
                let mut coset = r.coboundaries(x.degree(), x.weight());
                for y in &left.indeterminacy {
                    assert!(coset.insert(y));
                }
                assert!(right.indeterminacy.iter().all(|y| !coset.insert(y)));
                let mut difference = x.clone();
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
