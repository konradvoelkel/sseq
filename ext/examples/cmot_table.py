"""Decompose the output of the example `cmot` into cyclic modules, with products by h_i.

    cargo run --release --example cmot -- 60 > resolution.txt
    python3 examples/cmot_table.py resolution.txt > ext.csv

There is one line per class of a basis of Ext over F_2[tau]: the stem, the filtration, the
index in the bidegree, the weight, the power of tau that kills the class (empty for a free
summand), and for each i the product by h_i, as a sum of terms `tau^p*index`. The index counts
the classes of the target bidegree. A `?` is a product past the end of the resolution.

Setting tau = 1 turns a homogeneous cochain into a set of generators, and its weight is at most
the least weight in the set. So the cochain complex becomes a filtered complex over F_2, and the
decomposition is its barcode. The free summands are classical Ext.
"""

import argparse
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Optional

# A filtration s and an internal degree t.
Bidegree = tuple[int, int]
# Generators of the source and the target of a linear map, by index.
Pairs = list[tuple[int, int]]


@dataclass
class Summand:
    """A class of the basis, generating one cyclic summand."""

    # The bits are generators of the bidegree, in the order of `Cochains`.
    cocycle: int
    # The power of tau that kills the class, or `None`.
    torsion: Optional[int]


class Cochains:
    """The cochains in one bidegree and, once `decompose` has run, their cohomology.

    A cochain is an integer whose bits are the generators in order of falling weight, so that its
    leading bit determines the largest weight it lives in.
    """

    def __init__(self, weights: Mapping[int, int]) -> None:
        """`weights` has the weight of each generator, by index."""
        order = sorted(weights, key=lambda generator: (-weights[generator], generator))
        self.bits = {generator: bit for bit, generator in enumerate(order)}
        self.weights = [weights[generator] for generator in order]
        # The basis, by leading bit. The index of a class is its place in order of this.
        self.summands: dict[int, Summand] = {}

    def basis(self) -> list[tuple[int, Summand]]:
        """The leading bits and classes of the basis, in order."""
        return sorted(self.summands.items())

    def express(self, cocycle: int, weight: int) -> list[tuple[int, int]]:
        """The class of a cocycle of the given weight, as pairs (power of tau, index)."""
        indices = {bit: index for index, bit in enumerate(sorted(self.summands))}
        terms = []
        while cocycle:
            bit = leading_bit(cocycle)
            summand = self.summands[bit]
            power = self.weights[bit] - weight
            if power < 0:
                raise ValueError("the cocycle does not have this weight")
            if summand.torsion is None or power < summand.torsion:
                terms.append((power, indices[bit]))
            cocycle ^= summand.cocycle
        return sorted(terms, key=lambda term: term[1])


def leading_bit(cochain: int) -> int:
    return cochain.bit_length() - 1


def linear_map(pairs: Pairs, source: Cochains, target: Cochains) -> list[int]:
    """The images of the bits of `source` under a map given by pairs of generators."""
    images = [0] * len(source.weights)
    for j, k in pairs:
        images[source.bits[j]] ^= 1 << target.bits[k]
    return images


def apply(images: list[int], cochain: int) -> int:
    """The image of a cochain under a map given by the images of the bits."""
    out = 0
    for bit, image in enumerate(images):
        if cochain >> bit & 1:
            out ^= image
    return out


def parse(
    lines: Iterable[str],
) -> tuple[
    dict[Bidegree, Cochains],
    dict[Bidegree, Pairs],
    dict[tuple[int, int, int], Pairs],
]:
    """Read the output of `cmot`.

    This returns the cochains by bidegree (s, t), the coboundary out of each bidegree, and the
    products by h_i by (i, s, t), both as pairs of generators of the source and the target.
    """
    weights: dict[Bidegree, dict[int, int]] = defaultdict(dict)
    coboundaries: dict[Bidegree, Pairs] = defaultdict(list)
    products: dict[tuple[int, int, int], Pairs] = defaultdict(list)
    counted: set[Bidegree] = set()
    for line in filter(str.strip, lines):
        kind, *numbers = line.split()
        if kind == "G":
            s, t, k, weight = map(int, numbers)
            weights[s, t][k] = weight
        elif kind == "D":
            s, t, k, j, _ = map(int, numbers)
            coboundaries[s - 1, t].append((j, k))
        elif kind == "H":
            i, s, t, k, j, _ = map(int, numbers)
            products[i, s - 1, t - 2**i].append((j, k))
        else:
            s, t, count = map(int, [kind, *numbers])
            counted.add((s, t))
            if len(weights[s, t]) != count:
                raise ValueError(
                    f"generators are missing in filtration {s}, degree {t}"
                )
    if counted != set(weights):
        raise ValueError("the output of cmot is cut off")
    cochains = {bidegree: Cochains(w) for bidegree, w in weights.items()}
    return cochains, coboundaries, products


def decompose(
    cochains: Mapping[Bidegree, Cochains], coboundaries: Mapping[Bidegree, Pairs]
) -> None:
    """Find the cohomology in all bidegrees."""
    for (s, t), source in cochains.items():
        target = cochains.get((s + 1, t))
        if target:
            images = linear_map(coboundaries[s, t], source, target)
        else:
            images = [0] * len(source.weights)
        # Reduce the coboundaries of the bits, from the highest weight down.
        reduced: dict[int, tuple[int, int]] = {}
        for bit, image in enumerate(images):
            cochain = 1 << bit
            while image and leading_bit(image) in reduced:
                other_image, other = reduced[leading_bit(image)]
                image ^= other_image
                cochain ^= other
            if image and target:
                leading = leading_bit(image)
                reduced[leading] = (image, cochain)
                torsion = target.weights[leading] - source.weights[bit]
                target.summands[leading] = Summand(image, torsion)
            else:
                # If a coboundary has the same leading bit, it generates the summand.
                source.summands.setdefault(bit, Summand(cochain, None))


def table(lines: Iterable[str]) -> Iterator[str]:
    """The lines of the table for the given lines of output of `cmot`."""
    cochains, coboundaries, products = parse(lines)
    if not cochains:
        raise ValueError("there are no generators: is this the output of cmot?")
    decompose(cochains, coboundaries)
    squares = range(max((i for i, _, _ in products), default=-1) + 1)
    max_degree = max(t for _, t in cochains)
    # There is a power of h_0 in every filtration up to the largest degree.
    if (max_degree, max_degree) not in cochains:
        raise ValueError("the output of cmot is cut off")

    header = ["stem", "filtration", "index", "weight", "tau_torsion"]
    yield ",".join(header + [f"h{i}" for i in squares])
    for s, t in sorted(
        cochains, key=lambda bidegree: (bidegree[1] - bidegree[0], bidegree[0])
    ):
        source = cochains[s, t]
        maps: dict[int, tuple[list[int], Cochains]] = {}
        for i in squares:
            if (i, s, t) in products:
                target = cochains[s + 1, t + 2**i]
                maps[i] = linear_map(products[i, s, t], source, target), target
        for index, (bit, summand) in enumerate(source.basis()):
            weight = source.weights[bit]
            row = [
                t - s,
                s,
                index,
                weight,
                "" if summand.torsion is None else summand.torsion,
            ]
            for i in squares:
                if i in maps:
                    images, target = maps[i]
                    # The weight of h_i is 2^(i-1), and that of h_0 is 0.
                    product = target.express(
                        apply(images, summand.cocycle), weight + 2**i // 2
                    )
                    row.append(
                        "+".join(f"tau^{p}*{n}" if p else str(n) for p, n in product)
                    )
                else:
                    row.append("" if t + 2**i <= max_degree else "?")
            yield ",".join(map(str, row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "resolution", type=argparse.FileType(), help="the output of cmot"
    )
    for line in table(parser.parse_args().resolution):
        print(line)


if __name__ == "__main__":
    main()
