"""Check the tables of the example `cmot_tables` against each other.

    python3 examples/cmot_tables_check.py DIRECTORY [EXT]

This checks that the map i and the boundary map p respect the products by all factors,
i(f x) = f i(x) and p(f y) = f p(y), that the products of two factors commute, that p i = 0 and
that the sequence is exact, by counting. EXT is the output of `cmot_table.py`, for the same or a
larger degree, whose classes and products by h_i are compared with the tables of the sphere.
"""

import argparse
import csv
import gzip
import json
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Optional, TextIO

# A stem, a filtration and an index.
Class = tuple[int, int, int]
# A sum: the power of tau of each index. `None` is a sum that was not computed.
Sum = Optional[dict[int, int]]


def open_text(path: Path) -> TextIO:
    """Open a file that may be compressed."""
    if not path.exists():
        path = path.with_name(path.name + ".gz")
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def rows(path: Path) -> Iterator[dict[str, str]]:
    with open_text(path) as file:
        yield from csv.DictReader(file)


def key(row: Mapping[str, str]) -> Class:
    return int(row["stem"]), int(row["filtration"]), int(row["index"])


def parse(text: str) -> Sum:
    if text == "?":
        return None
    if not text:
        raise ValueError("an empty sum")
    terms = {}
    for term in text.split("+") if text != "-" else []:
        power, _, index = term.rpartition("*")
        terms[int(index)] = int(power.removeprefix("tau^") or 0)
    return terms


class Ring:
    """The classes of one ring with their weights and torsion, by bidegree."""

    def __init__(self, path: Path) -> None:
        self.weights: dict[Class, int] = {}
        self.torsion: dict[Class, Optional[int]] = {}
        for row in rows(path):
            torsion = row.get("tau_torsion", "1")
            self.weights[key(row)] = int(row["weight"])
            self.torsion[key(row)] = None if torsion == "free" else int(torsion)

    def add(
        self,
        total: dict[int, int],
        bidegree: tuple[int, int],
        terms: dict[int, int],
        power: int,
    ) -> None:
        """Add tau^power times a sum. The powers of tau follow from the weights."""
        for index, own in terms.items():
            torsion = self.torsion[*bidegree, index]
            if torsion is not None and own + power >= torsion:
                continue
            if index in total:
                if total.pop(index) != own + power:
                    raise ValueError("a sum of different weights")
            else:
                total[index] = own + power


def image(
    ring: Ring,
    terms: dict[int, int],
    bidegree: tuple[int, int],
    table: Mapping[Class, Sum],
    target: tuple[int, int],
) -> Sum:
    """The image of a sum under the linear map that `table` has on classes."""
    total: dict[int, int] = {}
    for index, power in terms.items():
        value = table[*bidegree, index]
        if value is None:
            return None
        ring.add(total, target, value, power)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("ext", type=Path, nargs="?", help="the output of cmot_table.py")
    args = parser.parse_args()
    directory: Path = args.directory
    manifest = json.loads((directory / "manifest.json").read_text())
    max_degree = manifest["max_degree"]
    problems: Counter[str] = Counter()
    checked: Counter[str] = Counter()

    def check(what: str, good: bool) -> None:
        checked[what] += 1
        problems[what] += not good

    for name, num_rows in manifest["rows"].items():
        check("number of rows", sum(1 for _ in rows(directory / name)) == num_rows)
    sphere = Ring(directory / "sphere.csv")
    cofiber = Ring(directory / "cofiber.csv")
    to_cofiber = {
        key(row): parse(row["image"]) for row in rows(directory / "map-i.csv")
    }
    boundary = {key(row): parse(row["image"]) for row in rows(directory / "map-p.csv")}
    factors: dict[str, dict[str, tuple[int, int, Sum]]] = {"S": {}, "C": {}}
    for row in rows(directory / "factors.csv"):
        degree = int(row["stem"]), int(row["filtration"])
        factors[row["ring"]][row["factor"]] = (*degree, parse(row["class"]))

    products: dict[str, dict[str, dict[Class, Sum]]] = {}
    for letter, name in ("S", "products-sphere.csv"), ("C", "products-cofiber.csv"):
        table: dict[str, dict[Class, Sum]] = {factor: {} for factor in factors[letter]}
        for row in rows(directory / name):
            place = key(row)
            for factor, (stem, filtration, _) in factors[letter].items():
                value = parse(row[factor])
                table[factor][place] = value
                beyond = sum(place[:2]) + stem + filtration > max_degree
                check("range", (value is None) == beyond)
        products[letter] = table

    # Exactness: a summand gives one class of the cofiber, and one more if it is torsion.
    count: Counter[tuple[int, int, int]] = Counter()
    for (stem, filtration, index), weight in sphere.weights.items():
        count[stem, filtration, weight] += 1
        torsion = sphere.torsion[stem, filtration, index]
        if torsion is not None:
            count[stem + 1, filtration - 1, weight - torsion] += 1
    other = Counter((n, s, weight) for (n, s, _), weight in cofiber.weights.items())
    for tridegree in count.keys() | other.keys():
        check("exactness", count[tridegree] == other[tridegree])

    for (stem, filtration, index), value in to_cofiber.items():
        bidegree, above = (stem, filtration), (stem - 1, filtration + 1)
        assert value is not None
        check("p i = 0", image(sphere, value, bidegree, boundary, above) == {})
        for factor, (n, s, _) in factors["S"].items():
            target = stem + n, filtration + s
            product = products["S"][factor][stem, filtration, index]
            if product is not None:
                # Multiples of tau restrict to zero.
                left = image(cofiber, product, target, to_cofiber, target)
                right = image(cofiber, value, bidegree, products["C"][factor], target)
                check("i(f x) = f i(x)", left == right)
    for (stem, filtration, index), value in boundary.items():
        above = stem - 1, filtration + 1
        assert value is not None
        for factor, (n, s, _) in factors["S"].items():
            product = products["C"][factor][stem, filtration, index]
            if product is not None:
                target = stem + n - 1, filtration + s + 1
                left = image(
                    sphere, product, (stem + n, filtration + s), boundary, target
                )
                right = image(sphere, value, above, products["S"][factor], target)
                check("p(f y) = f p(y)", left == right)

    for letter, ring in ("S", sphere), ("C", cofiber):
        for f, (n, s, x) in factors[letter].items():
            for g, (m, r, y) in factors[letter].items():
                assert x is not None and y is not None
                target = n + m, s + r
                left = image(ring, y, (m, r), products[letter][f], target)
                right = image(ring, x, (n, s), products[letter][g], target)
                check("f g = g f", left == right)

    if args.ext:
        found = set()
        for row in rows(args.ext):
            place = key(row)
            if sum(place[:2]) > max_degree:
                continue
            found.add(place)
            torsion = int(row["tau_torsion"]) if row["tau_torsion"] else None
            same = sphere.weights.get(place) == int(row["weight"])
            check("classes of cmot_table.py", same and sphere.torsion[place] == torsion)
            for factor, by_class in products["S"].items():
                if (
                    factor[0] == "h"
                    and factor[1:].isdigit()
                    and by_class[place] is not None
                ):
                    same = by_class[place] == parse(row[factor] or "-")
                    check("products of cmot_table.py", same)
        check("no other classes", found == sphere.weights.keys())

    for what, number in checked.items():
        print(f"{what}: {number} checked, {problems[what]} wrong")
    if problems.total():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
