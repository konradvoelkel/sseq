"""Ext over F_2[tau], with the products by the h_i, from the output of `cmot`.

    python3 cmot_table.py table.txt > ext.csv

One line per class of a decomposition into cyclic F_2[tau]-modules: stem, Adams filtration, index, weight, the power of tau that kills the class
(empty for a free summand), and for i = 0, 1, .. the product by h_i as a sum of terms `tau^p*index`, the index counting the classes of the target
bidegree. At tau = 1 the free summands give the classical Ext groups.

Method: setting tau = 1 turns a homogeneous element into a set of generators, its weight being at most the least weight of these. So the dual
complex is a filtered complex over F_2, and the decomposition is its barcode. A set is stored as an integer, the bits sorted by falling weight.
"""
import sys
from collections import defaultdict


class Classes:
    """The cohomology in one bidegree: a basis by leading (highest) bit."""

    def __init__(self, weights):
        self.order = sorted(range(len(weights)), key=lambda j: (-weights[j], j))
        self.bit = {j: b for b, j in enumerate(self.order)}
        self.w = [weights[j] for j in self.order]
        self.pivot = {}  # leading bit -> (cocycle, power of tau or None, index)

    def express(self, x, weight):
        """The class of the cocycle x in the given weight: the terms (power of tau, index)."""
        out = []
        while x:
            b = x.bit_length() - 1
            cocycle, kill, index = self.pivot[b]
            p = self.w[b] - weight
            assert p >= 0
            if kill is None or p < kill:
                out.append((p, index))
            x ^= cocycle
        return sorted(out, key=lambda y: y[1])


def main(path):
    weights, delta, h = defaultdict(dict), defaultdict(list), defaultdict(list)
    for line in open(path):
        p = line.split()
        if p[0] == "G":
            s, t, k, w = map(int, p[1:])
            weights[s, t][k] = w
        elif p[0] == "D":
            s, t, k, j, _ = map(int, p[1:])
            delta[s - 1, t].append((j, k))
        elif p[0] == "H":
            i, s, t, k, j, _ = map(int, p[1:])
            h[i, s - 1, t - 2**i].append((j, k))
    ext = {key: Classes([w[k] for k in range(len(w))]) for key, w in weights.items()}

    def images(pairs, source, target):
        out = [0] * len(source.w)
        for j, k in pairs:
            out[source.bit[j]] ^= 1 << target.bit[k]
        return out

    # Reduce the coboundaries, from the highest weight down.
    for (s, t), source in ext.items():
        target = ext.get((s + 1, t))
        columns = images(delta[s, t], source, target) if target else [0] * len(source.w)
        reduced = {}
        for b, y in enumerate(columns):
            x = 1 << b
            while y and (c := y.bit_length() - 1) in reduced:
                y, x = y ^ reduced[c][0], x ^ reduced[c][1]
            if y:
                c = y.bit_length() - 1
                reduced[c] = (y, x)
                target.pivot[c] = (y, target.w[c] - source.w[b], None)
            else:
                source.pivot.setdefault(b, (x, None, None))
    # Coboundaries win over the cocycles with the same leading bit, whatever the order above.
    for key, c in ext.items():
        names = [b for b in sorted(c.pivot)]
        for index, b in enumerate(names):
            c.pivot[b] = (*c.pivot[b][:2], index)

    top = max((i for i, _, _ in h), default=-1)
    print("stem,filtration,index,weight,tau_torsion," + ",".join(f"h{i}" for i in range(top + 1)))
    last = max(t for _, t in ext)
    for (s, t), c in sorted(ext.items(), key=lambda y: (y[0][1] - y[0][0], y[0][0])):
        maps = {}
        for i in range(top + 1):
            target = ext.get((s + 1, t + 2**i))
            if target and (i, s, t) in h:
                maps[i] = images(h[i, s, t], c, target), target, 2**i // 2
        for b in sorted(c.pivot):
            x, kill, index = c.pivot[b]
            cells = []
            for i in range(top + 1):
                y = 0
                if i in maps:
                    for d in range(x.bit_length()):
                        if x >> d & 1:
                            y ^= maps[i][0][d]
                    terms = maps[i][1].express(y, c.w[b] + maps[i][2])
                    cells.append("+".join(f"tau^{p}*{n}" if p else str(n) for p, n in terms))
                else:
                    cells.append("" if t + 2**i <= last else "?")
            print(f"{t - s},{s},{index},{c.w[b]},{'' if kill is None else kill}," + ",".join(cells))


main(sys.argv[1])
