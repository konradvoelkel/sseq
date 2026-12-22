"""Ext over F_2[tau] from the output of `cmot`.

    python3 cmot_table.py table.txt > ext.csv

One line per class of a decomposition into cyclic modules: stem, Adams filtration, and the power of tau that kills it (empty for a free summand).
At tau = 1 the free summands give the classical Ext groups.
"""
import sys
from collections import Counter, defaultdict

gens, delta = Counter(), defaultdict(dict)
for line in open(sys.argv[1]):
    p = line.split()
    if p[0] == "D":
        s, t, k, j, power = map(int, p[1:])
        delta[s, t].setdefault(k, {})[j] = power
    else:
        gens[int(p[0]), int(p[1])] = int(p[2])

torsion = {}
for key, rows in delta.items():
    rows, powers = [dict(r) for r in rows.values()], []
    while any(rows):
        q, i, c = min((q, i, c) for i, r in enumerate(rows) for c, q in r.items())
        pivot = rows.pop(i)
        for r in rows:
            if c in r:
                shift = r[c] - q
                for col, e in pivot.items():
                    if col in r:
                        assert r[col] == e + shift, "not homogeneous"
                        del r[col]
                    else:
                        r[col] = e + shift
        powers.append(q)
    torsion[key] = sorted(powers)

print("stem,filtration,tau_torsion")
for (s, t), n in sorted(gens.items(), key=lambda x: (x[0][1] - x[0][0], x[0][0])):
    killed = torsion.get((s, t), [])
    # A generator is either the source of a power of tau, the target of one, or free.
    free = n - len(killed) - len(torsion.get((s + 1, t), []))
    assert free >= 0
    for _ in range(free):
        print(f"{t - s},{s},")
    for q in killed:
        print(f"{t - s},{s},{q}")
