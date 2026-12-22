# The tables of `cmot_tables`

The example `cmot_tables` writes `Ext` over the C-motivic Steenrod algebra at the prime 2 as CSV files with a header, for other
programs to read: the $E_2$ pages of the Adams spectral sequences of the sphere (S) and of the cofiber of $\tau$ (C), the maps
between them, and products. The files may be compressed with gzip afterwards. This describes format 2.

## Classes

A class is given by its stem, filtration, weight and index. The index counts from 0 within the stem and filtration, over all
weights, so it determines the weight. The internal degree is stem + filtration. Multiplication by $\tau$ lowers the weight by 1.

- In S each class generates a cyclic summand over $\mathbb{F}_2[\tau]$. The indices are those of `cmot_table.py`.
- In C the classes are a basis over $\mathbb{F}_2$. The index is that of the generator in the output of `cmot`.

The indices in S and in C are unrelated. The map i relates the classes.

A class of S is a choice. Another generator of a summand is just as good if it differs by an element of the same degree and weight
that is a multiple of other classes and that the same power of $\tau$ kills. The column `modulo` lists a basis of these elements,
separated by spaces, or `-` if there is none. A name belongs to one of these generators, not necessarily to the one in the table.

## Sums

- `0+3` is a sum of classes, by index, in the bidegree and weight that the row implies.
- `tau^2*3+5` has powers of $\tau$. This happens only in S.
- `-` is zero.
- `?` was not computed, since it lies beyond the largest internal degree.

No sum is an empty field.

## Files

- `sphere.csv`: the classes of S. `tau_torsion` is the least power of $\tau$ that kills the class, or `free`. `name` is empty if no
  name was given to the program. `modulo` says what the class is determined modulo.
- `cofiber.csv`: the classes of C.
- `map-i.csv`: `image` is the image of a class of S in C, in the same stem, filtration and weight.
- `map-p.csv`: `image` is the image of a class of C under the boundary map to S, in the stem one lower, the filtration one higher
  and the weight one higher.
- `factors.csv`: the factors of the products. `class` is a sum in the ring that `ring` names.
- `products-sphere.csv` and `products-cofiber.csv`: for each class one column per factor, with the product. It lies in the sum of
  the stems, filtrations and weights.
- `manifest.json`: the format, the commit, the largest internal degree `max_degree` and the number of rows of each file. It is
  written last, so a directory without it is incomplete.

The factors of S are all $h_i$ in range and its other indecomposable classes of internal degree at most `factor_degree`. A factor
is called by the name of its class if that has one, and otherwise `s` with its stem, filtration and index. The factors of C are the
images of those of S, by the same names, and the classes that are indecomposable together with them, called `c` with their stem,
filtration and index.

## What was computed

A stem and filtration was computed exactly if their sum is at most `max_degree`. There, a missing row means that the group is
zero. Beyond, nothing is known, and no row says so.

`cmot_tables_check.py` checks a directory of tables for consistency.
