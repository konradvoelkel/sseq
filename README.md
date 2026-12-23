This is a fork
==============

This is the fork of [SpectralSequences/sseq](https://github.com/SpectralSequences/sseq) used by the
[Atlas of Spheres](https://spheres.konradvoelkel.com/tools/). It adds three programs for $\mathrm{Ext}$ over the
C-motivic Steenrod algebra at the prime 2, the $E_2$ page of the C-motivic Adams spectral sequence:

- `cmot` computes a minimal resolution, and from it `Ext` for the sphere with weights, $\tau$-torsion and the products by all $h_i$.
- `cmot_tables` writes tables for the sphere and for the cofiber of $\tau$, with products and the maps between the two.
- `cmot_products` answers single questions about products and Massey products.

For everything else use the original. Its README is [below](#the-spectral-sequences-project).

## Using `cmot`

You need git, a current stable [Rust](https://www.rust-lang.org/tools/install), Python 3.9 or later, and a 64-bit Unix system (tried on
Linux). A graphics card is not needed.

```shell
git clone --depth 1 https://github.com/konradvoelkel/sseq
cd sseq/ext
cargo run --release --example cmot -- 60 > resolution.txt
python3 examples/cmot_table.py resolution.txt > ext.csv
```

Each program compiles for a few minutes when it is first run; the computation here then takes about a second. The number 60 is the largest internal degree,
that is stem + filtration. It can be at most 280. To have every class of the stems up to $n$, over C, take $2n$.

### Reading `ext.csv`

There is one line per class. The classes generate `Ext` over $\mathbb{F}_2[\tau]$, each a cyclic summand.

```text
stem,filtration,index,weight,tau_torsion,h0,h1,h2,h3,h4,h5
3,1,0,2,,0,,0,,0,0
3,2,0,2,,tau^1*0,,,,0,0
3,3,0,3,,,0,,,0,0
```

- `index` counts the classes in one stem and filtration, from 0.
- `tau_torsion` is the power of $\tau$ that kills the class. It is empty if none does.
- The columns `h0`, `h1`, … have the product by $h_i$, as a sum of classes **by index** in the stem and filtration of the product.
  So `0` is the class with index 0, not zero. **An empty field is zero**, and `?` lies beyond the computed range.

The three lines are $h_2$, $h_0h_2$ and $h_1^3$. The second says that $h_0\cdot h_0h_2$ is $\tau$ times the class with index 0 in stem 3 and
filtration 3: $h_0^2h_2=\tau h_1^3$.

### Longer runs

Give a file as second argument, and the resolution is stored in it. A run that was stopped, or one with a larger degree, goes on from
there:

```shell
cargo run --release --example cmot -- 80 resolution.bin > resolution.txt
```

`CMOT_WORKERS` sets how many internal degrees are computed at once (6 if it is not set).

With an NVIDIA card the products can run on it. Building needs nothing more; running needs the driver and the library `libnvrtc` of the CUDA
toolkit, in a version that is not newer than the driver supports (`nvidia-smi` shows it as "CUDA Version"):

```shell
cargo run --release --no-default-features --features concurrent,gpu --example cmot -- 130 resolution.bin > resolution.txt
```

If the card cannot be used, the program says `no GPU multiply` with the reason and goes on without it, with the same result but slower. With
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION` the library is too new; put the folder of an older one into `LD_LIBRARY_PATH`.

Measured on a Ryzen 7 5700X with 8 cores and an RTX 4090, 8 degrees at once (`CMOT_WORKERS=8`), each from the start:

| Degree | Complete over C to stem | Without the card | With the card |
|---|---|---|---|
| 80 | 40 | 1.5 s | 1.9 s |
| 100 | 50 | 7 s | 3.4 s |
| 120 | 60 | 41 s, 0.6 GB of RAM | 10 s |
| 151 | 75 | not measured | 77 s |
| 205 | 102 | not measured | 35 minutes, 7.5 GB of RAM (on 16 threads) |

### Tables, and the cofiber of $\tau$

`cmot_tables` starts from the stored file. The arguments are the degree, the file, a directory that does not exist yet, and the largest
degree of the classes to multiply by:

```shell
cargo run --release --example cmot_tables -- 80 resolution.bin tables 30
```

[`ext/CMOT-TABLES.md`](ext/CMOT-TABLES.md) describes the files. `python3 examples/cmot_tables_check.py tables` checks them against each other.

### Single products and Massey products

`cmot_products` reads definitions and questions, one per line. Here `h0` and `h1` are defined by filtration, internal degree, weight and
generator, and then $h_1^2$ and $\langle h_0,h_1,h_0\rangle$ are asked for:

```shell
cargo run --release --example cmot_products -- 80 resolution.bin <<'END'
C h0 1 1 0 0
C h1 1 2 1 0
P h1 h1
M h0 h1 h0
END
```

```text
P h1 h1 = 2 4 2 0
M h0 h1 h0 = 2 4 1 0
```

Both answers lie in filtration 2 and internal degree 4, on the same generator 0. The weights are 2 and 1, so the bracket is $\tau h_1^2$. All kinds
of questions are listed at the top of [`ext/examples/cmot_products.rs`](ext/examples/cmot_products.rs), and the raw output of `cmot` at the
top of [`ext/examples/cmot.rs`](ext/examples/cmot.rs).

### If you only want the result

The atlas has [the table up to internal degree 231](https://spheres.konradvoelkel.com/ext/large/) to download, and says there what was checked.

### Whose work it is

The algorithm is Christian Nassau's ([arXiv 1910.04063](https://arxiv.org/abs/1910.04063)). The library is by Dexter Chua, Hood Chatham, Joey
Beauvais-Feisthauer and others, and the multiplication on the graphics card is Beauvais-Feisthauer's. What the fork adds was written with
Claude (Anthropic) for Konrad Völkel; no expert has reviewed it. [How it works](https://spheres.konradvoelkel.com/tools/#speedup) is
explained in the atlas.

The Spectral Sequences Project
==============================

This is a monorepo containing various projects:

1. `ext`
A general library to work with Ext over an Fp algebra. More generally, it
allows us to work compute in the derived category of said algebra. The primary
purpose is to compute the classical Adams E2 page by computing Ext over the
Steenrod algebra.

**To get started computing Ext over the Steenrod algebra, read the Quickstart [here](ext/README.md).**

2. `web_ext`
Web interfaces to `ext`. There are two subprojects at the moment:

 - `sseq_gui`: A GUI to work with the Adams spectral sequence. Given a
   Steenrod module, this computes its Ext and displays the associated Adams
   spectral sequence. The user can then interactively input differentials and
   the program can propagate differentials via the Leibniz rule.

   This can be tried out at https://spectralsequences.github.io/sseq/ which
   does not require installation.

 - `steenrod_calculator`: This is a simple user interface to compute sums and
   products in the Steenrod algebra and express the result in either the Adem
   or Milnor basis.

   This is available at
   https://spectralsequences.github.io/sseq/calculator/ .

3. `python_ext`
WIP python bindings for the `ext` library.

4. `chart`
A general spectral sequence web interface, with a python-based repl for
programmatic interaction.
