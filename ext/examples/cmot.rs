//! Resolves $\mathbb{F}_2[\tau]$ over the C-motivic Steenrod algebra at the prime 2, for the $E_2$
//! page of the C-motivic Adams spectral sequence of the sphere.
//!
//! # Usage
//! ```text
//! cargo run --release --no-default-features --features concurrent,gpu --example cmot -- T [FILE]
//! ```
//!
//! This resolves through internal degree (stem + filtration) `T`, which is at most 280. The lifted differentials are
//! stored in `FILE`, from which a run that was stopped, or a run with a larger `T`, goes on.
//! Without a `FILE` they are stored in a temporary file. `CMOT_WORKERS` sets how many internal
//! degrees are computed at once.
//!
//! The products run on an NVIDIA GPU with the `gpu` feature, and otherwise, which is much slower,
//! on one CPU thread per degree. `MILNOR_CUDA_DEVICE` chooses the GPU by number, and with
//! `MILNOR_CUDA_DISABLE` set none is used. The `logging` feature reports each finished degree.
//!
//! See [`ext::nassau::motivic::Resolution`] for the method. The program panics if a check of the
//! ranks or of $d^2 = 0$ fails.
//!
//! # Output
//! Generators are counted from 0 in each bidegree `(s, t)`, where `s` is the filtration and `t`
//! the internal degree. There are four kinds of lines.
//!
//! - `s t n`: there are `n` generators in `(s, t)`.
//! - `G s t k w`: generator `k` of `(s, t)` has weight `w`.
//! - `D s t k j p`: its differential contains $\tau^p g_j$, where $g_j$ is generator `j` of
//!   `(s - 1, t)`.
//! - `H i s t k j p`: its differential contains $\tau^p Sq^{2^i} g_j$, where $g_j$ is generator `j`
//!   of `(s - 1, t - 2^i)`.
//!
//! The cohomology of the complex dual to the `D` lines is `Ext` over $\mathbb{F}_2[\tau]$, and the
//! `H` lines give the products by $h_i$ on it. The script `cmot_table.py` next to this file
//! computes both.

#[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
fn main() -> anyhow::Result<()> {
    use std::{
        env::VarError,
        fs::{File, OpenOptions},
        io::Write,
    };

    use anyhow::Context;
    use ext::nassau::motivic::Resolution;

    /// The number of degrees to compute at once if `CMOT_WORKERS` is not set.
    const DEFAULT_WORKERS: usize = 6;

    ext::utils::init_logging()?;

    let mut args = std::env::args_os().skip(1);
    let max_degree = args
        .next()
        .and_then(|t| t.to_str()?.parse().ok())
        .context("usage: cmot T [FILE], with a degree T")?;
    let file: File = match args.next() {
        Some(path) => OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?,
        None => tempfile::tempfile()?,
    };
    anyhow::ensure!(args.next().is_none(), "usage: cmot T [FILE]");
    let workers = match std::env::var("CMOT_WORKERS") {
        Ok(workers) => workers
            .parse()
            .context("CMOT_WORKERS must be the number of degrees to compute at once")?,
        Err(VarError::NotPresent) => DEFAULT_WORKERS,
        Err(e) => return Err(e).context("CMOT_WORKERS"),
    };

    let resolution = Resolution::compute(max_degree, file, workers)?;

    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for s in 0..=max_degree {
        let mut num_gens = vec![0; max_degree as usize + 1];
        for (g, weight) in resolution.generators(s) {
            let (t, k) = (g.t(), g.idx());
            num_gens[t as usize] += 1;
            writeln!(out, "G {s} {t} {k} {weight}")?;
            for term in resolution.indecomposable_terms(g) {
                let (j, p) = (term.target.idx(), term.tau_exponent);
                match term.square {
                    None => writeln!(out, "D {s} {t} {k} {j} {p}")?,
                    Some(i) => writeln!(out, "H {i} {s} {t} {k} {j} {p}")?,
                }
            }
        }
        for (t, n) in num_gens.iter().enumerate().filter(|(_, n)| **n > 0) {
            writeln!(out, "{s} {t} {n}")?;
        }
    }
    out.flush()?;
    Ok(())
}

/// The save file is mapped into a large part of the address space and read in place.
#[cfg(not(all(unix, target_endian = "little", target_pointer_width = "64")))]
fn main() {
    eprintln!("This example needs a 64-bit little-endian Unix system");
}
