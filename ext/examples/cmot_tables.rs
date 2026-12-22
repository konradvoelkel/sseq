//! Writes tables of `Ext` over the C-motivic Steenrod algebra, for the sphere and the cofiber of
//! $\tau$: classes, the maps between the two, and products.
//!
//! # Usage
//! ```text
//! cargo run --release --no-default-features --features concurrent --example cmot_tables -- T FILE DIRECTORY FACTORS [NAMES]
//! ```
//!
//! `FILE` is a save file of the example `cmot`, and `T` the internal degree to resolve through, at
//! least that of the file. The tables go to `DIRECTORY`, which must not exist. They are described
//! in `CMOT-TABLES.md`. The products are those by all $h_i$ and by the indecomposable classes of
//! internal degree at most `FACTORS`.
//!
//! `NAMES` has names of classes of the sphere, one per line as `stem,filtration,index,name`. The
//! environment variable `CMOT_COMMIT` is copied to the manifest.

#[cfg(all(unix, target_endian = "little", target_pointer_width = "64"))]
fn main() -> anyhow::Result<()> {
    use std::{
        collections::HashMap,
        fs::{File, OpenOptions},
        io::{BufWriter, Write},
        path::Path,
    };

    use anyhow::Context;
    use ext::nassau::motivic::{Resolution, Ring, Tables};
    use sseq::coordinates::Bidegree;

    const USAGE: &str = "usage: cmot_tables T FILE DIRECTORY FACTORS [NAMES]";

    /// The names in a file, by bidegree and index.
    fn read_names(path: &str) -> anyhow::Result<HashMap<(Bidegree, usize), String>> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        let parse = |line: &str| -> anyhow::Result<_> {
            let [stem, filtration, index, name] = line.split(',').collect::<Vec<_>>()[..] else {
                anyhow::bail!("expected stem,filtration,index,name");
            };
            let degree = Bidegree::n_s(stem.parse()?, filtration.parse()?);
            Ok(((degree, index.parse()?), name.to_owned()))
        };
        let lines = text.lines();
        lines
            .map(|line| parse(line).with_context(|| format!("in `{line}`")))
            .collect()
    }

    /// Write one file, and return the number of its rows.
    fn write(
        directory: &Path,
        name: &str,
        table: impl FnOnce(&mut BufWriter<File>) -> std::io::Result<usize>,
    ) -> anyhow::Result<usize> {
        let mut out = BufWriter::new(File::create_new(directory.join(name))?);
        let num_rows = table(&mut out)?;
        out.flush()?;
        Ok(num_rows)
    }

    ext::utils::init_logging()?;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let (max_degree, path, directory, factor_degree, names) = match args.as_slice() {
        [t, path, directory, factors] => (t, path, directory, factors, None),
        [t, path, directory, factors, names] => (t, path, directory, factors, Some(names)),
        _ => anyhow::bail!(USAGE),
    };
    let max_degree: i32 = max_degree.parse().context(USAGE)?;
    let factor_degree: i32 = factor_degree.parse().context(USAGE)?;
    let names = names.map(|path| read_names(path)).transpose()?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .with_context(|| format!("opening {path}"))?;
    let directory = Path::new(directory);
    std::fs::create_dir(directory).with_context(|| format!("creating {}", directory.display()))?;

    let resolution = Resolution::compute(max_degree, file, 1)?;
    let tables = Tables::new(&resolution, factor_degree, names.unwrap_or_default());
    let mut num_rows = serde_json::Map::new();
    let mut add = |name: &str, n: usize| num_rows.insert(name.to_owned(), n.into());
    let t = &tables;
    add(
        "factors.csv",
        write(directory, "factors.csv", |out| t.write_factors(out))?,
    );
    add(
        "sphere.csv",
        write(directory, "sphere.csv", |out| t.write_sphere(out))?,
    );
    add(
        "cofiber.csv",
        write(directory, "cofiber.csv", |out| t.write_cofiber(out))?,
    );
    for (name, ring) in [
        ("map-i.csv", Ring::Sphere),
        ("map-p.csv", Ring::CofiberOfTau),
    ] {
        add(name, write(directory, name, |out| t.write_map(ring, out))?);
    }
    for (name, ring) in [
        ("products-sphere.csv", Ring::Sphere),
        ("products-cofiber.csv", Ring::CofiberOfTau),
    ] {
        add(
            name,
            write(directory, name, |out| t.write_products(ring, out))?,
        );
    }

    // Written last, so that a directory with a manifest is complete.
    let manifest = serde_json::json!({
        "format": 1,
        "program": "cmot_tables",
        "commit": std::env::var("CMOT_COMMIT").ok(),
        "max_degree": max_degree,
        "factor_degree": factor_degree,
        "rows": num_rows,
    });
    let manifest = format!("{}\n", serde_json::to_string_pretty(&manifest)?);
    std::fs::write(directory.join("manifest.json"), manifest)?;
    Ok(())
}

/// The save file is mapped into a large part of the address space and read in place.
#[cfg(not(all(unix, target_endian = "little", target_pointer_width = "64")))]
fn main() {
    eprintln!("This example needs a 64-bit little-endian Unix system");
}
