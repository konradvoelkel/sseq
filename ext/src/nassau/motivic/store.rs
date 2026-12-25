//! The file of a [`Resolution`](super::Resolution): the lifted differentials of its generators.

use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom, Write},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::Context;
use memmap2::{MmapOptions, MmapRaw};

use super::MAX_DEGREE;

/// The address space reserved for the file, which bounds its size.
const MAX_FILE_BYTES: usize = 1 << 42;

/// Takes the place of `s` in the records that are not generators.
const MARKER: u32 = u32::MAX;

/// Takes the place of `t` in the marker of a new session.
const NEW_SESSION: u32 = u32::MAX;

/// Which terms of a lifted differential to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Terms {
    /// Those without a power of $\tau$: the differential over $A_C/\tau$.
    ModTau,
    /// All of them.
    Lifted,
}

/// The part of a lifted differential that lies on one generator of the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Block {
    /// The generator, by its position in the target.
    pub(super) target: u32,
    /// The number of terms without a power of $\tau$, which come first, and of the others.
    mod_tau: u32,
    multiples: u32,
    /// The position of the terms in the file.
    position: u64,
}

impl Block {
    /// The number of terms.
    pub(super) fn len(&self, terms: Terms) -> usize {
        match terms {
            Terms::ModTau => self.mod_tau as usize,
            Terms::Lifted => self.mod_tau as usize + self.multiples as usize,
        }
    }
}

/// A generator and its lifted differential.
#[derive(Clone, Debug)]
pub(super) struct Generator {
    /// The internal degree.
    pub(super) degree: i32,
    /// The motivic weight.
    pub(super) weight: i32,
    /// The differential, in order of the targets.
    pub(super) differential: Vec<Block>,
}

/// The terms of one [`Block`] before they are stored: indices of operations.
#[derive(Clone, Debug, Default)]
pub(super) struct NewBlock {
    pub(super) mod_tau: Vec<u16>,
    pub(super) multiples: Vec<u16>,
}

/// The file, a sequence of records that only grows.
///
/// A generator is stored as the `u32`s `s`, `t`, its weight and the number of its blocks, then for
/// each [`Block`] the `u32`s `target`, `mod_tau` and `multiples` and the terms, as `u16`s. When
/// all generators of degree `t` are stored, the `u32`s [`MARKER`] and `t` follow. Degrees overlap,
/// so generators of later degrees may come before that; a process that continues the file computes
/// them again, and writes [`MARKER`] and [`NEW_SESSION`] first to void them. All numbers are
/// little-endian.
///
/// The terms, by far the largest part of a resolution, are read through a memory map and leave the
/// memory they take to the page cache.
pub(super) struct Store {
    file: File,
    map: MmapRaw,
    /// The bytes written so far.
    len: AtomicU64,
    /// Whether an earlier write failed. What it left behind has no place in the format, so nothing
    /// may follow it.
    failed: Mutex<bool>,
}

impl Store {
    /// Open the file, and return it with the generators stored in it, as pairs with their `s`, and
    /// the last degree that is complete. What was stored of later degrees is dropped.
    ///
    /// # Errors
    ///
    /// If another store has the file open, if a record is damaged, or if the file is not empty and
    /// does not have a complete degree, and so is probably not from a store. The file is then left
    /// as it is. Damage to the terms themselves is not noticed.
    pub(super) fn open(mut file: File) -> anyhow::Result<(Self, Vec<(usize, Generator)>, i32)> {
        file.try_lock()
            .context("locking the save file, which another process may use")?;
        let (generators, len, degree) = read_records(&file).context("reading the save file")?;
        anyhow::ensure!(
            len > 0 || is_new(&file)?,
            "the file has no complete degree of a resolution; if it is a save file, delete it"
        );
        file.set_len(len)?;
        file.seek(SeekFrom::Start(len))?;
        let map = MmapOptions::new()
            .len(MAX_FILE_BYTES)
            .map_raw_read_only(&file)
            .context("mapping the save file")?;
        let store = Self {
            file,
            map,
            len: AtomicU64::new(len),
            failed: Mutex::new(false),
        };
        if len > 0 {
            store.append(&words(&[MARKER, NEW_SESSION]))?;
        }
        Ok((store, generators, degree))
    }

    /// The terms of a block, as indices of operations.
    pub(super) fn terms(&self, block: &Block, terms: Terms) -> &[u16] {
        let n = block.len(terms);
        let end = block.position + (n * size_of::<u16>()) as u64;
        assert!(end <= self.len.load(Ordering::Acquire) && block.position.is_multiple_of(2));
        // SAFETY: the range was written before `len` was raised past it, is never written again,
        // and lies inside the file, which this process does not shorten once it is mapped. The map
        // starts at a page boundary, so the even position is aligned for `u16`.
        unsafe {
            let start = self.map.as_ptr().add(block.position as usize);
            std::slice::from_raw_parts(start.cast(), n)
        }
    }

    /// Store a generator of homological degree `s`. `differential` has the targets in order.
    pub(super) fn push_generator(
        &self,
        s: usize,
        degree: i32,
        weight: i32,
        differential: impl ExactSizeIterator<Item = (u32, NewBlock)>,
    ) -> anyhow::Result<Generator> {
        let mut record = words(&[
            s as u32,
            degree as u32,
            weight as u32,
            differential.len() as u32,
        ]);
        let mut blocks: Vec<Block> = differential
            .map(|(target, new)| {
                let (mod_tau, multiples) = (new.mod_tau.len() as u32, new.multiples.len() as u32);
                record.extend(words(&[target, mod_tau, multiples]));
                let position = record.len() as u64;
                let terms = new.mod_tau.iter().chain(&new.multiples);
                record.extend(terms.flat_map(|term| term.to_le_bytes()));
                Block {
                    target,
                    mod_tau,
                    multiples,
                    position,
                }
            })
            .collect();
        let start = self.append(&record)?;
        for block in &mut blocks {
            block.position += start;
        }
        Ok(Generator {
            degree,
            weight,
            differential: blocks,
        })
    }

    /// Record that all generators of the given degree are stored, and wait until they are on disk.
    pub(super) fn finish_degree(&self, degree: i32) -> anyhow::Result<()> {
        self.file.sync_data()?;
        self.append(&words(&[MARKER, degree as u32]))?;
        self.file.sync_data()?;
        Ok(())
    }

    /// Append a record and return its position.
    fn append(&self, record: &[u8]) -> anyhow::Result<u64> {
        let mut failed = self.failed.lock().unwrap();
        anyhow::ensure!(!*failed, "an earlier write to the save file failed");
        let end = self.len.load(Ordering::Relaxed) + record.len() as u64;
        anyhow::ensure!(end <= MAX_FILE_BYTES as u64, "the save file is too large");
        *failed = true;
        (&self.file)
            .write_all(record)
            .context("writing to the save file")?;
        *failed = false;
        Ok(self.len.fetch_add(record.len() as u64, Ordering::Release))
    }
}

/// Whether the file is empty or has at most the generator of degree 0, a record of zeros.
fn is_new(mut file: &File) -> std::io::Result<bool> {
    let mut start = vec![];
    file.seek(SeekFrom::Start(0))?;
    let zero = words(&[0; 4]);
    file.take(zero.len() as u64 + 1).read_to_end(&mut start)?;
    Ok(zero.starts_with(&start))
}

/// The bytes of the given numbers.
fn words(numbers: &[u32]) -> Vec<u8> {
    numbers.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Read the next number, or `None` at the end of the file.
fn read_word(file: &mut impl Read) -> std::io::Result<Option<u32>> {
    let mut bytes = [0; 4];
    match file.read_exact(&mut bytes) {
        Ok(()) => Ok(Some(u32::from_le_bytes(bytes))),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(e),
    }
}

/// The generators of all complete degrees, the length of the file up to the marker of the last of
/// them, and that degree.
///
/// An incomplete record at the end is what an interrupted process leaves. A record that no process
/// writes is an error.
fn read_records(file: &File) -> anyhow::Result<(Vec<(usize, Generator)>, u64, i32)> {
    let total = file.metadata()?.len();
    let mut file = BufReader::new(file);
    file.seek(SeekFrom::Start(0))?;
    let (mut complete, mut len, mut last_degree) = (vec![], 0, 0);
    // The generators of degrees whose marker has not come yet.
    let mut pending: Vec<(usize, Generator)> = vec![];
    // The number of generators read for each `s`.
    let mut counts: Vec<u32> = vec![];
    while let Some(s) = read_word(&mut file)? {
        let Some(degree) = read_word(&mut file)? else {
            break;
        };
        if s != MARKER {
            let position = file.stream_position()?;
            let s_max = (counts.len() as u32).min(degree);
            anyhow::ensure!(
                s <= s_max && degree <= MAX_DEGREE as u32,
                "the record before byte {position} is damaged"
            );
            let num_targets = if s == 0 { 0 } else { counts[s as usize - 1] };
            let Some(generator) = read_generator(&mut file, degree as i32, num_targets, total)?
            else {
                break;
            };
            if s as usize == counts.len() {
                counts.push(0);
            }
            counts[s as usize] += 1;
            pending.push((s as usize, generator));
        } else if degree == NEW_SESSION {
            for (s, _) in pending.drain(..) {
                counts[s] -= 1;
            }
        } else {
            anyhow::ensure!(
                degree == last_degree as u32 + 1,
                "degree {degree} is marked as complete after degree {last_degree}"
            );
            last_degree = degree as i32;
            complete.extend(pending.extract_if(.., |(_, g)| g.degree <= last_degree));
            len = file.stream_position()?;
        }
    }
    Ok((complete, len, last_degree))
}

/// Read the rest of the record of a generator, or `None` if it goes past `total`, the end of the
/// file. The differential must have targets below `num_targets`, in order.
fn read_generator(
    file: &mut BufReader<&File>,
    degree: i32,
    num_targets: u32,
    total: u64,
) -> anyhow::Result<Option<Generator>> {
    let (Some(weight), Some(num_blocks)) = (read_word(file)?, read_word(file)?) else {
        return Ok(None);
    };
    let start = file.stream_position()?;
    let damaged = || anyhow::anyhow!("the record at byte {start} is damaged");
    anyhow::ensure!(num_blocks <= num_targets, damaged());
    let mut differential: Vec<Block> = Vec::with_capacity(num_blocks as usize);
    for _ in 0..num_blocks {
        let (Some(target), Some(mod_tau), Some(multiples)) =
            (read_word(file)?, read_word(file)?, read_word(file)?)
        else {
            return Ok(None);
        };
        let in_order = differential.last().is_none_or(|b| b.target < target);
        let num_terms = u64::from(mod_tau) + u64::from(multiples);
        anyhow::ensure!(
            in_order && target < num_targets && (1..=1 << u16::BITS).contains(&num_terms),
            damaged()
        );
        let position = file.stream_position()?;
        let block = Block {
            target,
            mod_tau,
            multiples,
            position,
        };
        let bytes = (block.len(Terms::Lifted) * size_of::<u16>()) as i64;
        if position + bytes as u64 > total {
            return Ok(None);
        }
        file.seek_relative(bytes)?;
        differential.push(block);
    }
    Ok(Some(Generator {
        degree,
        weight: weight as i32,
        differential,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Store a generator whose differential is one term on generator 0, or zero if `s` is 0.
    fn push(store: &Store, s: usize, degree: i32) {
        let block = NewBlock {
            mod_tau: vec![1],
            multiples: vec![],
        };
        let differential = vec![(0, block); s.min(1)];
        store
            .push_generator(s, degree, 0, differential.into_iter())
            .unwrap();
    }

    fn contents(mut file: &File) -> Vec<u8> {
        let mut contents = vec![];
        file.rewind().unwrap();
        file.read_to_end(&mut contents).unwrap();
        contents
    }

    /// A differential with two blocks.
    fn differential() -> impl ExactSizeIterator<Item = (u32, NewBlock)> {
        let block = |mod_tau: &[u16], multiples: &[u16]| NewBlock {
            mod_tau: mod_tau.to_vec(),
            multiples: multiples.to_vec(),
        };
        vec![(0, block(&[1, 5], &[2])), (3, block(&[], &[0, 65535]))].into_iter()
    }

    #[test]
    fn terms_are_read_back() {
        let file = tempfile::tempfile().unwrap();
        let (store, generators, degree) = Store::open(file.try_clone().unwrap()).unwrap();
        assert!(generators.is_empty());
        assert_eq!(degree, 0);
        push(&store, 0, 0);
        for degree in 1..=4 {
            push(&store, 1, degree);
        }
        let g = store.push_generator(2, 7, 3, differential()).unwrap();
        let check = |store: &Store, g: &Generator| {
            assert_eq!((g.degree, g.weight), (7, 3));
            let [a, b] = &g.differential[..] else {
                panic!("expected two blocks");
            };
            assert_eq!((a.target, b.target), (0, 3));
            assert_eq!(store.terms(a, Terms::ModTau), [1, 5]);
            assert_eq!(store.terms(a, Terms::Lifted), [1, 5, 2]);
            assert!(store.terms(b, Terms::ModTau).is_empty());
            assert_eq!(store.terms(b, Terms::Lifted), [0, 65535]);
        };
        check(&store, &g);
        for degree in 1..=7 {
            store.finish_degree(degree).unwrap();
        }
        drop(store);

        let (store, generators, degree) = Store::open(file).unwrap();
        assert_eq!((generators.len(), generators[5].0, degree), (6, 2, 7));
        check(&store, &generators[5].1);
    }

    /// Two resolutions cannot write to the same file.
    #[test]
    fn file_is_locked() {
        let path = tempfile::NamedTempFile::new().unwrap();
        let open = || File::options().read(true).write(true).open(&path).unwrap();
        let store = Store::open(open()).unwrap();
        assert!(Store::open(open()).is_err());
        drop(store);
        assert!(Store::open(open()).is_ok());
    }

    /// A file that is not from a store is not changed.
    #[test]
    fn other_files_are_refused() {
        for contents in [&b"Dear diary"[..], &[0; 40000], &[255; 7]] {
            let mut file = tempfile::tempfile().unwrap();
            file.write_all(contents).unwrap();
            assert!(Store::open(file.try_clone().unwrap()).is_err());
            assert_eq!(self::contents(&file), contents);
        }
    }

    /// If a record before the last complete degree is damaged, the degrees after it are not lost.
    #[test]
    fn damaged_files_are_refused() {
        let file = tempfile::tempfile().unwrap();
        let (store, ..) = Store::open(file.try_clone().unwrap()).unwrap();
        push(&store, 0, 0);
        for degree in 1..=3 {
            push(&store, 1, degree);
            store.finish_degree(degree).unwrap();
        }
        drop(store);
        let intact = contents(&file);
        // The record of degree 1 follows that of degree 0, which has four numbers. These are its
        // `s`, its degree, the number of its blocks, and the target and number of terms of one.
        for word in [4, 5, 7, 8, 9] {
            let mut damaged = intact.clone();
            damaged[4 * word + 2] = 0x7f;
            let mut file = tempfile::tempfile().unwrap();
            file.write_all(&damaged).unwrap();
            assert!(Store::open(file.try_clone().unwrap()).is_err(), "{word}");
            assert_eq!(contents(&file), damaged);
        }
    }

    /// A store that has only the generator of degree 0 can be opened again.
    #[test]
    fn degree_0_is_new() {
        let file = tempfile::tempfile().unwrap();
        for _ in 0..2 {
            let (store, generators, _) = Store::open(file.try_clone().unwrap()).unwrap();
            assert!(generators.is_empty());
            store.push_generator(0, 0, 0, std::iter::empty()).unwrap();
        }
    }

    /// After a failed write nothing is written.
    #[test]
    fn failed_writes_are_final() {
        let path = tempfile::NamedTempFile::new().unwrap();
        let (mut store, ..) = Store::open(path.reopen().unwrap()).unwrap();
        let writable = std::mem::replace(&mut store.file, File::open(&path).unwrap());
        assert!(store.push_generator(0, 0, 0, std::iter::empty()).is_err());
        store.file = writable;
        assert!(store.finish_degree(1).is_err());
        assert_eq!(path.as_file().metadata().unwrap().len(), 0);
    }

    /// Generators of incomplete degrees are dropped, whether or not a later session finished them.
    #[test]
    fn incomplete_degrees_are_dropped() {
        let file = tempfile::tempfile().unwrap();
        let open = || Store::open(file.try_clone().unwrap()).unwrap();
        let degrees =
            |found: &[(usize, Generator)]| found.iter().map(|(_, g)| g.degree).collect::<Vec<_>>();

        let (store, ..) = open();
        push(&store, 0, 0);
        push(&store, 1, 1);
        push(&store, 1, 2);
        store.finish_degree(1).unwrap();
        push(&store, 2, 2);
        drop(store);

        let (store, found, degree) = open();
        assert_eq!((degrees(&found), degree), (vec![0, 1], 1));
        push(&store, 1, 2);
        store.finish_degree(2).unwrap();
        // The beginning of a record.
        store.append(&words(&[1, 3, 0])).unwrap();
        drop(store);

        let (_, found, degree) = open();
        assert_eq!((degrees(&found), degree), (vec![0, 1, 2], 2));
    }
}
