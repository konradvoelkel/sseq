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
    append: Mutex<()>,
}

impl Store {
    /// Open the file, and return it with the generators stored in it, as pairs with their `s`, and
    /// the last degree that is complete. What was stored of later degrees is dropped. Fails if another
    /// store has the file open.
    pub(super) fn open(mut file: File) -> anyhow::Result<(Self, Vec<(usize, Generator)>, i32)> {
        file.try_lock()
            .context("locking the save file, which another process may use")?;
        let (generators, len, degree) = read_records(&file).context("reading the save file")?;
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
            append: Mutex::new(()),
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
        let _guard = self.append.lock().unwrap();
        let end = self.len.load(Ordering::Relaxed) + record.len() as u64;
        anyhow::ensure!(end <= MAX_FILE_BYTES as u64, "the save file is too large");
        (&self.file)
            .write_all(record)
            .context("writing to the save file")?;
        Ok(self.len.fetch_add(record.len() as u64, Ordering::Release))
    }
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
fn read_records(file: &File) -> std::io::Result<(Vec<(usize, Generator)>, u64, i32)> {
    let total = file.metadata()?.len();
    let mut file = BufReader::new(file);
    file.seek(SeekFrom::Start(0))?;
    let (mut complete, mut len, mut last_degree) = (vec![], 0, 0);
    // The generators of degrees whose marker has not come yet.
    let mut pending: Vec<(usize, Generator)> = vec![];
    // An incomplete record is what an interrupted process leaves, and ends the file.
    while let Some(s) = read_word(&mut file)? {
        let Some(degree) = read_word(&mut file)? else {
            break;
        };
        if s != MARKER {
            let Some(generator) = read_generator(&mut file, degree as i32, total)? else {
                break;
            };
            pending.push((s as usize, generator));
        } else if degree == NEW_SESSION {
            pending.clear();
        } else {
            last_degree = degree as i32;
            complete.extend(pending.extract_if(.., |(_, g)| g.degree <= last_degree));
            len = file.stream_position()?;
        }
    }
    Ok((complete, len, last_degree))
}

/// Read the rest of the record of a generator, or `None` if it goes past `total`, the end of the
/// file.
fn read_generator(
    file: &mut BufReader<&File>,
    degree: i32,
    total: u64,
) -> std::io::Result<Option<Generator>> {
    let (Some(weight), Some(num_blocks)) = (read_word(file)?, read_word(file)?) else {
        return Ok(None);
    };
    let mut differential = vec![];
    for _ in 0..num_blocks {
        let (Some(target), Some(mod_tau), Some(multiples)) =
            (read_word(file)?, read_word(file)?, read_word(file)?)
        else {
            return Ok(None);
        };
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
        store.finish_degree(7).unwrap();
        drop(store);

        let (store, generators, degree) = Store::open(file).unwrap();
        assert_eq!((generators.len(), generators[0].0, degree), (1, 2, 7));
        check(&store, &generators[0].1);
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

    /// Generators of incomplete degrees are dropped, whether or not a later session finished them.
    #[test]
    fn incomplete_degrees_are_dropped() {
        let file = tempfile::tempfile().unwrap();
        let open = || Store::open(file.try_clone().unwrap()).unwrap();
        let degrees =
            |found: &[(usize, Generator)]| found.iter().map(|(_, g)| g.degree).collect::<Vec<_>>();

        let (store, ..) = open();
        store.push_generator(1, 1, 0, differential()).unwrap();
        store.push_generator(1, 2, 0, differential()).unwrap();
        store.finish_degree(1).unwrap();
        store.push_generator(2, 2, 0, differential()).unwrap();
        drop(store);

        let (store, found, degree) = open();
        assert_eq!((degrees(&found), degree), (vec![1], 1));
        store.push_generator(1, 2, 0, differential()).unwrap();
        store.finish_degree(2).unwrap();
        // The beginning of a record.
        store.append(&words(&[1, 3, 0])).unwrap();
        drop(store);

        let (_, found, degree) = open();
        assert_eq!((degrees(&found), degree), (vec![1, 2], 2));
    }
}
