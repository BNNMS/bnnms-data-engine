use super::{Error, Import};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

const BLOCK: usize = 256 * 1024;

pub(super) struct VerifiedSnapshot {
    input: File,
    hashes: BufReader<File>,
    block: Vec<u8>,
    size: u64,
    position: u64,
    loaded: Option<u64>,
    next_hash: u64,
}

impl VerifiedSnapshot {
    pub(super) fn open(path: &Path, import: &Import) -> Result<Self, Error> {
        let mut input = File::open(path)?;
        let mut hashes = BufWriter::new(tempfile::tempfile_in(
            path.parent().ok_or(Error::Snapshot)?,
        )?);
        let mut full = Sha256::new();
        let mut block = vec![0; BLOCK];
        let size = import.source_bytes;
        if input.metadata()?.len() != size {
            return Err(Error::Snapshot);
        }
        let mut remaining = size;
        while remaining > 0 {
            let count = remaining.min(BLOCK as u64) as usize;
            let bytes = &mut block[..count];
            read_exact(&mut input, bytes)?;
            full.update(&*bytes);
            hashes.write_all(&Sha256::digest(bytes))?;
            remaining -= count as u64;
        }
        if format!("{:x}", full.finalize()) != import.source_sha256 {
            return Err(Error::Snapshot);
        }
        let mut hashes = hashes.into_inner().map_err(|error| error.into_error())?;
        hashes.rewind()?;
        Ok(Self {
            input,
            hashes: BufReader::new(hashes),
            block,
            size,
            position: 0,
            loaded: None,
            next_hash: 0,
        })
    }

    pub(super) fn position(&mut self, offset: u64) -> Result<(), Error> {
        if offset > self.size || self.input.metadata()?.len() != self.size {
            return Err(Error::Snapshot);
        }
        self.position = offset;
        self.loaded = None;
        Ok(())
    }
}

impl Read for VerifiedSnapshot {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() || self.position == self.size {
            return Ok(0);
        }
        let index = self.position / BLOCK as u64;
        let start = index * BLOCK as u64;
        let length = (self.size - start).min(BLOCK as u64) as usize;
        if self.loaded != Some(index) {
            self.loaded = None;
            self.input.seek(SeekFrom::Start(start))?;
            self.input
                .read_exact(&mut self.block[..length])
                .map_err(snapshot_io)?;
            let mut expected = [0; 32];
            if self.next_hash != index {
                self.hashes.seek(SeekFrom::Start(index * 32))?;
            }
            self.hashes.read_exact(&mut expected)?;
            self.next_hash = index + 1;
            if Sha256::digest(&self.block[..length])[..] != expected {
                return Err(io::Error::new(io::ErrorKind::InvalidData, Error::Snapshot));
            }
            self.loaded = Some(index);
        }
        let offset = (self.position - start) as usize;
        let count = output.len().min(length - offset);
        output[..count].copy_from_slice(&self.block[offset..offset + count]);
        self.position += count as u64;
        Ok(count)
    }
}

fn snapshot_io(error: io::Error) -> io::Error {
    if error.kind() == io::ErrorKind::UnexpectedEof {
        io::Error::new(io::ErrorKind::InvalidData, Error::Snapshot)
    } else {
        error
    }
}

fn read_exact(input: &mut File, bytes: &mut [u8]) -> Result<(), Error> {
    match input.read_exact(bytes) {
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Err(Error::Snapshot),
        result => Ok(result?),
    }
}
