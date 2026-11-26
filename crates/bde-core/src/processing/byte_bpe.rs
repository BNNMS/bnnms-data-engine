use super::Error;
use serde::Deserialize;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

mod python_unicode;

const FIRST_MERGE: u32 = 259;
const MAX_DECODE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    kind: String,
    alphabet: String,
    merges: Vec<(u32, u32)>,
}

/// Byte-level BPE as serialized by the M108 training codec.
pub struct ByteBpe {
    merges: Vec<(u32, u32)>,
    ranks: HashMap<(u32, u32), u32>,
    lengths: Vec<usize>,
}

impl ByteBpe {
    pub fn from_bytes(json: &[u8]) -> Result<Self, Error> {
        let artifact: Artifact = serde_json::from_slice(json)?;
        if artifact.kind != "bpe" || !artifact.alphabet.is_empty() {
            return Err(Error::Invalid(
                "expected a byte BPE artifact with an empty alphabet",
            ));
        }
        let mut ranks = HashMap::with_capacity(artifact.merges.len());
        let mut lengths = vec![1usize; FIRST_MERGE as usize];
        for &(left, right) in &artifact.merges {
            let id = u32::try_from(lengths.len()).map_err(|_| Error::Tokenizer)?;
            if !(3..id).contains(&left) || !(3..id).contains(&right) {
                return Err(Error::Invalid(
                    "byte BPE merge must reference earlier byte or merge IDs",
                ));
            }
            if ranks.insert((left, right), id).is_some() {
                return Err(Error::Invalid("duplicate byte BPE merge"));
            }
            lengths.push(lengths[left as usize].saturating_add(lengths[right as usize]));
        }
        lengths[0] = 0;
        lengths[1] = 0;
        lengths[2] = 3;
        Ok(Self {
            merges: artifact.merges,
            ranks,
            lengths,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tokens(text).map(|(id, _)| id).collect()
    }

    /// Decode strict UTF-8, with a 32 MiB limit on expanded output.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        let len = ids.iter().try_fold(0usize, |len, &id| {
            let size = self
                .lengths
                .get(id as usize)
                .ok_or(Error::Invalid("unknown byte BPE token ID"))?;
            let len = len.saturating_add(*size);
            if len > MAX_DECODE_BYTES {
                return Err(Error::Invalid("byte BPE decoded output exceeds 32 MiB"));
            }
            Ok(len)
        })?;
        let mut bytes = Vec::with_capacity(len);
        let mut pending = Vec::new();
        for &id in ids {
            pending.push(id);
            while let Some(id) = pending.pop() {
                match id {
                    0 | 1 => {}
                    2 => bytes.extend_from_slice("�".as_bytes()),
                    3..FIRST_MERGE => bytes.push((id - 3) as u8),
                    _ => {
                        let (left, right) = self.merges[(id - FIRST_MERGE) as usize];
                        pending.extend([right, left]);
                    }
                }
            }
        }
        String::from_utf8(bytes).map_err(|_| Error::Invalid("byte BPE decoded output is not UTF-8"))
    }

    pub(super) fn tokens<'a>(&'a self, text: &'a str) -> impl Iterator<Item = (u32, usize)> + 'a {
        let mut chars = text.char_indices().peekable();
        let mut nodes = Vec::new();
        let mut queue = BinaryHeap::new();
        let mut piece_start = 0;
        let mut node = 0;
        std::iter::from_fn(move || {
            if node == nodes.len() {
                let (start, first) = chars.next()?;
                let class = python_unicode::class(first);
                let mut end = start + first.len_utf8();
                while class != 0
                    && chars
                        .peek()
                        .is_some_and(|&(_, c)| python_unicode::class(c) == class)
                {
                    let (offset, c) = chars.next().expect("peeked character");
                    end = offset + c.len_utf8();
                }
                piece_start = start;
                node = 0;
                self.merge_piece(&text.as_bytes()[start..end], &mut nodes, &mut queue);
            }
            let (id, _, next) = nodes[node];
            let offset = piece_start + node;
            node = next;
            Some((id, offset))
        })
    }

    fn merge_piece(
        &self,
        bytes: &[u8],
        nodes: &mut Vec<(u32, usize, usize)>,
        queue: &mut BinaryHeap<Reverse<(u32, usize)>>,
    ) {
        nodes.clear();
        // Each node keeps its token ID and the indices of its live neighbors.
        nodes.extend(
            bytes
                .iter()
                .enumerate()
                .map(|(i, &byte)| (u32::from(byte) + 3, i.wrapping_sub(1), i + 1)),
        );
        let rank = |nodes: &[(u32, usize, usize)], left: usize| {
            let &(id, _, right) = nodes.get(left)?;
            self.ranks.get(&(id, nodes.get(right)?.0)).copied()
        };
        for left in 0..nodes.len() - 1 {
            if let Some(id) = rank(nodes, left) {
                queue.push(Reverse((id, left)));
            }
        }
        // A merge creates only higher-ranked candidates. Leftmost tie-breaking
        // therefore applies each pair in the reference's non-overlapping order.
        while let Some(Reverse((id, left))) = queue.pop() {
            if nodes[left].0 == 0 || rank(nodes, left) != Some(id) {
                continue;
            }
            let (_, previous, right) = nodes[left];
            let next = nodes[right].2;
            nodes[right].0 = 0;
            nodes[left] = (id, previous, next);
            if let Some(node) = nodes.get_mut(next) {
                node.1 = left;
            }
            for neighbor in [previous, left] {
                if let Some(id) = rank(nodes, neighbor) {
                    queue.push(Reverse((id, neighbor)));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranked_merges_and_python_boundaries() {
        let codec = ByteBpe::from_bytes(br#"{"kind":"bpe","alphabet":"","merges":[[100,100],[100,101],[259,101],[35,31],[36,36],[100,207],[198,172]]}"#).unwrap();
        assert_eq!(codec.encode("aaaab aaab"), [259, 261, 35, 259, 260]);
        assert_eq!(codec.encode(" \x1c!!"), [262, 36, 36]);
        assert_eq!(codec.encode("a\u{301}é"), [100, 207, 132, 265]);
        assert_eq!(
            codec.tokens("é😀").collect::<Vec<_>>(),
            [(265, 0), (243, 2), (162, 3), (155, 4), (131, 5)]
        );
        assert!(codec.encode("").is_empty());
        assert_eq!(codec.decode(&[0, 1, 2, 198, 172, 265, 1]).unwrap(), "�éé");
        assert!(codec.decode(&[198]).is_err());
        assert!(codec.decode(&[266]).is_err());
    }

    #[test]
    fn rejects_malformed_artifacts() {
        for merges in [
            "[[0,3]]",
            "[[259,3]]",
            "[[3,4],[3,4]]",
            "[[-1,3]]",
            "[[3,4,5]]",
        ] {
            let json = format!(r#"{{"kind":"bpe","alphabet":"","merges":{merges}}}"#);
            assert!(ByteBpe::from_bytes(json.as_bytes()).is_err(), "{merges}");
        }
        assert!(ByteBpe::from_bytes(br#"{"kind":"bpe","alphabet":"a","merges":[]}"#).is_err());
    }
}
