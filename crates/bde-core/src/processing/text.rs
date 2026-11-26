use super::{ByteBpe, Error, Policy};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

pub enum Tokenizer {
    Unicode,
    ByteBpe(ByteBpe),
    Local(Box<tokenizers::Tokenizer>),
}

impl Tokenizer {
    pub fn load(path: Option<&Path>) -> Result<(Self, String), Error> {
        let Some(path) = path else {
            return Ok((Self::Unicode, "unicode-word-boundaries-v1".into()));
        };
        let mut bytes = Vec::new();
        File::open(path)?
            .take(32 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > 32 * 1024 * 1024 {
            return Err(Error::Invalid("tokenizer JSON exceeds 32 MiB"));
        }
        #[derive(Deserialize)]
        struct Header {
            kind: Option<String>,
        }
        let fingerprint = format!("sha256:{:x}", Sha256::digest(&bytes));
        if serde_json::from_slice::<Header>(&bytes)
            .is_ok_and(|header| header.kind.as_deref() == Some("bpe"))
        {
            return Ok((
                Self::ByteBpe(ByteBpe::from_bytes(&bytes)?),
                format!("m108-byte-bpe-v1:{fingerprint}"),
            ));
        }
        let mut tokenizer =
            tokenizers::Tokenizer::from_bytes(&bytes).map_err(|_| Error::Tokenizer)?;
        if let tokenizers::models::ModelWrapper::BPE(model) = tokenizer.get_model()
            && model.dropout.is_some_and(|dropout| dropout > 0.0)
        {
            return Err(Error::Invalid("tokenizer dropout must be disabled"));
        }
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|_| Error::Tokenizer)?;
        Ok((Self::Local(Box::new(tokenizer)), fingerprint))
    }

    fn offsets(&self, text: &str) -> Result<Vec<usize>, Error> {
        match self {
            Self::ByteBpe(tokenizer) => {
                Ok(tokenizer.tokens(text).map(|(_, start)| start).collect())
            }
            Self::Unicode => Ok(text
                .split_word_bound_indices()
                .filter(|(_, word)| !word.trim().is_empty())
                .map(|(start, _)| start)
                .collect()),
            Self::Local(tokenizer) => Ok(tokenizer
                .encode(text, false)
                .map_err(|_| Error::Tokenizer)?
                .get_offsets()
                .iter()
                .map(|&(start, _)| start)
                .collect()),
        }
    }

    fn count(&self, text: &str) -> Result<usize, Error> {
        match self {
            Self::ByteBpe(tokenizer) => Ok(tokenizer.tokens(text).count()),
            Self::Unicode => Ok(text
                .split_word_bounds()
                .filter(|word| !word.trim().is_empty())
                .count()),
            Self::Local(tokenizer) => Ok(tokenizer
                .encode_fast(text, false)
                .map_err(|_| Error::Tokenizer)?
                .len()),
        }
    }
}

pub struct Chunk {
    pub start: usize,
    pub end: usize,
    pub ordinal: usize,
    pub tokens: usize,
    pub digest: [u8; 32],
    pub simhash: Option<u64>,
}

pub struct Document {
    pub text: String,
    pub chunks: Vec<Chunk>,
    pub filtered: u64,
}

fn normalize(text: &str, policy: &Policy) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut output = String::new();
    for (index, line) in text.split('\n').enumerate() {
        if index != 0 {
            output.push('\n');
        }
        let line = if policy.trim_lines { line.trim() } else { line };
        output.extend(line.nfc().filter(|&character| {
            !policy.strip_controls || !character.is_control() || character == '\t'
        }));
    }
    output
}

pub fn prepare(text: &str, policy: &Policy, tokenizer: &Tokenizer) -> Result<Document, Error> {
    let text = normalize(text, policy);
    let mut chunks = Vec::new();
    let mut filtered = 0;
    let mut ordinal = 0;
    let mut start = 0;
    let mut offsets = tokenizer.offsets(&text)?;
    offsets.sort_unstable();
    let mut paragraph_ends = text
        .match_indices("\n\n")
        .map(|(index, _)| index + 2)
        .peekable();
    while start < text.len() {
        let remaining = &text[start..];
        start += remaining.len() - remaining.trim_start().len();
        if start == text.len() {
            break;
        }
        let first = offsets.partition_point(|&offset| offset < start);
        let stop = |count: usize| {
            let mut end = offsets.get(first + count).copied().unwrap_or(text.len());
            while end > start && !text.is_char_boundary(end) {
                end -= 1;
            }
            end
        };
        let target = stop(policy.target_tokens);
        let limit = stop(policy.max_tokens);
        let mut paragraph = None;
        while paragraph_ends.peek().is_some_and(|&end| end <= target) {
            let end = paragraph_ends.next().expect("checked paragraph boundary");
            if end > start
                && offsets.partition_point(|&offset| offset < end)
                    >= first + policy.target_tokens / 2
            {
                paragraph = Some(end);
            }
        }
        let mut end = paragraph.unwrap_or(if limit == text.len() { limit } else { target });
        if paragraph.is_none()
            && end > start
            && end < text.len()
            && !text[end..].starts_with(char::is_whitespace)
            && !text[..end].ends_with(char::is_whitespace)
            && let Some((boundary, character)) = text[start..end]
                .char_indices()
                .rev()
                .take(64)
                .find(|(_, character)| character.is_whitespace())
        {
            let word_end = start + boundary + character.len_utf8();
            if offsets.partition_point(|&offset| offset < word_end)
                >= first + policy.target_tokens / 2
            {
                end = word_end;
            }
        }
        if end <= start {
            end = start
                + text[start..]
                    .chars()
                    .next()
                    .expect("nonempty remainder")
                    .len_utf8();
        }
        let tokens = loop {
            let candidate = text[start..end].trim_end();
            let count = tokenizer.count(candidate)?;
            if count <= policy.max_tokens {
                break count;
            }
            let length = text[start..end]
                .char_indices()
                .next_back()
                .expect("nonempty candidate")
                .0;
            if length == 0 {
                return Err(Error::Invalid("token budget cannot hold one character"));
            }
            // Re-encoding a slice can alter token boundaries. Halve oversized
            // candidates so pathological tokenizers cannot force quadratic work.
            let mut next = length.min((end - start) / 2);
            while next > 0 && !text.is_char_boundary(start + next) {
                next -= 1;
            }
            end = start + if next == 0 { length } else { next };
        };
        let candidate = text[start..end].trim_end();
        let mut chars = 0;
        let mut letters = 0;
        for character in candidate
            .chars()
            .filter(|character| !character.is_whitespace())
        {
            chars += 1;
            letters += usize::from(character.is_alphabetic());
        }
        if tokens == 0
            || tokens < policy.min_tokens
            || 100 * letters < policy.min_letter_percent * chars
        {
            filtered += 1;
        } else {
            chunks.push(Chunk {
                start,
                end: start + candidate.len(),
                ordinal,
                tokens,
                digest: Sha256::digest(candidate.as_bytes()).into(),
                simhash: (policy.near_distance > 0)
                    .then(|| simhash(candidate))
                    .flatten(),
            });
        }
        ordinal += 1;
        start = end;
    }
    Ok(Document {
        text,
        chunks,
        filtered,
    })
}

fn simhash(text: &str) -> Option<u64> {
    // Stable FNV-1a over lowercase word trigrams, then a bitwise vote.
    let mut words = text.unicode_words().map(|word| {
        word.chars()
            .flat_map(char::to_lowercase)
            .fold(0xcbf29ce484222325_u64, |hash, character| {
                (hash ^ u64::from(character)).wrapping_mul(0x100000001b3)
            })
    });
    let (mut a, mut b) = (words.next()?, words.next()?);
    let mut votes = [0_i32; 64];
    let mut count = 0;
    for c in words {
        let mut hash = a.rotate_left(13) ^ b.rotate_left(29) ^ c;
        hash ^= hash >> 30;
        hash = hash.wrapping_mul(0xbf58476d1ce4e5b9);
        hash ^= hash >> 27;
        hash = hash.wrapping_mul(0x94d049bb133111eb);
        hash ^= hash >> 31;
        for (bit, vote) in votes.iter_mut().enumerate() {
            *vote += if hash & (1 << bit) == 0 { -1 } else { 1 };
        }
        (a, b) = (b, c);
        count += 1;
    }
    (count >= 3).then(|| {
        votes.iter().enumerate().fold(0, |value, (bit, &vote)| {
            value | (u64::from(vote > 0) << bit)
        })
    })
}
