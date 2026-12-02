use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

use fancy_regex::Regex;

use crate::{Error, Result};

const SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const SPLIT_35: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    regex: Regex,
    pieces: Vec<Vec<u8>>,
    bytes: [u32; 256],
    merges: HashMap<(u32, u32), (usize, u32)>,
}

fn unsupported(message: &str) -> Error {
    Error::new("unsupported_tokenizer", message)
}

impl Tokenizer {
    pub fn new(tokens: Vec<&str>, types: Vec<i32>, merges: Vec<&str>) -> Result<Self> {
        Self::with_pattern(tokens, types, merges, SPLIT)
    }

    pub fn qwen35(tokens: Vec<&str>, types: Vec<i32>, merges: Vec<&str>) -> Result<Self> {
        Self::with_pattern(tokens, types, merges, SPLIT_35)
    }

    fn with_pattern(
        tokens: Vec<&str>,
        types: Vec<i32>,
        merges: Vec<&str>,
        pattern: &str,
    ) -> Result<Self> {
        if tokens.len() != types.len() {
            return Err(unsupported("token and type counts differ"));
        }
        let mut inverse = [None; 324];
        let mut next = 256;
        for byte in 0..=255u8 {
            let direct = matches!(byte, 33..=126 | 161..=172 | 174..=255);
            let code = if direct {
                byte as usize
            } else {
                let code = next;
                next += 1;
                code
            };
            inverse[code] = Some(byte);
        }

        let mut bytes = [u32::MAX; 256];
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut ids = HashMap::with_capacity(tokens.len());
        for (id, (token, kind)) in tokens.into_iter().zip(types).enumerate() {
            if kind != 1 {
                pieces.push(Vec::new());
                continue;
            }
            let id = id as u32;
            if ids.insert(token, id).is_some() {
                return Err(unsupported("duplicate ordinary vocabulary token"));
            }
            let piece = token
                .chars()
                .map(|c| {
                    inverse.get(c as usize).copied().flatten().ok_or_else(|| {
                        unsupported("normal vocabulary token contains an unknown byte symbol")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if let [byte] = piece.as_slice() {
                bytes[*byte as usize] = id;
            }
            pieces.push(piece);
        }
        if bytes.contains(&u32::MAX) {
            return Err(unsupported("vocabulary lacks a byte token"));
        }

        let mut merge_table = HashMap::with_capacity(merges.len());
        let mut combined = String::new();
        for (rank, merge) in merges.into_iter().enumerate() {
            let (a, b) = merge
                .split_once(' ')
                .ok_or_else(|| unsupported("invalid BPE merge entry"))?;
            combined.clear();
            combined.push_str(a);
            combined.push_str(b);
            let (Some(&left), Some(&right), Some(&merged)) =
                (ids.get(a), ids.get(b), ids.get(combined.as_str()))
            else {
                return Err(unsupported(
                    "BPE merge does not match the supported vocabulary",
                ));
            };
            if merge_table.insert((left, right), (rank, merged)).is_some() {
                return Err(unsupported("duplicate BPE merge"));
            }
        }
        let regex = Regex::new(pattern).map_err(|e| Error::new("tokenizer_init", e.to_string()))?;
        Ok(Self {
            regex,
            pieces,
            bytes,
            merges: merge_table,
        })
    }

    pub fn encode(&self, prompt: &str, limit: usize) -> Result<Vec<u32>> {
        if prompt.is_empty() || prompt.len() > 65536 {
            return Err(Error::new(
                "invalid_prompt",
                "supply a nonempty UTF-8 prompt of at most 64 KiB",
            ));
        }
        let mut tokens = Vec::with_capacity(prompt.len().min(limit));
        let mut start = 0;
        while start < prompt.len() {
            let m = self
                .regex
                .find_from_pos(prompt, start)
                .ok()
                .flatten()
                .filter(|m| m.start() == start && m.end() > start)
                .ok_or_else(|| {
                    Error::new(
                        "invalid_prompt",
                        "cannot split prompt with the Qwen tokenizer",
                    )
                })?;
            self.encode_part(m.as_str().as_bytes(), &mut tokens, limit)?;
            start = m.end();
        }
        Ok(tokens)
    }

    pub fn piece(&self, token: u32) -> &[u8] {
        self.pieces.get(token as usize).map_or(&[], Vec::as_slice)
    }

    fn encode_part(&self, input: &[u8], output: &mut Vec<u32>, limit: usize) -> Result<()> {
        fn append(output: &mut Vec<u32>, id: u32, limit: usize) -> Result<()> {
            if output.len() >= limit {
                return Err(Error::new(
                    "context_exhausted",
                    "prompt and reserved output exceed the requested context",
                ));
            }
            output.push(id);
            Ok(())
        }
        if let [byte] = input {
            return append(output, self.bytes[*byte as usize], limit);
        }

        #[derive(Clone, Copy)]
        struct Node {
            token: u32,
            left: Option<usize>,
            right: Option<usize>,
            version: usize,
        }
        let mut nodes: Vec<_> = input
            .iter()
            .enumerate()
            .map(|(i, &byte)| Node {
                token: self.bytes[byte as usize],
                left: i.checked_sub(1),
                right: (i + 1 < input.len()).then_some(i + 1),
                version: 0,
            })
            .collect();
        let mut queue = BinaryHeap::new();
        let offer = |i: usize, nodes: &[Node], queue: &mut BinaryHeap<_>| {
            let left = nodes[i];
            if let Some(j) = left.right {
                let right = nodes[j];
                if let Some(&(rank, id)) = self.merges.get(&(left.token, right.token)) {
                    queue.push(Reverse((rank, i, j, left.version, right.version, id)));
                }
            }
        };
        for i in 0..nodes.len() - 1 {
            offer(i, &nodes, &mut queue);
        }
        while let Some(Reverse((_, i, j, l_version, r_version, id))) = queue.pop() {
            let (left, right) = (nodes[i], nodes[j]);
            if left.version != l_version || right.version != r_version || left.right != Some(j) {
                continue;
            }
            nodes[i].token = id;
            nodes[i].right = right.right;
            nodes[i].version += 1;
            nodes[j].version += 1;
            if let Some(next) = right.right {
                nodes[next].left = Some(i);
            }
            if let Some(previous) = left.left {
                offer(previous, &nodes, &mut queue);
            }
            offer(i, &nodes, &mut queue);
        }
        let mut index = Some(0);
        while let Some(i) = index {
            append(output, nodes[i].token, limit)?;
            index = nodes[i].right;
        }
        Ok(())
    }
}
