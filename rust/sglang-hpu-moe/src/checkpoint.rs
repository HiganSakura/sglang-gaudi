//! The checkpoint's routed experts, read in place from its safetensors shards.
//!
//! One read-only mapping per shard, as `prepared_load.MappedShards` does on the Python side: the page cache is the RAM
//! tier, and the serving process keeps the expert ranges locked in it (SERVING_PERFORMANCE.md 665).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::{Advice, Mmap, MmapMut};

use crate::mxfp4::{Expert, GROUP, Matrix};

pub struct Checkpoint {
    root: PathBuf,
    index: HashMap<String, String>,
    shards: HashMap<String, (Mmap, usize, serde_json::Value)>,
}

impl Checkpoint {
    pub fn open(root: impl AsRef<Path>) -> std::io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        let text = std::fs::read_to_string(root.join("model.safetensors.index.json"))?;
        let parsed: serde_json::Value = serde_json::from_str(&text).map_err(std::io::Error::other)?;
        let index = parsed["weight_map"]
            .as_object()
            .ok_or_else(|| std::io::Error::other("index has no weight_map"))?
            .iter()
            .map(|(name, file)| (name.clone(), file.as_str().unwrap_or_default().to_string()))
            .collect();
        Ok(Self { root, index, shards: HashMap::new() })
    }

    /// The checkpoint's `config.json`.
    pub fn config(&self) -> std::io::Result<serde_json::Value> {
        let text = std::fs::read_to_string(self.root.join("config.json"))?;
        serde_json::from_str(&text).map_err(std::io::Error::other)
    }

    /// `(intermediate, hidden)` of a routed expert, read from layer `layer`'s expert 0 `w1` header (packed two a byte).
    pub fn expert_shape(&self, layer: usize) -> (usize, usize) {
        let name = format!("layers.{layer}.ffn.experts.0.w1.weight");
        let file = self.index.get(&name).unwrap_or_else(|| panic!("{name} is not in the checkpoint"));
        let (_, _, header) = self.shards.get(file).unwrap_or_else(|| panic!("{file} is not mapped"));
        let shape = &header[&name]["shape"];
        (shape[0].as_u64().unwrap() as usize, 2 * shape[1].as_u64().unwrap() as usize)
    }

    /// Map every shard that holds a routed expert of these layers, so later lookups borrow immutably.
    pub fn map_layers(&mut self, layers: impl IntoIterator<Item = usize>) -> std::io::Result<()> {
        let mut files: Vec<String> = Vec::new();
        for layer in layers {
            let prefix = format!("layers.{layer}.ffn.experts.");
            files.extend(self.index.iter().filter(|(n, _)| n.starts_with(&prefix)).map(|(_, f)| f.clone()));
        }
        files.sort();
        files.dedup();
        for file in files {
            if self.shards.contains_key(&file) {
                continue;
            }
            let handle = File::open(self.root.join(&file))?;
            // SAFETY: the checkpoint is read-only for the life of the process; nothing truncates it.
            let map = unsafe { Mmap::map(&handle)? };
            let header_len = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
            let header: serde_json::Value =
                serde_json::from_slice(&map[8..8 + header_len]).map_err(std::io::Error::other)?;
            self.shards.insert(file, (map, 8 + header_len, header));
        }
        Ok(())
    }

    /// Fill every mapped shard's page tables from the page cache (`MADV_POPULATE_READ`). A first read of an expert
    /// through an unpopulated mapping takes a fault every 4 KB page: 0.67 ms an expert against 0.24 ms populated.
    pub fn populate(&self) -> std::io::Result<()> {
        for (map, _, _) in self.shards.values() {
            map.advise(Advice::PopulateRead)?;
        }
        Ok(())
    }

    fn tensor(&self, name: &str) -> &[u8] {
        let file = self.index.get(name).unwrap_or_else(|| panic!("{name} is not in the checkpoint"));
        let (map, base, header) = self.shards.get(file).unwrap_or_else(|| panic!("{file} is not mapped"));
        let offsets = &header[name]["data_offsets"];
        let (begin, end) = (offsets[0].as_u64().unwrap() as usize, offsets[1].as_u64().unwrap() as usize);
        &map[base + begin..base + end]
    }

    fn matrix(&self, layer: usize, expert: usize, projection: &str, rows: usize, cols: usize) -> Matrix<'_> {
        let prefix = format!("layers.{layer}.ffn.experts.{expert}.{projection}");
        Matrix::new(self.tensor(&format!("{prefix}.weight")), self.tensor(&format!("{prefix}.scale")), rows, cols)
    }

    /// One routed expert of DeepSeek-V4.1-Flash-1017: hidden 5120, intermediate 2304.
    pub fn expert(&self, layer: usize, expert: usize, hidden: usize, inter: usize) -> Expert<'_> {
        Expert {
            gate: self.matrix(layer, expert, "w1", inter, hidden),
            up: self.matrix(layer, expert, "w3", inter, hidden),
            down: self.matrix(layer, expert, "w2", hidden, inter),
        }
    }

    /// Copies of these experts in memory this process owns, on 2 MB pages when the kernel grants them (the host's
    /// transparent huge pages are `madvise`), first touched by the copying thread.
    pub fn copy_experts(&self, layer: usize, experts: &[usize], hidden: usize, inter: usize) -> std::io::Result<OwnedExperts> {
        let sources: Vec<Expert<'_>> = experts.iter().map(|&e| self.expert(layer, e, hidden, inter)).collect();
        let bytes: usize = sources.iter().map(expert_bytes).sum();
        let mut map = MmapMut::map_anon(bytes)?;
        map.advise(Advice::HugePage)?;
        let mut offset = 0;
        for expert in &sources {
            for matrix in [&expert.gate, &expert.up, &expert.down] {
                for part in [matrix.packed, matrix.scales] {
                    map[offset..offset + part.len()].copy_from_slice(part);
                    offset += part.len();
                }
            }
        }
        Ok(OwnedExperts { map, count: experts.len(), hidden, inter })
    }
}

fn expert_bytes(expert: &Expert) -> usize {
    [&expert.gate, &expert.up, &expert.down].iter().map(|m| m.packed.len() + m.scales.len()).sum()
}

/// Experts copied out of the checkpoint, in the order `Checkpoint::copy_experts` was given.
pub struct OwnedExperts {
    map: MmapMut,
    count: usize,
    hidden: usize,
    inter: usize,
}

impl OwnedExperts {
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn expert(&self, index: usize) -> Expert<'_> {
        let (hidden, inter) = (self.hidden, self.inter);
        let shapes = [(inter, hidden), (inter, hidden), (hidden, inter)];
        let per_expert: usize = shapes.iter().map(|&(r, c)| r * c / 2 + r * c / GROUP).sum();
        let mut offset = index * per_expert;
        let mut take = |rows: usize, cols: usize| {
            let packed = &self.map[offset..offset + rows * cols / 2];
            offset += rows * cols / 2;
            let scales = &self.map[offset..offset + rows * cols / GROUP];
            offset += rows * cols / GROUP;
            Matrix::new(packed, scales, rows, cols)
        };
        Expert { gate: take(inter, hidden), up: take(inter, hidden), down: take(hidden, inter) }
    }
}
