//! How the orchestrator splits a model's layers between nodes, from the
//! model's GGUF header alone: no node downloads or loads anything to plan.
//!
//! - The orchestrator reads only the start of the file over HTTP
//!   ([`crate::remote::fetch_header`]): a few MB of a multi-GB file.
//! - [`Profile`] is what the header says each part of the model costs in
//!   memory: the weights of each layer, the weights every slice carries, and
//!   the KV cache of each layer.
//! - [`plan`] gives each node, in pipeline order, a run of layers in
//!   proportion to the room its budget leaves, and refuses a plan that does
//!   not fit.
//!
//! The costs are estimates in the spirit of llama.cpp's own split (`--rpc`
//! splits by free memory); llama.cpp's `--fit` dry run would be the exact
//! figure, but it needs the file on the node.

use crate::gguf::{self, Header, Value};
use crate::stage::{N_BATCH, N_CTX};

/// What each part of a model costs in memory, from its GGUF header.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub arch: String,
    pub n_layer: u32,
    pub n_embd: u64,
    pub n_vocab: u64,
    /// Weight bytes of each layer (`blk.{i}.*`).
    pub layer_bytes: Vec<u64>,
    /// Weight bytes of every tensor outside `blk.*` (`token_embd`, `output`,
    /// ...). Every slice keeps them, so every node pays them.
    pub shared_bytes: u64,
    /// KV cache bytes per token of context, per layer: f16 K and V. Zero for
    /// layers without attention (LFM2's convolution layers). Sliding-window
    /// layers count the full context, as llama.cpp allocates them.
    pub kv_bytes_per_token: Vec<u64>,
    /// Largest feed-forward width, for the compute buffer estimate.
    pub n_ff_max: u64,
}

impl Profile {
    pub fn from_header(h: &Header) -> Result<Self, String> {
        let arch = h.arch().ok_or("no general.architecture")?.to_string();
        let n_layer = h
            .block_count()
            .ok_or_else(|| format!("no {arch}.block_count"))? as usize;
        let n_embd = h
            .embedding_length()
            .ok_or_else(|| format!("no {arch}.embedding_length"))?;
        let n_vocab = h
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or("no token_embd.weight")?;

        let mut layer_bytes = vec![0; n_layer];
        let mut shared_bytes = 0;
        for (i, t) in h.tensors.iter().enumerate() {
            match gguf::block_index(&t.name) {
                Some((b, _)) if (b as usize) < n_layer => {
                    layer_bytes[b as usize] += h.padded_size(i)
                }
                Some(_) => return Err(format!("{} is past block_count {n_layer}", t.name)),
                None => shared_bytes += h.padded_size(i),
            }
        }

        let per_layer = |key: &str| per_layer(h, &format!("{arch}.{key}"), n_layer);
        let n_head = per_layer("attention.head_count")?;
        let n_head_kv = match per_layer("attention.head_count_kv")? {
            Some(v) => Some(v),
            None => n_head.clone(),
        };
        let scalar = |key: &str| h.get(&format!("{arch}.{key}")).and_then(Value::as_u64);
        let kv_bytes_per_token = (0..n_layer)
            .map(|il| {
                let Some(n_head_kv) = n_head_kv.as_ref().map(|v| v[il]) else {
                    return 0;
                };
                let head = n_head.as_ref().map_or(0, |v| v[il]);
                let default_dim = n_embd.checked_div(head).unwrap_or(0);
                let k = scalar("attention.key_length").unwrap_or(default_dim);
                let v = scalar("attention.value_length").unwrap_or(default_dim);
                n_head_kv * (k + v) * 2
            })
            .collect();
        let n_ff_max = per_layer("feed_forward_length")?
            .and_then(|v| v.into_iter().max())
            .unwrap_or(0);

        Ok(Self {
            arch,
            n_layer: n_layer as u32,
            n_embd,
            n_vocab,
            layer_bytes,
            shared_bytes,
            kv_bytes_per_token,
            n_ff_max,
        })
    }

    /// Memory layer `il` takes on a node: its weights and its KV cache.
    pub fn layer_cost(&self, il: usize) -> u64 {
        self.layer_bytes[il] + self.kv_bytes_per_token[il] * u64::from(N_CTX)
    }

    /// Memory a node takes whatever its layers: the weights every slice
    /// keeps, and llama.cpp's compute buffer. The buffer is reserved for a
    /// full batch of outputs, and every slice keeps the output head, so each
    /// node pays a batch of logits (n_vocab f32 per token) plus the batch's
    /// activations. Checked against llama.cpp's own log for the pinned
    /// models: within a few MB above it.
    pub fn node_cost(&self) -> u64 {
        let batch = u64::from(N_BATCH);
        let compute = 4 * batch * (self.n_vocab + self.n_ff_max + 4 * self.n_embd);
        self.shared_bytes + compute
    }
}

/// A per-layer key: an array of `n_layer` values, or one value for every
/// layer. `None` when the key is absent.
fn per_layer(h: &Header, key: &str, n_layer: usize) -> Result<Option<Vec<u64>>, String> {
    match h.get(key) {
        None => Ok(None),
        Some(Value::Array { items, .. }) => {
            if items.len() != n_layer {
                return Err(format!(
                    "{key} has {} values for {n_layer} layers",
                    items.len()
                ));
            }
            items
                .iter()
                .map(|v| {
                    v.as_u64()
                        .ok_or_else(|| format!("{key} holds a non-integer"))
                })
                .collect::<Result<_, _>>()
                .map(Some)
        }
        Some(v) => {
            let v = v
                .as_u64()
                .ok_or_else(|| format!("{key} is not an integer"))?;
            Ok(Some(vec![v; n_layer]))
        }
    }
}

/// The share of a node's reported memory a model may use, as the backend
/// works it out (`backend/memory_budget.py`): the accelerator's memory if
/// the node reported one, never more than its total, times 0.8.
pub fn budget_bytes(total_mem_mb: u64, accelerator_mem_mb: u64) -> u64 {
    let source = if accelerator_mem_mb > 0 {
        accelerator_mem_mb.min(total_mem_mb)
    } else {
        total_mem_mb
    };
    source * 1024 * 1024 * 4 / 5
}

/// One node's part of a plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub layer_start: u32,
    pub layer_end: u32,
    /// What the node is expected to hold, from [`Profile`].
    pub bytes: u64,
}

/// Split the layers into one contiguous run per node, in the order of
/// `budgets` (bytes each node may use). Each node's run is proportional to
/// the room its budget leaves after [`Profile::node_cost`], measured in
/// bytes rather than layers, and every node gets at least one layer.
pub fn plan(profile: &Profile, budgets: &[u64]) -> Result<Vec<Stage>, String> {
    let n = profile.n_layer as usize;
    if budgets.is_empty() || n < budgets.len() {
        return Err(format!(
            "{n} layers cannot be split across {} nodes",
            budgets.len()
        ));
    }
    let mib = |b: u64| b / (1024 * 1024);
    let fixed = profile.node_cost();
    let rooms: Vec<u64> = budgets.iter().map(|b| b.saturating_sub(fixed)).collect();
    if let Some(i) = rooms.iter().position(|&r| r == 0) {
        return Err(format!(
            "node {i} has a budget of {} MiB, below the {} MiB every node needs before any layer",
            mib(budgets[i]),
            mib(fixed)
        ));
    }
    let costs: Vec<u64> = (0..n).map(|il| profile.layer_cost(il)).collect();
    let total: u64 = costs.iter().sum();
    let room: u64 = rooms.iter().sum();
    if total > room {
        return Err(format!(
            "the layers need {} MiB, the nodes have room for {} MiB",
            mib(total),
            mib(room)
        ));
    }

    // cum[b] is the cost of layers 0..b.
    let cum: Vec<u64> = std::iter::once(0)
        .chain(costs.iter().scan(0, |acc, &c| {
            *acc += c;
            Some(*acc)
        }))
        .collect();
    let mut stages = Vec::with_capacity(budgets.len());
    let mut start = 0;
    let mut room_before = 0u128;
    for (i, &r) in rooms.iter().enumerate() {
        let nodes_after = rooms.len() - i - 1;
        let end = if nodes_after == 0 {
            n
        } else {
            room_before += u128::from(r);
            let target = (u128::from(total) * room_before / u128::from(room)) as u64;
            // The boundary nearest the target, leaving a layer for each node
            // after this one, and within this node's room.
            let lo = start + 1;
            let hi = n - nodes_after;
            let mut end = (lo..=hi)
                .min_by_key(|&b| cum[b].abs_diff(target))
                .expect("lo <= hi, since n >= number of nodes");
            while end > lo && cum[end] - cum[start] > r {
                end -= 1;
            }
            end
        };
        let cost = cum[end] - cum[start];
        if cost > r {
            return Err(format!(
                "node {i} would hold layers {start}..{end} ({} MiB) with room for {} MiB",
                mib(cost),
                mib(r)
            ));
        }
        stages.push(Stage {
            layer_start: start as u32,
            layer_end: end as u32,
            bytes: fixed + cost,
        });
        start = end;
    }
    Ok(stages)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    /// `n` layers of `layer_mib` each, no KV cache, 100 MiB per node.
    fn profile(layer_mib: &[u64]) -> Profile {
        Profile {
            arch: "test".into(),
            n_layer: layer_mib.len() as u32,
            n_embd: 0,
            n_vocab: 0,
            layer_bytes: layer_mib.iter().map(|m| m * MIB).collect(),
            shared_bytes: 100 * MIB,
            kv_bytes_per_token: vec![0; layer_mib.len()],
            n_ff_max: 0,
        }
    }

    fn ranges(stages: &[Stage]) -> Vec<(u32, u32)> {
        stages
            .iter()
            .map(|s| (s.layer_start, s.layer_end))
            .collect()
    }

    #[test]
    fn equal_budgets_split_equal_layers_evenly() {
        let p = profile(&[10; 8]);
        let stages = plan(&p, &[1000 * MIB, 1000 * MIB]).unwrap();
        assert_eq!(ranges(&stages), [(0, 4), (4, 8)]);
        assert_eq!(stages[0].bytes, 140 * MIB);
    }

    #[test]
    fn a_node_with_three_times_the_room_gets_three_times_the_layers() {
        let p = profile(&[10; 8]);
        // Rooms after the 100 MiB per node: 300 and 100.
        let stages = plan(&p, &[400 * MIB, 200 * MIB]).unwrap();
        assert_eq!(ranges(&stages), [(0, 6), (6, 8)]);
    }

    #[test]
    fn the_split_balances_bytes_not_layer_counts() {
        let p = profile(&[30, 30, 10, 10, 10, 10, 10, 10]);
        let stages = plan(&p, &[1000 * MIB, 1000 * MIB]).unwrap();
        assert_eq!(ranges(&stages), [(0, 2), (2, 8)]);
    }

    #[test]
    fn every_node_gets_a_layer_and_no_node_more_than_its_room() {
        let p = profile(&[10; 4]);
        // The second node has room for a single layer.
        let stages = plan(&p, &[1000 * MIB, 110 * MIB]).unwrap();
        assert_eq!(ranges(&stages), [(0, 3), (3, 4)]);
    }

    #[test]
    fn a_model_that_does_not_fit_is_refused() {
        let p = profile(&[10; 8]);
        let err = plan(&p, &[130 * MIB, 130 * MIB]).unwrap_err();
        assert!(
            err.contains("need 80 MiB") && err.contains("room for 60 MiB"),
            "{err}"
        );
        let err = plan(&p, &[1000 * MIB, 50 * MIB]).unwrap_err();
        assert!(err.contains("node 1"), "{err}");
        let err = plan(&profile(&[10]), &[1000 * MIB, 1000 * MIB]).unwrap_err();
        assert!(
            err.contains("1 layers cannot be split across 2 nodes"),
            "{err}"
        );
    }

    #[test]
    fn the_budget_is_the_backends() {
        assert_eq!(budget_bytes(16384, 0), 16384 * MIB * 4 / 5);
        assert_eq!(budget_bytes(16384, 10922), 10922 * MIB * 4 / 5);
        assert_eq!(budget_bytes(8192, 16384), 8192 * MIB * 4 / 5);
    }

    /// The profile of a real model adds up to its data section, and the
    /// estimate is close to what llama.cpp allocated for it (its log: 99 MiB
    /// of weights, 45 MiB of KV cache, 103 + 7 MiB of compute buffers).
    #[test]
    fn the_smoke_models_profile_matches_llama_cpp() {
        let Some(path) = crate::pinned_model("smoke") else {
            return;
        };
        let h = gguf::read_header(&path).unwrap();
        let p = Profile::from_header(&h).unwrap();
        assert_eq!(
            (p.arch.as_str(), p.n_layer, p.n_embd, p.n_vocab),
            ("llama", 30, 576, 49152)
        );
        let weights = p.shared_bytes + p.layer_bytes.iter().sum::<u64>();
        assert_eq!(weights, h.file_len - h.data_start);
        let kv: u64 = (0..30)
            .map(|il| p.kv_bytes_per_token[il] * u64::from(N_CTX))
            .sum();
        assert_eq!(kv, 45 * MIB);
        let compute = p.node_cost() - p.shared_bytes;
        assert!(
            (103 * MIB..=115 * MIB).contains(&compute),
            "{}",
            compute / MIB
        );
    }
}
