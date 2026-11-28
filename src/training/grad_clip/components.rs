//! Read the existing CUDA clip reductions; never change gradients or optimizer state.
use std::collections::{BTreeMap, HashSet};

use cuda_core::CudaStream;
use gpt2_nvfp4::{GPT2_N_EMBD, attention_trainable_qkv_dim};
use rust_kernels_cuda::nvfp4_tma_matmul::kernels::{TILE_M, TILE_N};
use serde_json::{Value, json};

use super::{GradientClipBuffers, layout};
use crate::{
    AppResult,
    training::{
        grads::BackwardBuffers, next_latent::NextLatGradBuffers, optimizer_muon::MuonPointerTables,
    },
};

impl GradientClipBuffers {
    pub(in crate::training) fn uses_cached_matrix_norm(&self, gradient: u64) -> bool {
        self.matrix_sum_count != 0 && !self.recomputed_matrix_ptrs.contains(&gradient)
    }

    pub(in crate::training) fn norm_components(
        &self,
        stream: &CudaStream,
        grads: &BackwardBuffers,
        next_latent: &NextLatGradBuffers,
        tables: &MuonPointerTables,
    ) -> AppResult<Vec<Value>> {
        let mut ranges = layout::named_parameter_ranges(grads, next_latent);
        ranges.extend(self.extra_gradients.iter().cloned());
        let mut control_ptrs = HashSet::new();
        for desc in &tables.all.host_symexp_lin_slots {
            if desc.rows == 0 || desc.cols == 0 {
                continue;
            }
            let name = find_name(&ranges, desc.grad, (desc.rows * desc.cols) as usize)?;
            for (suffix, ptr) in [
                ("exponential", desc.exponential_grad),
                ("linear", desc.linear_grad),
                ("curvature", desc.curvature_grad),
            ] {
                if ptr != 0 {
                    control_ptrs.insert(ptr);
                    if !ranges.iter().any(|(_, start, _)| *start == ptr) {
                        ranges.push((format!("{name}.{suffix}"), ptr, 1));
                    }
                }
            }
        }
        let ptrs = self.chunk_ptrs.to_host_vec(stream)?;
        let lens = self.chunk_lens.to_host_vec(stream)?;
        let sums = self.chunk_sums.to_host_vec(stream)?;
        let matrix_sums = self.matrix_sums.to_host_vec(stream)?;
        let mut totals: BTreeMap<(String, &'static str), (usize, f64)> = BTreeMap::new();
        let mut attention_qkv_sections = BTreeMap::new();
        let mut outer_qkv_sections = BTreeMap::<String, BTreeMap<&str, f64>>::new();
        for ((ptr, len), sum) in ptrs.into_iter().zip(lens).zip(sums) {
            let (name, start, values) = find_range(&ranges, ptr, len as usize)?;
            if let Some(section) = crate::training::hnet::outer_qkv_gradient_section(
                name,
                *values,
                ((ptr - start) / size_of::<f32>() as u64) as usize,
                len as usize,
            ) {
                let sections = outer_qkv_sections.entry(name.clone()).or_default();
                *sections.entry(section).or_default() += f64::from(sum);
            }
            let kind = if control_ptrs.contains(&ptr) {
                "symexp_control"
            } else {
                "ordinary_parameter"
            };
            let total = totals.entry((name.clone(), kind)).or_default();
            total.0 += len as usize;
            total.1 += f64::from(sum);
        }
        if self.matrix_sum_count != 0 {
            for (slot, desc) in tables.all.host_symexp_lin_slots.iter().enumerate() {
                if desc.rows == 0 || desc.cols == 0 || !self.uses_cached_matrix_norm(desc.grad) {
                    continue;
                }
                let len = (desc.rows * desc.cols) as usize;
                let name = find_name(&ranges, desc.grad, len)?;
                let start = self.matrix_sum_offsets[slot] as usize;
                let count = (desc.cols.div_ceil(TILE_M) * desc.rows.div_ceil(TILE_N)) as usize;
                let tile_sums = &matrix_sums[start..start + count];
                let square = sum_tiles(tile_sums);
                if name.ends_with(".attn_qkv.weight")
                    && desc.cols as usize == GPT2_N_EMBD
                    && let Some(sections) = attention_qkv_squared_l2(tile_sums, desc.rows as usize)
                {
                    attention_qkv_sections.insert(name.clone(), sections);
                }
                let total = totals.entry((name, "muon_matrix")).or_default();
                total.0 += len;
                total.1 += square;
            }
        }
        let square = totals.values().map(|v| v.1).sum::<f64>();
        let mut result = totals
            .into_iter()
            .map(|((name, kind), (values, sum))| {
                let mut component =
                    json!({"name":name, "kind":kind, "values":values, "squared_l2":sum,
                    "l2":sum.sqrt(), "share_of_squared_norm":sum/square,
                    "finite":sum.is_finite() && sum >= 0.0});
                if kind == "muon_matrix"
                    && let Some(sections) = attention_qkv_sections.remove(&name)
                {
                    component["qkv_sections_squared_l2"] = sections;
                }
                if let Some(sections) = outer_qkv_sections.remove(&name) {
                    component["qkv_sections_squared_l2"] = json!(sections);
                }
                component
            })
            .collect::<Vec<_>>();
        result.sort_by(|a, b| {
            b["squared_l2"]
                .as_f64()
                .unwrap_or(f64::INFINITY)
                .total_cmp(&a["squared_l2"].as_f64().unwrap_or(f64::INFINITY))
        });
        Ok(result)
    }
}

fn sum_tiles(sums: &[f32]) -> f64 {
    sums.iter().map(|&value| f64::from(value)).sum()
}

fn attention_qkv_squared_l2(sums: &[f32], rows: usize) -> Option<Value> {
    // Fused dW dispatch maps weight rows to grid Y and input columns to grid X.
    // Store order is blockIdx.y * gridDim.x + blockIdx.x.
    let tile_height = TILE_M as usize;
    let tiles_across = GPT2_N_EMBD.div_ceil(TILE_N as usize);
    let projection_tiles = (GPT2_N_EMBD / tile_height) * tiles_across;
    let total_tiles = rows.div_ceil(tile_height) * tiles_across;
    let full_attention = rows == attention_trainable_qkv_dim(true);
    if (!full_attention && rows != attention_trainable_qkv_dim(false))
        || !GPT2_N_EMBD.is_multiple_of(tile_height)
        || sums.len() != total_tiles
    {
        return None;
    }

    let (query, rest) = sums.split_at(projection_tiles);
    let (key, rest) = rest.split_at(projection_tiles);
    let (value, rest) = rest.split_at(projection_tiles);
    let mut values =
        json!({"query":sum_tiles(query), "key":sum_tiles(key), "value":sum_tiles(value)});
    if full_attention {
        values["head_gate"] = json!((!rest.is_empty()).then(|| sum_tiles(rest)));
    } else {
        let (decay, beta_and_padding) = rest.split_at(projection_tiles);
        values["decay"] = json!(sum_tiles(decay));
        values["beta_and_padding"] = json!(sum_tiles(beta_and_padding));
    }
    Some(values)
}

fn find_name(ranges: &[(String, u64, usize)], ptr: u64, len: usize) -> AppResult<String> {
    Ok(find_range(ranges, ptr, len)?.0.clone())
}

fn find_range(
    ranges: &[(String, u64, usize)],
    ptr: u64,
    len: usize,
) -> AppResult<&(String, u64, usize)> {
    ranges
        .iter()
        .find(|(_, start, count)| {
            ptr >= *start && ptr + len as u64 * 4 <= *start + *count as u64 * 4
        })
        .ok_or_else(|| format!("unmapped native gradient range ptr={ptr:#x} len={len}").into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outer_hnet_clip_chunks_cover_each_kda_projection() {
        use crate::training::hnet::outer_qkv_gradient_section;
        use rust_kernels_cuda::optimizer::GRAD_CLIP_VALUES_PER_CHUNK as CHUNK;

        // The 512-column H-Net weight has 2176 rows after TMA alignment.
        let values = 2176 * 512;
        let mut sections = BTreeMap::new();
        for offset in (0..values).step_by(CHUNK) {
            let name = outer_qkv_gradient_section("hnet.decoder.0.qkv", values, offset, CHUNK)
                .expect("each clip chunk must fit one packed KDA projection");
            *sections.entry(name).or_insert(0) += CHUNK;
        }
        for name in ["query", "key", "value", "decay"] {
            assert_eq!(sections[name], 512 * 512);
        }
        assert_eq!(sections["beta"], (512 / gpt2_nvfp4::KDA_CHUNK_SIZE) * 512);
        assert_eq!(
            sections["padding"],
            values - 4 * 512 * 512 - sections["beta"]
        );
    }

    #[test]
    fn full_attention_qkv_sections_follow_dw_tile_rows() {
        let tile_height = TILE_M as usize;
        if !GPT2_N_EMBD.is_multiple_of(tile_height) {
            assert_eq!(
                attention_qkv_squared_l2(&[], attention_trainable_qkv_dim(true)),
                None
            );
            return;
        }
        let columns = GPT2_N_EMBD.div_ceil(TILE_N as usize);
        let rows = attention_trainable_qkv_dim(true).div_ceil(tile_height);
        let projection_rows = GPT2_N_EMBD / tile_height;
        let mut sums = vec![0.0; rows * columns];
        sums[columns - 1] = 1.0;
        sums[projection_rows * columns] = 2.0;
        sums[(3 * projection_rows - 1) * columns] = 4.0;
        let mut expected = json!({"query": 1.0, "key": 2.0, "value": 4.0, "head_gate": null});
        if rows > 3 * projection_rows {
            sums[3 * projection_rows * columns] = 8.0;
            expected["head_gate"] = json!(8.0);
        }
        let trainable = attention_trainable_qkv_dim(true);
        assert_eq!(attention_qkv_squared_l2(&sums, trainable), Some(expected));
        assert_eq!(attention_qkv_squared_l2(&sums[1..], trainable), None);
    }

    #[test]
    fn kda_qkv_sections_preserve_each_dw_tile_total() {
        let tile_height = TILE_M as usize;
        let rows = attention_trainable_qkv_dim(false);
        if !GPT2_N_EMBD.is_multiple_of(tile_height) {
            assert_eq!(attention_qkv_squared_l2(&[], rows), None);
            return;
        }
        let across = GPT2_N_EMBD.div_ceil(TILE_N as usize);
        let mut sums = vec![0.0; rows.div_ceil(tile_height) * across];
        let section_tiles = (GPT2_N_EMBD / tile_height) * across;
        for section in 0..5 {
            sums[section * section_tiles] = (1 << section) as f32;
        }
        assert_eq!(
            attention_qkv_squared_l2(&sums, rows),
            Some(json!({"query":1.0,"key":2.0,"value":4.0,"decay":8.0,"beta_and_padding":16.0}))
        );
    }
}
