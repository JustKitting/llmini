//! Backward semantic identity; forward unchanged, fresh trial state required.
use super::format::{CheckpointTensor, CheckpointWriter};
use crate::AppResult;
use std::{collections::HashMap, io::Write};
fn descriptor() -> [f32; 6] {
    [
        3., // Full state/decay, local query RHS and clamped-factor adjoints.
        1.,
        (gpt2_nvfp4::GPT2_N_EMBD / gpt2_nvfp4::GPT2_N_HEAD) as f32,
        gpt2_nvfp4::GPT2_SEQ_LEN as f32,
        (0..gpt2_nvfp4::GPT2_N_LAYER)
            .filter(|&i| !gpt2_nvfp4::uses_full_attention(i))
            .count() as f32,
        1.,
    ]
}
pub(super) fn extra_tensors() -> u32 {
    gpt2_nvfp4::GPT2_KDA_FULL_STATE_BACKWARD as u32
}
pub(super) fn write(w: &mut CheckpointWriter<impl Write>) -> AppResult {
    if gpt2_nvfp4::GPT2_KDA_FULL_STATE_BACKWARD {
        let values = descriptor();
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        w.write_tensor("kda_backward.config", values.len(), 1., &bytes, &[])?;
    }
    Ok(())
}
fn matches_descriptor(bytes: &[u8], expand_hnet_eval_capacity: bool) -> bool {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .zip(descriptor())
        .enumerate()
        .all(|(index, (stored, native))| {
            stored == native
                || (expand_hnet_eval_capacity
                    && index == 3
                    && stored > 0.0
                    && stored < native
                    && stored % gpt2_nvfp4::GPT2_MLP_ROUTE_TILE as f32 == 0.0)
        })
}

pub(super) fn take_and_validate(
    tensors: &mut HashMap<String, CheckpointTensor>,
    expand_hnet_eval_capacity: bool,
) -> AppResult {
    match tensors.remove("kda_backward.config") {
        None if !gpt2_nvfp4::GPT2_KDA_FULL_STATE_BACKWARD => Ok(()),
        Some(t)
            if gpt2_nvfp4::GPT2_KDA_FULL_STATE_BACKWARD
                && t.len == 6
                && t.bytes.len() == 24
                && t.scales.is_empty()
                && t.global_scale == 1.
                && matches_descriptor(&t.bytes, expand_hnet_eval_capacity) =>
        {
            Ok(())
        }
        _ => Err("checkpoint KDA backward semantics do not match this native executable".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hnet_evaluation_only_expands_the_saved_routed_capacity() {
        let encode = |values: [f32; 6]| values.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let mut saved = descriptor();
        let native_capacity = saved[3];
        saved[3] -= gpt2_nvfp4::GPT2_MLP_ROUTE_TILE as f32;
        if saved[3] > 0.0 {
            assert!(matches_descriptor(&encode(saved), true));
            assert!(!matches_descriptor(&encode(saved), false));
            saved[0] += 1.0;
            assert!(!matches_descriptor(&encode(saved), true));
        }
        saved = descriptor();
        saved[3] = native_capacity + gpt2_nvfp4::GPT2_MLP_ROUTE_TILE as f32;
        assert!(!matches_descriptor(&encode(saved), true));
    }
}
