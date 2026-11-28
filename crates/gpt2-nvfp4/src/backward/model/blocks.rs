use std::mem::size_of;

use cuda_core::{CudaStream, DeviceBuffer, DriverError, memory};

use super::types::{Gpt2BackwardModules, Gpt2BackwardSeeds, Gpt2BackwardWeights};
use crate::backward::{
    BlockAttentionBackwardArgs, BlockAttentionBackwardScratch, BlockMlpBackwardArgs,
    MlpBackwardScratch, attention_side_backward, attention_side_backward_branch, mlp_side_backward,
    mlp_side_backward_branch,
};
use crate::types::{BlockBackwardGrads, BlockForwardSaved};
use crate::{GPT2_N_LAYER, exclusive_self_attention_enabled, uses_full_attention};

pub(super) struct BlocksBackwardRun<'ctx, 'a, 'scratch, 'out> {
    pub documents: Option<&'a crate::BackboneDocuments>,
    pub stream: &'a CudaStream,
    pub modules: Gpt2BackwardModules<'a>,
    pub saved: [BlockForwardSaved<'a>; GPT2_N_LAYER],
    pub weights: Gpt2BackwardWeights<'a>,
    pub blocks: &'ctx mut [BlockBackwardGrads<'out>; GPT2_N_LAYER],
    pub d_xsa_alphas: &'ctx mut DeviceBuffer<f32>,
    pub d_embedding_residual: &'ctx mut DeviceBuffer<f32>,
    pub d_residual_after_attention: &'ctx mut DeviceBuffer<f32>,
    pub d_hidden: &'ctx mut DeviceBuffer<f32>,
    pub d_qkv: &'ctx mut DeviceBuffer<f32>,
    pub d_value_residual: &'ctx mut DeviceBuffer<f32>,
    pub d_mlp_up: &'ctx mut DeviceBuffer<f32>,
    pub attention_scratch: &'ctx mut BlockAttentionBackwardScratch<'scratch>,
    pub mlp_scratch: &'ctx mut MlpBackwardScratch<'scratch>,
    pub initial_d_residual_amax_chunks: Option<u32>,
    pub seeds: Gpt2BackwardSeeds,
}

pub(super) fn run_blocks(
    args: BlocksBackwardRun<'_, '_, '_, '_>,
    hook: &mut dyn FnMut(usize, &mut DeviceBuffer<f32>) -> Result<bool, DriverError>,
    boundary: &mut dyn FnMut(usize, bool, &mut DeviceBuffer<f32>) -> Result<bool, DriverError>,
) -> Result<(), DriverError> {
    if exclusive_self_attention_enabled() {
        unsafe {
            memory::memset_d8_async(
                args.d_xsa_alphas.cu_deviceptr(),
                0,
                args.d_xsa_alphas.len() * size_of::<f32>(),
                args.stream.cu_stream(),
            )?;
        }
    }
    let mut d_residual_amax_chunks = args.initial_d_residual_amax_chunks;
    for block_index in (0..GPT2_N_LAYER).rev() {
        let current = &mut args.blocks[block_index];
        d_residual_amax_chunks = run_block(
            args.documents,
            args.stream,
            args.modules,
            args.saved[block_index],
            args.weights,
            current,
            &mut *args.d_xsa_alphas,
            &mut *args.d_embedding_residual,
            &mut *args.d_residual_after_attention,
            &mut *args.d_hidden,
            &mut *args.d_qkv,
            &mut *args.d_value_residual,
            &mut *args.d_mlp_up,
            &mut *args.attention_scratch,
            &mut *args.mlp_scratch,
            d_residual_amax_chunks,
            args.seeds,
            block_index,
            boundary,
        )?;
        if hook(block_index, &mut *args.d_embedding_residual)? {
            // The hook changed the residual gradient; recompute its actual amax.
            d_residual_amax_chunks = None;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_block<'a, 'scratch, 'out>(
    documents: Option<&'a crate::BackboneDocuments>,
    stream: &'a cuda_core::CudaStream,
    modules: Gpt2BackwardModules<'a>,
    saved: BlockForwardSaved<'a>,
    weights: Gpt2BackwardWeights<'a>,
    current: &mut BlockBackwardGrads<'out>,
    d_xsa_alphas: &mut DeviceBuffer<f32>,
    d_residual: &mut DeviceBuffer<f32>,
    d_residual_after_attention: &mut DeviceBuffer<f32>,
    d_hidden: &mut DeviceBuffer<f32>,
    d_qkv: &mut DeviceBuffer<f32>,
    d_value_residual: &mut DeviceBuffer<f32>,
    d_mlp_up: &mut DeviceBuffer<f32>,
    attention_scratch: &mut BlockAttentionBackwardScratch<'scratch>,
    mlp_scratch: &mut MlpBackwardScratch<'scratch>,
    precomputed_d_residual_amax_chunks: Option<u32>,
    seeds: Gpt2BackwardSeeds,
    block_index: usize,
    boundary: &mut dyn FnMut(usize, bool, &mut DeviceBuffer<f32>) -> Result<bool, DriverError>,
) -> Result<Option<u32>, DriverError> {
    let mut grads = current.reborrow();
    let use_full_attention = uses_full_attention(block_index);
    let branch = block_index * 2;
    let isolated_mlp = boundary(branch + 1, true, d_residual)?;
    let mlp_args = BlockMlpBackwardArgs {
        documents,
        block_index,
        stream,
        modules: modules.mlp,
        saved,
        ln_2: weights.block_ln_2[block_index],
        canon_c: weights.block_canon_c[block_index],
        mlp_projections: weights.mlp[block_index],
        d_residual_out: &*d_residual,
        precomputed_d_residual_amax_chunks: if isolated_mlp {
            None
        } else {
            precomputed_d_residual_amax_chunks
        },
        d_residual_after_attention: &mut *d_residual_after_attention,
        d_residual_after_attention_chunk_amax: &mut *attention_scratch.c_proj.linear.e_h.chunk_amax,
        d_hidden: &mut *d_hidden,
        d_mlp_up: &mut *d_mlp_up,
        grads: grads.reborrow(),
        scratch: mlp_scratch.reborrow(),
        seeds: seeds.mlp[block_index],
    };
    let d_residual_after_attention_amax_chunks = if isolated_mlp {
        mlp_side_backward_branch(mlp_args)?
    } else {
        mlp_side_backward(mlp_args)?
    };
    let changed = boundary(branch + 1, false, d_residual_after_attention)?;
    let isolated_attention = boundary(branch, true, d_residual_after_attention)?;
    let attention_args = BlockAttentionBackwardArgs {
        documents,
        block_index,
        use_full_attention,
        reuse_forward_probs: use_full_attention,
        stream,
        modules: modules.attention,
        saved,
        ln_1: weights.block_ln_1[block_index],
        canon_a: weights.block_canon_a[block_index],
        projections: weights.attention[block_index],
        d_residual_after_attention: &*d_residual_after_attention,
        precomputed_d_residual_after_attention_amax_chunks: if changed || isolated_attention {
            None
        } else {
            Some(d_residual_after_attention_amax_chunks)
        },
        d_residual_in: &mut *d_residual,
        d_residual_in_chunk_amax: &mut *mlp_scratch.down_linear.e_h.chunk_amax,
        d_hidden,
        d_qkv,
        d_value_residual,
        d_xsa_alphas,
        grads: grads.reborrow(),
        scratch: attention_scratch.reborrow(),
        seeds: seeds.attention[block_index],
    };
    let amax = if isolated_attention {
        attention_side_backward_branch(attention_args)?
    } else {
        attention_side_backward(attention_args)?
    };
    Ok(if boundary(branch, false, d_residual)? {
        None
    } else {
        amax
    })
}
