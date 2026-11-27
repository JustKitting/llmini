//! Read-only measurement before Selective Attention changes the score gradient.
use std::sync::OnceLock;

use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy, DriverError, memory};

use super::matmul::{AttentionTcMatmulContext, run_tc_matmul};
use super::types::CausalAttentionBackwardTcScratch;
use crate::f16_tc_matmul::cta_tile::{CTA_M, CTA_N};

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::args_os().any(|arg| arg == "--inspect-gradients"))
}

pub(super) fn inspect(
    ctx: &AttentionTcMatmulContext<'_>,
    scratch: &CausalAttentionBackwardTcScratch<'_>,
    probs: &DeviceBuffer<u16>,
    delta: &DeviceBuffer<f32>,
    tile_scales: Option<&DeviceBuffer<f32>>,
    head_count: u32,
    block: u32,
) -> Result<(), DriverError> {
    let seq = ctx.seq_len as usize;
    let dim = ctx.head_dim as usize;
    let heads = head_count as usize;
    let tile_rows = seq.div_ceil(CTA_M as usize);
    let tile_cols = seq.div_ceil(CTA_N as usize);
    let mut dout = DeviceBuffer::zeroed(ctx.stream, seq * dim)?;
    let mut value = DeviceBuffer::zeroed(ctx.stream, seq * dim)?;
    let mut dots = DeviceBuffer::zeroed(ctx.stream, seq * seq)?;
    let mut queries = vec![0, 1, 7, 63, 64, 255, 511, 1023, 1024, 1536, seq - 1];
    queries.retain(|&q| q < seq);
    queries.sort_unstable();
    queries.dedup();

    for batch in 0..ctx.batch_head as usize / heads {
        // Include the selector-source head and one rotating head per sequence.
        let other = 1 + (batch * 7 + block as usize * 3) % heads.saturating_sub(1).max(1);
        for head in [0, other].into_iter().filter(|&h| h < heads) {
            let batch_head = batch * heads + head;
            let vector_offset = batch_head * seq * dim;
            copy_head(ctx.stream, scratch.d_out, vector_offset, &mut dout)?;
            copy_head(ctx.stream, scratch.v, vector_offset, &mut value)?;
            // This existing FP16-input CUDA kernel uses the same tile staging
            // and MMA loop as the fused dS producer, before its store epilogue.
            run_tc_matmul(
                ctx.stream,
                ctx.tc_module,
                &dout,
                &value,
                &mut dots,
                1,
                ctx.seq_len,
                ctx.seq_len,
                ctx.head_dim,
            )?;
            let keys = read(ctx.stream, scratch.k, vector_offset, seq * dim)?;
            let deltas = read(ctx.stream, delta, batch_head * seq, seq)?;
            let scales = tile_scales
                .map(|scales| {
                    read(
                        ctx.stream,
                        scales,
                        batch_head * tile_rows * tile_cols,
                        tile_rows * tile_cols,
                    )
                })
                .transpose()?;
            for &query in &queries {
                let scores_offset = (batch_head * seq + query) * seq;
                let probabilities = read(ctx.stream, probs, scores_offset, query + 1)?;
                let packed = read(ctx.stream, scratch.ds_half, scores_offset, query + 1)?;
                let dot = read(ctx.stream, &dots, query * seq, query + 1)?;
                let query_tile = query / CTA_M as usize;
                let first_tile =
                    query_tile.saturating_sub(ctx.attention_window as usize / CTA_N as usize);
                let mut row = Row::new(dim);

                for key in first_tile * CTA_N as usize..=query {
                    let p = f16::from_bits(probabilities[key]) as f32;
                    let scale = scales.as_ref().map_or(1.0, |scales| {
                        scales[query_tile * tile_cols + key / CTA_N as usize]
                    });
                    row.mass += f64::from(p);
                    row.dense_pre += f64::from(p * (dot[key] - deltas[query]));
                    // A dropped tile leaves stale dS bytes, so count it as zero.
                    if scale == 0.0 {
                        continue;
                    }
                    let before = scale * p * (dot[key] - deltas[query]);
                    let after = f16::from_bits(packed[key]) as f32;
                    row.observe(before, after, &keys[key * dim..(key + 1) * dim]);
                }

                println!(
                    "attention_cast block={block} batch={batch} head={head} query={query} mass={} delta={} dense_pre={} sampled_pre={} sampled_post={} residual={} sampled_l1={} residual_l1={} sampled_entries={} rounded_to_zero={} rounding_mismatch={} dq_pre_l2={} dq_error_l2={}",
                    row.mass,
                    deltas[query],
                    row.dense_pre,
                    row.sampled_pre,
                    row.sampled_post,
                    row.residual,
                    row.sampled_l1,
                    row.residual_l1,
                    row.entries,
                    row.rounded_to_zero,
                    row.rounding_mismatch,
                    l2(&row.dq_pre),
                    l2(&row.dq_error),
                );
            }
        }
    }
    Ok(())
}

struct Row {
    mass: f64,
    dense_pre: f64,
    sampled_pre: f64,
    sampled_post: f64,
    residual: f64,
    sampled_l1: f64,
    residual_l1: f64,
    entries: usize,
    rounded_to_zero: usize,
    rounding_mismatch: usize,
    dq_pre: Vec<f64>,
    dq_error: Vec<f64>,
}

impl Row {
    fn new(dim: usize) -> Self {
        Self {
            mass: 0.0,
            dense_pre: 0.0,
            sampled_pre: 0.0,
            sampled_post: 0.0,
            residual: 0.0,
            sampled_l1: 0.0,
            residual_l1: 0.0,
            entries: 0,
            rounded_to_zero: 0,
            rounding_mismatch: 0,
            dq_pre: vec![0.0; dim],
            dq_error: vec![0.0; dim],
        }
    }

    fn observe(&mut self, before: f32, after: f32, key: &[u16]) {
        let residual = f64::from(after) - f64::from(before);
        self.sampled_pre += f64::from(before);
        self.sampled_post += f64::from(after);
        self.residual += residual;
        self.sampled_l1 += f64::from(before.abs());
        self.residual_l1 += residual.abs();
        self.entries += usize::from(before != 0.0 || after != 0.0);
        self.rounded_to_zero += usize::from(before != 0.0 && after == 0.0);
        self.rounding_mismatch += usize::from((before as f16) as f32 != after);
        for ((reference, error), &key) in self.dq_pre.iter_mut().zip(&mut self.dq_error).zip(key) {
            let key = f64::from(f16::from_bits(key) as f32);
            *reference += f64::from(before) * key;
            *error += residual * key;
        }
    }
}

fn l2(vector: &[f64]) -> f64 {
    vector.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn copy_head(
    stream: &CudaStream,
    src: &DeviceBuffer<u16>,
    start: usize,
    dst: &mut DeviceBuffer<u16>,
) -> Result<(), DriverError> {
    assert!(start + dst.len() <= src.len());
    // Distinct allocations in the current stream's context, with both live
    // until the diagnostic's readback synchronizes the stream.
    unsafe {
        memory::memcpy_dtod_async(
            dst.cu_deviceptr(),
            src.cu_deviceptr() + (start * size_of::<u16>()) as u64,
            dst.num_bytes(),
            stream.cu_stream(),
        )
    }
}

fn read<T: Default + DeviceCopy>(
    stream: &CudaStream,
    src: &DeviceBuffer<T>,
    start: usize,
    len: usize,
) -> Result<Vec<T>, DriverError> {
    assert!(start + len <= src.len());
    let mut data = vec![T::default(); len];
    // Read a bounded range on the producer stream and wait before accessing
    // the host allocation or reusing any backward scratch.
    unsafe {
        memory::memcpy_dtoh_async(
            data.as_mut_ptr(),
            src.cu_deviceptr() + (start * size_of::<T>()) as u64,
            len * size_of::<T>(),
            stream.cu_stream(),
        )?;
    }
    stream.synchronize()?;
    Ok(data)
}
