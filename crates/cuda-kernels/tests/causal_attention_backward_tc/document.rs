use cuda_core::{CudaStream, DeviceBuffer};
use rust_kernels_cuda::attention::{
    ApplyRopeArgs, AttentionModule, CausalAttentionBackwardTcArgs, CausalAttentionTcArgs,
};
use rust_kernels_cuda::f16_tc_matmul::{F16TcMatmulModule, windowed_score_columns};
use rust_kernels_cuda::nvfp4::Nvfp4DeviceTensor;
use rust_kernels_cuda::position::DocumentPositions;
use std::error::Error;

use super::{
    TcForwardScratchBuffers, TcScratchBuffers, canonical_qk_scale_storage, common, selective_d_out,
    selective_qkv,
};

const HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const WIDTH: usize = HEADS * HEAD_DIM;
const QKV: usize = WIDTH * 3;
const WINDOW: usize = 64;

struct ResultRows {
    tape: Vec<u16>,
    output: Vec<f32>,
    lse: Vec<f32>,
    probabilities: Vec<u16>,
    grad: Vec<f32>,
    amax: Vec<f32>,
    scale_grad: f32,
}

struct Device<'a> {
    stream: &'a CudaStream,
    attention: AttentionModule,
    tc: F16TcMatmulModule,
    scale: Nvfp4DeviceTensor<'a>,
}

impl Device<'_> {
    fn run(
        &self,
        (batch, seq): (usize, usize),
        qkv_values: &[f32],
        dout: &[f32],
        spans: Option<&[[u32; 2]]>,
        banded: bool,
        selective: bool,
        budget: f32,
    ) -> Result<ResultRows, Box<dyn Error>> {
        let stream = self.stream;
        let rows = batch * seq;
        let batch_heads = batch * HEADS;
        let window = WINDOW.min(seq);
        let ncol = if banded {
            windowed_score_columns(seq as u32, window as u32) as usize
        } else {
            seq
        };
        let documents = spans
            .map(|spans| DocumentPositions::from_spans(stream, batch as u32, seq as u32, spans))
            .transpose()?;
        let mut qkv = DeviceBuffer::from_host(stream, qkv_values)?;
        let mut tape = DeviceBuffer::zeroed(stream, rows * (QKV + window))?;
        let rope = ApplyRopeArgs {
            stream,
            qkv: &mut qkv,
            qkv_f16: Some(&mut tape),
            row_count: rows as u32,
            seq_len: seq as u32,
            batch_size: batch as u32,
            embedding_dim: WIDTH as u32,
            qkv_dim: QKV as u32,
            head_count: HEADS as u32,
            head_dim: HEAD_DIM as u32,
        };
        if let Some(documents) = &documents {
            self.attention.apply_rope_documents(rope, documents)?;
        } else {
            self.attention.apply_rope(rope)?;
        }
        let mut forward = TcForwardScratchBuffers::new(stream, batch_heads, seq, HEAD_DIM)?;
        let mut scores = DeviceBuffer::zeroed(stream, batch_heads * seq * ncol)?;
        let mut scratch = forward.args();
        scratch.scores = &mut scores;
        let mut out = DeviceBuffer::zeroed(stream, rows * WIDTH)?;
        let mut out_tape = DeviceBuffer::zeroed(stream, rows * WIDTH)?;
        let mut probs = DeviceBuffer::zeroed(stream, batch_heads * seq * ncol)?;
        let mut lse = DeviceBuffer::zeroed(stream, batch_heads * seq)?;
        let args = CausalAttentionTcArgs {
            stream,
            tc_module: &self.tc,
            qkv: &qkv,
            qk_scale: self.scale,
            out: &mut out,
            qkv_f16: Some(&mut tape),
            attention_out_f16: Some(&mut out_tape),
            forward_probs_f16: Some(&mut probs),
            kda_v_new: None,
            kda_akk_inv: None,
            kda_w: None,
            kda_aqk: None,
            log_sum_exp: &mut lse,
            scratch,
            row_count: rows as u32,
            seq_len: seq as u32,
            batch_size: batch as u32,
            embedding_dim: WIDTH as u32,
            qkv_dim: QKV as u32,
            head_count: HEADS as u32,
            head_dim: HEAD_DIM as u32,
            attention_window: window as u32,
            partial_key_offset: true,
            selective_attention: selective,
            stable_mask_gamma: 0.7,
        };
        if let Some(documents) = &documents {
            self.attention
                .causal_attention_tc_documents(args, documents)?;
        } else {
            self.attention.causal_attention_tc(args)?;
        }
        let d_out = DeviceBuffer::from_host(stream, dout)?;
        let mut backward = TcScratchBuffers::new_for_shape(stream, batch_heads, seq, HEAD_DIM)?;
        let poisoned_scores = vec![0x7e00_u16; batch_heads * seq * ncol];
        let mut d_scores = DeviceBuffer::from_host(stream, &poisoned_scores)?;
        let mut scratch = backward.args();
        scratch.ds_half = &mut d_scores;
        let mut softmax_d = DeviceBuffer::zeroed(stream, batch_heads * seq)?;
        let mut qk_max = DeviceBuffer::zeroed(stream, HEADS * 2)?;
        let mut grad = DeviceBuffer::from_host(stream, &vec![f32::NAN; rows * QKV])?;
        let mut amax = DeviceBuffer::zeroed(stream, 3 * rows)?;
        let mut scale_grad = DeviceBuffer::zeroed(stream, 16)?;
        let args = CausalAttentionBackwardTcArgs {
            stream,
            tc_module: &self.tc,
            qkv: &tape,
            reuse_forward_probs: true,
            forward_probs_f16: Some(&probs),
            attention_out: &out_tape,
            kda_v_new: None,
            kda_akk_inv: None,
            kda_w: None,
            kda_aqk: None,
            d_out: &d_out,
            qk_scale: self.scale,
            log_sum_exp: &lse,
            softmax_d: &mut softmax_d,
            qk_norm_max: &mut qk_max,
            d_qkv: &mut grad,
            d_qkv_chunk_amax: &mut amax,
            d_qk_scale: &mut scale_grad,
            accumulate_value_grad: false,
            scratch,
            row_count: rows as u32,
            seq_len: seq as u32,
            batch_size: batch as u32,
            embedding_dim: WIDTH as u32,
            qkv_dim: QKV as u32,
            head_count: HEADS as u32,
            head_dim: HEAD_DIM as u32,
            attention_window: window as u32,
            partial_key_offset: true,
            selective_attention: selective,
            qk_norm_offset: 0,
            backward_mask_seed: 111,
            backward_tile_budget: budget,
        };
        if let Some(documents) = &documents {
            self.attention
                .causal_attention_backward_tc_documents(args, documents, false)?;
        } else {
            self.attention.causal_attention_backward_tc(args)?;
        }
        let stored = probs.to_host_vec(stream)?;
        let mut probabilities = vec![0u16; batch_heads * seq * seq];
        for head in 0..batch_heads {
            for query in 0..seq {
                let origin = if ncol == seq {
                    0
                } else {
                    (query / 64 * 64).saturating_sub(window)
                };
                let src = (head * seq + query) * ncol;
                let dst = (head * seq + query) * seq;
                let first = (query + 1).saturating_sub(window);
                probabilities[dst + first..=dst + query]
                    .copy_from_slice(&stored[src + first - origin..=src + query - origin]);
            }
        }
        Ok(ResultRows {
            tape: tape.to_host_vec(stream)?,
            output: out.to_host_vec(stream)?,
            lse: lse.to_host_vec(stream)?,
            probabilities,
            grad: grad.to_host_vec(stream)?,
            amax: amax.to_host_vec(stream)?,
            scale_grad: scale_grad.to_host_vec(stream)?[0],
        })
    }
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn document_attention_matches_independent_native_sequences() -> Result<(), Box<dyn Error>> {
    const BATCH: usize = 2;
    const SEQ: usize = 256;
    let (_, stream, ptx) = common::cuda_test_context()?;
    let (scale_bytes, scale_csf) = canonical_qk_scale_storage(&stream, 0x22)?;
    let scale_global = DeviceBuffer::from_host(&stream, &[1.0])?;
    let device = Device {
        stream: &stream,
        attention: AttentionModule::from_module(ptx.clone())?,
        tc: F16TcMatmulModule::from_module(ptx)?,
        scale: Nvfp4DeviceTensor::new(&scale_bytes, &scale_csf, &scale_global),
    };
    let spans = [[0, 77], [128, 190], [192, 193], [256, 364], [384, 479]];
    let mut inputs = selective_qkv(BATCH * SEQ, HEADS, HEAD_DIM);
    let mut dout = selective_d_out(BATCH * SEQ, HEADS, HEAD_DIM);
    let active = |row: usize| {
        spans
            .iter()
            .any(|&[start, end]| (start..end).contains(&(row as u32)))
    };
    for row in 0..BATCH * SEQ {
        if !active(row) {
            inputs[row * QKV..(row + 1) * QKV].fill(f32::NAN);
            dout[row * WIDTH..(row + 1) * WIDTH].fill(f32::NAN);
        }
    }
    for (banded, selective, budget) in [(false, false, 0.0), (true, true, 0.0), (true, true, 1.0e9)]
    {
        let packed = device.run(
            (BATCH, SEQ),
            &inputs,
            &dout,
            Some(&spans),
            banded,
            selective,
            budget,
        )?;
        let mut scale_adjoints = 0.0;
        for [begin, end] in spans {
            let start = begin as usize;
            let end = end as usize;
            let length = end - start;
            let independent = device.run(
                (1, length),
                &inputs[start * QKV..end * QKV],
                &dout[start * WIDTH..end * WIDTH],
                None,
                false,
                selective,
                budget,
            )?;
            assert_eq!(
                &packed.tape[start * QKV..end * QKV],
                &independent.tape[..length * QKV]
            );
            common::assert_slice_close(
                &packed.output[start * WIDTH..end * WIDTH],
                &independent.output,
                1e-5,
            );
            common::assert_slice_close(
                &packed.grad[start * QKV..end * QKV],
                &independent.grad,
                3e-5,
            );
            common::assert_slice_close(&packed.amax[start * 3..end * 3], &independent.amax, 3e-5);
            for head in 0..HEADS {
                let base = (start / SEQ * HEADS + head) * SEQ;
                let position = start % SEQ;
                common::assert_slice_close(
                    &packed.lse[base + position..base + position + length],
                    &independent.lse[head * length..(head + 1) * length],
                    1e-5,
                );
                for query in 0..length {
                    let row = (base + position + query) * SEQ;
                    let reference = (head * length + query) * length;
                    assert_eq!(
                        &packed.probabilities[row + position..row + position + length],
                        &independent.probabilities[reference..reference + length]
                    );
                    assert!(
                        packed.probabilities[row..row + position]
                            .iter()
                            .all(|&p| p == 0)
                    );
                }
            }
            scale_adjoints += independent.scale_grad;
        }
        common::assert_close(packed.scale_grad, scale_adjoints, 5e-4);
        for row in 0..BATCH * SEQ {
            if !active(row) {
                assert!(
                    packed.output[row * WIDTH..(row + 1) * WIDTH]
                        .iter()
                        .all(|&x| x == 0.0)
                );
                assert!(
                    packed.grad[row * QKV..(row + 1) * QKV]
                        .iter()
                        .all(|&x| x == 0.0)
                );
                assert_eq!(&packed.amax[row * 3..(row + 1) * 3], &[0.0; 3]);
            }
        }
    }
    let sparse = device.run((BATCH, SEQ), &inputs, &dout, Some(&spans), true, true, 1.0)?;
    assert!(sparse.grad.iter().all(|x| x.is_finite()));
    assert!(sparse.amax.iter().all(|x| x.is_finite()));
    assert!(sparse.scale_grad.is_finite());
    Ok(())
}
