use std::error::Error;

use cuda_core::DeviceBuffer;
use rust_kernels_cuda::attention::{
    AttentionModule, CausalAttentionBackwardTcArgs, CausalAttentionTcArgs,
};
use rust_kernels_cuda::f16_tc_matmul::F16TcMatmulModule;
use rust_kernels_cuda::nvfp4::Nvfp4DeviceTensor;

#[path = "causal_attention_backward_tc/case.rs"]
mod case;
mod common;
#[path = "causal_attention_backward_tc/document.rs"]
mod document;
#[path = "causal_attention_backward_tc/f16.rs"]
mod f16;
#[path = "causal_attention_backward_tc/reference.rs"]
mod reference;
#[path = "causal_attention_backward_tc/scratch.rs"]
mod scratch;
#[path = "causal_attention_backward_tc/shape.rs"]
mod shape;

use scratch::{TcForwardScratchBuffers, TcScratchBuffers};

// Use the production CSF vector header while preserving the fixture's exact
// original FP4 values and unit local scales. The padded tail is never read by
// these shapes, but must be a complete native vector allocation.
fn canonical_qk_scale_storage(
    stream: &cuda_core::CudaStream,
    packed: u8,
) -> Result<(DeviceBuffer<u8>, DeviceBuffer<u8>), cuda_core::DriverError> {
    let scales = rust_kernels_cuda::nvfp4::csf::encode_host(&[0x38_u8; 8], 1, 128);
    Ok((
        DeviceBuffer::from_host(stream, &[packed; 64])?,
        DeviceBuffer::from_host(stream, &scales)?,
    ))
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn packed_attention_preserves_probabilities_and_both_backward_paths() -> Result<(), Box<dyn Error>> {
    const BATCH: usize = 2;
    const SEQUENCE: usize = 256;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 64;
    const WIDTH: usize = HEADS * HEAD_DIM;
    const WINDOW: usize = 128;
    const ROWS: usize = BATCH * SEQUENCE;
    const QKV: usize = 3 * WIDTH;
    const BATCH_HEADS: usize = BATCH * HEADS;

    let (_, stream, ptx) = common::cuda_test_context()?;
    let attention = AttentionModule::from_module(ptx.clone())?;
    let tc = F16TcMatmulModule::from_module(ptx)?;
    let qkv_values = selective_qkv(ROWS, HEADS, HEAD_DIM);
    let qkv = DeviceBuffer::from_host(&stream, &qkv_values)?;
    let d_out = DeviceBuffer::from_host(&stream, &selective_d_out(ROWS, HEADS, HEAD_DIM))?;
    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(&stream, 0x22_u8)?;
    let qk_scale_global = DeviceBuffer::from_host(&stream, &[1.0_f32])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global);
    let (qkv_half, _) = f16::saved_f16(&stream, &tc, &qkv_values)?;
    let mut tape_values = qkv_half.to_host_vec(&stream)?;
    tape_values.resize(ROWS * (QKV + WINDOW), 0);

    for selective in [false, true] {
        let launch = |columns, probability_columns| -> Result<_, Box<dyn Error>> {
            let mut scores =
                DeviceBuffer::<f32>::zeroed(&stream, BATCH_HEADS * SEQUENCE * columns)?;
            let mut workspace =
                TcForwardScratchBuffers::new(&stream, BATCH_HEADS, SEQUENCE, HEAD_DIM)?;
            let mut scratch = workspace.args();
            scratch.scores = &mut scores;
            let mut out = DeviceBuffer::<f32>::zeroed(&stream, ROWS * WIDTH)?;
            let mut qkv_tape = DeviceBuffer::from_host(&stream, &tape_values)?;
            let mut attention_out_f16 = DeviceBuffer::<u16>::zeroed(&stream, ROWS * WIDTH)?;
            let mut probs =
                DeviceBuffer::<u16>::zeroed(&stream, BATCH_HEADS * SEQUENCE * probability_columns)?;
            let mut lse = DeviceBuffer::<f32>::zeroed(&stream, BATCH_HEADS * SEQUENCE)?;
            attention.causal_attention_tc(CausalAttentionTcArgs {
                stream: &stream,
                tc_module: &tc,
                qkv: &qkv,
                qk_scale,
                out: &mut out,
                qkv_f16: Some(&mut qkv_tape),
                attention_out_f16: Some(&mut attention_out_f16),
                forward_probs_f16: Some(&mut probs),
                kda_v_new: None,
                kda_akk_inv: None,
                kda_w: None,
                kda_aqk: None,
                log_sum_exp: &mut lse,
                scratch,
                row_count: (ROWS - 5) as u32,
                seq_len: SEQUENCE as u32,
                batch_size: BATCH as u32,
                embedding_dim: WIDTH as u32,
                qkv_dim: QKV as u32,
                head_count: HEADS as u32,
                head_dim: HEAD_DIM as u32,
                attention_window: WINDOW as u32,
                partial_key_offset: true,
                selective_attention: selective,
                stable_mask_gamma: 0.7,
            })?;
            let mut gradients = Vec::new();
            for (budget, dense_value) in [(0.0, false), (2.0, false), (2.0, true)] {
                let mut backward =
                    TcScratchBuffers::new_for_shape(&stream, BATCH_HEADS, SEQUENCE, HEAD_DIM)?;
                let mut ds =
                    DeviceBuffer::<u16>::zeroed(&stream, BATCH_HEADS * SEQUENCE * probability_columns)?;
                let mut scratch = backward.args();
                scratch.ds_half = &mut ds;
                let mut softmax_d = DeviceBuffer::<f32>::zeroed(&stream, BATCH_HEADS * SEQUENCE)?;
                let mut norm_max = DeviceBuffer::<f32>::zeroed(&stream, HEADS * 2)?;
                let mut d_qkv = DeviceBuffer::<f32>::zeroed(&stream, ROWS * QKV)?;
                let mut amax = DeviceBuffer::<f32>::zeroed(&stream, ROWS * 3)?;
                let mut d_scale = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
                let args = CausalAttentionBackwardTcArgs {
                    reuse_forward_probs: true,
                    forward_probs_f16: Some(&probs),
                    stream: &stream,
                    tc_module: &tc,
                    qkv: &qkv_tape,
                    attention_out: &attention_out_f16,
                    kda_v_new: None,
                    kda_akk_inv: None,
                    kda_w: None,
                    kda_aqk: None,
                    d_out: &d_out,
                    qk_scale,
                    log_sum_exp: &lse,
                    softmax_d: &mut softmax_d,
                    qk_norm_max: &mut norm_max,
                    d_qkv: &mut d_qkv,
                    d_qkv_chunk_amax: &mut amax,
                    d_qk_scale: &mut d_scale,
                    accumulate_value_grad: false,
                    scratch,
                    row_count: (ROWS - 5) as u32,
                    seq_len: SEQUENCE as u32,
                    batch_size: BATCH as u32,
                    embedding_dim: WIDTH as u32,
                    qkv_dim: QKV as u32,
                    head_count: HEADS as u32,
                    head_dim: HEAD_DIM as u32,
                    attention_window: WINDOW as u32,
                    partial_key_offset: true,
                    selective_attention: selective,
                    qk_norm_offset: 0,
                    backward_mask_seed: 0x12345678,
                    backward_tile_budget: budget,
                };
                if dense_value {
                    attention.causal_attention_backward_tc_dense_value(args)?;
                } else {
                    attention.causal_attention_backward_tc(args)?;
                }
                gradients.push((d_qkv.to_host_vec(&stream)?, d_scale.to_host_vec(&stream)?));
            }

            let stored = probs.to_host_vec(&stream)?;
            let mut visible = Vec::new();
            for batch_head in 0..BATCH_HEADS {
                for query in 0..SEQUENCE {
                    let origin = if probability_columns == SEQUENCE {
                        0
                    } else {
                        (query / 64 * 64).saturating_sub(WINDOW)
                    };
                    let base = (batch_head * SEQUENCE + query) * probability_columns;
                    let first = (query + 1).saturating_sub(WINDOW);
                    visible.extend_from_slice(&stored[base + first - origin..=base + query - origin]);
                }
            }
            Ok((
                out.to_host_vec(&stream)?,
                visible,
                lse.to_host_vec(&stream)?,
                qkv_tape.to_host_vec(&stream)?,
                gradients,
            ))
        };
        let packed_columns = rust_kernels_cuda::f16_tc_matmul::windowed_score_columns(
            SEQUENCE as u32, WINDOW as u32,
        ) as usize;
        let dense = launch(SEQUENCE, SEQUENCE)?;
        let scores_only = launch(packed_columns, SEQUENCE)?;
        assert_eq!(scores_only, dense, "selective={selective}, packed scores");
        let packed = launch(packed_columns, packed_columns)?;
        assert_eq!(packed, dense, "selective={selective}");
    }
    Ok(())
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn selective_attention_backward_matches_finite_difference_and_dense_sparse_paths()
-> Result<(), Box<dyn Error>> {
    const SEQ: usize = 64;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    const EMBEDDING: usize = HEADS * HEAD_DIM;
    const QKV_DIM: usize = 3 * EMBEDDING;
    const EPS: f32 = 0.0625;

    let (_, stream, ptx) = common::cuda_test_context()?;
    let attention = AttentionModule::from_module(ptx.clone())?;
    let tc = F16TcMatmulModule::from_module(ptx)?;
    let qkv_values = selective_qkv(SEQ, HEADS, HEAD_DIM);
    let d_out_values = selective_d_out(SEQ, HEADS, HEAD_DIM);
    let qkv = DeviceBuffer::from_host(&stream, &qkv_values)?;
    let (active_qkv_f16, _) = f16::saved_f16(&stream, &tc, &qkv_values)?;
    let mut qkv_tape_values = active_qkv_f16.to_host_vec(&stream)?;
    qkv_tape_values.resize(SEQ * QKV_DIM + SEQ * SEQ, 0);
    let mut qkv_tape = DeviceBuffer::from_host(&stream, &qkv_tape_values)?;
    let d_out = DeviceBuffer::from_host(&stream, &d_out_values)?;

    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(&stream, 0_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(&stream, &[1.0_f32])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut out = DeviceBuffer::<f32>::zeroed(&stream, SEQ * EMBEDDING)?;
    let mut attention_out_f16 = DeviceBuffer::<u16>::zeroed(&stream, SEQ * EMBEDDING)?;
    let mut probabilities_f16 = DeviceBuffer::<u16>::zeroed(&stream, HEADS * SEQ * SEQ)?;
    let mut log_sum_exp = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
    let mut forward_scratch = TcForwardScratchBuffers::new(&stream, HEADS, SEQ, HEAD_DIM)?;
    attention.causal_attention_tc(CausalAttentionTcArgs {
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv,
        qk_scale,
        out: &mut out,
        qkv_f16: Some(&mut qkv_tape),
        attention_out_f16: Some(&mut attention_out_f16),
        forward_probs_f16: Some(&mut probabilities_f16),
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        log_sum_exp: &mut log_sum_exp,
        scratch: forward_scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: EMBEDDING as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: false,
        selective_attention: true,
        stable_mask_gamma: 0.0,
    })?;

    let run_backward = |tile_budget: f32, dense_value: bool| -> Result<Vec<f32>, Box<dyn Error>> {
        let mut softmax_d = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
        let mut qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * HEADS)?;
        let mut d_qkv = DeviceBuffer::<f32>::zeroed(&stream, SEQ * QKV_DIM)?;
        let mut d_qkv_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * SEQ)?;
        let mut d_qk_scale = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
        let mut backward_scratch = TcScratchBuffers::new_for_shape(&stream, HEADS, SEQ, HEAD_DIM)?;
        let args = CausalAttentionBackwardTcArgs {
            reuse_forward_probs: true,
            forward_probs_f16: Some(&probabilities_f16),
            stream: &stream,
            tc_module: &tc,
            qkv: &qkv_tape,
            attention_out: &attention_out_f16,
            kda_v_new: None,
            kda_akk_inv: None,
            kda_w: None,
            kda_aqk: None,
            d_out: &d_out,
            qk_scale,
            log_sum_exp: &log_sum_exp,
            softmax_d: &mut softmax_d,
            qk_norm_max: &mut qk_norm_max,
            d_qkv: &mut d_qkv,
            d_qkv_chunk_amax: &mut d_qkv_chunk_amax,
            d_qk_scale: &mut d_qk_scale,
            accumulate_value_grad: false,
            scratch: backward_scratch.args(),
            row_count: SEQ as u32,
            seq_len: SEQ as u32,
            batch_size: 1,
            embedding_dim: EMBEDDING as u32,
            qkv_dim: QKV_DIM as u32,
            head_count: HEADS as u32,
            head_dim: HEAD_DIM as u32,
            attention_window: SEQ as u32,
            partial_key_offset: false,
            selective_attention: true,
            qk_norm_offset: 0,
            backward_mask_seed: 0x1234_5678,
            backward_tile_budget: tile_budget,
        };
        if dense_value {
            attention.causal_attention_backward_tc_dense_value(args)?;
        } else {
            attention.causal_attention_backward_tc(args)?;
        }
        Ok(d_qkv.to_host_vec(&stream)?)
    };

    let dense_gradients = run_backward(0.0, false)?;
    let all_tiles_sparse_gradients = run_backward(100.0, false)?;
    common::assert_slice_close(&all_tiles_sparse_gradients, &dense_gradients, 2.0e-5);
    // With this seed and subunit budget, one head's tile drops and one stays.
    let sampled_gradients = run_backward(0.75, false)?;
    let sampled_qk_dense_v = run_backward(0.75, true)?;
    let mut sampled_value_changed = false;
    for row in 0..SEQ {
        let qk = row * QKV_DIM..row * QKV_DIM + 2 * EMBEDDING;
        let v = qk.end..(row + 1) * QKV_DIM;
        assert_eq!(sampled_qk_dense_v[qk.clone()], sampled_gradients[qk]);
        assert_eq!(sampled_qk_dense_v[v.clone()], dense_gradients[v.clone()]);
        sampled_value_changed |= sampled_gradients[v.clone()] != dense_gradients[v];
    }
    assert!(
        sampled_value_changed,
        "fixture must exercise value tile sampling"
    );

    for (token, head, dim, section) in [
        (4_usize, 0_usize, 1_usize, 0_usize),
        (1, 0, 0, 1),
        (7, 1, 2, 0),
        (5, 1, 3, 1),
    ] {
        let index = token * QKV_DIM + section * EMBEDDING + head * HEAD_DIM + dim;
        let mut plus_values = qkv_values.clone();
        plus_values[index] += EPS;
        let plus_qkv = DeviceBuffer::from_host(&stream, &plus_values)?;
        let plus = selective_forward_loss(
            &stream,
            &attention,
            &tc,
            &plus_qkv,
            &d_out_values,
            SEQ,
            HEADS,
            HEAD_DIM,
        )?;

        let mut minus_values = qkv_values.clone();
        minus_values[index] -= EPS;
        let minus_qkv = DeviceBuffer::from_host(&stream, &minus_values)?;
        let minus = selective_forward_loss(
            &stream,
            &attention,
            &tc,
            &minus_qkv,
            &d_out_values,
            SEQ,
            HEADS,
            HEAD_DIM,
        )?;

        let expected = (plus - minus) / (2.0 * EPS);
        let actual = rotated_qk_gradient(
            &dense_gradients,
            token,
            head,
            dim,
            section,
            EMBEDDING,
            QKV_DIM,
            HEAD_DIM,
        );
        let tolerance = expected.abs().max(actual.abs()) * 0.15 + 3.0e-3;
        assert!(
            (actual - expected).abs() <= tolerance,
            "selective attention gradient mismatch at token={token} head={head} dim={dim} \
             section={section}: actual={actual:.8e} finite_difference={expected:.8e} \
             tolerance={tolerance:.8e}"
        );
    }
    Ok(())
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn stable_mask_forward_and_backward_match_reference() -> Result<(), Box<dyn Error>> {
    const SEQ: usize = 64;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    const EMBEDDING: usize = HEADS * HEAD_DIM;
    const QKV_DIM: usize = 3 * EMBEDDING;
    const GAMMA: f32 = 0.5;
    const EPS: f32 = 0.0625;

    let (_, stream, ptx) = common::cuda_test_context()?;
    let attention = AttentionModule::from_module(ptx.clone())?;
    let tc = F16TcMatmulModule::from_module(ptx)?;
    let qkv_values = selective_qkv(SEQ, HEADS, HEAD_DIM);
    let d_out_values = selective_d_out(SEQ, HEADS, HEAD_DIM);
    let qkv = DeviceBuffer::from_host(&stream, &qkv_values)?;
    let (qkv_f16, qkv_rounded) = f16::saved_f16(&stream, &tc, &qkv_values)?;
    let d_out = DeviceBuffer::from_host(&stream, &d_out_values)?;

    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(&stream, 0_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(&stream, &[1.0_f32])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut out = DeviceBuffer::<f32>::zeroed(&stream, SEQ * EMBEDDING)?;
    let mut attention_out_f16 = DeviceBuffer::<u16>::zeroed(&stream, SEQ * EMBEDDING)?;
    let mut probabilities_f16 = DeviceBuffer::<u16>::zeroed(&stream, HEADS * SEQ * SEQ)?;
    let mut log_sum_exp = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
    let mut forward_scratch = TcForwardScratchBuffers::new(&stream, HEADS, SEQ, HEAD_DIM)?;
    attention.causal_attention_tc(CausalAttentionTcArgs {
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv,
        qk_scale,
        out: &mut out,
        qkv_f16: None,
        attention_out_f16: Some(&mut attention_out_f16),
        forward_probs_f16: Some(&mut probabilities_f16),
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        log_sum_exp: &mut log_sum_exp,
        scratch: forward_scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: EMBEDDING as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: false,
        selective_attention: false,
        stable_mask_gamma: GAMMA,
    })?;

    let (expected_probs, expected_lse, expected_out) =
        stable_mask_reference(&qkv_rounded, SEQ, HEADS, HEAD_DIM, GAMMA);
    let actual_probs: Vec<f32> = probabilities_f16
        .to_host_vec(&stream)?
        .into_iter()
        .map(f16::f16_bits_to_f32)
        .collect();
    let actual_lse = log_sum_exp.to_host_vec(&stream)?;
    let actual_out = out.to_host_vec(&stream)?;
    common::assert_slice_close(&actual_probs, &expected_probs, 5.0e-4);
    common::assert_slice_close(&actual_lse, &expected_lse, 3.0e-5);
    common::assert_slice_close(&actual_out, &expected_out, 2.0e-3);

    let first_row_mass: f32 = actual_probs[..SEQ].iter().sum();
    let last_row = (SEQ - 1) * SEQ;
    let last_row_mass: f32 = actual_probs[last_row..last_row + SEQ].iter().sum();
    assert!(
        first_row_mass < 0.75,
        "StableMask should leave substantial pseudo-mass in the first row: {first_row_mass}"
    );
    assert!(
        (last_row_mass - 1.0).abs() <= 5.0e-4,
        "the final row has no future pseudo-logits: {last_row_mass}"
    );

    let run_backward = |reuse_forward_probs: bool| -> Result<Vec<f32>, Box<dyn Error>> {
        let mut softmax_d = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
        let mut qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * HEADS)?;
        let mut d_qkv = DeviceBuffer::<f32>::zeroed(&stream, SEQ * QKV_DIM)?;
        let mut d_qkv_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * SEQ)?;
        let mut d_qk_scale = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
        let mut backward_scratch = TcScratchBuffers::new_for_shape(&stream, HEADS, SEQ, HEAD_DIM)?;
        attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
            reuse_forward_probs,
            forward_probs_f16: reuse_forward_probs.then_some(&probabilities_f16),
            stream: &stream,
            tc_module: &tc,
            qkv: &qkv_f16,
            attention_out: &attention_out_f16,
            kda_v_new: None,
            kda_akk_inv: None,
            kda_w: None,
            kda_aqk: None,
            d_out: &d_out,
            qk_scale,
            log_sum_exp: &log_sum_exp,
            softmax_d: &mut softmax_d,
            qk_norm_max: &mut qk_norm_max,
            d_qkv: &mut d_qkv,
            d_qkv_chunk_amax: &mut d_qkv_chunk_amax,
            d_qk_scale: &mut d_qk_scale,
            accumulate_value_grad: false,
            scratch: backward_scratch.args(),
            row_count: SEQ as u32,
            seq_len: SEQ as u32,
            batch_size: 1,
            embedding_dim: EMBEDDING as u32,
            qkv_dim: QKV_DIM as u32,
            head_count: HEADS as u32,
            head_dim: HEAD_DIM as u32,
            attention_window: SEQ as u32,
            partial_key_offset: false,
            selective_attention: false,
            qk_norm_offset: 0,
            backward_mask_seed: 0x1234_5678,
            backward_tile_budget: 0.0,
        })?;
        Ok(d_qkv.to_host_vec(&stream)?)
    };
    let saved_gradients = run_backward(true)?;
    let recomputed_gradients = run_backward(false)?;
    common::assert_slice_close(&saved_gradients, &recomputed_gradients, 4.0e-3);

    for (token, head, dim, section) in [
        (4_usize, 0_usize, 1_usize, 0_usize),
        (1, 0, 0, 1),
        (7, 1, 2, 2),
    ] {
        let index = token * QKV_DIM + section * EMBEDDING + head * HEAD_DIM + dim;
        let mut plus_values = qkv_values.clone();
        plus_values[index] += EPS;
        let plus_qkv = DeviceBuffer::from_host(&stream, &plus_values)?;
        let plus = stable_mask_forward_loss(
            &stream,
            &attention,
            &tc,
            &plus_qkv,
            &d_out_values,
            SEQ,
            HEADS,
            HEAD_DIM,
            GAMMA,
        )?;

        let mut minus_values = qkv_values.clone();
        minus_values[index] -= EPS;
        let minus_qkv = DeviceBuffer::from_host(&stream, &minus_values)?;
        let minus = stable_mask_forward_loss(
            &stream,
            &attention,
            &tc,
            &minus_qkv,
            &d_out_values,
            SEQ,
            HEADS,
            HEAD_DIM,
            GAMMA,
        )?;

        let expected = (plus - minus) / (2.0 * EPS);
        let actual = if section < 2 {
            rotated_qk_gradient(
                &saved_gradients,
                token,
                head,
                dim,
                section,
                EMBEDDING,
                QKV_DIM,
                HEAD_DIM,
            )
        } else {
            saved_gradients[index]
        };
        let tolerance = expected.abs().max(actual.abs()) * 0.15 + 3.0e-3;
        assert!(
            (actual - expected).abs() <= tolerance,
            "StableMask gradient mismatch at token={token} head={head} dim={dim} \
             section={section}: actual={actual:.8e} finite_difference={expected:.8e} \
             tolerance={tolerance:.8e}"
        );
    }
    Ok(())
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn qknorm_backward_matches_scale_finite_difference() -> Result<(), Box<dyn Error>> {
    const SEQ: usize = 16;
    const HEADS: usize = 5;
    const HEAD_DIM: usize = 64;
    const EMBEDDING: usize = HEADS * HEAD_DIM;
    const QKV_DIM: usize = 3 * EMBEDDING;
    const SCALE: f32 = 4.0;
    const EPS: f32 = 0.25;

    let (_, stream, ptx) = common::cuda_test_context()?;
    let attention = AttentionModule::from_module(ptx.clone())?;
    let tc = F16TcMatmulModule::from_module(ptx)?;
    let qkv_values = qknorm_qkv(SEQ, HEADS, HEAD_DIM);
    let d_out_values = qknorm_d_out(SEQ, HEADS, HEAD_DIM);
    let qkv = DeviceBuffer::from_host(&stream, &qkv_values)?;
    let (qkv_f16, qkv_rounded) = f16::saved_f16(&stream, &tc, &qkv_values)?;
    let d_out = DeviceBuffer::from_host(&stream, &d_out_values)?;

    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(&stream, 0x02_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(&stream, &[SCALE])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut out = DeviceBuffer::<f32>::zeroed(&stream, SEQ * EMBEDDING)?;
    let mut attention_out_f16 = DeviceBuffer::<u16>::zeroed(&stream, SEQ * EMBEDDING)?;
    let mut probabilities_f16 = DeviceBuffer::<u16>::zeroed(&stream, HEADS * SEQ * SEQ)?;
    let mut log_sum_exp = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
    let mut forward_scratch = TcForwardScratchBuffers::new(&stream, HEADS, SEQ, HEAD_DIM)?;
    attention.causal_attention_tc(CausalAttentionTcArgs {
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv,
        qk_scale,
        out: &mut out,
        qkv_f16: None,
        attention_out_f16: Some(&mut attention_out_f16),
        forward_probs_f16: Some(&mut probabilities_f16),
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        log_sum_exp: &mut log_sum_exp,
        scratch: forward_scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: EMBEDDING as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: false,
        selective_attention: false,
        stable_mask_gamma: 0.0,
    })?;

    let mut softmax_d = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
    let mut qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * HEADS)?;
    let mut d_qkv = DeviceBuffer::<f32>::zeroed(&stream, SEQ * QKV_DIM)?;
    let mut d_qkv_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * SEQ)?;
    let mut d_qk_scale = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut backward_scratch = TcScratchBuffers::new_for_shape(&stream, HEADS, SEQ, HEAD_DIM)?;
    attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
        reuse_forward_probs: true,
        forward_probs_f16: Some(&probabilities_f16),
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv_f16,
        attention_out: &attention_out_f16,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        d_out: &d_out,
        qk_scale,
        log_sum_exp: &log_sum_exp,
        softmax_d: &mut softmax_d,
        qk_norm_max: &mut qk_norm_max,
        d_qkv: &mut d_qkv,
        d_qkv_chunk_amax: &mut d_qkv_chunk_amax,
        d_qk_scale: &mut d_qk_scale,
        accumulate_value_grad: false,
        scratch: backward_scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: EMBEDDING as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: false,
        selective_attention: false,
        qk_norm_offset: 0,
        backward_mask_seed: 0,
        backward_tile_budget: 0.0,
    })?;

    let plus = qknorm_forward_loss(
        &stream,
        &attention,
        &tc,
        &qkv,
        &d_out_values,
        SCALE + EPS,
        SEQ,
        HEADS,
        HEAD_DIM,
        false,
    )?;
    let minus = qknorm_forward_loss(
        &stream,
        &attention,
        &tc,
        &qkv,
        &d_out_values,
        SCALE - EPS,
        SEQ,
        HEADS,
        HEAD_DIM,
        false,
    )?;
    let expected_scale_grad = (plus - minus) / (2.0 * EPS);
    let scale_grads = d_qk_scale.to_host_vec(&stream)?;
    let actual_scale_grad = scale_grads[0];
    let tolerance = expected_scale_grad.abs() * 0.08 + 2.0e-3;
    assert!(
        (actual_scale_grad - expected_scale_grad).abs() <= tolerance,
        "qk scale gradient mismatch: actual={actual_scale_grad:.8e} \
         finite_difference={expected_scale_grad:.8e} tolerance={tolerance:.8e}"
    );
    assert!(scale_grads[1..].iter().all(|value| *value == 0.0));

    let gradients = d_qkv.to_host_vec(&stream)?;
    assert_qk_gradients_are_tangent(&qkv_rounded, &gradients, SEQ, HEADS, HEAD_DIM);

    let mut direct_value_grad = vec![0.0_f32; SEQ * QKV_DIM];
    for row in 0..SEQ {
        for col in 0..EMBEDDING {
            direct_value_grad[row * QKV_DIM + 2 * EMBEDDING + col] =
                ((row + col) as f32 % 11.0 - 5.0) * 0.00390625;
        }
    }
    let mut accumulated_grad = DeviceBuffer::from_host(&stream, &direct_value_grad)?;
    let mut accumulated_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * SEQ)?;
    let mut accumulated_softmax_d = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
    let mut accumulated_qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * HEADS)?;
    let mut accumulated_qk_scale_grad = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut accumulated_scratch = TcScratchBuffers::new_for_shape(&stream, HEADS, SEQ, HEAD_DIM)?;
    attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
        reuse_forward_probs: true,
        forward_probs_f16: Some(&probabilities_f16),
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv_f16,
        attention_out: &attention_out_f16,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        d_out: &d_out,
        qk_scale,
        log_sum_exp: &log_sum_exp,
        softmax_d: &mut accumulated_softmax_d,
        qk_norm_max: &mut accumulated_qk_norm_max,
        d_qkv: &mut accumulated_grad,
        d_qkv_chunk_amax: &mut accumulated_chunk_amax,
        d_qk_scale: &mut accumulated_qk_scale_grad,
        accumulate_value_grad: true,
        scratch: accumulated_scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: EMBEDDING as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: false,
        selective_attention: false,
        qk_norm_offset: 0,
        backward_mask_seed: 0,
        backward_tile_budget: 0.0,
    })?;
    let mut expected_accumulated = gradients.clone();
    for row in 0..SEQ {
        for col in 0..EMBEDDING {
            let index = row * QKV_DIM + 2 * EMBEDDING + col;
            expected_accumulated[index] += direct_value_grad[index];
        }
    }
    let accumulated = accumulated_grad.to_host_vec(&stream)?;
    common::assert_slice_close(&accumulated, &expected_accumulated, 1.0e-6);
    let accumulated_amax = accumulated_chunk_amax.to_host_vec(&stream)?;
    for (section, values) in accumulated.chunks(EMBEDDING).enumerate() {
        let expected_amax = values.iter().copied().map(f32::abs).fold(0.0, f32::max);
        assert_eq!(accumulated_amax[section].to_bits(), expected_amax.to_bits());
    }
    Ok(())
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn partial_key_offset_backward_matches_key_finite_differences() -> Result<(), Box<dyn Error>> {
    const SEQ: usize = 16;
    const HEADS: usize = 1;
    const HEAD_DIM: usize = 64;
    const EMBEDDING: usize = HEADS * HEAD_DIM;
    const QKV_DIM: usize = 3 * EMBEDDING;
    const SCALE: f32 = 4.0;
    const EPS: f32 = 0.015625;

    let (_, stream, ptx) = common::cuda_test_context()?;
    let attention = AttentionModule::from_module(ptx.clone())?;
    let tc = F16TcMatmulModule::from_module(ptx)?;
    let qkv_values = qknorm_qkv(SEQ, HEADS, HEAD_DIM);
    let d_out_values = qknorm_d_out(SEQ, HEADS, HEAD_DIM);
    let qkv = DeviceBuffer::from_host(&stream, &qkv_values)?;
    let (qkv_f16, qkv_rounded) = f16::saved_f16(&stream, &tc, &qkv_values)?;
    let d_out = DeviceBuffer::from_host(&stream, &d_out_values)?;

    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(&stream, 0x02_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(&stream, &[SCALE])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut out = DeviceBuffer::<f32>::zeroed(&stream, SEQ * EMBEDDING)?;
    let mut attention_out_f16 = DeviceBuffer::<u16>::zeroed(&stream, SEQ * EMBEDDING)?;
    let mut probabilities_f16 = DeviceBuffer::<u16>::zeroed(&stream, HEADS * SEQ * SEQ)?;
    let mut log_sum_exp = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
    let mut forward_scratch = TcForwardScratchBuffers::new(&stream, HEADS, SEQ, HEAD_DIM)?;
    attention.causal_attention_tc(CausalAttentionTcArgs {
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv,
        qk_scale,
        out: &mut out,
        qkv_f16: None,
        attention_out_f16: Some(&mut attention_out_f16),
        forward_probs_f16: Some(&mut probabilities_f16),
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        log_sum_exp: &mut log_sum_exp,
        scratch: forward_scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: EMBEDDING as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: true,
        selective_attention: false,
        stable_mask_gamma: 0.0,
    })?;

    let mut softmax_d = DeviceBuffer::<f32>::zeroed(&stream, HEADS * SEQ)?;
    let mut qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * HEADS)?;
    let mut d_qkv = DeviceBuffer::<f32>::zeroed(&stream, SEQ * QKV_DIM)?;
    let mut d_qkv_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * SEQ)?;
    let mut d_qk_scale = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut backward_scratch = TcScratchBuffers::new_for_shape(&stream, HEADS, SEQ, HEAD_DIM)?;
    attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
        reuse_forward_probs: true,
        forward_probs_f16: Some(&probabilities_f16),
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv_f16,
        attention_out: &attention_out_f16,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        d_out: &d_out,
        qk_scale,
        log_sum_exp: &log_sum_exp,
        softmax_d: &mut softmax_d,
        qk_norm_max: &mut qk_norm_max,
        d_qkv: &mut d_qkv,
        d_qkv_chunk_amax: &mut d_qkv_chunk_amax,
        d_qk_scale: &mut d_qk_scale,
        accumulate_value_grad: false,
        scratch: backward_scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: EMBEDDING as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: true,
        selective_attention: false,
        qk_norm_offset: 0,
        backward_mask_seed: 0,
        backward_tile_budget: 0.0,
    })?;

    let gradients = d_qkv.to_host_vec(&stream)?;
    assert_qk_gradients_are_tangent(&qkv_rounded, &gradients, SEQ, HEADS, HEAD_DIM);

    // Cover both shifted quarters, an unshifted dimension, the duplicated
    // first-token source, a middle token, and the final-token normalization
    // dependency. The forward finite difference is with respect to the
    // already-RoPE-rotated QKV tensor, so rotate the raw CUDA gradient back
    // into that coordinate system before comparing.
    for (token, dim) in [
        (0_usize, 8_usize),
        (0, 16),
        (0, 48),
        (4, 8),
        (4, 16),
        (4, 48),
        (15, 8),
        (15, 16),
        (15, 48),
    ] {
        let index = token * QKV_DIM + EMBEDDING + dim;
        let mut plus_values = qkv_values.clone();
        plus_values[index] += EPS;
        let plus_qkv = DeviceBuffer::from_host(&stream, &plus_values)?;
        let plus = qknorm_forward_loss(
            &stream,
            &attention,
            &tc,
            &plus_qkv,
            &d_out_values,
            SCALE,
            SEQ,
            HEADS,
            HEAD_DIM,
            true,
        )?;

        let mut minus_values = qkv_values.clone();
        minus_values[index] -= EPS;
        let minus_qkv = DeviceBuffer::from_host(&stream, &minus_values)?;
        let minus = qknorm_forward_loss(
            &stream,
            &attention,
            &tc,
            &minus_qkv,
            &d_out_values,
            SCALE,
            SEQ,
            HEADS,
            HEAD_DIM,
            true,
        )?;

        let expected = (plus - minus) / (2.0 * EPS);
        let actual = rotated_key_gradient(&gradients, token, dim, EMBEDDING, QKV_DIM, HEAD_DIM);
        let tolerance = expected.abs().max(actual.abs()) * 0.12 + 2.0e-3;
        assert!(
            (actual - expected).abs() <= tolerance,
            "partial key offset gradient mismatch at token={token} dim={dim}: \
             actual={actual:.8e} finite_difference={expected:.8e} \
             tolerance={tolerance:.8e}"
        );
    }
    Ok(())
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn materialized_tc_backward_matches_reference() -> Result<(), Box<dyn Error>> {
    let (_, stream, ptx) = common::cuda_test_context()?;
    let attention = AttentionModule::from_module(ptx.clone())?;
    let tc = F16TcMatmulModule::from_module(ptx)?;
    let case = case::simple_case();

    let (qkv, qkv_ref) = f16::saved_f16(&stream, &tc, &case.qkv)?;
    let (out, out_ref) = f16::saved_f16(&stream, &tc, &case.out)?;
    let (_, d_out_ref) = f16::saved_f16(&stream, &tc, &case.d_out)?;
    let d_out = DeviceBuffer::from_host(&stream, &case.d_out)?;
    let log_sum_exp = DeviceBuffer::from_host(&stream, &case.log_sum_exp)?;
    let expected = reference::backward(
        &qkv_ref,
        &out_ref,
        &case.d_out,
        &d_out_ref,
        &case.log_sum_exp,
    );
    let mut tc_softmax_d = DeviceBuffer::<f32>::zeroed(&stream, shape::TOKEN_COUNT * shape::HEADS)?;
    let mut tc_qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * shape::HEADS)?;
    let mut tc_grad = DeviceBuffer::<f32>::zeroed(&stream, shape::TOKEN_COUNT * shape::QKV_DIM)?;
    let mut tc_grad_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * shape::TOKEN_COUNT)?;
    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(&stream, 0_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(&stream, &[1.0_f32])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut tc_qk_scale_grad = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut scratch = TcScratchBuffers::new(&stream)?;
    let tc_chunk_count = attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
        reuse_forward_probs: false,
        forward_probs_f16: None,
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv,
        attention_out: &out,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        d_out: &d_out,
        qk_scale,
        log_sum_exp: &log_sum_exp,
        softmax_d: &mut tc_softmax_d,
        qk_norm_max: &mut tc_qk_norm_max,
        d_qkv: &mut tc_grad,
        d_qkv_chunk_amax: &mut tc_grad_chunk_amax,
        d_qk_scale: &mut tc_qk_scale_grad,
        accumulate_value_grad: false,
        scratch: scratch.args(),
        row_count: shape::TOKEN_COUNT as u32,
        seq_len: shape::TOKEN_COUNT as u32,
        batch_size: 1,
        embedding_dim: shape::EMBEDDING as u32,
        qkv_dim: shape::QKV_DIM as u32,
        head_count: shape::HEADS as u32,
        head_dim: shape::HEAD_DIM as u32,
        attention_window: shape::TOKEN_COUNT as u32,
        partial_key_offset: false,
        selective_attention: false,
        qk_norm_offset: 0,
        backward_mask_seed: 0,
        backward_tile_budget: 0.0,
    })?;

    let recomputed = tc_grad.to_host_vec(&stream)?;
    common::assert_slice_close(&recomputed, &expected, 1.0e-6);
    let chunk_amax = tc_grad_chunk_amax.to_host_vec(&stream)?;
    assert_eq!(tc_chunk_count as usize, chunk_amax.len());
    for (section, values) in recomputed.chunks(shape::EMBEDDING).enumerate() {
        let expected_amax = values.iter().copied().map(f32::abs).fold(0.0, f32::max);
        assert_eq!(chunk_amax[section].to_bits(), expected_amax.to_bits());
    }

    let mut direct_value_grad = vec![0.0_f32; shape::TOKEN_COUNT * shape::QKV_DIM];
    for token in 0..shape::TOKEN_COUNT {
        for col in 0..shape::EMBEDDING {
            direct_value_grad[token * shape::QKV_DIM + 2 * shape::EMBEDDING + col] =
                (col as f32 - 7.5) * 0.0078125;
        }
    }
    let mut accumulated_grad = DeviceBuffer::from_host(&stream, &direct_value_grad)?;
    let mut accumulated_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * shape::TOKEN_COUNT)?;
    let mut accumulated_softmax_d =
        DeviceBuffer::<f32>::zeroed(&stream, shape::TOKEN_COUNT * shape::HEADS)?;
    let mut accumulated_qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * shape::HEADS)?;
    let mut accumulated_qk_scale_grad = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut accumulated_scratch = TcScratchBuffers::new(&stream)?;
    let accumulated_chunk_count =
        attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
            reuse_forward_probs: false,
            forward_probs_f16: None,
            stream: &stream,
            tc_module: &tc,
            qkv: &qkv,
            attention_out: &out,
            kda_v_new: None,
            kda_akk_inv: None,
            kda_w: None,
            kda_aqk: None,
            d_out: &d_out,
            qk_scale,
            log_sum_exp: &log_sum_exp,
            softmax_d: &mut accumulated_softmax_d,
            qk_norm_max: &mut accumulated_qk_norm_max,
            d_qkv: &mut accumulated_grad,
            d_qkv_chunk_amax: &mut accumulated_chunk_amax,
            d_qk_scale: &mut accumulated_qk_scale_grad,
            accumulate_value_grad: true,
            scratch: accumulated_scratch.args(),
            row_count: shape::TOKEN_COUNT as u32,
            seq_len: shape::TOKEN_COUNT as u32,
            batch_size: 1,
            embedding_dim: shape::EMBEDDING as u32,
            qkv_dim: shape::QKV_DIM as u32,
            head_count: shape::HEADS as u32,
            head_dim: shape::HEAD_DIM as u32,
            attention_window: shape::TOKEN_COUNT as u32,
            partial_key_offset: false,
            selective_attention: false,
            qk_norm_offset: 0,
            backward_mask_seed: 0,
            backward_tile_budget: 0.0,
        })?;
    assert_eq!(accumulated_chunk_count, tc_chunk_count);
    let mut expected_accumulated = recomputed.clone();
    for token in 0..shape::TOKEN_COUNT {
        for col in 0..shape::EMBEDDING {
            let index = token * shape::QKV_DIM + 2 * shape::EMBEDDING + col;
            expected_accumulated[index] += direct_value_grad[index];
        }
    }
    let accumulated = accumulated_grad.to_host_vec(&stream)?;
    common::assert_slice_close(&accumulated, &expected_accumulated, 1.0e-6);
    let accumulated_amax = accumulated_chunk_amax.to_host_vec(&stream)?;
    for (section, values) in accumulated.chunks(shape::EMBEDDING).enumerate() {
        let expected_amax = values.iter().copied().map(f32::abs).fold(0.0, f32::max);
        assert_eq!(accumulated_amax[section].to_bits(), expected_amax.to_bits());
    }

    let mut saved_probs = vec![0_u16; shape::HEADS * shape::TOKEN_COUNT * shape::TOKEN_COUNT];
    for head in 0..shape::HEADS {
        let base = head * shape::TOKEN_COUNT * shape::TOKEN_COUNT;
        saved_probs[base] = 0x3c00;
        saved_probs[base + shape::TOKEN_COUNT] = 0x3800;
        saved_probs[base + shape::TOKEN_COUNT + 1] = 0x3800;
    }
    let mut reuse_softmax_d =
        DeviceBuffer::<f32>::zeroed(&stream, shape::TOKEN_COUNT * shape::HEADS)?;
    let mut reuse_qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * shape::HEADS)?;
    let mut reuse_grad = DeviceBuffer::<f32>::zeroed(&stream, shape::TOKEN_COUNT * shape::QKV_DIM)?;
    let mut reuse_grad_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * shape::TOKEN_COUNT)?;
    let mut reuse_qk_scale_grad = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut reuse_scratch = TcScratchBuffers::new(&stream)?;
    let saved_probs = DeviceBuffer::from_host(&stream, &saved_probs)?;
    attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
        reuse_forward_probs: true,
        forward_probs_f16: Some(&saved_probs),
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv,
        attention_out: &out,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        d_out: &d_out,
        qk_scale,
        log_sum_exp: &log_sum_exp,
        softmax_d: &mut reuse_softmax_d,
        qk_norm_max: &mut reuse_qk_norm_max,
        d_qkv: &mut reuse_grad,
        d_qkv_chunk_amax: &mut reuse_grad_chunk_amax,
        d_qk_scale: &mut reuse_qk_scale_grad,
        accumulate_value_grad: false,
        scratch: reuse_scratch.args(),
        row_count: shape::TOKEN_COUNT as u32,
        seq_len: shape::TOKEN_COUNT as u32,
        batch_size: 1,
        embedding_dim: shape::EMBEDDING as u32,
        qkv_dim: shape::QKV_DIM as u32,
        head_count: shape::HEADS as u32,
        head_dim: shape::HEAD_DIM as u32,
        attention_window: shape::TOKEN_COUNT as u32,
        partial_key_offset: false,
        selective_attention: false,
        qk_norm_offset: 0,
        backward_mask_seed: 0,
        backward_tile_budget: 0.0,
    })?;
    common::assert_slice_close(&reuse_grad.to_host_vec(&stream)?, &recomputed, 1.0e-6);
    Ok(())
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn sparse_tile_minimum_mass_uses_actual_draw_probability() -> Result<(), Box<dyn Error>> {
    const SEQ: usize = 64;
    const HEAD_DIM: usize = 64;
    const QKV_DIM: usize = 3 * HEAD_DIM;
    const DRAW_COUNT: u32 = 1 << 24;

    let (_, stream, ptx) = common::cuda_test_context()?;
    let attention = AttentionModule::from_module(ptx.clone())?;
    let tc = F16TcMatmulModule::from_module(ptx)?;
    // One represented probability at FP16's smallest positive value. With
    // budget12 and64 query rows, requested inclusion is3*2^-28. The U24
    // lottery accepts exactly its zero draw, so actual inclusion is2^-24.
    let mut probability_bits = vec![0_u16; SEQ * SEQ];
    probability_bits[0] = 1;
    let probabilities = DeviceBuffer::from_host(&stream, &probability_bits)?;
    let qkv = DeviceBuffer::<u16>::zeroed(&stream, SEQ * QKV_DIM)?;
    let attention_out = DeviceBuffer::<u16>::zeroed(&stream, SEQ * HEAD_DIM)?;
    let d_out = DeviceBuffer::<f32>::zeroed(&stream, SEQ * HEAD_DIM)?;
    let log_sum_exp = DeviceBuffer::<f32>::zeroed(&stream, SEQ)?;
    let mut softmax_d = DeviceBuffer::<f32>::zeroed(&stream, SEQ)?;
    let mut qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2)?;
    let mut d_qkv = DeviceBuffer::<f32>::zeroed(&stream, SEQ * QKV_DIM)?;
    let mut d_qkv_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * SEQ)?;
    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(&stream, 0)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(&stream, &[1.0_f32])?;
    let mut d_qk_scale = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut scratch = TcScratchBuffers::new_for_shape(&stream, 1, SEQ, HEAD_DIM)?;
    attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
        reuse_forward_probs: true,
        forward_probs_f16: Some(&probabilities),
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv,
        attention_out: &attention_out,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        d_out: &d_out,
        qk_scale: Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale),
        log_sum_exp: &log_sum_exp,
        softmax_d: &mut softmax_d,
        qk_norm_max: &mut qk_norm_max,
        d_qkv: &mut d_qkv,
        d_qkv_chunk_amax: &mut d_qkv_chunk_amax,
        d_qk_scale: &mut d_qk_scale,
        accumulate_value_grad: false,
        scratch: scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: HEAD_DIM as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: 1,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: false,
        selective_attention: false,
        qk_norm_offset: 0,
        backward_mask_seed: 0, // hash(0)==0 retains the only nonempty tile.
        backward_tile_budget: 12.0,
    })?;
    let scale = scratch.p().to_host_vec(&stream)?[0];
    assert_eq!(scale.to_bits(), (DRAW_COUNT as f32).to_bits());
    assert!(d_qkv.to_host_vec(&stream)?.iter().all(|&g| g == 0.0));
    Ok(())
}

// Count accepted U24 draws by monotone search through the original float
// comparison, independently of the production cutoff calculation.
fn accepted_u24_draws(q: f32) -> u32 {
    const DRAW_COUNT: u32 = 1 << 24;
    let (mut lo, mut hi) = (0, DRAW_COUNT);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if (mid as f32) / (DRAW_COUNT as f32) < q {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn sparse_tile_map_matches_probability_mass_and_seed() -> Result<(), Box<dyn Error>> {
    const SEQ: usize = 1024;
    const HEADS: usize = 1;
    const HEAD_DIM: usize = 64;
    const EMBEDDING: usize = HEADS * HEAD_DIM;
    const QKV_DIM: usize = 3 * EMBEDDING;
    const TILE: usize = 64;
    const TILES: usize = SEQ / TILE;
    const TILE_BUDGET: f32 = 12.0;
    const SEED: u32 = 0x1234_5678;

    let (_, stream, ptx) = common::cuda_test_context()?;
    let attention = AttentionModule::from_module(ptx.clone())?;
    let tc = F16TcMatmulModule::from_module(ptx)?;

    let mut probabilities = vec![0.0_f32; SEQ * SEQ];
    for query in 0..SEQ {
        let probability = 1.0 / (query + 1) as f32;
        for key in 0..=query {
            probabilities[query * SEQ + key] = probability;
        }
    }
    let (probabilities, rounded_probabilities) = f16::saved_f16(&stream, &tc, &probabilities)?;

    let qkv = DeviceBuffer::<u16>::zeroed(&stream, SEQ * QKV_DIM)?;
    let attention_out = DeviceBuffer::<u16>::zeroed(&stream, SEQ * EMBEDDING)?;
    let d_out = DeviceBuffer::<f32>::zeroed(&stream, SEQ * EMBEDDING)?;
    let log_sum_exp = DeviceBuffer::<f32>::zeroed(&stream, SEQ * HEADS)?;
    let mut softmax_d = DeviceBuffer::<f32>::zeroed(&stream, SEQ * HEADS)?;
    let mut qk_norm_max = DeviceBuffer::<f32>::zeroed(&stream, 2 * HEADS)?;
    let mut d_qkv = DeviceBuffer::<f32>::zeroed(&stream, SEQ * QKV_DIM)?;
    let mut d_qkv_chunk_amax = DeviceBuffer::<f32>::zeroed(&stream, 3 * SEQ)?;
    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(&stream, 0_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(&stream, &[1.0_f32])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut d_qk_scale = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut scratch = TcScratchBuffers::new_for_shape(&stream, HEADS, SEQ, HEAD_DIM)?;

    attention.causal_attention_backward_tc(CausalAttentionBackwardTcArgs {
        reuse_forward_probs: true,
        forward_probs_f16: Some(&probabilities),
        stream: &stream,
        tc_module: &tc,
        qkv: &qkv,
        attention_out: &attention_out,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        d_out: &d_out,
        qk_scale,
        log_sum_exp: &log_sum_exp,
        softmax_d: &mut softmax_d,
        qk_norm_max: &mut qk_norm_max,
        d_qkv: &mut d_qkv,
        d_qkv_chunk_amax: &mut d_qkv_chunk_amax,
        d_qk_scale: &mut d_qk_scale,
        accumulate_value_grad: false,
        scratch: scratch.args(),
        row_count: SEQ as u32,
        seq_len: SEQ as u32,
        batch_size: 1,
        embedding_dim: EMBEDDING as u32,
        qkv_dim: QKV_DIM as u32,
        head_count: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        attention_window: SEQ as u32,
        partial_key_offset: false,
        selective_attention: false,
        qk_norm_offset: 0,
        backward_mask_seed: SEED,
        backward_tile_budget: TILE_BUDGET,
    })?;

    let actual_scales = scratch.p().to_host_vec(&stream)?;
    let mut retained_stochastic_tiles = 0;
    let mut dropped_stochastic_tiles = 0;
    for query_tile in 0..TILES {
        for key_tile in 0..TILES {
            let tile_index = query_tile * TILES + key_tile;
            if key_tile > query_tile {
                assert_eq!(actual_scales[tile_index].to_bits(), 0.0_f32.to_bits());
                continue;
            }

            let mut tile_mass = 0.0;
            for query in query_tile * TILE..(query_tile + 1) * TILE {
                for key in key_tile * TILE..(key_tile + 1) * TILE {
                    tile_mass += rounded_probabilities[query * SEQ + key];
                }
            }
            let q = (TILE_BUDGET * tile_mass / TILE as f32).min(1.0);
            let random = (hash_u32(SEED ^ (tile_index as u32).wrapping_mul(0x9e37_79b9)) >> 8)
                as f32
                / 16_777_216.0;
            let accepted_draws = accepted_u24_draws(q);
            let expected = if q > 0.0 && random < q {
                16_777_216.0 / accepted_draws as f32
            } else {
                0.0
            };
            let actual = actual_scales[tile_index];
            let tolerance = expected.abs() * 1.0e-4 + 1.0e-6;
            assert!(
                (actual - expected).abs() <= tolerance,
                "tile ({query_tile}, {key_tile}) mismatch: actual={actual}, expected={expected}, \
                 q={q}, random={random}"
            );
            if q < 1.0 {
                if expected == 0.0 {
                    dropped_stochastic_tiles += 1;
                } else {
                    retained_stochastic_tiles += 1;
                }
            }
        }
    }
    assert!(retained_stochastic_tiles > 0);
    assert!(dropped_stochastic_tiles > 0);
    assert!(
        d_qkv
            .to_host_vec(&stream)?
            .iter()
            .all(|value| *value == 0.0)
    );
    Ok(())
}

fn hash_u32(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

fn qknorm_qkv(seq_len: usize, head_count: usize, head_dim: usize) -> Vec<f32> {
    let embedding = head_count * head_dim;
    let qkv_dim = 3 * embedding;
    let mut qkv = vec![0.0_f32; seq_len * qkv_dim];
    for token in 0..seq_len {
        for col in 0..embedding {
            let q = ((token * 5 + col * 3) % 17) as i32 - 8;
            let k = ((token * 7 + col * 5 + 3) % 19) as i32 - 9;
            let v = ((token * 11 + col * 2 + 1) % 23) as i32 - 11;
            let row = token * qkv_dim;
            qkv[row + col] = q as f32 * 0.0625;
            qkv[row + embedding + col] = k as f32 * 0.0625;
            qkv[row + 2 * embedding + col] = v as f32 * 0.03125;
        }
    }
    qkv
}

fn qknorm_d_out(seq_len: usize, head_count: usize, head_dim: usize) -> Vec<f32> {
    let embedding = head_count * head_dim;
    let mut values = vec![0.0_f32; seq_len * embedding];
    for token in 0..seq_len {
        for col in 0..embedding {
            let value = ((token * 3 + col * 7 + 2) % 13) as i32 - 6;
            values[token * embedding + col] = value as f32 * 0.03125;
        }
    }
    values
}

fn selective_qkv(seq_len: usize, head_count: usize, head_dim: usize) -> Vec<f32> {
    let embedding = head_count * head_dim;
    let qkv_dim = 3 * embedding;
    let mut values = vec![0.0_f32; seq_len * qkv_dim];
    for token in 0..seq_len {
        for head in 0..head_count {
            for dim in 0..head_dim {
                let row = token * qkv_dim;
                let col = head * head_dim + dim;
                let q = if head == 0 {
                    ((token * 3 + dim * 2) % 7 + 2) as f32 * 0.0625
                } else {
                    (((token * 5 + dim * 3) % 11) as i32 - 5) as f32 * 0.0625
                };
                let k = if head == 0 {
                    ((token * 2 + dim * 3) % 5 + 2) as f32 * 0.0625
                } else {
                    (((token * 7 + dim * 2 + 1) % 13) as i32 - 6) as f32 * 0.0625
                };
                let v = (((token * 11 + head * 5 + dim * 7) % 17) as i32 - 8) as f32 * 0.03125;
                values[row + col] = q;
                values[row + embedding + col] = k;
                values[row + 2 * embedding + col] = v;
            }
        }
    }
    values
}

fn selective_d_out(seq_len: usize, head_count: usize, head_dim: usize) -> Vec<f32> {
    let embedding = head_count * head_dim;
    let mut values = vec![0.0_f32; seq_len * embedding];
    for token in 0..seq_len {
        for col in 0..embedding {
            values[token * embedding + col] =
                (((token * 7 + col * 3 + 2) % 19) as i32 - 9) as f32 * 0.5;
        }
    }
    values
}

fn stable_mask_reference(
    qkv: &[f32],
    seq_len: usize,
    head_count: usize,
    head_dim: usize,
    gamma: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let embedding = head_count * head_dim;
    let qkv_dim = 3 * embedding;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut probs = vec![0.0_f32; head_count * seq_len * seq_len];
    let mut log_sum_exp = vec![0.0_f32; head_count * seq_len];
    let mut out = vec![0.0_f32; seq_len * embedding];

    for head in 0..head_count {
        for query in 0..seq_len {
            let score = |key: usize| {
                (0..head_dim)
                    .map(|dim| {
                        let q = qkv[query * qkv_dim + head * head_dim + dim];
                        let k = qkv[key * qkv_dim + embedding + head * head_dim + dim];
                        q * k
                    })
                    .sum::<f32>()
                    * scale
            };
            let pseudo_max = if query + 1 < seq_len {
                -((query + 1) as f32) * gamma
            } else {
                f32::NEG_INFINITY
            };
            let max_score = (0..=query)
                .map(score)
                .fold(pseudo_max, |max, value| max.max(value));
            let real_sum: f32 = (0..=query).map(|key| (score(key) - max_score).exp()).sum();
            let pseudo_sum: f32 = (query + 1..seq_len)
                .map(|key| (-(key as f32) * gamma - max_score).exp())
                .sum();
            let denom = real_sum + pseudo_sum;
            log_sum_exp[head * seq_len + query] = max_score + denom.ln();

            for key in 0..=query {
                let probability = (score(key) - max_score).exp() / denom;
                let probability_index = (head * seq_len + query) * seq_len + key;
                probs[probability_index] = probability;
                for dim in 0..head_dim {
                    out[query * embedding + head * head_dim + dim] +=
                        probability * qkv[key * qkv_dim + 2 * embedding + head * head_dim + dim];
                }
            }
        }
    }
    (probs, log_sum_exp, out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "the finite-difference helper mirrors the CUDA call"
)]
fn stable_mask_forward_loss(
    stream: &cuda_core::CudaStream,
    attention: &AttentionModule,
    tc: &F16TcMatmulModule,
    qkv: &DeviceBuffer<f32>,
    d_out: &[f32],
    seq_len: usize,
    head_count: usize,
    head_dim: usize,
    gamma: f32,
) -> Result<f32, Box<dyn Error>> {
    let embedding = head_count * head_dim;
    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(stream, 0_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(stream, &[1.0_f32])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut out = DeviceBuffer::<f32>::zeroed(stream, seq_len * embedding)?;
    let mut log_sum_exp = DeviceBuffer::<f32>::zeroed(stream, head_count * seq_len)?;
    let mut scratch = TcForwardScratchBuffers::new(stream, head_count, seq_len, head_dim)?;
    attention.causal_attention_tc(CausalAttentionTcArgs {
        stream,
        tc_module: tc,
        qkv,
        qk_scale,
        out: &mut out,
        qkv_f16: None,
        attention_out_f16: None,
        forward_probs_f16: None,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        log_sum_exp: &mut log_sum_exp,
        scratch: scratch.args(),
        row_count: seq_len as u32,
        seq_len: seq_len as u32,
        batch_size: 1,
        embedding_dim: embedding as u32,
        qkv_dim: (3 * embedding) as u32,
        head_count: head_count as u32,
        head_dim: head_dim as u32,
        attention_window: seq_len as u32,
        partial_key_offset: false,
        selective_attention: false,
        stable_mask_gamma: gamma,
    })?;
    Ok(out
        .to_host_vec(stream)?
        .iter()
        .zip(d_out)
        .map(|(out, grad)| out * grad)
        .sum())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the finite-difference helper mirrors the CUDA call"
)]
fn selective_forward_loss(
    stream: &cuda_core::CudaStream,
    attention: &AttentionModule,
    tc: &F16TcMatmulModule,
    qkv: &DeviceBuffer<f32>,
    d_out: &[f32],
    seq_len: usize,
    head_count: usize,
    head_dim: usize,
) -> Result<f32, Box<dyn Error>> {
    let embedding = head_count * head_dim;
    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(stream, 0_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(stream, &[1.0_f32])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut out = DeviceBuffer::<f32>::zeroed(stream, seq_len * embedding)?;
    let mut log_sum_exp = DeviceBuffer::<f32>::zeroed(stream, head_count * seq_len)?;
    let mut scratch = TcForwardScratchBuffers::new(stream, head_count, seq_len, head_dim)?;
    attention.causal_attention_tc(CausalAttentionTcArgs {
        stream,
        tc_module: tc,
        qkv,
        qk_scale,
        out: &mut out,
        qkv_f16: None,
        attention_out_f16: None,
        forward_probs_f16: None,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        log_sum_exp: &mut log_sum_exp,
        scratch: scratch.args(),
        row_count: seq_len as u32,
        seq_len: seq_len as u32,
        batch_size: 1,
        embedding_dim: embedding as u32,
        qkv_dim: (3 * embedding) as u32,
        head_count: head_count as u32,
        head_dim: head_dim as u32,
        attention_window: seq_len as u32,
        partial_key_offset: false,
        selective_attention: true,
        stable_mask_gamma: 0.0,
    })?;
    Ok(out
        .to_host_vec(stream)?
        .iter()
        .zip(d_out)
        .map(|(out, grad)| out * grad)
        .sum())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the finite-difference helper mirrors the CUDA call"
)]
fn qknorm_forward_loss(
    stream: &cuda_core::CudaStream,
    attention: &AttentionModule,
    tc: &F16TcMatmulModule,
    qkv: &DeviceBuffer<f32>,
    d_out: &[f32],
    scale: f32,
    seq_len: usize,
    head_count: usize,
    head_dim: usize,
    partial_key_offset: bool,
) -> Result<f32, Box<dyn Error>> {
    let embedding = head_count * head_dim;
    let (qk_scale_bytes, qk_scale_scales) = canonical_qk_scale_storage(stream, 0x02_u8)?;
    let qk_scale_global_scale = DeviceBuffer::from_host(stream, &[scale])?;
    let qk_scale =
        Nvfp4DeviceTensor::new(&qk_scale_bytes, &qk_scale_scales, &qk_scale_global_scale);
    let mut out = DeviceBuffer::<f32>::zeroed(stream, seq_len * embedding)?;
    let mut log_sum_exp = DeviceBuffer::<f32>::zeroed(stream, head_count * seq_len)?;
    let mut scratch = TcForwardScratchBuffers::new(stream, head_count, seq_len, head_dim)?;
    attention.causal_attention_tc(CausalAttentionTcArgs {
        stream,
        tc_module: tc,
        qkv,
        qk_scale,
        out: &mut out,
        qkv_f16: None,
        attention_out_f16: None,
        forward_probs_f16: None,
        kda_v_new: None,
        kda_akk_inv: None,
        kda_w: None,
        kda_aqk: None,
        log_sum_exp: &mut log_sum_exp,
        scratch: scratch.args(),
        row_count: seq_len as u32,
        seq_len: seq_len as u32,
        batch_size: 1,
        embedding_dim: embedding as u32,
        qkv_dim: (3 * embedding) as u32,
        head_count: head_count as u32,
        head_dim: head_dim as u32,
        attention_window: seq_len as u32,
        partial_key_offset,
        selective_attention: false,
        stable_mask_gamma: 0.0,
    })?;
    Ok(out
        .to_host_vec(stream)?
        .iter()
        .zip(d_out)
        .map(|(out, grad)| out * grad)
        .sum())
}

fn rotated_key_gradient(
    gradients_raw: &[f32],
    token: usize,
    dim: usize,
    embedding: usize,
    qkv_dim: usize,
    head_dim: usize,
) -> f32 {
    let pair_start = dim & !1;
    let base = token * qkv_dim + embedding + pair_start;
    let raw_even = gradients_raw[base];
    let raw_odd = gradients_raw[base + 1];
    let angle = token as f32 * (-9.210_340_5 * pair_start as f32 / head_dim as f32).exp();
    let (sin, cos) = angle.sin_cos();
    if dim.is_multiple_of(2) {
        raw_even * cos - raw_odd * sin
    } else {
        raw_odd * cos + raw_even * sin
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the test needs explicit Q/K coordinates"
)]
fn rotated_qk_gradient(
    gradients_raw: &[f32],
    token: usize,
    head: usize,
    dim: usize,
    section: usize,
    embedding: usize,
    qkv_dim: usize,
    head_dim: usize,
) -> f32 {
    let pair_start = dim & !1;
    let base = token * qkv_dim + section * embedding + head * head_dim + pair_start;
    let raw_even = gradients_raw[base];
    let raw_odd = gradients_raw[base + 1];
    let angle = token as f32 * (-9.210_340_5 * pair_start as f32 / head_dim as f32).exp();
    let (sin, cos) = angle.sin_cos();
    if dim.is_multiple_of(2) {
        raw_even * cos - raw_odd * sin
    } else {
        raw_odd * cos + raw_even * sin
    }
}

fn assert_qk_gradients_are_tangent(
    qkv_rotated: &[f32],
    gradients_raw: &[f32],
    seq_len: usize,
    head_count: usize,
    head_dim: usize,
) {
    let embedding = head_count * head_dim;
    let qkv_dim = 3 * embedding;
    for token in 0..seq_len {
        for section in 0..2 {
            for head in 0..head_count {
                let offset = section * embedding + head * head_dim;
                let mut dot = 0.0_f32;
                let mut value_sumsq = 0.0_f32;
                let mut grad_sumsq = 0.0_f32;
                for dim in (0..head_dim).step_by(2) {
                    let angle = token as f32 * (-9.210_340_5 * dim as f32 / head_dim as f32).exp();
                    let (sin, cos) = angle.sin_cos();
                    let base = token * qkv_dim + offset + dim;
                    let grad_even = gradients_raw[base];
                    let grad_odd = gradients_raw[base + 1];
                    let rotated_grad_even = grad_even * cos - grad_odd * sin;
                    let rotated_grad_odd = grad_odd * cos + grad_even * sin;
                    let value_even = qkv_rotated[base];
                    let value_odd = qkv_rotated[base + 1];
                    dot += value_even * rotated_grad_even + value_odd * rotated_grad_odd;
                    value_sumsq += value_even * value_even + value_odd * value_odd;
                    grad_sumsq +=
                        rotated_grad_even * rotated_grad_even + rotated_grad_odd * rotated_grad_odd;
                }
                let scale = (value_sumsq * grad_sumsq).sqrt();
                let tolerance = scale * 2.0e-3 + 1.0e-5;
                assert!(
                    dot.abs() <= tolerance,
                    "normalization VJP is not tangent at token={token} head={head} \
                     section={section}: dot={dot:.8e} tolerance={tolerance:.8e}"
                );
            }
        }
    }
}
