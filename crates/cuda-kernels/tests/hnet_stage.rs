use cuda_core::{CudaStream, DeviceBuffer};
use rust_kernels_cuda::hnet_stage::{HnetDocumentSpans, HnetStage, RatioObjective, StageShape};

mod common;

const HALF_INTEGERS: [u16; 13] = [
    0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0x4880, 0x4900, 0x4980,
    0x4a00,
];

fn fp16(values: &[i8]) -> Vec<u16> {
    values
        .iter()
        .map(|&value| {
            HALF_INTEGERS[value.unsigned_abs() as usize] | if value < 0 { 1 << 15 } else { 0 }
        })
        .collect()
}

const DOC_WIDTH: usize = 128;
const ROUTER_WIDTH: usize = 4;

struct DocumentInput {
    queries: Vec<u16>,
    keys: Vec<u16>,
    encoded: Vec<u16>,
    d_expanded: Vec<f32>,
}

impl DocumentInput {
    fn new(rows: usize) -> Self {
        Self {
            queries: vec![0x7e00; rows * ROUTER_WIDTH],
            keys: vec![0x7e00; rows * ROUTER_WIDTH],
            encoded: vec![0x7e00; rows * DOC_WIDTH],
            d_expanded: vec![f32::NAN; rows * DOC_WIDTH],
        }
    }

    fn fill(&mut self, begin: usize, length: usize, document: usize) {
        for position in 0..length {
            let row = begin + position;
            let route = row * ROUTER_WIDTH;
            let data = row * DOC_WIDTH;
            self.queries[route..route + ROUTER_WIDTH].copy_from_slice(&fp16(&[1, 0, 0, 0]));
            let key = match position % 4 {
                0 => [1, 0, 0, 0],
                1 => [1, 2, 0, 0],
                _ => [-1, 1, 0, 0],
            };
            self.keys[route..route + ROUTER_WIDTH].copy_from_slice(&fp16(&key));
            self.encoded[data..data + DOC_WIDTH]
                .copy_from_slice(&fp16(&[(document + position + 1) as i8; DOC_WIDTH]));
            self.d_expanded[data..data + DOC_WIDTH]
                .fill((2 * document + position + 1) as f32 / 8.0);
        }
    }
}

struct DocumentResult {
    stride: usize,
    spans: Vec<[u32; 2]>,
    selected: usize,
    ratio: f32,
    gathered: Vec<u16>,
    expanded: Vec<f32>,
    d_inner: Vec<f32>,
    d_encoded: Vec<f32>,
    d_queries: Vec<f32>,
    d_keys: Vec<f32>,
}

fn run_documents(
    stream: &CudaStream,
    stage: &HnetStage,
    input: &DocumentInput,
    stride: usize,
    lengths: &[u32],
    spans: Option<&[[u32; 2]]>,
) -> Result<DocumentResult, Box<dyn std::error::Error>> {
    use rust_kernels_cuda::nvfp4::{Nvfp4DeviceTensor, csf};

    let shape = StageShape {
        batch: lengths.len() as u32,
        outer_stride: stride as u32,
        features: DOC_WIDTH as u32,
        router_width: ROUTER_WIDTH as u32,
        inner_alignment: if spans.is_some() { 128 } else { 1 },
    };
    let objective = RatioObjective {
        target: 4.0,
        weight: 0.3,
    };
    let lengths = DeviceBuffer::from_host(stream, lengths)?;
    let q = DeviceBuffer::from_host(stream, &input.queries)?;
    let k = DeviceBuffer::from_host(stream, &input.keys)?;
    let encoded = DeviceBuffer::from_host(stream, &input.encoded)?;
    let d_expanded = DeviceBuffer::from_host(stream, &input.d_expanded)?;
    let documents = spans
        .map(|spans| HnetDocumentSpans::from_host(stream, shape.batch, shape.outer_stride, spans))
        .transpose()?;
    let plan = if let Some(documents) = &documents {
        stage.route_documents(stream, &q, &k, &lengths, shape, objective, documents)?
    } else {
        stage.route(stream, &q, &k, &lengths, shape, objective)?
    };
    let inner = stage.gather(&plan, &encoded)?;
    let smoothed = stage.smooth_chunks(&plan, &inner)?;
    let reverse = stage.backward(&smoothed, &d_expanded)?;

    let skip = DeviceBuffer::zeroed(stream, input.encoded.len())?;
    let biases = DeviceBuffer::zeroed(stream, DOC_WIDTH / 2)?;
    let encoded_scales = csf::encode_host(&[0x38; DOC_WIDTH / 16], 1, DOC_WIDTH);
    let scales = DeviceBuffer::from_host(stream, &encoded_scales)?;
    let global = DeviceBuffer::from_host(stream, &[1.0_f32])?;
    let expanded = stage.decoder_input(
        &smoothed,
        &skip,
        Nvfp4DeviceTensor::new(&biases, &scales, &global),
    )?;
    stream.synchronize()?;
    let d_encoded = stage.scatter(&plan, &reverse.d_inner)?;
    let inner_stride = plan.inner_stride() as usize;
    let spans = if let Some(spans) = plan.read_inner_document_spans()? {
        spans
    } else {
        plan.inner_lengths()
            .to_host_vec(stream)?
            .into_iter()
            .enumerate()
            .map(|(row, length)| {
                let first = (row * inner_stride) as u32;
                [first, first + length]
            })
            .collect()
    };
    let padded_rows = lengths.len() * inner_stride;
    let width = DOC_WIDTH + 2;
    let padding = DeviceBuffer::from_host(stream, &fp16(&[3, 5]))?;
    let poison = vec![f32::NAN; padded_rows * width];
    let mut residual = DeviceBuffer::from_host(stream, &poison)?;
    stage.write_residual(&plan, &inner, width as u32, Some(&padding), &mut residual)?;
    let residual = residual.to_host_vec(stream)?;
    let d_residual = DeviceBuffer::from_host(stream, &vec![1.0f32; padded_rows * width])?;
    let width_adj = stage.split_input_adjoint(&plan, &d_residual, width as u32)?;
    let d_features = width_adj.d_features.to_host_vec(stream)?;
    for row in 0..padded_rows {
        let active = spans
            .iter()
            .any(|&[lo, hi]| (lo..hi).contains(&(row as u32)));
        let expected_pad = if active { [3.0, 5.0] } else { [0.0, 0.0] };
        assert_eq!(
            residual[row * width + DOC_WIDTH..(row + 1) * width],
            expected_pad
        );
        assert_eq!(
            d_features[row * DOC_WIDTH..(row + 1) * DOC_WIDTH],
            [f32::from(u8::from(active)); DOC_WIDTH]
        );
    }
    assert_eq!(
        width_adj.d_padding.unwrap().to_host_vec(stream)?,
        [plan.routed_chunks() as f32; 2]
    );

    Ok(DocumentResult {
        stride: inner_stride,
        spans,
        selected: plan.routed_chunks() as usize,
        ratio: plan.ratio_loss().to_host_vec(stream)?[0],
        gathered: inner.to_host_vec(stream)?,
        expanded: expanded.to_host_vec(stream)?,
        d_inner: reverse.d_inner.to_host_vec(stream)?,
        d_encoded: d_encoded.to_host_vec(stream)?,
        d_queries: reverse.d_queries.to_host_vec(stream)?,
        d_keys: reverse.d_keys.to_host_vec(stream)?,
    })
}

#[test]
#[ignore = "uses native H-Net document routing and dechunking on sm_120a"]
fn packed_hnet_routing_matches_independent_documents() -> Result<(), Box<dyn std::error::Error>> {
    let (_, stream, stage) = common::cuda_test_module(HnetStage::from_module)?;
    const PACKED_STRIDE: usize = 256;
    const SEPARATE_STRIDE: usize = 8;
    let spans = [[0, 5], [64, 68], [128, 129], [256, 262], [384, 391]];
    let lengths = spans.map(|[lo, hi]| hi - lo);
    let mut packed_inputs = DocumentInput::new(2 * PACKED_STRIDE);
    let mut separate_inputs = DocumentInput::new(spans.len() * SEPARATE_STRIDE);
    for (doc, &[lo, hi]) in spans.iter().enumerate() {
        packed_inputs.fill(lo as usize, (hi - lo) as usize, doc);
        separate_inputs.fill(doc * SEPARATE_STRIDE, (hi - lo) as usize, doc);
    }
    let packed = run_documents(
        &stream,
        &stage,
        &packed_inputs,
        PACKED_STRIDE,
        &[129, 135],
        Some(&spans),
    )?;
    let separate = run_documents(
        &stream,
        &stage,
        &separate_inputs,
        SEPARATE_STRIDE,
        &lengths,
        None,
    )?;
    assert_eq!(packed.stride, 256);
    assert_eq!(packed.selected, separate.selected);
    assert_eq!(packed.ratio, separate.ratio);
    assert!(packed.d_queries.iter().any(|&x| x != 0.0));
    assert!(packed.d_keys.iter().any(|&x| x != 0.0));
    for (doc, &[lo, hi]) in spans.iter().enumerate() {
        let lo = lo as usize;
        let hi = hi as usize;
        let sep = doc * SEPARATE_STRIDE;
        for (a, b, width) in [
            (&packed.expanded, &separate.expanded, DOC_WIDTH),
            (&packed.d_encoded, &separate.d_encoded, DOC_WIDTH),
            (&packed.d_queries, &separate.d_queries, ROUTER_WIDTH),
            (&packed.d_keys, &separate.d_keys, ROUTER_WIDTH),
        ] {
            assert_eq!(
                a[lo * width..hi * width],
                b[sep * width..(sep + hi - lo) * width]
            );
        }
        let [begin, end] = packed.spans[doc].map(|row| row as usize * DOC_WIDTH);
        let [a, b] = separate.spans[doc].map(|row| row as usize * DOC_WIDTH);
        assert_eq!(packed.gathered[begin..end], separate.gathered[a..b]);
        assert_eq!(packed.d_inner[begin..end], separate.d_inner[a..b]);
    }
    for row in 0..2 * PACKED_STRIDE {
        for (values, width, active) in [
            (&packed.expanded, DOC_WIDTH, &spans[..]),
            (&packed.d_inner, DOC_WIDTH, &packed.spans[..]),
            (&packed.d_encoded, DOC_WIDTH, &spans[..]),
            (&packed.d_queries, ROUTER_WIDTH, &spans[..]),
            (&packed.d_keys, ROUTER_WIDTH, &spans[..]),
        ] {
            if !active
                .iter()
                .any(|&[lo, hi]| (lo..hi).contains(&(row as u32)))
            {
                assert_eq!(values[row * width..(row + 1) * width], vec![0.0; width]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "uses the CUDA H-Net decoder and its generated sm_120a PTX"]
fn fused_decoder_preserves_causal_expansion_and_skip_rounding()
-> Result<(), Box<dyn std::error::Error>> {
    use rust_kernels_cuda::nvfp4::{Nvfp4DeviceTensor, csf};

    const WIDTH: usize = 128;
    let (_, stream, stage) = common::cuda_test_module(HnetStage::from_module)?;
    let mut queries = [1, 0, 0, 0].repeat(8);
    queries[4..8].copy_from_slice(&[1, 1, 1, 1]);
    let mut keys = [1, 0, 0, 0].repeat(8);
    keys[8..12].copy_from_slice(&[-1, -1, -1, 1]);
    keys[12] = -1;
    let queries = DeviceBuffer::from_host(&stream, &fp16(&queries))?;
    let keys = DeviceBuffer::from_host(&stream, &fp16(&keys))?;
    let lengths = DeviceBuffer::from_host(&stream, &[4_u32, 1])?;
    let plan = stage.route(
        &stream,
        &queries,
        &keys,
        &lengths,
        StageShape {
            batch: 2,
            outer_stride: 4,
            features: WIDTH as u32,
            router_width: 4,
            inner_alignment: 1,
        },
        RatioObjective {
            target: 4.0,
            weight: 0.03,
        },
    )?;
    assert_eq!(plan.inner_lengths().to_host_vec(&stream)?, [3, 1]);
    assert_eq!(plan.routed_chunks(), 4);

    let mut compact = fp16(&[2; WIDTH]);
    compact.extend(fp16(&[6; WIDTH]));
    compact.extend(fp16(&[0; WIDTH]));
    compact.extend(fp16(&[-3; WIDTH]));
    compact.extend([0x7e00; 2 * WIDTH]);
    let inner = DeviceBuffer::from_host(&stream, &compact)?;
    let smoothed = stage.smooth_chunks(&plan, &inner)?;
    let mut skip = [-0.75_f32; 8 * WIDTH];
    skip[0] = 16_777_216.0;
    skip[5 * WIDTH..].fill(f32::NAN);
    let skip_dev = DeviceBuffer::from_host(&stream, &skip)?;
    let biases = DeviceBuffer::from_host(&stream, &[0x22_u8; WIDTH / 2])?;
    let scales =
        DeviceBuffer::from_host(&stream, &csf::encode_host(&[0x38; WIDTH / 16], 1, WIDTH))?;
    let global = DeviceBuffer::from_host(&stream, &[1.0_f32])?;
    let actual = stage
        .decoder_input(
            &smoothed,
            &skip_dev,
            Nvfp4DeviceTensor::new(&biases, &scales, &global),
        )?
        .to_host_vec(&stream)?;
    let restored = [2.0_f32, 2.0, 5.0, 5.0, -3.0];
    assert_eq!(actual.len(), skip.len());
    for (index, value) in actual.into_iter().enumerate() {
        if index / WIDTH == 3 {
            // A boundary with p=1 still keeps a small amount of the previous
            // chunk through the released EMA's clamp.
            common::assert_close(value, 0.25 + 5.0e-4, 1.0e-6);
            continue;
        }
        let expected = restored
            .get(index / WIDTH)
            .map_or(0.0, |chunk| chunk + (skip[index] + 1.0));
        assert_eq!(
            value.to_bits(),
            expected.to_bits(),
            "decoder element {index}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "uses the CUDA H-Net RMSNorm and width-truncation adjoint"]
fn hnet_rms_uses_the_full_width_and_ignores_padding() -> Result<(), Box<dyn std::error::Error>> {
    use rust_kernels_cuda::{
        hnet_rms_norm::{RmsForward, RmsNormModule, RmsShape},
        nvfp4::{Nvfp4DeviceTensor, csf},
    };

    const WIDTH: usize = 128;
    let (_, stream, norm) = common::cuda_test_module(RmsNormModule::from_module)?;
    let mut rows = [1.0_f32; 2 * WIDTH];
    rows[WIDTH - 1] = 3.0;
    rows[WIDTH..].fill(f32::NAN);
    let input = DeviceBuffer::from_host(&stream, &rows)?;
    let lengths = DeviceBuffer::from_host(&stream, &[1_u32])?;
    let bytes = DeviceBuffer::from_host(&stream, &[0x22_u8; WIDTH / 2])?;
    let scales =
        DeviceBuffer::from_host(&stream, &csf::encode_host(&[0x38; WIDTH / 16], 1, WIDTH))?;
    let global = DeviceBuffer::from_host(&stream, &[1.0_f32])?;
    let (value, tape) = norm.residual(RmsForward {
        stream: &stream,
        residual: &input,
        lengths: &lengths,
        scale: Nvfp4DeviceTensor::new(&bytes, &scales, &global),
        shape: RmsShape {
            batch: 1,
            stride: 2,
            width: WIDTH as u32,
            output_width: 2,
        },
    })?;
    let inverse = (136.0_f32 / WIDTH as f32 + 1e-5).sqrt().recip();
    common::assert_slice_close(
        &value.to_host_vec(&stream)?,
        &[inverse, inverse, 0.0, 0.0],
        1e-6,
    );

    let gradient = DeviceBuffer::from_host(&stream, &[1.0_f32, 0.0, f32::NAN, f32::NAN])?;
    let (d_input, d_scale) = norm.backward(&stream, tape, &gradient)?;
    let d_input = d_input.to_host_vec(&stream)?;
    let mean = inverse * inverse / WIDTH as f32;
    common::assert_close(d_input[0], inverse * (1.0 - mean), 2e-5);
    common::assert_close(d_input[WIDTH - 1], -3.0 * inverse * mean, 3e-5);
    assert!(d_input[WIDTH..].iter().all(|&grad| grad == 0.0));
    let d_scale = d_scale.to_host_vec(&stream)?;
    common::assert_close(d_scale[0], inverse, 3e-4);
    assert!(d_scale[1..].iter().all(|&grad| grad == 0.0));
    Ok(())
}

#[test]
#[ignore = "uses the CUDA H-Net stage and its generated sm_120a PTX"]
fn ragged_hnet_stage_matches_causal_forward_and_backward() -> Result<(), Box<dyn std::error::Error>>
{
    let (_, stream, stage) = common::cuda_test_module(HnetStage::from_module)?;
    let mut q = [1, 0, 0, 0].repeat(10);
    q[4..8].copy_from_slice(&[1, 1, 1, 1]);
    let mut k = [1, 0, 0, 0].repeat(10);
    k[4..8].copy_from_slice(&[0, 1, 0, 0]);
    k[8..12].copy_from_slice(&[-1, -1, -1, 1]);
    k[16] = -1;
    let q = fp16(&q);
    let mut k = fp16(&k);
    // Close to opposite, but with a nonzero cosine derivative. The router
    // rounds this boundary probability to one in its FP16 tape.
    k[17] = 0x2400; // 1/64
    let encoded = fp16(&[2, 4, 9, 9, 6, 8, 9, 9, 10, 12, 1, 2, 9, 9, 9, 9, 9, 9, 9, 9]);
    let lengths = [5, 2];
    let d_expanded = [1.0; 20];
    let q_dev = DeviceBuffer::from_host(&stream, &q)?;
    let k_dev = DeviceBuffer::from_host(&stream, &k)?;
    let encoded_dev = DeviceBuffer::from_host(&stream, &encoded)?;
    let length_dev = DeviceBuffer::from_host(&stream, &lengths)?;
    let d_expanded_dev = DeviceBuffer::from_host(&stream, &d_expanded)?;
    let plan = stage.route(
        &stream,
        &q_dev,
        &k_dev,
        &length_dev,
        StageShape {
            batch: 2,
            outer_stride: 5,
            features: 2,
            router_width: 4,
            inner_alignment: 1,
        },
        RatioObjective {
            target: 4.0,
            weight: 0.03,
        },
    )?;
    assert_eq!(plan.inner_stride(), 3);
    assert_eq!(plan.inner_lengths().to_host_vec(&stream)?, [3, 1]);
    common::assert_slice_close(
        &plan.ratio_loss().to_host_vec(&stream)?,
        &[0.03 * 79.0 / 49.0],
        1e-6,
    );

    let gathered = stage.gather(&plan, &encoded_dev)?;
    assert_eq!(
        gathered.to_host_vec(&stream)?,
        fp16(&[2, 4, 6, 8, 10, 12, 1, 2, 0, 0, 0, 0])
    );
    let padding = DeviceBuffer::from_host(&stream, &fp16(&[3, 5]))?;
    let mut residual = DeviceBuffer::zeroed(&stream, 24)?;
    stage.write_residual(&plan, &gathered, 4, Some(&padding), &mut residual)?;
    assert_eq!(
        residual.to_host_vec(&stream)?,
        [
            2., 4., 3., 5., 6., 8., 3., 5., 10., 12., 3., 5., 1., 2., 3., 5., 0., 0., 0., 0., 0.,
            0., 0., 0.,
        ]
    );
    assert_eq!(
        stage
            .read_residual(&plan, &residual, 4)?
            .to_host_vec(&stream)?,
        gathered.to_host_vec(&stream)?
    );
    let d_narrow = DeviceBuffer::from_host(&stream, &[1.0; 12])?;
    let d_wide = stage.widen_output_adjoint(&plan, &d_narrow, 4)?;
    assert_eq!(
        d_wide.to_host_vec(&stream)?,
        [
            1., 1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.,
            0., 0.,
        ]
    );
    let d_wide = DeviceBuffer::from_host(&stream, &[1.0, 2.0, 3.0, 4.0].repeat(6))?;
    let width_adjoint = stage.split_input_adjoint(&plan, &d_wide, 4)?;
    assert_eq!(
        width_adjoint.d_features.to_host_vec(&stream)?,
        [1., 2., 1., 2., 1., 2., 1., 2., 0., 0., 0., 0.]
    );
    assert_eq!(
        width_adjoint.d_padding.unwrap().to_host_vec(&stream)?,
        [12., 16.]
    );

    // Use the identity as the inner model to isolate the hierarchy operators.
    let smoothed = stage.smooth_chunks(&plan, &gathered)?;
    let reverse = stage.backward(&smoothed, &d_expanded_dev)?;
    let cap = 1.0_f32 - 1.0e-4;
    let d_middle = 2.0 + (1.0 - cap);
    let first = cap * (2.0 + 0.25 * d_middle);
    let middle = 0.75 * d_middle;
    common::assert_slice_close(
        &reverse.d_inner.to_host_vec(&stream)?,
        &[
            first,
            first,
            middle,
            middle,
            cap,
            cap,
            2.0 * cap,
            2.0 * cap,
            0.,
            0.,
            0.,
            0.,
        ],
        1e-6,
    );
    let d_ratio = 0.03 * (4.0 / 3.0) * (16.0 / 7.0 - 1.0) / 7.0;
    // The tied pair continues the previous chunk, so its STE adjoint is
    // negative. The selected pair gets both the STE and smoothing terms.
    let d_tied_cosine = -0.5 * (-6.0 + d_ratio);
    let d_selected_cosine = -0.5 * (12.0 + 8.0 * d_middle + d_ratio);
    let mut d_q = [0.0; 40];
    let mut d_k = [0.0; 40];
    d_q[1] = d_tied_cosine;
    d_k[4] = d_tied_cosine;
    for feature in 0..3 {
        d_q[4 + feature] = -0.125 * d_selected_cosine;
        d_k[8 + feature] = 0.125 * d_selected_cosine;
    }
    d_q[7] = 0.375 * d_selected_cosine;
    d_k[11] = 0.375 * d_selected_cosine;
    // The saturated boundary receives the STE dot product (10 + 12) and
    // the ratio adjoint. The output difference of the EMA contributes zero.
    let d_saturated_cosine = -0.5 * (22.0 + d_ratio);
    let inverse = (1.0_f32 + (1.0_f32 / 64.0).powi(2)).sqrt().recip();
    let cosine = -inverse;
    let normalized_k_y = inverse / 64.0;
    d_q[13] = d_saturated_cosine * normalized_k_y;
    d_k[16] = d_saturated_cosine * (1.0 - cosine * cosine) * inverse;
    d_k[17] = d_saturated_cosine * (-cosine * normalized_k_y) * inverse;
    common::assert_slice_close(&reverse.d_queries.to_host_vec(&stream)?, &d_q, 1e-5);
    common::assert_slice_close(&reverse.d_keys.to_host_vec(&stream)?, &d_k, 1e-5);
    common::assert_slice_close(
        &stage
            .scatter(&plan, &reverse.d_inner)?
            .to_host_vec(&stream)?,
        &[
            first,
            first,
            0.,
            0.,
            middle,
            middle,
            0.,
            0.,
            cap,
            cap,
            2.0 * cap,
            2.0 * cap,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
        ],
        1e-6,
    );
    Ok(())
}
