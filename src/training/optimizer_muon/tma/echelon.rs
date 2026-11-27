use cuda_core::{DeviceBuffer, DriverError};
use rust_kernels_cuda::f32_matrix_ops::{F32Linear2Args, F32Linear3Args};
use rust_kernels_cuda::optimizer::echelon::{
    EchelonModule, FrameModule, FrameScratch, Shape, TailScratch, TailState,
};

use super::{
    MuonGroupTable, MuonTmaOperandScratch, Runtime, TmaDims, TmaScratchRefs, bound_source_and_gram,
    crop_tma_out, operand_refs, polar_shape, quantize_operand_padded,
    quantize_operand_padded_with_amax, quantize_operand_transposed_padded,
    quantize_operand_transposed_padded_with_amax, run_tma_gemm_self_prepared,
};

const HEAD_RANK: u32 = 128;
const COLD_REFRESHES: usize = 3;
const HEAD_ITERATIONS: usize = 5;
const HEAD_LINEAR: f32 = 3.4445;
const HEAD_CUBIC: f32 = -4.7750;
const HEAD_QUINTIC: f32 = 2.0315;

pub(in crate::training) struct Echelon {
    kernels: EchelonModule,
    qr: FrameModule,
    slots: Vec<Option<Slot>>,
    scratch: Scratch,
}

struct Slot {
    shape: Shape,
    frame: DeviceBuffer<u16>,
    tail: TailState,
    seed: u32,
    refreshed: bool,
}

struct Scratch {
    q: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    factor: DeviceBuffer<f32>,
    head: DeviceBuffer<f32>,
    polar: DeviceBuffer<f32>,
    next_polar: DeviceBuffer<f32>,
    gram: DeviceBuffer<f32>,
    gram_squared: DeviceBuffer<f32>,
    polynomial: DeviceBuffer<f32>,
    norm_chunks: DeviceBuffer<f32>,
    frame: FrameScratch,
    tail: TailScratch,
    momentum_transpose: MuonTmaOperandScratch,
}

impl Echelon {
    pub(in crate::training) fn new(
        runtime: &Runtime,
        table: &MuonGroupTable,
        seed: u64,
    ) -> Result<Self, DriverError> {
        Self::for_shapes(
            runtime,
            table.host_slots.iter().copied().map(polar_shape),
            seed,
        )
    }

    fn for_shapes(
        runtime: &Runtime,
        shapes: impl Iterator<Item = (u32, u32)>,
        seed: u64,
    ) -> Result<Self, DriverError> {
        let stream = runtime.stream.as_ref();
        let (kernels, qr) = runtime.echelon_modules()?;
        let mut slots = Vec::new();
        let (mut max_short, mut max_long, mut max_rank) = (0, 0, 0);
        for (index, (short, long)) in shapes.enumerate() {
            if short == 0 || long == 0 {
                slots.push(None);
                continue;
            }
            let rank = HEAD_RANK.min(short / 2);
            let shape = Shape::new(short, long, rank)?;
            max_short = max_short.max(short);
            max_long = max_long.max(long);
            max_rank = max_rank.max(rank);
            let seed = seed as u32 ^ (seed >> 32) as u32 ^ (index as u32).wrapping_mul(0x9e37_79b9);
            slots.push(Some(Slot {
                shape,
                frame: DeviceBuffer::zeroed(stream, (rank * short) as usize)?,
                tail: kernels.new_tail_state(stream, shape, seed ^ 0x21f0_aaad)?,
                seed,
                refreshed: false,
            }));
        }
        let capacity = Shape::new(max_short, max_long, max_rank)?;
        let allocate = |len: u32| DeviceBuffer::zeroed(stream, len as usize);
        let thin = max_long * max_rank;
        let square = max_rank * max_rank;
        let momentum_dims = TmaDims::new(max_rank, max_long, max_short);
        let scratch = Scratch {
            q: allocate(max_short * max_rank)?,
            v: allocate(thin)?,
            factor: allocate(thin)?,
            head: allocate(thin)?,
            polar: allocate(thin)?,
            next_polar: allocate(thin)?,
            gram: allocate(square)?,
            gram_squared: allocate(square)?,
            polynomial: allocate(square)?,
            norm_chunks: allocate(thin.div_ceil(128))?,
            frame: FrameScratch::new(stream, 1, max_rank, max_long)?,
            tail: TailScratch::new(stream, capacity)?,
            momentum_transpose: MuonTmaOperandScratch::new(
                stream,
                momentum_dims.n as usize * momentum_dims.k as usize,
                momentum_dims.n as usize,
                momentum_dims.k as usize,
            )?,
        };
        Ok(Self {
            kernels,
            qr,
            slots,
            scratch,
        })
    }

    pub(super) fn apply(
        &mut self,
        runtime: &Runtime,
        slot_index: usize,
        x: &DeviceBuffer<f32>,
        residual: &mut DeviceBuffer<f32>,
        update: &mut DeviceBuffer<f32>,
        tma: &mut TmaScratchRefs<'_>,
    ) -> Result<(), DriverError> {
        let stream = runtime.stream.as_ref();
        let slot = self
            .slots
            .get_mut(slot_index)
            .and_then(Option::as_mut)
            .ok_or(DriverError(1))?;
        let (short, long, rank) = slot.shape.dimensions();
        let s = &mut self.scratch;
        let cold = !slot.refreshed;
        let (sample, refresh) =
            pack_momentum(runtime, tma, &mut s.momentum_transpose, x, slot.shape)?;
        self.qr
            .load_warm(stream, &slot.frame, &mut s.q, slot.seed, short, cold)?;
        for _ in 0..if cold { COLD_REFRESHES } else { 1 } {
            // QᵀX then VᵀXᵀ. Each factor is orthonormalized before
            // the next half-step, following the two-sided power iteration.
            product_with_momentum_transpose(
                runtime,
                tma,
                &mut s.momentum_transpose,
                &s.q,
                &mut s.factor,
                sample,
                short,
            )?;
            self.qr
                .orthonormalize(stream, &mut s.factor, &mut s.v, &mut s.frame, 1, rank, long)?;
            product(
                runtime,
                tma,
                (&s.v, false),
                None,
                &mut s.factor,
                refresh,
                long,
            )?;
            self.qr
                .orthonormalize(stream, &mut s.factor, &mut s.q, &mut s.frame, 1, rank, short)?;
        }
        self.qr.store_warm(stream, &s.q, &mut slot.frame)?;
        product_with_momentum_transpose(
            runtime,
            tma,
            &mut s.momentum_transpose,
            &s.q,
            &mut s.head,
            sample,
            short,
        )?;
        let lift = TmaDims::new(short, long, rank);
        product(
            runtime,
            tma,
            (&s.q, true),
            Some((&s.head, true)),
            residual,
            lift,
            rank,
        )?;
        let inverse = self.kernels.estimate_tail_from_projection(
            stream,
            x,
            residual,
            &mut slot.tail,
            &mut s.tail,
        )?;

        self.kernels.normalize_head(
            stream,
            &s.head,
            &mut s.polar,
            &mut s.norm_chunks,
            slot.shape,
        )?;
        let square_dims = TmaDims::new(rank, rank, rank);
        let head_dims = TmaDims::new(rank, long, rank);
        for _ in 0..HEAD_ITERATIONS {
            // P <- aP + (bG + cG²)P, with G = PPᵀ. Only the head
            // participates in the quintic; all products use NVFP4.
            bound_head(
                runtime,
                tma,
                &self.kernels,
                &mut s.polar,
                &mut s.gram,
                rank,
                long,
            )?;
            self_product(
                runtime,
                tma,
                &s.gram,
                &mut s.gram_squared,
                square_dims,
                rank,
            )?;
            runtime.f32_ops.linear2(F32Linear2Args {
                stream,
                a: &s.gram,
                b: &s.gram_squared,
                out: &mut s.polynomial,
                len: rank * rank,
                a_scale: HEAD_CUBIC,
                b_scale: HEAD_QUINTIC,
            })?;
            product(
                runtime,
                tma,
                (&s.polynomial, false),
                Some((&s.polar, true)),
                &mut s.next_polar,
                head_dims,
                rank,
            )?;
            runtime.f32_ops.linear3(F32Linear3Args {
                stream,
                a: &s.polar,
                b: &s.polar,
                c_out: &mut s.next_polar,
                len: rank * long,
                a_scale: HEAD_LINEAR,
                b_scale: 0.0,
                c_scale: 1.0,
            })?;
            std::mem::swap(&mut s.polar, &mut s.next_polar);
        }
        bound_head(
            runtime,
            tma,
            &self.kernels,
            &mut s.polar,
            &mut s.gram,
            rank,
            long,
        )?;
        product(
            runtime,
            tma,
            (&s.q, true),
            Some((&s.polar, true)),
            update,
            lift,
            rank,
        )?;
        self.kernels
            .add_tail(stream, inverse, residual, update, slot.shape)?;
        slot.refreshed = true;
        Ok(())
    }
}

fn bound_head(
    runtime: &Runtime,
    tma: &mut TmaScratchRefs<'_>,
    kernels: &EchelonModule,
    head: &mut DeviceBuffer<f32>,
    gram: &mut DeviceBuffer<f32>,
    rank: u32,
    width: u32,
) -> Result<(), DriverError> {
    let stream = &runtime.stream;
    // An entry maximum misses correlated rows. Bound the spectrum of the
    // symmetric NVFP4 Gram by its largest absolute row sum before the quintic.
    self_product(
        runtime,
        tma,
        head,
        gram,
        TmaDims::new(rank, rank, width),
        width,
    )?;
    kernels.head_gram_spectral_bound(stream, gram, tma.bound_amax, rank)?;
    bound_source_and_gram(
        stream,
        runtime,
        head,
        gram,
        tma.reborrow(),
        rank,
        width,
        false,
    )
}

/// Both layouts use the exact amax emitted by momentum preparation. The
/// packed operands are read-only until the final head projection of this slot.
fn pack_momentum(
    runtime: &Runtime,
    tma: &mut TmaScratchRefs<'_>,
    transpose: &mut MuonTmaOperandScratch,
    momentum: &DeviceBuffer<f32>,
    shape: Shape,
) -> Result<(TmaDims, TmaDims), DriverError> {
    let stream = runtime.stream.as_ref();
    let (short, long, rank) = shape.dimensions();
    let sample = TmaDims::new(rank, long, short);
    let refresh = TmaDims::new(rank, short, long);
    let mut transpose = operand_refs(transpose);
    transpose.amax = &mut *tma.a.amax;
    quantize_operand_transposed_padded_with_amax(
        stream, runtime, momentum, transpose, short, long, sample.n, sample.k,
    )?;
    let mut direct = tma.b.reborrow();
    direct.amax = &mut *tma.a.amax;
    quantize_operand_padded_with_amax(
        stream,
        runtime,
        momentum,
        direct,
        short,
        long,
        refresh.n,
        refresh.k,
        tma.bound_amax,
    )?;
    Ok((sample, refresh))
}

fn product_with_momentum_transpose(
    runtime: &Runtime,
    tma: &mut TmaScratchRefs<'_>,
    transpose: &mut MuonTmaOperandScratch,
    frame: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    dims: TmaDims,
    inner: u32,
) -> Result<(), DriverError> {
    let mut tma = tma.reborrow();
    tma.b = operand_refs(transpose);
    product(runtime, &mut tma, (frame, false), None, output, dims, inner)
}

fn self_product(
    runtime: &Runtime,
    tma: &mut TmaScratchRefs<'_>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    dims: TmaDims,
    inner: u32,
) -> Result<(), DriverError> {
    let stream = runtime.stream.as_ref();
    quantize_operand_padded(
        stream,
        runtime,
        input,
        tma.a.reborrow(),
        dims.logical_m,
        inner,
        dims.m,
        dims.k,
        tma.bound_amax,
    )?;
    run_tma_gemm_self_prepared(stream, runtime, output, tma, dims)
}

/// Pack NVFP4 rows of length `inner` unless the right operand is already
/// packed. The TMA product contracts those rows and crops the output padding.
fn product(
    runtime: &Runtime,
    tma: &mut TmaScratchRefs<'_>,
    a: (&DeviceBuffer<f32>, bool),
    b: Option<(&DeviceBuffer<f32>, bool)>,
    output: &mut DeviceBuffer<f32>,
    dims: TmaDims,
    inner: u32,
) -> Result<(), DriverError> {
    let stream = runtime.stream.as_ref();
    for (operand, scratch, rows, padded_rows) in [
        (Some(a), tma.a.reborrow(), dims.logical_m, dims.m),
        (b, tma.b.reborrow(), dims.logical_n, dims.n),
    ] {
        let Some((input, transposed)) = operand else {
            continue;
        };
        if transposed {
            quantize_operand_transposed_padded(
                stream,
                runtime,
                input,
                scratch,
                inner,
                rows,
                padded_rows,
                dims.k,
            )?;
        } else {
            quantize_operand_padded(
                stream,
                runtime,
                input,
                scratch,
                rows,
                inner,
                padded_rows,
                dims.k,
                tma.bound_amax,
            )?;
        }
    }
    let gemm = runtime.optimizer.tma_gemm();
    gemm.prepare_tma_nvfp4_device_scales_into(
        stream,
        tma.a.bytes,
        tma.a.scale_packed,
        tma.b.bytes,
        tma.b.scale_packed,
        dims.m,
        dims.k,
        dims.n,
        tma.descriptors,
    )?;
    let out = if dims.is_exact() {
        &mut *output
    } else {
        &mut *tma.out_padded
    };
    gemm.gemm_tma_nvfp4_device_scales_and_global_scale_buffers(
        stream,
        tma.descriptors,
        out,
        dims.m,
        dims.k,
        dims.n,
        tma.a.global_scale,
        tma.b.global_scale,
    )?;
    if !dims.is_exact() {
        crop_tma_out(stream, runtime, output, tma.out_padded, dims)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::optimizer_tc_scratch::MuonScratchBuffers;
    use rust_kernels_cuda::nvfp4_quant::TensorAmaxArgs;

    fn prepare_fixture_amax(
        runtime: &Runtime,
        x: &DeviceBuffer<f32>,
        tma: &mut TmaScratchRefs<'_>,
    ) -> Result<(), DriverError> {
        runtime.quant.tensor_amax_f32(TensorAmaxArgs {
            stream: &runtime.stream,
            x,
            chunk_amax: &mut *tma.a.chunk_amax,
            out: &mut *tma.a.amax,
            element_count: x.len() as u32,
        })
    }

    #[test]
    #[ignore = "uses the Blackwell NVFP4 TMA optimizer path"]
    fn cached_momentum_matches_repacking_in_both_orientations() -> crate::AppResult {
        let runtime = Runtime::new()?;
        let stream = &runtime.stream;
        let mut muon = MuonScratchBuffers::new(stream)?;
        let mut tma = super::super::tma_refs(&mut muon.tma);
        let capacity = TmaDims::new(8, 256, 128);
        let mut transpose = MuonTmaOperandScratch::new(
            stream,
            (capacity.n * capacity.k) as usize,
            capacity.n as usize,
            capacity.k as usize,
        )?;
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for (case, (short, long, rank)) in [(128, 256, 8), (3, 5, 1), (128, 256, 8)]
            .into_iter()
            .enumerate()
        {
            let make = |len: u32, offset: u32| {
                let values = (0..len)
                    .map(|i| ((i.wrapping_mul(13) + offset) % 37) as f32 * 0.0625 - 1.0)
                    .collect::<Vec<_>>();
                DeviceBuffer::from_host(stream, &values)
            };
            let momentum = make(short * long, case as u32 + 1)?;
            let query = make(rank * short, 11)?;
            let frame = make(rank * long, 19)?;
            let mut actual_right = DeviceBuffer::zeroed(stream, (rank * long) as usize)?;
            let mut expected_right = DeviceBuffer::zeroed(stream, (rank * long) as usize)?;
            let mut actual_left = DeviceBuffer::zeroed(stream, (rank * short) as usize)?;
            let mut expected_left = DeviceBuffer::zeroed(stream, (rank * short) as usize)?;
            prepare_fixture_amax(&runtime, &momentum, &mut tma)?;
            let (sample, refresh) = pack_momentum(
                &runtime,
                &mut tma,
                &mut transpose,
                &momentum,
                Shape::new(short, long, rank)?,
            )?;
            for _ in 0..2 {
                product_with_momentum_transpose(
                    &runtime,
                    &mut tma,
                    &mut transpose,
                    &query,
                    &mut actual_right,
                    sample,
                    short,
                )?;
                product(
                    &runtime,
                    &mut tma,
                    (&frame, false),
                    None,
                    &mut actual_left,
                    refresh,
                    long,
                )?;
            }
            for (basis, transposed, output, dims, inner) in [
                (&query, true, &mut expected_right, sample, short),
                (&frame, false, &mut expected_left, refresh, long),
            ] {
                product(
                    &runtime,
                    &mut tma,
                    (basis, false),
                    Some((&momentum, transposed)),
                    output,
                    dims,
                    inner,
                )?;
            }
            assert_eq!(
                bits(actual_right.to_host_vec(stream)?),
                bits(expected_right.to_host_vec(stream)?),
            );
            assert_eq!(
                bits(actual_left.to_host_vec(stream)?),
                bits(expected_left.to_host_vec(stream)?),
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses the Blackwell NVFP4 TMA optimizer path"]
    fn echelon_polar_preserves_the_tail_and_zero_update() -> crate::AppResult {
        let runtime = Runtime::new()?;
        let stream = runtime.stream.as_ref();
        let mut muon = MuonScratchBuffers::new(stream)?;
        let mut echelon = Echelon::for_shapes(&runtime, [(3, 5)].into_iter(), 61)?;
        let x = DeviceBuffer::from_host(
            stream,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.125, 0.0, 0.0,
            ],
        )?;
        let mut residual = DeviceBuffer::zeroed(stream, 15)?;
        let mut update = DeviceBuffer::zeroed(stream, 15)?;
        for _ in 0..2 {
            let mut tma = super::super::tma_refs(&mut muon.tma);
            prepare_fixture_amax(&runtime, &x, &mut tma)?;
            echelon.apply(&runtime, 0, &x, &mut residual, &mut update, &mut tma)?;
            let actual = update.to_host_vec(stream)?;
            let mut dominant = 1.0_f32;
            for _ in 0..HEAD_ITERATIONS {
                let square = dominant * dominant;
                dominant *= HEAD_LINEAR + HEAD_CUBIC * square + HEAD_QUINTIC * square * square;
            }
            for (index, value) in actual.into_iter().enumerate() {
                let expected = match index {
                    0 => dominant,
                    6 => 1.0 / 1.05,
                    12 => 0.5 / 1.05,
                    _ => 0.0,
                };
                assert!(
                    (value - expected).abs() < 0.04,
                    "index={index} actual={value} expected={expected}",
                );
            }
        }
        let zero = DeviceBuffer::zeroed(stream, 15)?;
        let mut tma = super::super::tma_refs(&mut muon.tma);
        prepare_fixture_amax(&runtime, &zero, &mut tma)?;
        echelon.apply(&runtime, 0, &zero, &mut residual, &mut update, &mut tma)?;
        assert_eq!(update.to_host_vec(stream)?, [0.0; 15]);
        Ok(())
    }

    #[test]
    #[ignore = "uses the exact widest Rational NVFP4 matrix geometry"]
    fn full_width_echelon_rank_128_preserves_head_and_tail() -> crate::AppResult {
        use crate::training::optimizer_tc_scratch::MuonTmaScratch;
        use rust_kernels_cuda::nvfp4_tma_matmul::tma::TmaNvfp4DeviceScaleDescriptors;

        let short = gpt2_nvfp4::GPT2_N_EMBD as u32;
        let long = gpt2_nvfp4::GPT2_QKV as u32;
        assert_eq!((short, long, HEAD_RANK), (2048, 8320, 128));
        let runtime = Runtime::new()?;
        let stream = &runtime.stream;
        let mut echelon = Echelon::for_shapes(&runtime, [(short, long)].into_iter(), 61)?;
        let n = (short * long) as usize;
        let capacity = TmaDims::new(short, long, long);
        let mut tma = MuonTmaScratch {
            out_padded: DeviceBuffer::zeroed(stream, (capacity.m * capacity.n) as usize)?,
            a: MuonTmaOperandScratch::new(
                stream,
                (capacity.m * capacity.k) as usize,
                capacity.m as usize,
                capacity.k as usize,
            )?,
            b: MuonTmaOperandScratch::new(
                stream,
                (capacity.n * capacity.k) as usize,
                capacity.n as usize,
                capacity.k as usize,
            )?,
            bound_amax: DeviceBuffer::zeroed(stream, 1)?,
            descriptors: TmaNvfp4DeviceScaleDescriptors::new(stream)?,
        };
        let mut diagonal = vec![0.0_f32; n];
        for row in 0..short as usize {
            diagonal[row * long as usize + row] =
                if row < HEAD_RANK as usize { 1.0 } else { 0.125 };
        }
        let x = DeviceBuffer::from_host(stream, &diagonal)?;
        drop(diagonal);
        let mut residual = DeviceBuffer::zeroed(stream, n)?;
        let mut update = DeviceBuffer::zeroed(stream, n)?;
        let width = long as usize;
        for phase in ["cold", "warm"] {
            let mut scratch = super::super::tma_refs(&mut tma);
            prepare_fixture_amax(&runtime, &x, &mut scratch)?;
            echelon.apply(&runtime, 0, &x, &mut residual, &mut update, &mut scratch)?;
            let represented = update.to_host_vec(stream)?;
            let polar = echelon.scratch.polar.to_host_vec(stream)?;
            let head_norm = spectral_probe(&polar, HEAD_RANK as usize, width);
            let update_norm = spectral_probe(&represented, short as usize, width);
            assert!(represented.iter().all(|v| v.is_finite()));
            let mut head_trace = 0.0;
            let mut tail_trace = 0.0;
            for (row, values) in represented.chunks_exact(width).enumerate() {
                let diag = f64::from(values[row]);
                if row < HEAD_RANK as usize {
                    head_trace += diag;
                } else {
                    tail_trace += diag;
                }
            }
            let head_mean = head_trace / f64::from(HEAD_RANK);
            let tail_mean = tail_trace / f64::from(short - HEAD_RANK);
            println!(
                "phase={phase} short={short} long={long} rank={HEAD_RANK} head_mean={head_mean:.8} tail_mean={tail_mean:.8} head_norm_lower={head_norm:.8} update_norm_lower={update_norm:.8}",
            );
            assert!(head_mean > 0.0 && tail_mean > 0.0);
            assert!(head_norm < 1.0, "unstable head at {phase}: {head_norm}");
            assert!(
                update_norm < 3.0_f64.sqrt(),
                "unstable update at {phase}: {update_norm}"
            );
        }
        Ok(())
    }

    fn spectral_probe(matrix: &[f32], rows: usize, cols: usize) -> f64 {
        let mut left = (0..rows)
            .map(|i| {
                if (i.wrapping_mul(1789) % 919) & 1 == 0 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect::<Vec<f64>>();
        let mut right = vec![0.0; cols];
        let mut right_norm = 0.0;
        for _ in 0..6 {
            let norm = left.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm == 0.0 {
                return 0.0;
            }
            right.fill(0.0);
            for (row, &weight) in matrix.chunks_exact(cols).zip(&left) {
                for (v, &x) in right.iter_mut().zip(row) {
                    *v += f64::from(x) * (weight / norm);
                }
            }
            right_norm = right.iter().map(|x| x * x).sum::<f64>().sqrt();
            for (v, row) in left.iter_mut().zip(matrix.chunks_exact(cols)) {
                *v = row
                    .iter()
                    .zip(&right)
                    .map(|(&x, &z)| f64::from(x) * z)
                    .sum::<f64>();
            }
        }
        right_norm
    }
}
