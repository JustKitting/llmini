//! Declared before the fused mHC RMS/NVFP4 producer: preserve the exact256-
//! thread RMS sum, inverse bits, normalized-value rounding, derived maxima,
//! row globals, native FP4 payload and canonical compressed CSF scale bytes.
//! Full B8/S2048 rows, zero/tiny/subnormal/large/outlier inputs, odd row counts,
//! complete guards and rejected shapes; no new normalization architecture.
use cuda_core::{DeviceBuffer, LaunchConfig};
use rust_kernels_cuda::mhc::kernels as legacy;
use rust_kernels_cuda::mhc_rms_quant::{MhcRmsQuantModule, RmsQuantArgs};
use rust_kernels_cuda::nvfp4_quant::{Nvfp4QuantModule, Nvfp4QuantRowwiseDerivedAmaxArgs};
use std::error::Error;
mod common;
const WIDTH: usize = 8192;
const GUARD: usize = 257;
fn value(row: usize, j: usize) -> f32 {
    match row % 8 {
        0 => 0.0,
        1 => {
            if j % 2 == 0 {
                1e-30
            } else {
                -1e-30
            }
        }
        2 => {
            if j % 2 == 0 {
                1e10
            } else {
                -1e10
            }
        }
        3 => {
            if j == (row * 17) % WIDTH {
                60000.0
            } else {
                0.00013
            }
        }
        4 => ((j % 7) as i32 - 3) as f32 / 1024.0,
        6 => {
            if j % 2 == 0 {
                f32::from_bits(0x80000000)
            } else {
                0.0
            }
        }
        7 => f32::from_bits((j % 13) as u32 + 1) * if j % 2 == 0 { 1.0 } else { -1.0 },
        _ => {
            (((row * 17 + j * 19) % 101) as i32 - 50) as f32
                * 0.013
                * (1.0 + ((row / 8) % 31) as f32 / 32.0)
        }
    }
}
fn fp_equal(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label} i={i} old={a:e} new={b:e}"
        );
    }
}
#[test]
#[ignore = "native complete B8/S2048/8192-wide exact RMS and NVFP4/CSF fused production"]
fn native_mhc_rms_quant_preserves_inverse_payload_scales_and_rounding() -> Result<(), Box<dyn Error>>
{
    let (ctx, stream, ptx) = common::cuda_test_context()?;
    // Keep the reference independent of the shared quantizer extraction.
    // This frozen native module predates that extraction and must still load
    // through the ordinary quantizer interface without missing-symbol probes.
    let reference_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/profiles/20261116/mhc-vector-batch.ptx");
    let reference = ctx.load_module_from_file(reference_path.to_str().unwrap())?;
    let old = legacy::from_module(reference.clone())?;
    let quant = Nvfp4QuantModule::from_module(reference)?;
    let new = MhcRmsQuantModule::from_module(ptx)?;
    let mut bytes_compared = 0usize;
    for n in [1usize, 3, 7, 8, 9, 31, 128, 16384] {
        let elements = n * WIDTH;
        let scale_count = rust_kernels_cuda::nvfp4::csf::rowwise_encoded_len(n, WIDTH);
        let input = (0..elements)
            .map(|i| value(i / WIDTH, i % WIDTH))
            .collect::<Vec<_>>();
        let xd = DeviceBuffer::from_host(&stream, &input)?;
        drop(input);
        let mut normalized = DeviceBuffer::zeroed(&stream, elements)?;
        let mut inv0 = DeviceBuffer::from_host(&stream, &vec![0.375f32; n + GUARD])?;
        let mut inv1 = DeviceBuffer::from_host(&stream, &vec![0.375f32; n + GUARD])?;
        let mut max0 = DeviceBuffer::from_host(&stream, &vec![0.375f32; n + GUARD])?;
        let mut max1 = DeviceBuffer::from_host(&stream, &vec![0.375f32; n + GUARD])?;
        let mut global0 = DeviceBuffer::from_host(&stream, &vec![0.375f32; n + GUARD])?;
        let mut global1 = DeviceBuffer::from_host(&stream, &vec![0.375f32; n + GUARD])?;
        let mut payload0 = DeviceBuffer::from_host(&stream, &vec![0xA5u8; elements / 2 + GUARD])?;
        let mut payload1 = DeviceBuffer::from_host(&stream, &vec![0xA5u8; elements / 2 + GUARD])?;
        let mut scales0 = DeviceBuffer::from_host(&stream, &vec![0xA5u8; scale_count + GUARD])?;
        let mut scales1 = DeviceBuffer::from_host(&stream, &vec![0xA5u8; scale_count + GUARD])?;
        old.mhc_rms_kernel(
            &stream,
            LaunchConfig {
                grid_dim: (n as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            &xd,
            &mut normalized,
            &mut inv0,
            n as u32,
            WIDTH as u32,
        )?;
        quant.fp32_to_nvfp4_four_six_rowwise_derived_amax(Nvfp4QuantRowwiseDerivedAmaxArgs {
            stream: &stream,
            x: &normalized,
            amax: &mut max0,
            out_fp4: &mut payload0,
            out_scales: &mut scales0,
            out_global_scale: &mut global0,
            row_count: n as u32,
            row_len: WIDTH as u32,
        })?;
        new.forward(RmsQuantArgs {
            stream: &stream,
            input: &xd,
            inverse: &mut inv1,
            amax: &mut max1,
            payload: &mut payload1,
            scales: &mut scales1,
            global_scales: &mut global1,
            rows: n as u32,
        })?;
        for (a, b, label) in [
            (&inv0, &inv1, "inverse"),
            (&max0, &max1, "amax"),
            (&global0, &global1, "row global"),
        ] {
            let a = a.to_host_vec(&stream)?;
            let b = b.to_host_vec(&stream)?;
            fp_equal(&a, &b, label);
            assert!(b[n..].iter().all(|&x| x == 0.375));
        }
        for (a, b, active, label) in [
            (&payload0, &payload1, elements / 2, "FP4 payload"),
            (&scales0, &scales1, scale_count, "CSF scales"),
        ] {
            let a = a.to_host_vec(&stream)?;
            let b = b.to_host_vec(&stream)?;
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert_eq!(a, b, "{label} n={n} i={i}");
            }
            assert!(b[active..].iter().all(|&x| x == 0xA5));
            bytes_compared += active;
        }
    }
    let one = DeviceBuffer::from_host(&stream, &[1.0f32])?;
    let mut inv = DeviceBuffer::from_host(&stream, &[0.375f32; GUARD])?;
    let mut max = DeviceBuffer::from_host(&stream, &[0.375f32; GUARD])?;
    let mut global = DeviceBuffer::from_host(&stream, &[0.375f32; GUARD])?;
    let mut payload = DeviceBuffer::from_host(&stream, &[0xA5u8; GUARD])?;
    let mut scales = DeviceBuffer::from_host(&stream, &[0xA5u8; GUARD])?;
    for rows in [0, u32::MAX, 16384] {
        assert!(
            new.forward(RmsQuantArgs {
                stream: &stream,
                input: &one,
                inverse: &mut inv,
                amax: &mut max,
                payload: &mut payload,
                scales: &mut scales,
                global_scales: &mut global,
                rows
            })
            .is_err()
        );
    }
    for data in [&inv, &max, &global] {
        assert!(data.to_host_vec(&stream)?.iter().all(|&x| x == 0.375));
    }
    for data in [&payload, &scales] {
        assert!(data.to_host_vec(&stream)?.iter().all(|&x| x == 0xA5));
    }
    println!(
        "native_mhc_fused_rms_quant_verified max_rows=16384 width=8192 row_counts=8 inverse_amax_globals_exact=true FP4_payload_CSF_scales_exact=true original_RMS_reduction_order=true bytes_compared={bytes_compared} global_normalized_FP32_plane=false"
    );
    Ok(())
}

#[test]
#[ignore = "native CUDA comparison of the attention-to-MLP post-map and NVFP4 pack"]
fn native_mhc_post_rms_quant_matches_the_unfused_boundary() -> Result<(), Box<dyn Error>> {
    use rust_kernels_cuda::mhc_post_reuse::PostArgs;
    use rust_kernels_cuda::mhc_rms_quant::{MhcPostRmsQuantModule, PostRmsQuantArgs};

    let (context, stream, ptx) = common::cuda_test_context()?;
    let post = legacy::from_module(ptx.clone())?;
    let rms_quant = MhcRmsQuantModule::from_module(ptx.clone())?;
    let fused = MhcPostRmsQuantModule::from_module(ptx)?;
    let dim = WIDTH / 4;
    for n in [1usize, 3, 9, 16384] {
        let values = n * WIDTH;
        let input = (0..values)
            .map(|i| value(i / WIDTH, i % WIDTH))
            .collect::<Vec<_>>();
        let input = DeviceBuffer::from_host(&stream, &input)?;
        let branch = (0..n * dim)
            .map(|i| value((i / dim + 1) % 8, i % dim))
            .collect::<Vec<_>>();
        let branch = DeviceBuffer::from_host(&stream, &branch)?;
        let coeff = (0..n * 24)
            .map(|i| (((i * 17 + i / 24 * 7) % 31) as i32 - 15) as f32 / 19.)
            .collect::<Vec<_>>();
        let coeff = DeviceBuffer::from_host(&stream, &coeff)?;
        let scale_count = rust_kernels_cuda::nvfp4::csf::rowwise_encoded_len(n, WIDTH);
        let [mut stream0, mut stream1] = [
            DeviceBuffer::zeroed(&stream, values + GUARD)?,
            DeviceBuffer::zeroed(&stream, values + GUARD)?,
        ];
        let floats = || DeviceBuffer::from_host(&stream, &vec![0.375f32; n + GUARD]);
        let [mut inverse0, mut inverse1] = [floats()?, floats()?];
        let [mut amax0, mut amax1] = [floats()?, floats()?];
        let [mut globals0, mut globals1] = [floats()?, floats()?];
        let bytes = |count| DeviceBuffer::from_host(&stream, &vec![0xA5u8; count + GUARD]);
        let [mut fp40, mut fp41] = [bytes(values / 2)?, bytes(values / 2)?];
        let [mut scales0, mut scales1] = [bytes(scale_count)?, bytes(scale_count)?];

        let mut reference = || -> Result<(), cuda_core::DriverError> {
            post.mhc_post_kernel(
                &stream,
                LaunchConfig {
                    grid_dim: ((values as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &input,
                &branch,
                &coeff,
                &mut stream0,
                n as u32,
                dim as u32,
            )?;
            rms_quant.forward(RmsQuantArgs {
                stream: &stream,
                input: &stream0,
                inverse: &mut inverse0,
                amax: &mut amax0,
                payload: &mut fp40,
                scales: &mut scales0,
                global_scales: &mut globals0,
                rows: n as u32,
            })
        };
        let mut candidate = || {
            fused.forward(PostRmsQuantArgs {
                post: PostArgs {
                    stream: &stream,
                    input: &input,
                    branch: &branch,
                    coefficients: &coeff,
                    out: &mut stream1,
                    rows: n as u32,
                    dim: dim as u32,
                },
                inverse: &mut inverse1,
                amax: &mut amax1,
                payload: &mut fp41,
                scales: &mut scales1,
                global_scales: &mut globals1,
            })
        };
        reference()?;
        candidate()?;
        let mut timings = Vec::new();
        if n == 16384 {
            let start = context.new_event(Some(0))?;
            let stop = context.new_event(Some(0))?;
            let measure = |launch: &mut dyn FnMut() -> Result<(), cuda_core::DriverError>| {
                const REPEATS: u32 = 12;
                start.record(&stream)?;
                for _ in 0..REPEATS {
                    launch()?;
                }
                stop.record(&stream)?;
                stop.synchronize()?;
                Ok::<_, cuda_core::DriverError>(start.elapsed_ms(&stop)? / REPEATS as f32)
            };
            for round in 0..8 {
                let (reference_ms, fused_ms) = if round % 2 == 0 {
                    (measure(&mut reference)?, measure(&mut candidate)?)
                } else {
                    let fused_ms = measure(&mut candidate)?;
                    (measure(&mut reference)?, fused_ms)
                };
                timings.push((reference_ms, fused_ms));
            }
        }
        for (reference, candidate, label) in [
            (&stream0, &stream1, "post-mixed stream"),
            (&inverse0, &inverse1, "inverse"),
            (&amax0, &amax1, "amax"),
            (&globals0, &globals1, "row global"),
        ] {
            fp_equal(
                &reference.to_host_vec(&stream)?,
                &candidate.to_host_vec(&stream)?,
                label,
            );
        }
        for (reference, candidate, label) in [
            (&fp40, &fp41, "FP4 payload"),
            (&scales0, &scales1, "CSF scales"),
        ] {
            let a = reference.to_host_vec(&stream)?;
            let b = candidate.to_host_vec(&stream)?;
            if let Some(index) = a.iter().zip(&b).position(|(a, b)| a != b) {
                panic!(
                    "{label} rows={n} offset={index}, expected={} got={}",
                    a[index], b[index]
                );
            }
        }
        println!("native_mhc_post_rms_quant_exact rows={n} post_values={values}");
        for (round, (reference_ms, fused_ms)) in timings.into_iter().enumerate() {
            println!(
                "mhc_post_rms_quant_timing round={round} reference_ms={reference_ms:.6} fused_ms={fused_ms:.6}"
            );
        }
    }
    Ok(())
}
