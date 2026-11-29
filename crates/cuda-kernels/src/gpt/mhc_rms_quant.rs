//! Fused existing8192-wide mHC RMS and native Four-Six FP4/CSF producer.
//! Keep the original sum and multiply rounding. No global normalized FP32
//! output or extra state tape; the backward path still uses the saved inverse.
use cuda_core::{CudaModule, CudaStream, DeviceBuffer, DriverError, LaunchConfig};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel};
use std::sync::Arc;
pub struct MhcRmsQuantModule {
    kernels: kernels::LoadedModule,
}
pub struct MhcPostRmsQuantModule {
    kernels: post_kernels::LoadedModule,
}
pub struct RmsQuantArgs<'a, 'out> {
    pub stream: &'a CudaStream,
    pub input: &'a DeviceBuffer<f32>,
    pub inverse: &'out mut DeviceBuffer<f32>,
    pub amax: &'out mut DeviceBuffer<f32>,
    pub payload: &'out mut DeviceBuffer<u8>,
    pub scales: &'out mut DeviceBuffer<u8>,
    pub global_scales: &'out mut DeviceBuffer<f32>,
    pub rows: u32,
}
pub struct PostRmsQuantArgs<'a, 'out> {
    pub post: crate::mhc_post_reuse::PostArgs<'a, 'out>,
    pub inverse: &'out mut DeviceBuffer<f32>,
    pub amax: &'out mut DeviceBuffer<f32>,
    pub payload: &'out mut DeviceBuffer<u8>,
    pub scales: &'out mut DeviceBuffer<u8>,
    pub global_scales: &'out mut DeviceBuffer<f32>,
}
impl MhcRmsQuantModule {
    pub fn from_module(module: Arc<CudaModule>) -> Result<Self, DriverError> {
        if !crate::module_exports::contains(&module, b"mhc_rms_quant_8192_kernel")? {
            return Err(DriverError(1));
        }
        Ok(Self {
            kernels: kernels::from_module(module)?,
        })
    }
    pub fn forward(&self, a: RmsQuantArgs<'_, '_>) -> Result<(), DriverError> {
        let n = a
            .rows
            .checked_mul(8192)
            .filter(|&n| n > 0)
            .ok_or(DriverError(1))? as usize;
        let scale_count = crate::nvfp4::csf::rowwise_encoded_len(a.rows as usize, 8192);
        if a.input.len() < n
            || a.payload.len() < n / 2
            || a.scales.len() < scale_count
            || [a.inverse.len(), a.amax.len(), a.global_scales.len()]
                .iter()
                .any(|&len| len < a.rows as usize)
        {
            return Err(DriverError(1));
        }
        self.kernels.mhc_rms_quant_8192_kernel(
            a.stream,
            LaunchConfig {
                grid_dim: (a.rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            a.input,
            a.inverse,
            a.amax,
            a.payload,
            a.scales,
            a.global_scales,
            a.rows,
        )
    }
}
impl MhcPostRmsQuantModule {
    pub fn from_module(module: Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            kernels: post_kernels::from_module(module)?,
        })
    }

    pub fn forward(&self, a: PostRmsQuantArgs<'_, '_>) -> Result<(), DriverError> {
        let p = a.post;
        let n = p
            .rows
            .checked_mul(8192)
            .filter(|&n| n > 0)
            .ok_or(DriverError(1))? as usize;
        let scale_count = crate::nvfp4::csf::rowwise_encoded_len(p.rows as usize, 8192);
        if p.dim != 2048
            || p.input.len() < n
            || p.out.len() < n
            || p.branch.len() < n / 4
            || p.coefficients.len() < p.rows as usize * 24
            || a.payload.len() < n / 2
            || a.scales.len() < scale_count
            || [a.inverse.len(), a.amax.len(), a.global_scales.len()]
                .iter()
                .any(|&len| len < p.rows as usize)
        {
            return Err(DriverError(1));
        }
        self.kernels.mhc_post_rms_quant_8192_kernel(
            p.stream,
            LaunchConfig {
                grid_dim: (p.rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            p.input,
            p.branch,
            p.coefficients,
            p.out,
            a.inverse,
            a.amax,
            a.payload,
            a.scales,
            a.global_scales,
            p.rows,
        )
    }
}
#[cuda_module]
pub mod kernels {
    use super::*;
    #[kernel]
    pub fn mhc_rms_quant_8192_kernel(
        input: &[f32],
        inverse: DisjointSlice<f32>,
        amax: DisjointSlice<f32>,
        payload: DisjointSlice<u8>,
        scales: DisjointSlice<u8>,
        global: DisjointSlice<f32>,
        rows: u32,
    ) {
        static mut REDUCE: SharedArray<f32, 8> = SharedArray::UNINIT;
        unsafe {
            crate::nvfp4_quant::kernels::four_six::module::mhc_rms_quant_body(
                input,
                inverse,
                amax,
                payload,
                scales,
                global,
                rows,
                &mut REDUCE,
            );
        }
    }
}

#[cuda_module]
pub mod post_kernels {
    use super::*;
    use cuda_device::thread;

    #[kernel]
    pub fn mhc_post_rms_quant_8192_kernel(
        input: &[f32],
        branch: &[f32],
        coefficients: &[f32],
        mut out: DisjointSlice<f32>,
        mut inverse: DisjointSlice<f32>,
        amax: DisjointSlice<f32>,
        payload: DisjointSlice<u8>,
        scales: DisjointSlice<u8>,
        global: DisjointSlice<f32>,
        rows: u32,
    ) {
        let row = thread::blockIdx_x();
        if row >= rows {
            return;
        }
        // Align the shared row for the packer's paired f32 loads.
        static mut MIXED: SharedArray<u64, 4096> = SharedArray::UNINIT;
        static mut REDUCE: SharedArray<f32, 8> = SharedArray::UNINIT;
        let mixed = unsafe { MIXED.as_mut_ptr().cast::<f32>() };
        let tid = thread::threadIdx_x() as usize;
        let base = row as usize * 8192;
        let cb = row as usize * 24;
        let mut j = tid;
        while j < 2048 {
            let x0 = input[base + j];
            let x1 = input[base + j + 2048];
            let x2 = input[base + j + 4096];
            let x3 = input[base + j + 6144];
            let f = branch[row as usize * 2048 + j];
            for k in 0..4 {
                let value =
                    crate::mhc_post_reuse::kernels::mix(coefficients, cb, k, f, x0, x1, x2, x3);
                let at = k * 2048 + j;
                unsafe {
                    *mixed.add(at) = value;
                    *out.get_unchecked_mut(base + at) = value;
                }
            }
            j += 256;
        }

        // Match the independent RMS kernel's per-lane accumulation and tree.
        let mut square = 0.0;
        j = tid;
        while j < 8192 {
            let value = unsafe { *mixed.add(j) };
            square += value * value;
            j += 256;
        }
        let reduce = unsafe { &mut REDUCE };
        let total = crate::block_reduce::block_sum_shared_f32(
            reduce,
            square,
            tid as u32 % 32,
            tid as u32 / 32,
        );
        let factor = 1.0 / crate::float_ptx::sqrt_f32(total / 8192.0 + 1e-6);
        if tid == 0 {
            unsafe { *inverse.get_unchecked_mut(row as usize) = factor };
        }
        crate::nvfp4_quant::kernels::four_six::module::rowwise_derived_amax_8192_cached_body::<
            true,
            false,
            true,
        >(
            mixed,
            amax,
            payload,
            scales,
            global,
            rows,
            crate::nvfp4_quant::SCALE_OVERRIDE,
            factor,
            reduce,
        );
    }
}
