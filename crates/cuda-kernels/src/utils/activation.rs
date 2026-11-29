//! Optional fixed initialization-mean shift for the ReLU-squared MLP.
include!(concat!(env!("OUT_DIR"), "/activation_config.rs"));
#[inline(always)]
pub fn centered_relu2_from_positive(relu: f32) -> f32 {
    relu * relu - RELU2_INITIAL_MEAN
}
#[inline(always)]
pub(crate) fn unshifted_relu2(value: f32) -> f32 {
    let positive = crate::float_ptx::max_f32(value, 0.0);
    positive * positive
}

#[cfg(unshifted_relu2)]
#[cuda_device::cuda_module]
pub mod graph {
    use cuda_device::{DisjointSlice, kernel};

    #[kernel]
    pub fn unshifted_relu2_signature_kernel(mut output: DisjointSlice<f32>) {
        if cuda_device::thread::threadIdx_x() == 0 {
            unsafe { *output.get_unchecked_mut(0) = super::RELU2_INITIAL_MEAN };
        }
    }
}
