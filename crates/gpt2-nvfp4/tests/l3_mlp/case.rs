use gpt2_nvfp4::{GPT2_CONTEXT_LEN, HiddenStateDevice, MlpForwardArgs, MlpScratch, MlpWeights};
use rust_kernels_cuda::mlp::MlpModule;
use rust_kernels_cuda::nvfp4_quant::Nvfp4QuantModule;
use rust_kernels_cuda::nvfp4_tma_matmul::{
    launcher::Nvfp4GemmModule, tma::TmaNvfp4DeviceScaleDescriptors,
};

use crate::assertions::{assert_down_projection_residual_add, assert_relu2_samples};
use crate::buffers::ScratchBuffers;
use crate::common::cuda_test_context;
use crate::common::upload::TestResult;
use crate::data::{normalized_input, residual_input};
use crate::weights::WeightBuffers;

pub fn run() -> TestResult {
    let (_, stream, module) = cuda_test_context()?;
    let mlp_module = MlpModule::from_module(module.clone())?;
    let quant_module = Nvfp4QuantModule::from_module(module.clone())?;
    let tma = Nvfp4GemmModule::from_module(module)?;
    let mut descriptors = TmaNvfp4DeviceScaleDescriptors::new(&stream)?;

    let normalized = normalized_input();
    let amax = vec![0.5_f32; gpt2_nvfp4::GPT2_CONTEXT_LEN];
    let residual_before = residual_input();
    let mut scratch = ScratchBuffers::new(&stream, &normalized, &amax, &residual_before)?;
    let weights = WeightBuffers::new(&stream)?;

    MlpWeights::forward(MlpForwardArgs {
        documents: None,
        projection_observer: None,
        block_index: 0,
        module: &mlp_module,
        tma_module: &tma,
        quant_module: &quant_module,
        scratch: MlpScratch {
            input_nvfp4: scratch.input_nvfp4.scratch(),
            activation_nvfp4: scratch.activation_nvfp4.scratch(),
            paired: &mut scratch.paired,
            activation: &mut scratch.activation,
            route_scores: &mut scratch.route_scores,
            route_masks: &mut scratch.route_masks,
            tma_descriptors: &mut descriptors,
        },
        projections: weights.projections(),
        input_prequantized: false,
        hidden: HiddenStateDevice {
            stream: &stream,
            batch_size: 1,
            seq_len: GPT2_CONTEXT_LEN as u32,
            row_count: GPT2_CONTEXT_LEN as u32,
            residual: &mut scratch.residual,
            normalized: &mut scratch.normalized,
            normalized_amax: &mut scratch.amax,
            mean: &mut scratch.mean,
            inv_std: &mut scratch.inv_std,
        },
        tape: None,
    })?;

    let activation = scratch.activation.to_host_vec(&stream)?;
    let residual_after = scratch.residual.to_host_vec(&stream)?;
    assert_relu2_samples(&activation);
    assert_down_projection_residual_add(&residual_before, &residual_after);
    Ok(())
}
