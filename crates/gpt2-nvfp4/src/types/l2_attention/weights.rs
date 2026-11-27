use cuda_core::DriverError;

use super::forward;
use super::tensors::AttentionForwardArgs;
use crate::depth_growth::LayerLayout;
use crate::random::InitRng;
use crate::types::{
    HiddenStateDevice, Nvfp4ShapeInit, QkScaleShape, QkScaleTensor, QkvLinear, ResidualLinear,
};

#[derive(Clone, Debug)]
pub struct AttentionWeights {
    pub c_attn: QkvLinear,
    pub qk_scale: QkScaleTensor,
    pub c_proj: ResidualLinear,
}

impl AttentionWeights {
    pub fn forward_branch<'a, 'scratch>(
        args: AttentionForwardArgs<'a, 'scratch>,
    ) -> Result<HiddenStateDevice<'a>, DriverError> {
        forward::forward_impl(args, false, crate::GPT2_N_LAYER.into())
    }
    pub(crate) fn init(rng: &mut InitRng, residual_projection_scale: f32) -> Self {
        Self {
            c_attn: QkvLinear::init(rng),
            qk_scale: QkScaleShape::scalar_tensor(crate::qk_norm_initial_scale()),
            c_proj: ResidualLinear::init_with_weight_scale(rng, residual_projection_scale),
        }
    }

    pub fn forward<'a, 'scratch>(
        args: AttentionForwardArgs<'a, 'scratch>,
    ) -> Result<HiddenStateDevice<'a>, DriverError> {
        forward::forward(args)
    }

    pub(crate) fn forward_at_depth<'a, 'scratch>(
        args: AttentionForwardArgs<'a, 'scratch>,
        add_residual: bool,
        layout: LayerLayout,
    ) -> Result<HiddenStateDevice<'a>, DriverError> {
        forward::forward_impl(args, add_residual, layout)
    }
}
