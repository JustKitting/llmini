//! Device optimizer kernels and launch wrappers.
//!
//! Folder ownership:
//! - `adam`: AdamW updates for scalar/vector weights where Muon does not apply.
//! - `muon`: Muon updates for matrix-shaped weights.
//! - `embedding`: token-embedding gradient scatter from residual gradients.
//! - `grad_clip`: global-norm clipping over parameter-gradient buffers.
//! - `schedule_free`: z/x interpolation and materialization for schedule-free state.
//! - `launcher`: host-side CUDA launch wrappers around the device kernels.
//! - `modules`: CUDA module loading registry.
//! - `threads`: shared launch-size constants.

mod adam;
mod args;
mod embedding;
mod ember;
mod grad_clip;
mod kda_clip;
mod launcher;
mod modules;
mod muon;
mod schedule_free;
mod storage;
mod symexp_lin;
mod threads;
mod work_grid;

pub use args::{
    AdamWUpdateArgs, EmbeddingLookupGradArgs, EmberUpdateArgs, Fp32AdamWUpdateArgs,
    GradientClipArgs, KdaMuonClipArgs, KdaMuonClipFactorArgs, MuonMegaUpdateArgs,
    MuonSlotDescriptor, MuonTmaFinishArgs, MuonTmaHyperballFinishArgs, MuonTmaPrepareArgs,
    MuonTmaSignUpdateArgs, ScheduleFreeMaterializeArgs, ScheduleFreeMaterializePrecomputedArgs,
    SymExpLinScaleRefs, SymExpLinSlotDescriptor,
};
pub use ember::ember_column_partial_len;
pub use grad_clip::GRAD_CLIP_VALUES_PER_CHUNK;
pub(crate) use kda_clip::score::clip_factor as kda_qk_clip_factor;
pub use launcher::OptimizerModule;
pub use muon::polar::fused::{
    Coefficients as MuonPolarCoefficients, coefficients as muon_polar_coefficients,
};
pub use storage::MUON_STORAGE_LAYOUT_VERSION;

include!(concat!(env!("OUT_DIR"), "/optimizer_config.rs"));

pub const KDA_QK_CLIP_TAU: f32 = 100.0;
