//! Complete four-query/shared-value adjoint, all dense products native NVFP4.
use super::*;
use crate::training::runtime::Runtime;
use gpt2_nvfp4::GPT2_N_EMBD;
use rust_kernels_cuda::{
    engram_multi::GATE_BACKWARD_TILE_WIDTH,
    linear_backward::{
        LinearBackwardInputTranspose, LinearBackwardMsEdenArgs, LinearBackwardWeightTranspose,
    },
    residual::ResidualGradAccumulateArgs,
};

impl Module {
    pub fn backward_multistream(
        &mut self,
        r: &Runtime,
        w: &ModuleWeights,
        dres: &mut DeviceBuffer<f32>,
        scratch: &mut super::backward_scratch::BackwardScratch,
    ) -> Result<(), DriverError> {
        let s = r.stream.as_ref();
        let n = self.n;
        let d = GPT2_N_EMBD as u32;
        let memory = self.cfg.memory() as u32;
        let multi = self.multi.as_ref().expect("four-stream CUDA module");
        for g in self.ng.iter().chain(&self.fg) {
            zero(s, g)?;
        }
        // pre becomes d(convolution preactivation) after its forward SiLU.
        self.module
            .engram_conv_delta_kernel(s, grid(n * d * 4), dres, &mut self.pre, n * d * 4)?;
        multi.engram4_conv_input_backward_kernel(
            s,
            grid(n * d * 4),
            &self.pre,
            &w.fp[3].weight,
            &mut scratch.d_un,
            n,
            d,
            self.seq,
            self.cfg.convolution_dilation,
        )?;
        // One token block sums all four dV contributions before shared V's
        // only dense backward. Direct residual/query gradients add in place.
        let [d_key0, d_key1, d_key2, d_key3] = scratch.d_keys.as_mut_slice() else {
            return Err(DriverError(1));
        };
        if GPT2_N_EMBD <= GATE_BACKWARD_TILE_WIDTH {
            multi.engram4_gate_norm_backward_kernel(
                s,
                rows(n),
                &self.hidden,
                &self.key,
                &self.value,
                &w.fp[0].weight,
                &w.fp[1].weight,
                &self.stats,
                &self.gated,
                &scratch.d_un,
                &w.fp[2].weight,
                &self.inv_u,
                dres,
                d_key0,
                d_key1,
                d_key2,
                d_key3,
                &mut scratch.d_value,
                &mut scratch.d_dot,
                n,
                d,
            )?;
        } else {
            multi.engram4_norm_backward_kernel(
                s,
                rows(n * 4),
                &self.gated,
                &scratch.d_un,
                &w.fp[2].weight,
                &self.inv_u,
                dres,
                &mut scratch.d_u,
                n,
                d,
            )?;
            multi.engram4_gate_backward_kernel(
                s,
                rows(n),
                &self.hidden,
                &self.key,
                &self.value,
                &w.fp[0].weight,
                &w.fp[1].weight,
                &self.stats,
                &scratch.d_u,
                dres,
                d_key0,
                d_key1,
                d_key2,
                d_key3,
                &mut scratch.d_value,
                &mut scratch.d_dot,
                n,
                d,
            )?;
        }
        let [gh, gk, gu, gw] = &mut self.fg;
        multi.engram4_parameter_backward_kernel(
            s,
            grid(d * 4 * 16),
            &self.hidden,
            &self.key,
            &w.fp[0].weight,
            &w.fp[1].weight,
            &self.stats,
            &scratch.d_dot,
            &self.gated,
            &self.normalized,
            &self.inv_u,
            &scratch.d_un,
            &self.pre,
            gh,
            gk,
            gu,
            gw,
            n,
            d,
            self.seq,
            self.cfg.convolution_dilation,
        )?;

        for wi in self.cfg.projector_indices() {
            let is_value = wi == self.cfg.value_index();
            let e = if is_value {
                &scratch.d_value
            } else {
                &scratch.d_keys[(wi - 1) / 2]
            };
            let sign_seed = self.rng.next_u32();
            let scale_seed = self.rng.next_u32();
            let (before_bias, bias_and_after) = self.ng.split_at_mut(wi + 1);
            let first = wi == self.cfg.key_index(0);
            let dinput = if first {
                &mut scratch.d_mem_key
            } else {
                &mut scratch.d_mem_value
            };
            r.linear.backward_ms_eden(LinearBackwardMsEdenArgs {
                stream: s,
                quant_module: &r.quant,
                e,
                weight_t: LinearBackwardWeightTranspose::Nvfp4(w.nv[wi].device()),
                input_t: LinearBackwardInputTranspose::RowwiseNvfp4(self.memory_q.rowwise()),
                scratch: scratch.linear.parts(),
                dinput,
                dweight: &mut before_bias[wi],
                dbias: Some(&mut bias_and_after[0]),
                token_count: n,
                input_dim: memory,
                output_dim: d,
                sign_seed,
                scale_seed,
                precomputed_e_amax_chunks: None,
            })?;
            #[cfg(test)]
            if let Some(verification) = &mut self.memory_adjoint_verification {
                verification.observe(s, wi, dinput, (n * memory) as usize)?;
            }
            if !first {
                r.residual.grad_accumulate(ResidualGradAccumulateArgs {
                    stream: s,
                    branch: &scratch.d_mem_value,
                    out: &mut scratch.d_mem_key,
                    len: n * memory,
                })?;
            }
        }
        // Shared addressing is scattered once, after all K and V adjoints.
        multi.engram4_memory_scatter_kernel(
            s,
            grid(n * memory),
            &self.ids,
            &scratch.d_mem_key,
            &mut self.ng[0],
            n,
            self.cfg.primes.len() as u32,
            self.cfg.head_dim as u32,
        )
    }
}
