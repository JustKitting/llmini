use cuda_core::{CudaStream, DeviceBuffer, DriverError};

use super::{ApplyRopeParams, THREADS_PER_BLOCK};
use crate::attention::AttentionModule;
use crate::launch::linear_config;
use crate::position::DocumentPositions;

pub struct ApplyRopeArgs<'a, 'out> {
    pub stream: &'a CudaStream,
    pub qkv: &'out mut DeviceBuffer<f32>,
    pub qkv_f16: Option<&'out mut DeviceBuffer<u16>>,
    pub row_count: u32,
    pub seq_len: u32,
    pub batch_size: u32,
    pub embedding_dim: u32,
    pub qkv_dim: u32,
    pub head_count: u32,
    pub head_dim: u32,
}

impl AttentionModule {
    pub fn apply_rope(&self, args: ApplyRopeArgs<'_, '_>) -> Result<(), DriverError> {
        self.apply_rope_impl(args, None)
    }

    pub fn apply_rope_documents(
        &self,
        args: ApplyRopeArgs<'_, '_>,
        documents: &DocumentPositions,
    ) -> Result<(), DriverError> {
        self.apply_rope_impl(args, Some(documents))
    }

    fn apply_rope_impl(
        &self,
        args: ApplyRopeArgs<'_, '_>,
        documents: Option<&DocumentPositions>,
    ) -> Result<(), DriverError> {
        let pair_count = args.batch_size * args.seq_len * args.head_count * (args.head_dim / 2);
        let config = linear_config(pair_count, THREADS_PER_BLOCK);
        let documents = documents
            .map(|positions| {
                positions.launch_layout(args.stream, args.batch_size, args.row_count, args.seq_len)
            })
            .transpose()?
            .unwrap_or_default();
        let params = ApplyRopeParams {
            documents,
            row_count: args.row_count,
            seq_len: args.seq_len,
            batch_size: args.batch_size,
            embedding_dim: args.embedding_dim,
            qkv_dim: args.qkv_dim,
            head_count: args.head_count,
            head_dim: args.head_dim,
        };

        if let Some(qkv_f16) = args.qkv_f16 {
            if documents.is_bound() {
                return self.rope.apply_rope_documents_save_f16_kernel(
                    args.stream,
                    config,
                    args.qkv,
                    qkv_f16,
                    params,
                );
            }
            return self.rope.apply_rope_save_f16_kernel(
                args.stream,
                config,
                args.qkv,
                qkv_f16,
                params,
            );
        }

        self.rope
            .apply_rope_kernel(args.stream, config, args.qkv, params)
    }
}
