use cuda_core::{CudaStream, DriverError};
use rust_kernels_cuda::{attention::KdaSequenceRanges, position::DocumentPositions};

/// One routed document layout shared by every layer of a backbone pass.
pub struct BackboneDocuments {
    pub(crate) positions: DocumentPositions,
    pub(crate) kda_ranges: KdaSequenceRanges,
}

impl BackboneDocuments {
    pub fn from_spans(
        stream: &CudaStream,
        batch: u32,
        stride: u32,
        spans: &[[u32; 2]],
    ) -> Result<Self, DriverError> {
        Ok(Self {
            positions: DocumentPositions::from_spans(stream, batch, stride, spans)?,
            kda_ranges: KdaSequenceRanges::from_document_spans(stream, batch, stride, spans)?,
        })
    }
}
