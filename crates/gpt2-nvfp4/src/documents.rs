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
        let tile = crate::GPT2_MLP_ROUTE_TILE as u32;
        if !stride.is_multiple_of(tile)
            || spans.iter().any(|&[start, _]| !start.is_multiple_of(tile))
        {
            return Err(DriverError(1));
        }
        Ok(Self {
            positions: DocumentPositions::from_spans(stream, batch, stride, spans)?,
            kda_ranges: KdaSequenceRanges::from_document_spans(stream, batch, stride, spans)?,
        })
    }
}
