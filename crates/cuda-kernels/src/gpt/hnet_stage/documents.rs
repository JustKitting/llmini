use cuda_core::{CudaStream, DeviceBuffer, DriverError};

use crate::{kda_launch::KDA_HEAD_DIM, position::DocumentPositions};

/// Active document fragments in the flattened outer batch. Each start is
/// aligned to a native recurrence chunk, and any gaps are padding.
pub struct HnetDocumentSpans {
    pub(super) batch: u32,
    pub(super) stride: u32,
    pub(super) positions: DocumentPositions,
    pub(super) device_spans: DeviceBuffer<u32>,
    pub(super) spans: Vec<[u32; 2]>,
}

impl HnetDocumentSpans {
    pub fn from_host(
        stream: &CudaStream,
        batch: u32,
        stride: u32,
        spans: &[[u32; 2]],
    ) -> Result<Self, DriverError> {
        if spans.is_empty()
            || !stride.is_multiple_of(KDA_HEAD_DIM)
            || spans
                .iter()
                .any(|&[start, _]| !start.is_multiple_of(KDA_HEAD_DIM))
        {
            return Err(DriverError(1));
        }
        let positions = DocumentPositions::from_spans(stream, batch, stride, spans)?;
        let device_spans = DeviceBuffer::from_host(stream, spans.as_flattened())?;
        stream.synchronize()?;
        Ok(Self {
            batch,
            stride,
            positions,
            device_spans,
            spans: spans.to_vec(),
        })
    }
}

pub(super) struct DocumentRoutes<'a> {
    pub(super) outer: &'a HnetDocumentSpans,
    pub(super) inner: DeviceBuffer<u32>,
}

impl DocumentRoutes<'_> {
    pub(super) fn read(
        &self,
        stream: &CudaStream,
        stride: u32,
    ) -> Result<Vec<[u32; 2]>, DriverError> {
        let values = self.inner.to_host_vec(stream)?;
        Ok(self
            .outer
            .spans
            .iter()
            .zip(values.chunks_exact(2))
            .map(|(&[start, _], pair)| {
                let row = start / self.outer.stride;
                [row * stride + pair[0], row * stride + pair[1]]
            })
            .collect())
    }
}
