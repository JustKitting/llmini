use cuda_core::{CudaStream, DeviceBuffer, DriverError};

use crate::{hnet_chunk::INVALID, kda_launch::KDA_HEAD_DIM};

use super::area;

/// Active document fragments in the flattened outer batch. Each start is
/// aligned to a native recurrence chunk, and any gaps are padding.
pub struct HnetDocumentSpans {
    pub(super) batch: u32,
    pub(super) stride: u32,
    pub(super) positions: DeviceBuffer<u32>,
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
        let rows = area(batch, stride)?;
        if spans.is_empty() || !stride.is_multiple_of(KDA_HEAD_DIM) {
            return Err(DriverError(1));
        }
        let mut positions = vec![INVALID; rows as usize];
        let mut next = 0;
        for &[start, end] in spans {
            if !start.is_multiple_of(KDA_HEAD_DIM)
                || start < next
                || end <= start
                || end > rows
                || start / stride != (end - 1) / stride
            {
                return Err(DriverError(1));
            }
            for (position, row) in positions[start as usize..end as usize]
                .iter_mut()
                .enumerate()
            {
                *row = position as u32;
            }
            next = end;
        }
        Ok(Self {
            batch,
            stride,
            positions: DeviceBuffer::from_host(stream, &positions)?,
            device_spans: DeviceBuffer::from_host(stream, spans.as_flattened())?,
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
