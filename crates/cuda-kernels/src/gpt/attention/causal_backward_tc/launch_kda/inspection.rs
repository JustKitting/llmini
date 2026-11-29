use cuda_core::{CudaStream, DeviceBuffer, DriverError};

pub(super) fn selected_block(norm_offset: u32, heads: u32) -> Option<u32> {
    let requested = std::env::var("TRAIN_KDA_BACKWARD_INSPECT_BLOCK")
        .ok()?
        .parse::<u32>()
        .ok()?;
    (norm_offset == requested.checked_mul(heads.checked_mul(2)?)?).then_some(requested)
}

pub(super) fn f32(
    stream: &CudaStream,
    block: u32,
    stage: &str,
    buffer: &DeviceBuffer<f32>,
    elements: usize,
) -> Result<(), DriverError> {
    let values = buffer.to_host_vec(stream)?;
    inspect(
        block,
        stage,
        elements,
        values[..elements]
            .iter()
            .copied()
            .map(f32::to_bits)
            .enumerate(),
        0x7fff_ffff,
        0x7f80_0000,
    );
    Ok(())
}

pub(super) fn f16(
    stream: &CudaStream,
    block: u32,
    stage: &str,
    buffer: &DeviceBuffer<u16>,
    elements: usize,
) -> Result<(), DriverError> {
    let values = buffer.to_host_vec(stream)?;
    inspect(
        block,
        stage,
        elements,
        values[..elements]
            .iter()
            .copied()
            .map(u32::from)
            .enumerate(),
        0x7fff,
        0x7c00,
    );
    Ok(())
}

pub(super) fn qkv(
    stream: &CudaStream,
    block: u32,
    stage: &str,
    buffer: &DeviceBuffer<f32>,
    rows: usize,
    stride: usize,
    columns: usize,
) -> Result<(), DriverError> {
    let values = buffer.to_host_vec(stream)?;
    let rows = &values[..rows * stride];
    let cells = rows
        .chunks_exact(stride)
        .enumerate()
        .flat_map(|(row, values)| {
            values[..columns]
                .iter()
                .enumerate()
                .map(move |(column, value)| (row * stride + column, value.to_bits()))
        });
    inspect(
        block,
        stage,
        rows.len() / stride * columns,
        cells,
        0x7fff_ffff,
        0x7f80_0000,
    );
    Ok(())
}

fn inspect(
    block: u32,
    stage: &str,
    elements: usize,
    values: impl Iterator<Item = (usize, u32)>,
    sign_mask: u32,
    infinity: u32,
) {
    let mut first = None;
    let mut inf = 0;
    let mut nan = 0;
    let mut max_finite = 0;
    for (index, raw) in values {
        let absolute = raw & sign_mask;
        if absolute < infinity {
            max_finite = max_finite.max(absolute);
        } else {
            first.get_or_insert((index, raw));
            if absolute == infinity {
                inf += 1;
            } else {
                nan += 1;
            }
        }
    }
    eprintln!(
        "kda_backward_inspect block={block} stage={stage} elements={elements} infinity={inf} nan={nan} first_index_and_bits={first:?} max_finite_bits=0x{max_finite:x}"
    );
}
