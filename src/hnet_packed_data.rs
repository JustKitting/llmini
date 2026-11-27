/// Packed training rows share the BPE window's context and target boundaries.
/// The header stores the number of rows and maximum number of input symbols.
/// Each row stores its symbol count and context prefix count as little-endian
/// u32s, then its byte and document-boundary symbols as little-endian u16s.
pub(crate) const MAGIC: &[u8] = b"NVFP4_PACKEDSEQ_BYTES_V1\n";
