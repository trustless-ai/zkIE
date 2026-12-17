//! Turn the Hugging Face GPT-2 `model.safetensors` into the fixed-point
//! `*_i32.bin` layout `zkie_models_gpt2::build_gpt2` reads.
//!
//! This is a Rust port of the weight and table parts of
//! `scripts/extract_gpt2.py`, `scripts/extract_exp_table.py` and
//! `scripts/extract_rsqrt_piecewise.py`, so the demo needs no Python, torch or
//! ONNX. Values are quantized as `round_half_even(x * 2^16)` clipped to `i32`,
//! which is what `np.round` does.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;

const SCALE: f64 = 65536.0;
const H: usize = 768;
const H_PAD: usize = 1024;
const FFN: usize = 3072;
const FFN_PAD: usize = 4096;
const VOCAB: usize = 50257;
const VOCAB_PAD: usize = 65536;
const N_CTX: usize = 1024;
const LAYERS: usize = 12;

/// Written last into a finished weights directory. Bump the version when the
/// output layout changes so stale caches are rebuilt.
pub const STAMP: &str = ".zkie-gpt2-v1";

#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("not a safetensors file: {0}")]
    BadHeader(String),
    #[error("tensor {0} is missing from the safetensors file")]
    Missing(String),
    #[error("tensor {name} is {dtype}, expected F32")]
    Dtype { name: String, dtype: String },
    #[error("tensor {name} has shape {got:?}, expected {expected:?}")]
    Shape {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
}

fn io_err(path: &Path) -> impl FnOnce(io::Error) -> ConvertError + '_ {
    move |source| ConvertError::Io {
        path: path.to_path_buf(),
        source,
    }
}

#[derive(serde::Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// A memory-mapped safetensors file.
pub struct SafeTensors {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self, ConvertError> {
        let file = File::open(path).map_err(io_err(path))?;
        // SAFETY: the file is opened read-only and not modified while mapped.
        let mmap = unsafe { Mmap::map(&file) }.map_err(io_err(path))?;
        Self::parse(mmap)
    }

    fn parse(mmap: Mmap) -> Result<Self, ConvertError> {
        let len_bytes: [u8; 8] = mmap
            .get(..8)
            .and_then(|b| b.try_into().ok())
            .ok_or_else(|| ConvertError::BadHeader("shorter than 8 bytes".into()))?;
        let header_len = u64::from_le_bytes(len_bytes) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .filter(|&end| end <= mmap.len())
            .ok_or_else(|| ConvertError::BadHeader("header runs past end of file".into()))?;
        let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|e| ConvertError::BadHeader(e.to_string()))?;
        let tensors = raw
            .into_iter()
            .filter(|(name, _)| name != "__metadata__")
            .map(|(name, v)| {
                serde_json::from_value(v)
                    .map(|info| (name.clone(), info))
                    .map_err(|e| ConvertError::BadHeader(format!("{name}: {e}")))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            mmap,
            data_start,
            tensors,
        })
    }

    /// The f32 values of `name`, checked against `shape`.
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ConvertError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ConvertError::Missing(name.to_string()))?;
        if info.dtype != "F32" {
            return Err(ConvertError::Dtype {
                name: name.to_string(),
                dtype: info.dtype.clone(),
            });
        }
        if info.shape != shape {
            return Err(ConvertError::Shape {
                name: name.to_string(),
                expected: shape.to_vec(),
                got: info.shape.clone(),
            });
        }
        let [begin, end] = info.data_offsets;
        let want = shape.iter().try_fold(4usize, |n, &d| n.checked_mul(d));
        let bytes = self
            .data_start
            .checked_add(begin)
            .zip(self.data_start.checked_add(end))
            .and_then(|(b, e)| self.mmap.get(b..e))
            .filter(|b| Some(b.len()) == want)
            .ok_or_else(|| ConvertError::BadHeader(format!("{name}: bad data_offsets")))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

/// `round_half_even(x * 2^16)` clipped to the `i32` range, as `np.round` does.
pub fn quantize(x: f64) -> i32 {
    (x * SCALE)
        .round_ties_even()
        .clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

/// Write a `rows x cols` row-major i32 matrix; `value(r, c)` returns `None` for
/// zero padding.
fn write_matrix(
    path: &Path,
    rows: usize,
    cols: usize,
    value: impl Fn(usize, usize) -> Option<f32>,
) -> Result<(), ConvertError> {
    let mut out = BufWriter::new(File::create(path).map_err(io_err(path))?);
    for r in 0..rows {
        for c in 0..cols {
            let q = value(r, c).map_or(0, |v| quantize(v as f64));
            out.write_all(&q.to_le_bytes()).map_err(io_err(path))?;
        }
    }
    out.flush().map_err(io_err(path))
}

fn write_i32(path: &Path, values: impl Iterator<Item = i32>) -> Result<(), ConvertError> {
    let mut out = BufWriter::new(File::create(path).map_err(io_err(path))?);
    for v in values {
        out.write_all(&v.to_le_bytes()).map_err(io_err(path))?;
    }
    out.flush().map_err(io_err(path))
}

/// Columns `c0..c0 + width` of a row-major `[rows, cols]` matrix, zero-padded
/// to `[rows_pad, cols_pad]`.
fn write_cols(
    path: &Path,
    m: &[f32],
    cols: usize,
    c0: usize,
    width: usize,
    rows_pad: usize,
    cols_pad: usize,
) -> Result<(), ConvertError> {
    let rows = m.len() / cols;
    write_matrix(path, rows_pad, cols_pad, |r, c| {
        (r < rows && c < width).then(|| m[r * cols + c0 + c])
    })
}

/// The transpose of a row-major `[rows, cols]` matrix, zero-padded to
/// `[cols_pad, rows_pad]`.
fn write_transposed(
    path: &Path,
    m: &[f32],
    cols: usize,
    cols_pad: usize,
    rows_pad: usize,
) -> Result<(), ConvertError> {
    let rows = m.len() / cols;
    write_matrix(path, cols_pad, rows_pad, |r, c| {
        (r < cols && c < rows).then(|| m[c * cols + r])
    })
}

fn write_vec(path: &Path, v: &[f32], pad: usize) -> Result<(), ConvertError> {
    write_matrix(path, 1, pad, |_, c| v.get(c).copied())
}

/// Convert `safetensors` into `out_dir`. Writes into a sibling temp directory
/// and renames it into place, so `out_dir` either holds a complete conversion
/// or does not exist.
pub fn convert_gpt2(safetensors: &Path, out_dir: &Path) -> Result<(), ConvertError> {
    if out_dir.join(STAMP).exists() {
        return Ok(());
    }
    let tmp = out_dir.with_extension("tmp");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(io_err(&tmp))?;

    let st = SafeTensors::open(safetensors)?;
    write_weights(&st, &tmp)?;
    write_tables(&tmp)?;
    File::create(tmp.join(STAMP)).map_err(io_err(&tmp))?;

    let _ = fs::remove_dir_all(out_dir);
    fs::rename(&tmp, out_dir).map_err(io_err(out_dir))
}

fn write_weights(st: &SafeTensors, dir: &Path) -> Result<(), ConvertError> {
    for l in 0..LAYERS {
        let p = format!("h.{l}.");
        let f = |name: &str| dir.join(format!("L{l}_{name}_i32.bin"));
        let t = |name: &str, shape: &[usize]| st.f32(&format!("{p}{name}"), shape);

        write_vec(&f("ln1_w"), &t("ln_1.weight", &[H])?, H_PAD)?;
        write_vec(&f("ln1_b"), &t("ln_1.bias", &[H])?, H_PAD)?;
        write_vec(&f("ln2_w"), &t("ln_2.weight", &[H])?, H_PAD)?;
        write_vec(&f("ln2_b"), &t("ln_2.bias", &[H])?, H_PAD)?;

        // c_attn packs q | k | v along the columns: [768, 2304].
        let qkv_w = t("attn.c_attn.weight", &[H, 3 * H])?;
        let qkv_b = t("attn.c_attn.bias", &[3 * H])?;
        for (i, name) in ["q", "k", "v"].into_iter().enumerate() {
            let w = f(&format!("{name}_w"));
            write_cols(&w, &qkv_w, 3 * H, i * H, H, H_PAD, H_PAD)?;
            write_vec(&f(&format!("{name}_b")), &qkv_b[i * H..(i + 1) * H], H_PAD)?;
        }

        let o_w = t("attn.c_proj.weight", &[H, H])?;
        write_cols(&f("o_proj_w"), &o_w, H, 0, H, H_PAD, H_PAD)?;
        write_vec(&f("o_proj_b"), &t("attn.c_proj.bias", &[H])?, H_PAD)?;

        let fc_w = t("mlp.c_fc.weight", &[H, FFN])?;
        write_cols(&f("fc_w"), &fc_w, FFN, 0, FFN, H_PAD, FFN_PAD)?;
        write_vec(&f("fc_b"), &t("mlp.c_fc.bias", &[FFN])?, FFN_PAD)?;
        let proj_w = t("mlp.c_proj.weight", &[FFN, H])?;
        write_cols(&f("proj_w"), &proj_w, H, 0, H, FFN_PAD, H_PAD)?;
        write_vec(&f("proj_b"), &t("mlp.c_proj.bias", &[H])?, H_PAD)?;
    }

    write_vec(
        &dir.join("ln_f_w_i32.bin"),
        &st.f32("ln_f.weight", &[H])?,
        H_PAD,
    )?;
    write_vec(
        &dir.join("ln_f_b_i32.bin"),
        &st.f32("ln_f.bias", &[H])?,
        H_PAD,
    )?;

    // lm_head is wte transposed to [hidden, vocab]; the token embedding reuses it.
    let wte = st.f32("wte.weight", &[VOCAB, H])?;
    write_transposed(&dir.join("lm_head_w_i32.bin"), &wte, H, H_PAD, VOCAB_PAD)?;
    // Every position, so any sequence length up to the context fits.
    let wpe = st.f32("wpe.weight", &[N_CTX, H])?;
    write_cols(&dir.join("pos_emb_i32.bin"), &wpe, H, 0, H, N_CTX, H_PAD)
}

fn clip_u31(x: f64) -> i32 {
    (x * SCALE).round_ties_even().clamp(0.0, i32::MAX as f64) as i32
}

/// exp over x in [-32, 0] at scale 2^16 (`extract_exp_table.py`).
pub fn exp_table() -> impl Iterator<Item = i32> {
    const OFFSET: i64 = 1 << 21;
    (0..1i64 << 21).map(|i| clip_u31(((i - OFFSET) as f64 / SCALE).exp()))
}

/// Three-tier piecewise rsqrt (`extract_rsqrt_piecewise.py`); the index layout
/// is `zkie_ops::compose::rsqrt_index`.
pub fn rsqrt_table() -> impl Iterator<Item = i32> {
    const INDEX_SCALE: f64 = (1 << 14) as f64;
    const EPS: f64 = 1e-6;
    const FINE: i64 = 1 << 20;
    const COARSE: i64 = 1 << 22;
    const COARSE2: i64 = 1 << 21;
    const COARSE2_START: i64 = FINE + COARSE * (1 << 8);
    let raw = (0..FINE)
        .chain((0..COARSE).map(|k| FINE + (k << 8)))
        .chain((0..COARSE2).map(|k| COARSE2_START + (k << 16)));
    raw.map(|r| clip_u31(1.0 / (r as f64 / INDEX_SCALE + EPS).sqrt()))
}

/// gelu_new over 2^24 entries centred at 2^23 (`extract_gpt2.py`).
pub fn gelu_table() -> impl Iterator<Item = i32> {
    const OFFSET: i64 = 1 << 23;
    let k = (2.0 / std::f64::consts::PI).sqrt();
    (0..1i64 << 24).map(move |i| {
        let x = (i - OFFSET) as f64 / SCALE;
        let g = 0.5 * x * (1.0 + (k * (x + 0.044715 * x.powf(3.0))).tanh());
        (g * SCALE)
            .round_ties_even()
            .clamp(i32::MIN as f64, i32::MAX as f64) as i32
    })
}

fn write_tables(dir: &Path) -> Result<(), ConvertError> {
    write_i32(&dir.join("exp_table_i32.bin"), exp_table())?;
    write_i32(&dir.join("rsqrt_table_i32.bin"), rsqrt_table())?;
    write_i32(&dir.join("gelu_table_i32.bin"), gelu_table())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_rounds_half_to_even_and_clips() {
        // 0.5 / 2^16 and 1.5 / 2^16 land exactly on a half.
        assert_eq!(quantize(0.5 / SCALE), 0);
        assert_eq!(quantize(1.5 / SCALE), 2);
        assert_eq!(quantize(-2.5 / SCALE), -2);
        assert_eq!(quantize(1e9), i32::MAX);
        assert_eq!(quantize(-1e9), i32::MIN);
    }

    #[test]
    fn rsqrt_table_matches_the_op_index_layout() {
        let table: Vec<i32> = rsqrt_table().collect();
        assert_eq!(table.len(), zkie_ops::compose::RSQRT_TABLE_LEN);
        // Variance 1.0 at 2^32 scale -> rstd 1.0 at 2^16.
        let i = zkie_ops::compose::rsqrt_index(1 << 32) as usize;
        assert_eq!(table[i], 65536);
        // Both edges of every tier; golden values from extract_rsqrt_piecewise.py.
        let fine = 1 << 20;
        let coarse = fine + (1 << 22);
        assert_eq!(table[1], 8320722);
        assert_eq!(table[fine - 1], 8192);
        assert_eq!(table[fine], 8192);
        assert_eq!(table[coarse - 1], 256);
        assert_eq!(table[coarse], 256);
        assert_eq!(table[coarse + (1 << 21) - 1], 23);
    }

    #[test]
    fn gelu_table_matches_the_python_generator() {
        let table: Vec<i32> = gelu_table().collect();
        assert_eq!(table.len(), 1 << 24);
        let at = |x: i64| table[((1 << 23) + x) as usize];
        assert_eq!(at(0), 0);
        assert_eq!(at(65536), 55128); // gelu(1.0) at 2^16
        assert_eq!(at(-65536), -10408); // gelu(-1.0)
        assert_eq!(table[0], 0);
        assert_eq!(*table.last().unwrap(), 8388607);
    }

    fn read_i32(path: &Path) -> Vec<i32> {
        fs::read(path)
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn write_transposed_flips_and_zero_pads() {
        // [2, 3] -> [3, 2], padded to [4, 4].
        let m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].map(|v| v / SCALE as f32);
        let path = tmp("t.bin");
        write_transposed(&path, &m, 3, 4, 4).unwrap();
        assert_eq!(
            read_i32(&path),
            vec![1, 4, 0, 0, 2, 5, 0, 0, 3, 6, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn write_cols_slices_and_zero_pads() {
        // [2, 3] matrix, take columns 1..3 into a [3, 4] padded block.
        let m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].map(|v| v / SCALE as f32);
        let path = tmp("cols.bin");
        write_cols(&path, &m, 3, 1, 2, 3, 4).unwrap();
        assert_eq!(read_i32(&path), vec![2, 3, 0, 0, 5, 6, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn exp_table_ends_at_one() {
        let table: Vec<i32> = exp_table().collect();
        assert_eq!(table.len(), 1 << 21);
        assert_eq!(table[0], 0);
        assert_eq!(*table.last().unwrap(), 65535); // exp(-1/2^16) * 2^16
    }

    fn write_safetensors(path: &Path, header: &str, data: &[u8]) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        fs::write(path, bytes).unwrap();
    }

    fn tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("zkie-convert-{}-{name}", std::process::id()))
    }

    #[test]
    fn reads_a_tensor_and_rejects_a_wrong_shape() {
        let path = tmp("ok.safetensors");
        let data: Vec<u8> = [1.0f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_safetensors(
            &path,
            r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &data,
        );
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!(st.f32("a", &[2]).unwrap(), vec![1.0, -2.0]);
        assert!(matches!(
            st.f32("a", &[1, 2]),
            Err(ConvertError::Shape { .. })
        ));
        assert!(matches!(st.f32("b", &[2]), Err(ConvertError::Missing(n)) if n == "b"));
    }

    #[test]
    fn rejects_data_offsets_past_the_end() {
        let path = tmp("short.safetensors");
        write_safetensors(
            &path,
            r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            &[0u8; 8],
        );
        let st = SafeTensors::open(&path).unwrap();
        assert!(matches!(st.f32("a", &[4]), Err(ConvertError::BadHeader(_))));
    }
}
