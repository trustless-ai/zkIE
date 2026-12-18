//! Research-only static vector commitment timing; NOT a lookup proof.
//! Run as a zkie-core example; all u32 values are represented losslessly.
use std::{env, error::Error, fs::{self, File}, io::{BufReader, Read}, path::Path, time::Instant};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};

fn rss_kib() -> Result<u64, Box<dyn Error>> {
    let s = fs::read_to_string("/proc/self/status")?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:")).ok_or("VmHWM missing")?;
    Ok(line.split_whitespace().nth(1).ok_or("VmHWM value missing")?.parse()?)
}
fn read_table(path: &str, max_entries: usize) -> Result<(Vec<Scalar>, usize), Box<dyn Error>> {
    let f = File::open(Path::new(path))?;
    let bytes = f.metadata()?.len();
    if bytes == 0 || bytes % 4 != 0 { return Err("input must be non-empty aligned u32 little-endian".into()); }
    let n: usize = (bytes / 4).try_into()?;
    if n > max_entries { return Err("input exceeds explicit max_entries".into()); }
    let padded = n.checked_next_power_of_two().ok_or("table too large")?.max(256);
    if padded > max_entries { return Err("padded table exceeds explicit max_entries".into()); }
    let mut table = Vec::with_capacity(padded);
    let mut reader = BufReader::new(f);
    let mut bytes = [0u8; 4];
    for _ in 0..n { reader.read_exact(&mut bytes)?; table.push(Scalar::new(u32::from_le_bytes(bytes) as u64)); }
    let mut extra = [0u8; 1];
    if reader.read(&mut extra)? != 0 { return Err("input changed while reading".into()); }
    table.resize(padded, Scalar::new(0));
    Ok((table, n))
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 3 && args.len() != 4 { return Err("usage: exp_whir_commit MAX_PADDED_ENTRIES VALUES_U32LE [KEYS_U32LE]".into()); }
    let max_entries: usize = args[1].parse()?;
    let overall = Instant::now();
    let read = Instant::now();
    let (values, n) = read_table(&args[2], max_entries)?;
    let keys = if args.len() == 4 {
        let (k, kn) = read_table(&args[3], max_entries)?;
        if kn != n { return Err("keys and values must have identical raw entry count".into()); }
        Some(k)
    } else { None };
    let padded = values.len();
    let num_variables = padded.trailing_zeros() as usize;
    println!("mode=research-only raw_entries={n} padded_entries={padded} padding_u32=0 values={} keys={} input_read_seconds={:.6} rss_hwm_kib={}", args[2], args.get(3).map(String::as_str).unwrap_or("implicit"), read.elapsed().as_secs_f64(), rss_kib()?);
    let params = Parameters { version: 1, num_variables, security_bits: 32, pow_bits: 10 };
    let setup = Instant::now();
    let backend = Backend::new(params).map_err(|e| format!("backend: {e:?}"))?;
    println!("version=1 variables={num_variables} security_bits=32 pow_bits=10 setup_seconds={:.6} rss_hwm_kib={}", setup.elapsed().as_secs_f64(), rss_kib()?);
    let commit_total = Instant::now();
    // Keep both commitments and their prover data live until the end: peak includes both.
    let _key_commit = if let Some(ref k) = keys {
        let mut ctx = backend.context();
        let started = Instant::now();
        let commitment = backend.commit(k, &mut ctx).map_err(|e| format!("keys commit: {e:?}"))?;
        println!("role=keys commit_seconds={:.6} rss_hwm_kib={}", started.elapsed().as_secs_f64(), rss_kib()?);
        Some(commitment)
    } else { None };
    let mut ctx = backend.context();
    let started = Instant::now();
    let _value_commit = backend.commit(&values, &mut ctx).map_err(|e| format!("values commit: {e:?}"))?;
    println!("role=values commit_seconds={:.6} rss_hwm_kib={}", started.elapsed().as_secs_f64(), rss_kib()?);
    println!("status=ok commit_total_seconds={:.6} overall_seconds={:.6} rss_hwm_kib={} scope=commitment_only_not_lookup_proof", commit_total.elapsed().as_secs_f64(), overall.elapsed().as_secs_f64(), rss_kib()?);
    Ok(())
}
