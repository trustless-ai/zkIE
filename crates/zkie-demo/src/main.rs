//! `zkie-demo`: prompt in, generated text out, then a zkIE proof of the GPT-2
//! forward pass that produced it.
//!
//! ```text
//! cargo run --release -p zkie-demo -- --prompt "The sky is" --verify
//! ```

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use zkie_demo::convert::convert_gpt2;
use zkie_demo::fetch::{fetch, Artifact};
use zkie_demo::gpt2;

/// `openai-community/gpt2` at a pinned commit, pinned again by content hash.
const GPT2_SAFETENSORS: Artifact<'static> = Artifact {
    url: "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors",
    sha256: "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    file_name: "gpt2-model.safetensors",
};

#[derive(Parser)]
#[command(about = "Generate text with GPT-2, then prove and verify the forward pass with zkIE")]
struct Args {
    /// Text for GPT-2 to continue.
    #[arg(long, default_value = "The sky is")]
    prompt: String,
    /// Tokens proven: the prompt plus what is generated, 16 or 512. Proving 16
    /// takes ~25 GB of RAM; 512 takes ~45 GB and generates token by token, so
    /// it is slow.
    #[arg(long, default_value_t = 16, value_parser = parse_length)]
    length: usize,
    /// Verify the proof after writing it.
    #[arg(long)]
    verify: bool,
    /// Where weights are cached [default: $ZKIE_CACHE or ~/.cache/zkie].
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Where to write the proof.
    #[arg(long, default_value = "proof.bin")]
    out: PathBuf,
}

fn parse_length(s: &str) -> Result<usize, String> {
    let n: usize = s.parse().map_err(|e| format!("{e}"))?;
    // The two lengths the GPT-2 prover is benchmarked at; the PCS is sized
    // for at most 512.
    if n == 16 || n == 512 {
        Ok(n)
    } else {
        Err(format!("{n} is not supported, use 16 or 512"))
    }
}

fn cache_dir(arg: Option<PathBuf>) -> Option<PathBuf> {
    arg.or_else(|| std::env::var_os("ZKIE_CACHE").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".cache/zkie")))
}

fn stage(n: usize, what: &str) {
    println!("[{n}/6] {what}");
}

/// A download progress line that redraws once per MiB, not once per read.
fn progress() -> impl FnMut(u64, Option<u64>) {
    const MIB: u64 = 1024 * 1024;
    let mut last = u64::MAX;
    move |done, total| {
        if done / MIB == last && Some(done) != total {
            return;
        }
        last = done / MIB;
        match total {
            Some(t) => eprint!("\r      {} / {} MiB", done / MIB, t / MIB),
            None => eprint!("\r      {} MiB", done / MIB),
        }
    }
}

/// Peak resident set size in bytes (`ru_maxrss` is KiB on Linux, bytes on macOS).
fn peak_rss_bytes() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: getrusage only writes into the struct we pass.
    let usage = unsafe {
        libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
        usage.assume_init()
    };
    let max = usage.ru_maxrss as u64;
    if cfg!(target_os = "macos") {
        max
    } else {
        max * 1024
    }
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let cache = cache_dir(args.cache_dir).ok_or("no cache dir: pass --cache-dir or set HOME")?;
    let gpt2_dir = cache.join("gpt2");

    stage(1, "fetch GPT-2 weights");
    let safetensors = fetch(&GPT2_SAFETENSORS, &gpt2_dir, progress())?;
    eprintln!();
    println!("      {} (sha256 ok)", safetensors.display());

    stage(2, "convert to fixed point");
    let weights = gpt2_dir.join("weights");
    convert_gpt2(&safetensors, &weights)?;
    let weights = weights.to_str().ok_or("cache path is not UTF-8")?;

    stage(3, "tokenize");
    let bpe = tiktoken_rs::r50k_base()?;
    let prompt = bpe.encode_ordinary(&args.prompt);
    if prompt.is_empty() || prompt.len() >= args.length {
        return Err(format!(
            "prompt is {} tokens; it must be 1 to {} for --length {}",
            prompt.len(),
            args.length - 1,
            args.length
        )
        .into());
    }
    println!("      {} tokens: {prompt:?}", prompt.len());

    stage(4, "generate (fixed-point forward, greedy)");
    print!("      {}", args.prompt);
    // A multi-byte character can span tokens: print only once bytes are UTF-8.
    let mut pending = Vec::new();
    let tokens = gpt2::generate(weights, &prompt, args.length, |t| {
        pending.extend(bpe.decode_bytes(&[t]).unwrap_or_default());
        if let Ok(text) = std::str::from_utf8(&pending) {
            print!("{text}");
            pending.clear();
            let _ = std::io::stdout().flush();
        }
    });
    print!("{}", String::from_utf8_lossy(&pending));
    println!();

    stage(5, "commit weights and prove");
    let t0 = Instant::now();
    let proven = gpt2::prove(weights, &tokens, &gpt2_dir.join("commit-scratch"))?;
    let prove_time = t0.elapsed();
    std::fs::write(&args.out, &proven.proof)?;
    println!(
        "      {:.1?}, {:.1} MiB -> {}",
        prove_time,
        proven.proof.len() as f64 / (1024.0 * 1024.0),
        args.out.display()
    );

    let verify_time = if args.verify {
        stage(6, "verify");
        let proof = std::fs::read(&args.out)?;
        let t1 = Instant::now();
        if !gpt2::verify(&proven.graph, &proof, &prompt) {
            return Err("verification FAILED".into());
        }
        let took = t1.elapsed();
        println!("      PASS in {took:.1?}");
        Some(took)
    } else {
        stage(6, "verify (skipped, pass --verify)");
        None
    };

    println!(
        "\nprove {prove_time:.1?} | verify {} | proof {} bytes | peak RSS {:.1} GiB",
        verify_time.map_or("-".to_string(), |t| format!("{t:.1?}")),
        proven.proof.len(),
        peak_rss_bytes() as f64 / (1u64 << 30) as f64
    );
    Ok(())
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_is_16_or_512() {
        assert_eq!(parse_length("16"), Ok(16));
        assert_eq!(parse_length("512"), Ok(512));
        assert!(parse_length("8").is_err());
        assert!(parse_length("24").is_err());
        assert!(parse_length("1024").is_err());
        assert!(parse_length("2048").is_err());
        assert!(parse_length("x").is_err());
    }
}
