//! Download a pinned artifact into a cache directory.
//!
//! The file is streamed into `<name>.part`, hashed, and only renamed to
//! `<name>` once its sha256 matches the pin, so a cached file is always a
//! verified one. An interrupted download leaves the `.part` behind and the next
//! run resumes it with an HTTP `Range` request.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// A remote file pinned by its sha256.
#[derive(Clone, Copy, Debug)]
pub struct Artifact<'a> {
    pub url: &'a str,
    /// Lowercase hex sha256 of the full file.
    pub sha256: &'a str,
    /// Name of the file inside the cache directory.
    pub file_name: &'a str,
}

#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error("could not reach {url}: {source}")]
    Transport {
        url: String,
        #[source]
        source: Box<ureq::Transport>,
    },
    #[error("{url} answered HTTP {status}")]
    Status { url: String, status: u16 },
    #[error("download of {url} stopped at {got} of {expected} bytes")]
    Truncated {
        url: String,
        expected: u64,
        got: u64,
    },
    #[error("checksum mismatch for {}: expected sha256 {expected}, got {actual}", path.display())]
    ChecksumMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

fn io_err(path: &Path) -> impl FnOnce(io::Error) -> FetchError + '_ {
    move |source| FetchError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Return the path of `artifact` inside `cache_dir`, downloading it first if
/// it is missing or does not match its pin. `progress` is called with
/// `(bytes_so_far, total_if_known)` as the download advances.
pub fn fetch(
    artifact: &Artifact,
    cache_dir: &Path,
    mut progress: impl FnMut(u64, Option<u64>),
) -> Result<PathBuf, FetchError> {
    fs::create_dir_all(cache_dir).map_err(io_err(cache_dir))?;
    let dest = cache_dir.join(artifact.file_name);
    if dest.exists() {
        if sha256_file(&dest)? == artifact.sha256 {
            return Ok(dest);
        }
        // A cached file that no longer matches its pin is replaced, not trusted.
        fs::remove_file(&dest).map_err(io_err(&dest))?;
    }

    let part = cache_dir.join(format!("{}.part", artifact.file_name));
    download(artifact.url, &part, &mut progress)?;

    let actual = sha256_file(&part)?;
    if actual != artifact.sha256 {
        // Bad bytes must not be resumed from on the next run.
        fs::remove_file(&part).map_err(io_err(&part))?;
        return Err(FetchError::ChecksumMismatch {
            path: dest,
            expected: artifact.sha256.to_string(),
            actual,
        });
    }
    fs::rename(&part, &dest).map_err(io_err(&dest))?;
    Ok(dest)
}

/// Give up on a connect, or on a read that stalls, after this long. A stalled
/// download keeps its `.part` and resumes on the next run.
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Stream `url` into `part`, resuming from whatever `part` already holds.
fn download(
    url: &str,
    part: &Path,
    progress: &mut impl FnMut(u64, Option<u64>),
) -> Result<(), FetchError> {
    let offset = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(TIMEOUT)
        .timeout_read(TIMEOUT)
        .build();
    let mut request = agent.get(url);
    if offset > 0 {
        request = request.set("Range", &format!("bytes={offset}-"));
    }
    let response = match request.call() {
        Ok(response) => response,
        // The part file already holds every byte; the checksum decides the rest.
        Err(ureq::Error::Status(416, _)) if offset > 0 => return Ok(()),
        Err(ureq::Error::Status(status, _)) => {
            return Err(FetchError::Status {
                url: url.to_string(),
                status,
            })
        }
        Err(ureq::Error::Transport(t)) => {
            return Err(FetchError::Transport {
                url: url.to_string(),
                source: Box::new(t),
            })
        }
    };

    // A server that ignores `Range` sends the whole file with 200: start over.
    let resumed = offset > 0 && response.status() == 206;
    let start = if resumed { offset } else { 0 };
    let total = response
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok())
        .map(|len| len + start);
    let mut file = if resumed {
        OpenOptions::new().append(true).open(part)
    } else {
        File::create(part)
    }
    .map_err(io_err(part))?;

    let mut reader = response.into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let mut done = start;
    loop {
        let n = reader.read(&mut buf).map_err(io_err(part))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(io_err(part))?;
        done += n as u64;
        progress(done, total);
    }
    file.sync_all().map_err(io_err(part))?;
    match total {
        Some(expected) if done != expected => Err(FetchError::Truncated {
            url: url.to_string(),
            expected,
            got: done,
        }),
        _ => Ok(()),
    }
}

/// Lowercase hex sha256 of a file, read in 1 MiB chunks.
pub fn sha256_file(path: &Path) -> Result<String, FetchError> {
    let mut file = File::open(path).map_err(io_err(path))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(io_err(path))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(to_hex(&hasher.finalize()))
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    /// What the test server saw: one entry per request, holding its Range header.
    type Seen = Arc<Mutex<Vec<Option<String>>>>;

    /// A one-file HTTP/1.1 server on localhost. With `ranges` it honours
    /// `Range: bytes=N-`; without, it always sends the whole body with 200.
    fn serve(body: Vec<u8>, status: u16, ranges: bool) -> (String, Seen) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.bin", listener.local_addr().unwrap());
        let seen: Seen = Arc::default();
        let log = Arc::clone(&seen);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = io::BufReader::new(stream.try_clone().unwrap());
                let mut range = None;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some(v) = line.strip_prefix("Range: bytes=") {
                        range = Some(v.trim().trim_end_matches('-').to_string());
                    }
                }
                log.lock().unwrap().push(range.clone());
                let from: usize = range.and_then(|r| r.parse().ok()).unwrap_or(0);
                let (code, slice) = match (status, from) {
                    (200, 0) => (200, &body[..]),
                    (200, n) if ranges => (206, &body[n..]),
                    (200, _) => (200, &body[..]),
                    (s, _) => (s, &[][..]),
                };
                let head = format!(
                    "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    slice.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(slice);
            }
        });
        (url, seen)
    }

    fn body() -> Vec<u8> {
        (0..200_000u32).map(|i| (i * 7 % 251) as u8).collect()
    }

    fn sha(bytes: &[u8]) -> String {
        to_hex(&Sha256::digest(bytes))
    }

    fn cache() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "zkie-fetch-{}-{:?}",
            std::process::id(),
            thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn downloads_verifies_and_reuses_the_cache() {
        let body = body();
        let hash = sha(&body);
        let (url, seen) = serve(body.clone(), 200, true);
        let art = Artifact {
            url: &url,
            sha256: &hash,
            file_name: "model.bin",
        };
        let dir = cache();

        let mut last = (0, None);
        let path = fetch(&art, &dir, |d, t| last = (d, t)).unwrap();
        assert_eq!(fs::read(&path).unwrap(), body);
        assert_eq!(last, (body.len() as u64, Some(body.len() as u64)));
        assert!(!dir.join("model.bin.part").exists());

        // Second call is served from the cache: no new request.
        fetch(&art, &dir, |_, _| {}).unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn checksum_mismatch_is_an_error_and_leaves_nothing_behind() {
        let (url, _) = serve(body(), 200, true);
        let wrong = sha(b"not the model");
        let art = Artifact {
            url: &url,
            sha256: &wrong,
            file_name: "model.bin",
        };
        let dir = cache();

        let err = fetch(&art, &dir, |_, _| {}).unwrap_err();
        match err {
            FetchError::ChecksumMismatch {
                expected, actual, ..
            } => {
                assert_eq!(expected, wrong);
                assert_eq!(actual, sha(&body()));
            }
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }
        assert!(!dir.join("model.bin").exists());
        assert!(!dir.join("model.bin.part").exists());
    }

    #[test]
    fn resumes_a_partial_download_with_a_range_request() {
        let body = body();
        let hash = sha(&body);
        let (url, seen) = serve(body.clone(), 200, true);
        let art = Artifact {
            url: &url,
            sha256: &hash,
            file_name: "model.bin",
        };
        let dir = cache();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.bin.part"), &body[..123_456]).unwrap();

        let path = fetch(&art, &dir, |_, _| {}).unwrap();
        assert_eq!(fs::read(path).unwrap(), body);
        assert_eq!(*seen.lock().unwrap(), vec![Some("123456".to_string())]);
    }

    #[test]
    fn restarts_when_the_server_ignores_range() {
        let body = body();
        let hash = sha(&body);
        let (url, seen) = serve(body.clone(), 200, false);
        let art = Artifact {
            url: &url,
            sha256: &hash,
            file_name: "model.bin",
        };
        let dir = cache();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.bin.part"), &body[..1000]).unwrap();

        // A 200 to a Range request must overwrite the part, not append to it.
        let path = fetch(&art, &dir, |_, _| {}).unwrap();
        assert_eq!(fs::read(path).unwrap(), body);
        assert_eq!(*seen.lock().unwrap(), vec![Some("1000".to_string())]);
    }

    #[test]
    fn replaces_a_cached_file_that_fails_its_pin() {
        let body = body();
        let hash = sha(&body);
        let (url, seen) = serve(body.clone(), 200, true);
        let art = Artifact {
            url: &url,
            sha256: &hash,
            file_name: "model.bin",
        };
        let dir = cache();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.bin"), b"corrupted").unwrap();

        let path = fetch(&art, &dir, |_, _| {}).unwrap();
        assert_eq!(fs::read(path).unwrap(), body);
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn http_error_reports_the_status() {
        let (url, _) = serve(Vec::new(), 404, true);
        let art = Artifact {
            url: &url,
            sha256: "00",
            file_name: "model.bin",
        };
        let err = fetch(&art, &cache(), |_, _| {}).unwrap_err();
        assert!(
            matches!(err, FetchError::Status { status: 404, .. }),
            "{err:?}"
        );
    }
}
