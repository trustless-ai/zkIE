#!/usr/bin/env bash
# From a fresh clone to a verified proof in one command:
#   ./run_demo.sh --prompt "The sky is" --length 16
# Downloads GPT-2 (~520 MiB, sha256-pinned) on first run, generates text,
# proves the forward pass, writes proof.bin and verifies it.
# Options are those of `zkie-demo --help`.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v cargo >/dev/null; then
  echo "cargo not found. Install Rust from https://rustup.rs and re-run." >&2
  exit 1
fi

case " $* " in
  *" --verify "*) ;;
  *) set -- --verify "$@" ;;
esac

exec cargo run --release -p zkie-demo -- "$@"
