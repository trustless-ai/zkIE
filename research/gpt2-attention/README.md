# GPT-2 attention sampling

This is a research input sampler, not a proof or an implementation of Softmax
verification. It only uses the frozen local official snapshot and checks the
actual weight and configuration bytes before loading. The token file and its
digest must be explicitly supplied. The known 16-token input is a limited
"The sky is" continuation, not a representative natural-language corpus.

Under a separate coordinator grant, for example:

```sh
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  /path/to/python -B research/gpt2-attention/capture_attention.py \
  --snapshot /path/to/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --tokens /path/to/tokens_i32.bin \
  --tokens-sha256 REPLACE_WITH_TOKEN_SHA256 \
  --output-dir /path/to/NEW_TASK_OWNED_OUTPUT_DIR \
  --threads 2 --seed 0
```

Use a hard process memory/time limit and exact lease cleanup around the command;
this example does not itself grant CPU or enforce a lease. All caches are
redirected beneath the new output directory; the venv, snapshot and token files
are read-only. The script requires 2–128 tokens and 1–4 compute threads.

The wrapper calls the original PyTorch softmax, observing its actual input and
result only when its immediate caller is the installed GPT-2 eager attention
function. It rejects any execution that does not produce exactly 12 matching
layer calls, each with expected heads, shape, float32 dtype, causal masking, and
valid probability rows. If the runtime uses another attention path, sampling
fails rather than substituting recomputed scores. It saves the original tensor
pairs and a manifest; raw masked positions are not mixed into the unmasked
score ranges. The entry was exercised with the installed library on the recorded 16-token
sample and the eight cases below; other library versions remain unverified.

## Multiple fixed inputs and lengths

The calibration driver uses two separately labelled, pinned token sources: an
existing 512-token generated sequence, and text from the pinned model snapshot's
model card, encoded by its pinned tokenizer. It takes each source's first 16,
32, 64 and 128 tokens. Prefixes of the same source are related observations,
not independent natural-language samples; the model card is not a corpus.
Neither source is random synthetic numeric data.

Under a coordinator grant with an existing environment containing `tokenizers`,
`transformers`, `torch`, `numpy` and `safetensors`, run (paths are supplied by
the operator and are not embedded in the research data):

```sh
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  /path/to/python -B research/gpt2-attention/multi_capture.py \
  --snapshot /path/to/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --tokens512 /path/to/frozen_tokens_512_i32.bin \
  --output-dir /path/to/NEW_TASK_OWNED_OUTPUT_DIR --threads 2
```

The generated sequence must hash to
`c1faf43c893763e30998f5a7a47795c6e19bfc2cd46c7875cd21a0c453b855d9`;
the driver independently checks the model card and tokenizer hashes, and the
existing capture checks model and configuration hashes. The output index pins
scripts, input, token and array hashes, identifies source and token counts, and
records the first 32 coordinates and values outside the *candidate* range
`[-16, 0]`. Complete unmodified captured score and probability tensors are kept
in each case's NPZ, so every candidate outlier can be independently inspected.
Maxima and subtraction in the analysis are post-hoc descriptions of captured
scores, not claims that the native model's Max/Sub operations were captured.
The observed score ranges do not establish a universal model bound or proof.
