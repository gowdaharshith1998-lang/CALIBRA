# Real Confidence Signal — Investigation (v0.3.0 Phase 4)

**Status: BLOCKED at runtime backend layer.** The v0.2.0 proxy
(f1/contains/length-based confidence in `brain/core/calibration.py`) remains in
place. Deferred to v0.3.1.

## Goal

Replace the v0.2.0 confidence proxy with a per-token model confidence
derived from response logprobs, computed as

```
confidence = mean(exp(logprob_i)) for i over response tokens
```

This is the geometric mean of per-token probabilities — a Bayesian-grounded
confidence signal that the conformal calibration on top can convert into a
calibrated decision threshold.

## What was probed

Ollama daemon version `0.20.7`, model `smollm2:360m`.

### `POST /api/generate` with logprobs option

```bash
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "smollm2:360m",
  "prompt": "What is 2+2?",
  "stream": false,
  "options": {
    "num_predict": 10,
    "logprobs": true,
    "top_logprobs": 3
  }
}'
```

Response keys: `model`, `created_at`, `response`, `done`, `done_reason`,
`context`, `total_duration`, `load_duration`, `prompt_eval_count`,
`prompt_eval_duration`, `eval_count`, `eval_duration`.

Explicitly absent: `logprobs`, `top_logprobs`, `token_logprobs`,
`eval_metadata`, `tokens`, `logit_bias`. The `logprobs` option in the request
is silently ignored.

### `POST /api/chat` with logprobs option

Response shape: same metadata fields. `message.content` is the plain string;
the `message` object has only `role` and `content` keys.

Conclusion: as of Ollama `0.20.7` (released within the v0.3.0 window) the
HTTP API does not surface per-token log probabilities.

## What would be needed

Three viable paths for v0.3.1:

1. **Switch to llama.cpp directly.** llama.cpp's server (`./server -m
   model.gguf --logits-all`) exposes `logprobs` in its `/completion`
   response. Replacing the Ollama provider with a direct `llama.cpp` server
   for `confidence`-requiring callers would unblock this. Cost: another
   backend to ship and ops.

2. **Embedded `llama-cpp-python` inference.** The Python bindings to
   llama.cpp expose `Llama.create_completion(..., logprobs=N)`. We could call
   it directly from the runtime for the calibration path while keeping
   Ollama for normal chat. Cost: ship a second weights loader. Memory
   doubles when both providers load the same model.

3. **Wait for Ollama support.** Ollama maintains an open issue
   (ollama/ollama#2415) requesting logprobs. If shipped, the existing
   provider works as-is. Cost: external timeline.

Recommended for v0.3.1: option 2. It keeps Ollama as the chat-path default,
adds llama-cpp-python as a calibration-only loader, and falls back gracefully
to the v0.2.0 proxy when the calibration model isn't loaded.

## v0.2.0 proxy that remains in place

`brain/core/calibration.py` ships a holdout-calibrated conformal threshold
(`brain/data/calibration_holdout_v1.jsonl`, N=20 examples) computed from a
combined signal of F1, response/answer textual overlap, and length. The
conformal layer (`brain/core/conformal.py`) provides empirical coverage
guarantees regardless of the underlying signal quality — the math holds, but
the signal is weaker than per-token logprobs would be.

No changes to that pipeline in v0.3.0.

## v0.2.0 backend math protected

The brief explicitly forbids touching `brain/quantum_memory/`,
`brain/core/conformal.py`, `brain/core/calibration.py`, `brain/eval_gate/`,
`brain/curiosity/` outside Phase 4. With Phase 4 blocked, none of these were
modified in v0.3.0.
