# Qwen4-35B-A3B on A100 (design and plan)

**Goal:** serve Qwen4-35B-A3B at the highest measured throughput on A100-SXM4-40GB,
started with one shell command, on 1-4 GPUs.

**Decisions**
- PBS job, never a direct launch: visible GPUs may be allocated to someone else.
- `int4` (community W4A16): one copy per GPU, 1-4 GPUs. `fp8` (official): one copy
  per two GPUs, 2 or 4 GPUs. One TP=4 copy rejected (most cross-GPU traffic, vLLM #72714).
- Independent vLLM servers behind a least-loaded proxy. vLLM's own
  `--data-parallel-size` was rejected: MoE ranks step in lockstep with dummy batches.
- NVFP4 KV cache on A100 needs vLLM #73459, newer than v0.35.0: pinned nightly 5443de9e.
- The endpoint listens on the cluster network, so it requires a per-user API key.
- PBS here counts GPUs but does not say which are ours or hide the others. The job
  takes idle GPUs only when PBS's counts make the choice unambiguous, else it stops.

**Steps**
1. `scripts/vllm-docker/lib.sh`: `GPU_DEVICES` override; disjoint GPU slices for TP>1. Tests.
2. Recipe, PBS job, proxy, `qwen4` shell command. Tests with a stubbed `qsub`.
3. Benchmark int4/fp8 with MTP off/on; make the fastest the default; record results.
