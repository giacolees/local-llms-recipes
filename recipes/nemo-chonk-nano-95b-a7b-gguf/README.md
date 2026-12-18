# NemoChonk Nano 95B-A7B GGUF (Mistral 5 Nano) — llama.cpp recipe

Serves `mistralai/NemoChonk-Nano-95B-A7B-Preview` via the GGUF quantisations
published by **AtomicChat** (`AtomicChat/NemoChonk-Nano-95B-A7B-GGUF`) with a
pinned llama.cpp build, in the same shape as the qwen4 recipe: one wrapper
command, PBS job or `--here` on the current node, Apptainer SIF, Pi integration.

## Requirements

- llama.cpp **>= 80ca635e** (PR #35028 "add Mistral NemoChonk Nano and Flash
  support", merged 2026-12-18). `build-sif.sh` pins exactly that merge commit.
- Ampere/Ada GPUs are fine (CUDA arch 80/86) — unlike the vLLM route, which
  needs Hopper/Blackwell. This is the path that works on the A100-40GB nodes.
- ~59 GB of weights for the default Q4_K_M variant, 2+ free GPUs (2×40 GB is
  the comfortable target: ~29.5 GB weights + buffers per GPU).

## Variants

| variant     | size     | GPUs | notes |
|-------------|----------|------|-------|
| `q4_k_m`    | 59.1 GB  | 2–4  | default; best quality per byte of the usable quants |
| `iq2_m`     | 34.7 GB  | 1    | fits a single 40 GB card |
| `mxfp4_moe` | 53.4 GB  | 2–4  | original Mistral expert packing (not downloaded by default) |

## Known limits of these GGUF builds (from the upstream README)

- **Text only** — no vision tower in these conversions.
- **Context**: upstream tested these builds up to 2048 tokens/sequence and the
  GGUF metadata advertises 1M. This recipe runs `--ctx-size 262144`
  (`CHONK_CTX` to change): llama.cpp implements the model's DSA sparse attention
  (indexer tensors are present in the GGUF, topk 2048) and only the 23 attention
  layers keep KV cache (~23 KB/token), so 256K costs ~6 GB and follows the
  trained pattern. 2048 is too small for Pi's system prompt + tools.
- **No MTP speculative decoding, no long-context sparse attention** in these
  builds; the reasoning template defaults to low effort.

## Usage

```bash
# one-time: build the container image (~10 min, needs proxy for apt/git)
recipes/nemo-chonk-nano-95b-a7b-gguf/build-sif.sh

# one-time: fetch weights (~16 min at cluster proxy speed)
chonk download q4_k_m

# start (PBS job on 2 GPUs), prints the URL when the server is up
chonk up                    # == chonk up q4_k_m 2
chonk up iq2_m 1            # single-GPU variant
chonk up --here q4_k_m 2    # on this node instead of PBS

chonk status                # job state + URL
chonk env                   # eval "$(chonk env)" for curl/scripts
chonk logs                  # follow job + server logs
chonk pi                    # Pi coding agent against the running server
chonk stop                  # qdel / kill the --here server
```

`CHONK_QUEUE` (default `gpu`), `CHONK_WALLTIME` (default `24:00:00`),
`CHONK_CTX` (default `262144`), `CHONK_PORT` (default `8091`),
`CHONK_TEMPLATE=none` (skip the vendored template and use the GGUF's built-in
one), and `CHONK_PLACE=excl` (wait for a node with no other jobs) can override
defaults. The selected context is recorded with the job and used by `chonk pi`.

GPU selection reuses `recipes/qwen4-35b-a3b/pick_gpus.sh` (PBS does not report
per-job GPU assignments, so that heuristic is shared).

## Pi integration

`chonk pi` registers a `nemo-chonk` provider in `~/.pi/agent/models.json`
(`pi_config.py`), using the running job's context size, and execs
`pi --model nemo-chonk/nemo-chonk-nano-95b-a7b`.

Reasoning levels: the chat template renders **low / high / max** distinctly and
rejects other `reasoning_effort` values with a 400, so Pi's off/minimal/medium
levels are hidden in the thinking-level map and xhigh maps to `max`. llama-server's
differential autoparser derives the `[THINK]...[/THINK]` reasoning tags from the
template itself (verified in common/chat.cpp at the pinned commit), so with
`--jinja` and default `--reasoning auto` the trace lands in `reasoning_content`
for clients that show it.

## Files

- `nemo-chonk.def` / `build-sif.sh` — llama.cpp pinned to
  `80ca635e13fe0baadbb82861e5937b0400ce7ba2`, CUDA 12.8.1 base, SM80+86.
- `job.sh` — PBS/here entry: picks GPUs, starts `llama-server` in the SIF with
  `--split-mode layer --tensor-split 1,1,...`, writes `run/<job>/endpoint`.
- `chonk.sh` — the wrapper (source it from `~/.bashrc`).
- `pi_config.py` — Pi provider registration.

Weights land in `~/models/gguf/NemoChonk-Nano-95B-A7B-GGUF/<variant>/`;
runtime state in `/davinci-1/work/$USER/nemo-chonk/` (same conventions as
qwen4: `api_key`, `run/`, `cache/`).