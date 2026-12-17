# qwen4-35b-a3b

Qwen4-35B-A3B on A100-SXM4-40GB through PBS, behind one OpenAI-compatible URL.

```bash
source recipes/qwen4-35b-a3b/qwen4.sh   # once, from ~/.bashrc
qwen4 up              # int4 on 4 GPUs
qwen4 up 2            # int4 on 2 GPUs
qwen4 up fp8 2        # official FP8 weights on 2 GPUs
qwen4 up --here 2     # on this node instead of a PBS-chosen one
qwen4 status
eval "$(qwen4 env)"   # OPENAI_BASE_URL and OPENAI_API_KEY for clients
qwen4 pi              # the Pi coding agent on the running server
qwen4 pi --here 2     # same, first starting a server on this node if none is running
qwen4 stop
```

`qwen4 pi` writes a `qwen4` provider to `~/.pi/agent/models.json` with the current
job's URL and passes other options to `pi`, e.g. `qwen4 pi --thinking low`. Thinking
levels are off, low, high and xhigh. Run it again after a new `qwen4 up`, because the
URL changes; it also keeps the node out of the HTTP proxy, which plain `pi` may not.
The server keeps running after Pi exits; `qwen4 stop` stops it.

| Variant | Weights | GPUs | Layout |
| --- | --- | --- | --- |
| `int4` | `Avesed/Qwen4-35B-A3B-INT4-W4A16` (community) | 1, 2, 3, 4 | one copy per GPU |
| `fp8` | `Qwen/Qwen4-35B-A3B-FP8` (official) | 2, 4 | one copy per two GPUs |

Each copy is an independent vLLM server; `proxy.py` sends each request to the least
busy one. The URL is reachable from the cluster network and needs the key in
`$Q4_HOME/api_key` (default `/davinci-1/work/$USER/qwen4`), created on first use.
Logs are in `$Q4_HOME/run/<job>/`. The model thinks by default; send
`"chat_template_kwargs": {"enable_thinking": false}` to turn that off.

PBS here does not say which GPUs of a shared node belong to a job. With 1-3 GPUs the
job therefore stops if it cannot tell them from another job's idle ones;
`Q4_PLACE=excl qwen4 up 2` waits for a node with no other jobs instead.

`--here` works with every command and means the server on the current node, which can run
next to a PBS one. Without it, commands refer to the latest server still in use.
`qwen4 up --here` starts the server on the current node. In an interactive PBS session (`submit`)
it uses that session's GPUs and ends with it. Outside PBS it takes any idle GPUs, even ones PBS has
assigned to a job, has no time limit, and PBS does not know about it, so prefer a session.
Stop it from the same node.

`Q4_QUEUE`, `Q4_WALLTIME` and `MTP_TOKENS` (speculative tokens per step) can be set in
the environment. `qwen4 bench` submits the 4-GPU comparison of both variants with
speculative decoding off and on; it needs prompts in
ShareGPT format at `$Q4_HOME/bench.json`.

A100 needs vLLM PR #73459 for the NVFP4 KV cache, which v0.35.0 lacks. `qwen4.sh` pins
the nightly image; build it once with:

```bash
apptainer pull /davinci-1/work/$USER/vllm-images/vllm-nightly-5443de9e.sif \
  docker://vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2
```

`serve.sh`, `run.sh`, `status.sh` and `stop.sh` work as in the other recipes, with
`VARIANT=int4|fp8` and, for part of a node, `GPU_DEVICES=0,1`.
