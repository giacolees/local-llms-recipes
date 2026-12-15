#!/usr/bin/env bash
# Server job behind the `qwen4` command, run by PBS or by `qwen4 up --here`. Q4_MODE=serve keeps one endpoint up;
# Q4_MODE=bench measures each configuration and exits.
set -uo pipefail
ulimit -Sn "$(ulimit -Hn)"  # the proxy holds two connections per request
: "${Q4_REPO:?}" "${Q4_HOME:?}" "${Q4_GPUS:?}" "${Q4_ID:=${PBS_JOBID:?}}"
HERE="$Q4_REPO/recipes/qwen4-35b-a3b"
# PBS keeps the copy made at submission; run the current one, so fixes reach queued jobs.
[[ -n "${Q4_LIVE:-}" ]] || Q4_LIVE=1 exec "$HERE/job.sh"
RUN="$Q4_HOME/run/$Q4_ID"; mkdir -p "$RUN" "$Q4_HOME/cache"
exec >"$RUN/job.log" 2>&1
fail() { echo "ERROR: $*"; echo "$*" >"$RUN/failed"; exit 1; }

source "$HERE/pick_gpus.sh"
GPU_DEVICES="$(pick_gpus "$Q4_GPUS" "${Q4_MINE:-$Q4_GPUS}" 2>"$RUN/pick")" || {
    advice="Try later, or wait for a node of your own: Q4_PLACE=excl qwen4 up $Q4_VARIANT $Q4_GPUS"
    [[ -z "${Q4_MINE:-}" ]] || advice="Let PBS find a node instead: 'qwen4 up' (or 'qwen4 bench') without --here"
    fail "no safe choice of GPUs on $(hostname -s): $(<"$RUN/pick"). $advice"
}

export GPU_DEVICES LLM_HW_PROFILE=4xa100 LLM_RUNTIME=apptainer
export VLLM_SIF="$Q4_SIF" VLLM_IMAGE="$Q4_IMAGE" HF_HOME="$Q4_HF_HOME"
VLLM_API_KEY="$(<"$Q4_HOME/api_key")"
export APPTAINERENV_VLLM_API_KEY="$VLLM_API_KEY" APPTAINERENV_OPENAI_API_KEY="$VLLM_API_KEY"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_VLLM_CACHE_ROOT=/q4/cache/vllm APPTAINERENV_TRITON_CACHE_DIR=/q4/cache/triton
export APPTAINER_BIND="$Q4_HOME:/q4,$HERE:/recipe:ro"
export no_proxy='*' NO_PROXY='*'

free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1])'; }

pids=()
stop_stack() {
    ((${#pids[@]})) || return 0
    kill -- "${pids[@]/#/-}" 2>/dev/null
    for _ in {1..30}; do kill -0 -- "${pids[@]/#/-}" 2>/dev/null || break; sleep 1; done
    kill -9 -- "${pids[@]/#/-}" 2>/dev/null
    wait "${pids[@]}" 2>/dev/null
    pids=()
}
trap stop_stack EXIT
trap 'exit 143' TERM INT

# start_stack VARIANT MTP_TOKENS LOGDIR: sets PORT_PUBLIC; returns 1 if a copy fails.
start_stack() {
    local variant="$1" mtp="$2" logs="$3" tp=1 i port urls=()
    [[ "$variant" != fp8 ]] || tp=2
    mkdir -p "$logs"
    set -m  # each server gets its own process group, so stop_stack reaches its workers
    for ((i = 0; i < Q4_GPUS / tp; i++)); do
        port="$(free_port)"
        VARIANT="$variant" MTP_TOKENS="$mtp" REPLICA_INDEX="$i" HOST=127.0.0.1 PORT="$port" \
            LOG_DIR="$logs/copy$i" "$HERE/serve.sh" >/dev/null 2>"$logs/copy$i.err" &
        pids+=($!); urls+=("http://127.0.0.1:$port")
    done
    set +m
    for i in "${!urls[@]}"; do
        until curl -fsS -m 5 -o /dev/null "${urls[$i]}/health" 2>/dev/null; do
            kill -0 "${pids[$i]}" 2>/dev/null || { echo "copy $i exited; see $logs/copy$i"; return 1; }
            ((SECONDS < deadline)) || { echo "copy $i not ready in time"; return 1; }
            sleep 3
        done
        echo "$(date +%T) copy $i ready"
    done
    PORT_PUBLIC="$(free_port)"
    set -m
    apptainer exec --cleanenv "$Q4_SIF" python3 /recipe/proxy.py "$PORT_PUBLIC" "${urls[@]}" &
    pids+=($!)
    set +m
    until curl -fsS -m 5 -o /dev/null "http://127.0.0.1:$PORT_PUBLIC/health" 2>/dev/null; do
        kill -0 "${pids[-1]}" 2>/dev/null || { echo 'proxy exited'; return 1; }
        sleep 1
    done
}

echo "$(date) host=$(hostname) gpus=$GPU_DEVICES mode=$Q4_MODE"
if [[ "$Q4_MODE" == serve ]]; then
    deadline=$((SECONDS + 2700))
    start_stack "$Q4_VARIANT" "$Q4_MTP" "$RUN/logs" || fail "the server did not start; logs in $RUN"
    echo "http://$(hostname -s):$PORT_PUBLIC/v1" >"$RUN/endpoint.tmp"
    mv "$RUN/endpoint.tmp" "$RUN/endpoint"
    wait -n "${pids[@]}"
    rm -f "$RUN/endpoint"
    fail "a server process exited; logs in $RUN"
fi

bench() {  # bench NAME CONCURRENCY NUM_PROMPTS DATASET_ARGS...
    local name="$1" conc="$2" num="$3"; shift 3
    apptainer exec --cleanenv --bind "$HF_HOME:/hf" --env HF_HOME=/hf "$Q4_SIF" \
        vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
        --base-url "http://127.0.0.1:$PORT_PUBLIC" --model qwen4-35b-a3b \
        --tokenizer /hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e \
        --trust-remote-code --max-concurrency "$conc" --num-prompts "$num" --seed 42 --temperature 1.0 --top-p 0.95 --top-k 20 \
        --save-result --result-dir "/q4/run/$Q4_ID/results" --result-filename "$name-c$conc.json" "$@" \
        >"$RUN/results/$name-c$conc.log" 2>&1 || echo "bench $name c=$conc FAILED"
}
mkdir -p "$RUN/results"
for config in ${Q4_CONFIGS:-int4:0 int4:2 fp8:0 fp8:2}; do
    IFS=: read -r variant mtp <<<"$config"
    name="$variant-mtp$mtp"; echo "$(date +%T) starting $name"
    deadline=$((SECONDS + 2700))
    if start_stack "$variant" "$mtp" "$RUN/$name"; then
        chat=(--dataset-name sharegpt --dataset-path /q4/bench.json --sharegpt-output-len 512)
        bench "$name-warmup" 64 128 "${chat[@]}"
        for c in 16 128 512 1024; do bench "$name-chat" "$c" "$((c < 128 ? 128 : c * 4))" "${chat[@]}"; done
        bench "$name-long" 128 512 --dataset-name random --random-input-len 8192 --random-output-len 256
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
    fi
    stop_stack; echo "$(date +%T) finished $name"
done
touch "$RUN/done"
