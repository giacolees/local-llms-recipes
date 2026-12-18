#!/usr/bin/env bash
# Server job for NemoChonk Nano GGUF (llama.cpp), run by PBS or by `chonk up --here`.
# One llama-server spreads the GGUF over CHONK_GPUS GPUs with --split-mode layer.
set -uo pipefail
: "${CHONK_REPO:?}" "${CHONK_HOME:?}" "${CHONK_GGUF:?}" "${CHONK_SIF:?}" "${CHONK_GPUS:?}" "${CHONK_ID:=${PBS_JOBID:?}}"
CHONK_VARIANT="${CHONK_VARIANT:-q4_k_m}"
HERE="$CHONK_REPO/recipes/nemo-chonk-nano-95b-a7b-gguf"
# PBS keeps the copy made at submission; run the current one, so fixes reach queued jobs.
[[ -n "${CHONK_LIVE:-}" ]] || CHONK_LIVE=1 exec "$HERE/job.sh"
RUN="$CHONK_HOME/run/$CHONK_ID"; mkdir -p "$RUN"
exec >"$RUN/job.log" 2>&1
fail() { echo "ERROR: $*"; echo "$*" >"$RUN/failed"; exit 1; }
[[ "$CHONK_GPUS" =~ ^[1-9][0-9]*$ ]] || fail "CHONK_GPUS must be a positive integer, got '$CHONK_GPUS'"

source "$CHONK_REPO/recipes/qwen4-35b-a3b/pick_gpus.sh"
GPU_DEVICES="$(pick_gpus "$CHONK_GPUS" "${CHONK_MINE:-$CHONK_GPUS}" 2>"$RUN/pick")" || {
    advice="Try later, or wait for a node of your own: CHONK_PLACE=excl chonk up $CHONK_VARIANT $CHONK_GPUS"
    [[ -z "${CHONK_MINE:-}" ]] || advice="Let PBS find a node instead: 'chonk up' without --here"
    fail "no safe choice of GPUs on $(hostname -s): $(<"$RUN/pick"). $advice"
}

# VARIANT: GGUF subdir (hf download preserves the repo layout), entry shard.
# All shards must sit in the same directory as the entry shard.
case "${CHONK_VARIANT:-q4_k_m}" in
    q4_k_m)    _dir=Q4_K_M/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M;    _file=NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-00001-of-00002.gguf ;;
    iq2_m)     _dir=IQ2_M/NemoChonk-Nano-95B-A7B-Preview-IQ2_M;      _file=NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf ;;
    mxfp4_moe) _dir=MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE; _file=NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf ;;
    *) fail "unknown variant '$CHONK_VARIANT' (q4_k_m, iq2_m, mxfp4_moe)" ;;
esac
MODEL_DIR="$CHONK_GGUF/$_dir"
[[ -r "$MODEL_DIR/$_file" ]] || fail "model file not found: $MODEL_DIR/$_file (download it with 'chonk download $CHONK_VARIANT')"
[[ -r "$CHONK_SIF" ]] || fail "missing container image: $CHONK_SIF (build it with $HERE/build-sif.sh)"

mkdir -p "$CHONK_HOME/cache/llama.cpp"
[[ -s "$CHONK_HOME/api_key" ]] || (umask 077; od -An -N24 -tx1 /dev/urandom | tr -d ' \n' >"$CHONK_HOME/api_key")
PORT="${CHONK_PORT:-8091}"
# AtomicChat tested these builds up to 2048 tokens/sequence, but llama.cpp
# implements the model's DSA sparse attention (indexer tensors are in the GGUF,
# topk 2048), so longer contexts follow the trained pattern; KV is cheap here
# (only the 23 attention layers keep KV, ~23 KB/token). 2048 is too small for
# Pi's system prompt + tools, so default to 256K (~6 GB of KV; the GGUF
# advertises 1M, and 2x40 GB leaves ~20 GB for KV after the 59 GB of weights).
CTX="${CHONK_CTX:-262144}"
[[ "$CTX" =~ ^[1-9][0-9]*$ ]] || fail "CHONK_CTX must be a positive integer, got '$CTX'"
[[ "$PORT" =~ ^[0-9]+$ ]] && ((10#$PORT >= 1 && 10#$PORT <= 65535)) || fail "CHONK_PORT must be between 1 and 65535, got '$PORT'"
printf '%s\n' "$CTX" >"$RUN/context"
TENSOR_SPLIT="$(python3 -c "print(','.join(['1'] * $CHONK_GPUS))")"
# The GGUF embeds a simplified input-only template that ignores tools; use the
# full llama.cpp template (vendored here, same pinned commit) for tool calls
# and [THINK] reasoning extraction. CHONK_TEMPLATE=none skips this override and uses the GGUF's built-in template instead.
TEMPLATE_ARGS=()
if [[ "${CHONK_TEMPLATE:-auto}" != none && -r "$HERE/templates/mistralai-NemoChonk.jinja" ]]; then
    TEMPLATE_ARGS=(--chat-template-file /templates/mistralai-NemoChonk.jinja)
fi

echo "$(date) host=$(hostname -s) gpus=$GPU_DEVICES variant=$CHONK_VARIANT port=$PORT ctx=$CTX"
apptainer exec --cleanenv --nv \
    --bind "$MODEL_DIR:/models:ro" --bind "$CHONK_HOME:/chonk" \
    --bind "$HERE/templates:/templates:ro" \
    --env "CUDA_VISIBLE_DEVICES=$GPU_DEVICES" \
    --env GGML_CUDA_P2P=1 \
    --env HF_HUB_OFFLINE=1 \
    --env LLAMA_CACHE=/chonk/cache/llama.cpp \
    "$CHONK_SIF" /opt/llama.cpp/build/bin/llama-server \
    --model "/models/$_file" \
    --alias nemo-chonk-nano-95b-a7b \
    --host 0.0.0.0 --port "$PORT" \
    --api-key-file /chonk/api_key \
    --jinja "${TEMPLATE_ARGS[@]}" \
    --n-gpu-layers all \
    --split-mode layer --tensor-split "$TENSOR_SPLIT" \
    --ctx-size "$CTX" --parallel 1 \
    --batch-size 2048 --ubatch-size 512 \
    --temp 1.0 --top-p 1.0 --min-p 0.005 \
    --cache-prompt --metrics --slots \
    >"$RUN/server.log" 2>&1 &
server=$!
server_active=1
cleanup() {
    local status=$?
    trap - EXIT
    if ((server_active)); then
        kill "$server" 2>/dev/null
        wait "$server" 2>/dev/null
    fi
    rm -f "$RUN/endpoint"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

deadline=$((SECONDS + 2700))
until curl -fsS -m 5 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; do
    kill -0 "$server" 2>/dev/null || { echo "server exited; see $RUN/server.log"; tail -20 "$RUN/server.log"; fail "the server did not start; logs in $RUN"; }
    ((SECONDS < deadline)) || fail "the server did not become ready in 45 min; logs in $RUN"
    sleep 3
done
echo "$(date +%T) ready"
echo "http://$(hostname -s):$PORT/v1" >"$RUN/endpoint.tmp"
mv "$RUN/endpoint.tmp" "$RUN/endpoint"
wait "$server"
server_active=0
fail "the server exited; logs in $RUN"