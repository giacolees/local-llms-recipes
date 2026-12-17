# pick_gpus WANTED [MINE]: print a comma-separated list of GPU indices we may use.
# MINE is how many GPUs PBS assigned to the job we are in (default WANTED; 0 outside PBS).
#
# PBS here neither sets CUDA_VISIBLE_DEVICES nor hides other jobs' GPUs; it only
# counts them. So: total - (assigned to others) GPUs are ours or free, and they can be
# told apart only if exactly that many are idle. More idle ones means another job has
# not started using its GPUs yet, and taking one could collide with it.
pick_gpus() {
    local wanted="$1" mine="${2:-$1}" node total assigned idle count available
    if ((mine > 0)) && [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        count="$(tr ',' '\n' <<<"$CUDA_VISIBLE_DEVICES" | grep -c .)"
        ((count == wanted)) || { echo "CUDA_VISIBLE_DEVICES lists $count GPU(s), not $wanted" >&2; return 1; }
        echo "$CUDA_VISIBLE_DEVICES"
        return
    fi
    ((mine == 0 || wanted <= mine)) || { echo "this PBS job has $mine GPU(s), not $wanted" >&2; return 1; }
    if ((mine == 0)); then
        # Outside PBS (qwen4 up --here): ignore what PBS has assigned; take GPUs nothing is using.
        idle="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 100 {print $1}')"
        count="$(grep -c . <<<"$idle")"
        ((count >= wanted)) || { echo "only $count idle GPU(s) here: something is already using the others" >&2; return 1; }
        head -n "$wanted" <<<"$idle" | paste -sd,
        return
    fi
    node="$(pbsnodes "$(hostname -s)")" || { echo "cannot query PBS for this node" >&2; return 1; }
    total="$(awk '$1=="resources_available.ngpus"{print $3}' <<<"$node")"
    assigned="$(awk '$1=="resources_assigned.ngpus"{print $3}' <<<"$node")"
    [[ "$total" =~ ^[0-9]+$ && "$assigned" =~ ^[0-9]+$ ]] || { echo "PBS reports no GPU counts" >&2; return 1; }
    ((assigned >= mine)) || { echo "PBS has not assigned $mine GPU(s) on this node" >&2; return 1; }
    available=$((total - assigned + mine))
    ((available >= wanted)) ||
        { echo "PBS has assigned $((assigned - mine)) of the $total GPUs to other jobs, even if they look idle" >&2; return 1; }
    idle="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 100 {print $1}')"
    count="$(grep -c . <<<"$idle")"
    if ((count < wanted)); then
        echo "only $count idle GPU(s) here: something is already using the others" >&2; return 1
    elif ((count > available)); then
        echo "$count GPUs look idle but only $available are ours or free: another job holds some it is not using yet" >&2; return 1
    fi
    head -n "$wanted" <<<"$idle" | paste -sd,
}
