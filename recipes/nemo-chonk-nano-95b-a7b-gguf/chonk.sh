# Source from ~/.bashrc. Provides: chonk up|download|status|stop|logs|env|pi
# NemoChonk Nano 95B-A7B (Mistral 5 Nano Preview) GGUF via llama.cpp,
# in the same shape as the qwen4 command: PBS job or --here on this node.
_CHONK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

chonk() (
    home="${CHONK_HOME:-/davinci-1/work/$USER/nemo-chonk}"
    sif="${CHONK_SIF:-/davinci-1/work/$USER/llama-images/nemo-chonk-llamacpp.sif}"
    gguf="${CHONK_GGUF:-$HOME/models/gguf/NemoChonk-Nano-95B-A7B-GGUF}"
    hf="${HF:-/davinci-1/work/$USER/huggingface_cache/cli/venv/bin/hf}"
    repo=AtomicChat/NemoChonk-Nano-95B-A7B-GGUF
    usage() {
        cat <<'U'
Usage:
  chonk up [q4_k_m|iq2_m|mxfp4_moe] [gpus]   start the server and print its URL
                                 q4_k_m:  59.1 GB, 2-4 GPUs (default, best quality)
                                 iq2_m:   34.7 GB, 1 GPU
                                 mxfp4_moe: 53.4 GB, 2-4 GPUs (original packed experts)
                                 default: q4_k_m on 2 GPUs
  chonk download [q4_k_m|iq2_m|mxfp4_moe|all]  fetch GGUF weights (default: q4_k_m)
  chonk status                 job state and URL
  chonk env                    print exports for OpenAI clients: eval "$(chonk env)"
  chonk pi [pi options]        the Pi coding agent on the running server
  chonk logs                   follow the job log
  chonk stop                   stop the server, or cancel it while queued
Add --here to any command to mean this node instead of a PBS job:
  chonk up --here [variant] [gpus]   uses your PBS session's GPUs if you are in one,
                                     else any idle GPUs (ignores PBS assignments)
  chonk status|env|logs|stop --here
Settings: CHONK_QUEUE (gpu), CHONK_WALLTIME (24:00:00), CHONK_CTX (262144),
          CHONK_PORT (8091), CHONK_TEMPLATE=auto (none skips the vendored template),
          CHONK_PLACE=excl (wait for a node with no other jobs; use if GPUs are refused)
Limits: text-only GGUF builds; 256K context here (upstream tested 2048); no vision, no MTP.
U
    }
    die() { echo "chonk: $*" >&2; exit 1; }
    variant_dir() {
        case "$1" in
            q4_k_m) echo "NemoChonk-Nano-95B-A7B-Preview-Q4_K_M" ;;
            iq2_m) echo "NemoChonk-Nano-95B-A7B-Preview-IQ2_M" ;;
            mxfp4_moe) echo "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE" ;;
            *) return 1 ;;
        esac
    }
    variant_gpus() { case "$1" in iq2_m) echo 1 ;; *) echo 2 ;; esac; }
    # "current" is the latest server; each node also records the one started on it.
    here=0 args=() local_file="$home/current-$(hostname -s)"
    for arg in "$@"; do
        if [[ "$arg" == --here ]]; then here=1; else args+=("$arg"); fi
    done
    set -- "${args[@]}"
    current="$home/current"; ((!here)) || current="$local_file"
    job="$(cat "$current" 2>/dev/null)"
    state() {
        case "$job" in
            here-*) here_alive && echo R; return ;;
        esac
        [[ -n "$job" ]] && qstat -f "$job" 2>/dev/null | awk '$1=="job_state"{print $3}'
    }
    here_host() { local h="${job#here-}"; echo "${h%-*}"; }
    here_alive() {  # exact on the server's own node; elsewhere, ask the endpoint
        local pid url
        if [[ "$(here_host)" == "$(hostname -s)" ]]; then
            pid="$(cat "$home/run/$job/pid" 2>/dev/null)" &&
                { tr '\0' '\n' <"/proc/$pid/environ"; } 2>/dev/null | grep -qx "CHONK_ID=$job"
        else
            url="$(cat "$home/run/$job/endpoint" 2>/dev/null)" &&
                curl -fsS --noproxy '*' -m 5 -o /dev/null "${url%/v1}/health" 2>/dev/null
        fi
    }
    prepare() {
        [[ -r "$sif" ]] || die "missing container image: $sif (build it with $_CHONK_REPO/recipes/nemo-chonk-nano-95b-a7b-gguf/build-sif.sh)"
        mkdir -p "$home/run"
        [[ -s "$home/api_key" ]] || (umask 077; od -An -N24 -tx1 /dev/urandom | tr -d ' \n' >"$home/api_key")
    }
    start_here() {  # start_here VARIANT GPUS: sets job
        local mine=0 latest pid
        if [[ -n "${PBS_JOBID:-}" ]]; then
            mine="$(qstat -f "$PBS_JOBID" 2>/dev/null | awk '$1=="Resource_List.ngpus"{print $3}')"
            mine="${mine:-0}"
            ((mine > 0)) || die "your PBS session $PBS_JOBID has no GPUs; use 'chonk up' without --here"
        fi
        prepare
        job="here-$(hostname -s)-$(date +%s)"
        mkdir -p "$home/run/$job"
        # Not detached with setsid: inside a PBS session, PBS must be able to clean it up.
        # Its own process group (set -m) keeps the terminal's Ctrl-C away from the server.
        set -m
        CHONK_ID="$job" CHONK_MINE="$mine" CHONK_VARIANT="$1" CHONK_GPUS="$2" \
            CHONK_REPO="$_CHONK_REPO" CHONK_HOME="$home" CHONK_SIF="$sif" CHONK_GGUF="$gguf" \
            CHONK_CTX="${CHONK_CTX:-262144}" CHONK_PORT="${CHONK_PORT:-8091}" \
            CHONK_TEMPLATE="${CHONK_TEMPLATE:-auto}" \
            nohup "$_CHONK_REPO/recipes/nemo-chonk-nano-95b-a7b-gguf/job.sh" </dev/null >/dev/null 2>&1 &
        pid=$!
        echo "$pid" >"$home/run/$job/pid"
        set +m
        # Wait for job.sh to open its log (or exit). During the nohup/exec
        # window /proc/<pid>/environ can be empty, so here_alive alone is not
        # a reliable startup handshake.
        for _ in {1..50}; do
            [[ -e "$home/run/$job/job.log" || -e "$home/run/$job/failed" ]] && break
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.1
        done
        echo "$job" >"$local_file"
        # Plain commands follow this server too, unless a PBS one is still in use.
        latest="$(job="$(cat "$home/current" 2>/dev/null)"; state)"
        case "$latest" in ''|F) echo "$job" >"$home/current" ;; esac
        if ((mine)); then echo "It stops when your PBS session $PBS_JOBID ends."
        else echo "Note: this runs outside PBS, so PBS may later give the same GPUs to someone else."; fi
    }
    submit() {  # submit VARIANT GPUS WALLTIME
        prepare
        qsub -N "chonk-$1" -q "${CHONK_QUEUE:-gpu}" -j oe -o "$home/run/" \
            -l "select=1:ncpus=$((48 * $2)):ngpus=$2,walltime=$3" -l "place=${CHONK_PLACE:-free}" \
            -v "CHONK_VARIANT=$1,CHONK_GPUS=$2,CHONK_REPO=$_CHONK_REPO,CHONK_HOME=$home,CHONK_SIF=$sif,CHONK_GGUF=$gguf,CHONK_CTX=${CHONK_CTX:-262144},CHONK_PORT=${CHONK_PORT:-8091},CHONK_TEMPLATE=${CHONK_TEMPLATE:-auto}" \
            "$_CHONK_REPO/recipes/nemo-chonk-nano-95b-a7b-gguf/job.sh"
    }
    ready() {
        echo "Ready:  $(cat "$home/run/$job/endpoint")   model: nemo-chonk-nano-95b-a7b"
        echo "Key:    $home/api_key   (or: eval \"\$(chonk env)\")"
    }
    busy() {  # refuse to start a second server in the same place
        local flag=; ((!here)) || flag=' --here'
        case "$(state)" in ''|F) ;; *) die "already submitted as $job; see 'chonk status$flag' or 'chonk stop$flag'" ;; esac
    }
    running() {  # sets url and host, or exits
        [[ -s "$home/run/$job/endpoint" && "$(state)" == R ]] || die "not running; start it with 'chonk up'"
        url="$(cat "$home/run/$job/endpoint")"; host="${url#http://}"; host="${host%%:*}"
    }
    command="${1:-}"; [[ $# -eq 0 ]] || shift
    case "$command" in
    -h|--help|help) usage; exit 0 ;;
    download)
        [[ -x "$hf" ]] || die "hf CLI not found: $hf"
        local variants=("$@")
        ((${#variants[@]})) || variants=(q4_k_m)
        for v in "${variants[@]}"; do
            if [[ "$v" == all ]]; then
                "$hf" download "$repo" --include "*Q4_K_M*" --local-dir "$gguf/Q4_K_M" || die "download failed for Q4_K_M"
                "$hf" download "$repo" --include "*IQ2_M*" --local-dir "$gguf/IQ2_M" || die "download failed for IQ2_M"
                "$hf" download "$repo" --include "*MXFP4_MOE*" --local-dir "$gguf/MXFP4_MOE" || die "download failed for MXFP4_MOE"
            else
                variant_dir "$v" >/dev/null || die "unknown variant '$v'"
                "$hf" download "$repo" --include "*$(variant_dir "$v")*" --local-dir "$gguf/$(variant_dir "$v")" || die "download failed for $v"
            fi
        done
        echo "Downloaded to $gguf" ;;
    up)
        variant= gpus=
        for arg in "$@"; do
            case "$arg" in
                q4_k_m|iq2_m|mxfp4_moe) variant="$arg" ;;
                [1-4]) gpus="$arg" ;;
                *) usage >&2; die "unknown option '$arg' (a node has 4 GPUs)" ;;
            esac
        done
        [[ -n "$variant" ]] || variant=q4_k_m
        [[ -n "$gpus" ]] || gpus="$(variant_gpus "$variant")"
        if [[ "$variant" == iq2_m ]]; then
            ((gpus == 1)) || die "iq2_m fits one GPU: use 'chonk up iq2_m 1', or run q4_k_m on $gpus"
        else
            ((gpus >= 2)) || die "$variant needs two or more GPUs (59/53 GB of weights)"
        fi
        variant_dir "$variant" >/dev/null || die "unknown variant"
        busy
        if ((here)); then start_here "$variant" "$gpus"
        else
            job="$(submit "$variant" "$gpus" "${CHONK_WALLTIME:-24:00:00}")" || die "qsub failed"
            echo "$job" >"$current"
        fi
        echo "Started $job: $variant on $gpus GPU(s). Ctrl-C stops waiting, not the server."
        [[ "${CHONK_NO_WAIT:-0}" != 1 ]] || exit 0
        last= missing=0
        while [[ ! -s "$home/run/$job/endpoint" ]]; do
            [[ ! -s "$home/run/$job/failed" ]] || die "$(cat "$home/run/$job/failed")"
            now="$(state)"
            [[ -z "$now" || "$now" == F ]] || missing=0
            case "$now" in
                ''|F)
                    # qstat and /proc can briefly be unavailable during exec.
                    # Give those reads a few retries before declaring failure.
                    if ((missing < 5)); then
                        ((missing += 1))
                        sleep 1
                        continue
                    fi
                    [[ ! -s "$home/run/$job/failed" ]] || continue  # it failed just now; report why
                    die "the job ended before it was ready; see $home/run/$job" ;;
                "$last") ;;
                Q) echo "Waiting in the queue..." ;;
                R) echo "Running; loading the model..." ;;
            esac
            last="$now"; sleep 5
        done
        ready ;;
    status)
        now="$(state)"
        case "$now" in
            ''|F) echo "Not running."; exit 1 ;;
            R) if [[ -s "$home/run/$job/endpoint" ]]; then ready; else echo "$job is loading the model."; fi ;;
            *) echo "$job is waiting (state $now)."; qstat -f "$job" | sed -n 's/^ *comment = //p' ;;
        esac ;;
    env)
        running
        echo "export OPENAI_BASE_URL=$url OPENAI_API_KEY=$(cat "$home/api_key")"
        echo "export no_proxy=\"\${no_proxy:+\$no_proxy,}$host\"" ;;
    pi)
        command -v pi >/dev/null || die "pi is not installed"
        if ((here)); then
            # These are chonk options, not Pi options, even when a server is
            # already running. Strip them before deciding whether to start one.
            options=()
            while [[ "${1:-}" =~ ^(q4_k_m|iq2_m|mxfp4_moe|[1-4])$ ]]; do options+=("$1"); shift; done
            if [[ -s "$home/run/$job/endpoint" && "$(state)" == R ]]; then
                echo "Using the server that is already running: $(cat "$home/run/$job/endpoint")"
            else
                CHONK_NO_WAIT=0 chonk up --here "${options[@]}" || exit 1
                job="$(cat "$current")"
            fi
        fi
        running
        context="${CHONK_CTX:-262144}"
        [[ ! -r "$home/run/$job/context" ]] || context="$(cat "$home/run/$job/context")"
        python3 "$_CHONK_REPO/recipes/nemo-chonk-nano-95b-a7b-gguf/pi_config.py" "$url" "$home/api_key" "$context" || die "could not configure pi"
        export no_proxy="${no_proxy:+$no_proxy,}$host"
        export NO_PROXY="$no_proxy"
        exec pi --model nemo-chonk/nemo-chonk-nano-95b-a7b "$@" ;;
    logs) exec tail -F "$home/run/$job/job.log" "$home/run/$job/server.log" 2>/dev/null ;;
    stop)
        case "$(state):$job" in
            :*|F:*) echo "Not running." ;;
            *:here-*)
                [[ "$(here_host)" == "$(hostname -s)" ]] || die "it runs on $(here_host); run 'chonk stop' there"
                kill "$(cat "$home/run/$job/pid")" && echo "Stopping $job." ;;
            *) qdel "$job" && echo "Stopped $job." ;;
        esac ;;
    '')
        usage
        ;;
    *)
        usage >&2
        die "unknown command '$command'"
        ;;
    esac
)
