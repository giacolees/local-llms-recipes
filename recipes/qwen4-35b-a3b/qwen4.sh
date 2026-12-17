# Source from ~/.bashrc. Provides: qwen4 up|status|stop|logs|env|pi|bench
_Q4_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

qwen4() (
    home="${Q4_HOME:-/davinci-1/work/$USER/qwen4}"
    sif="${Q4_SIF:-/davinci-1/work/$USER/vllm-images/vllm-nightly-5443de9e.sif}"
    image=vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2
    hf="${HF_HOME:-/davinci-1/work/$USER/huggingface_cache}"
    usage() {
        cat <<'U'
Usage:
  qwen4 up [int4|fp8] [gpus]   start the server (default: int4 on 4 GPUs) and print its URL
                                 int4: 1-4 GPUs, one copy per GPU
                                 fp8:  2 or 4 GPUs, one copy per two GPUs
  qwen4 status                 job state and URL
  qwen4 env                    print exports for OpenAI clients: eval "$(qwen4 env)"
  qwen4 pi [pi options]        start the Pi coding agent on the running server
  qwen4 logs                   follow the job log
  qwen4 stop                   stop the server, or cancel it while queued
  qwen4 bench                  submit the 4-GPU benchmark job
Add --here to any command to mean this node instead of a PBS job:
  qwen4 up --here [int4|fp8] [gpus]     uses your PBS session's GPUs if you are in one,
                                          else any idle GPUs (ignores PBS assignments)
  qwen4 pi --here [int4|fp8] [gpus] [pi options]   starts the server first if needed
  qwen4 status|env|logs|stop|bench --here
Settings: Q4_QUEUE (gpu), Q4_WALLTIME (24:00:00), MTP_TOKENS (speculative tokens),
          Q4_PLACE=excl (wait for a node with no other jobs; use if 1-3 GPUs are refused)
U
    }
    die() { echo "qwen4: $*" >&2; exit 1; }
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
        if [[ "$(here_host)" == "$(hostname -s)" ]]; then
            pid="$(cat "$home/run/$job/pid" 2>/dev/null)" &&
                { tr '\0' '\n' <"/proc/$pid/environ"; } 2>/dev/null | grep -qx "Q4_ID=$job"
        else
            url="$(cat "$home/run/$job/endpoint" 2>/dev/null)" &&
                curl -fsS --noproxy '*' -m 5 -o /dev/null "${url%/v1}/health" 2>/dev/null
        fi
    }
    prepare() {
        [[ -r "$sif" ]] || die "missing container image: $sif"
        mkdir -p "$home/run"
        [[ -s "$home/api_key" ]] || (umask 077; od -An -N24 -tx1 /dev/urandom | tr -d ' \n' >"$home/api_key")
    }
    start_here() {  # start_here MODE VARIANT GPUS: sets job
        local mine=0 latest
        if [[ -n "${PBS_JOBID:-}" ]]; then
            mine="$(qstat -f "$PBS_JOBID" 2>/dev/null | awk '$1=="Resource_List.ngpus"{print $3}')"
            mine="${mine:-0}"
            ((mine > 0)) || die "your PBS session $PBS_JOBID has no GPUs; use 'qwen4 up' without --here"
        fi
        prepare
        job="here-$(hostname -s)-$(date +%s)"
        mkdir -p "$home/run/$job"
        # Not detached with setsid: inside a PBS session, PBS must be able to clean it up.
        # Its own process group (set -m) keeps the terminal's Ctrl-C away from the server.
        set -m
        Q4_ID="$job" Q4_MINE="$mine" Q4_MODE="$1" Q4_VARIANT="$2" Q4_GPUS="$3" Q4_MTP="${MTP_TOKENS:-0}" \
            Q4_REPO="$_Q4_REPO" Q4_HOME="$home" Q4_SIF="$sif" Q4_IMAGE="$image" Q4_HF_HOME="$hf" \
            nohup "$_Q4_REPO/recipes/qwen4-35b-a3b/job.sh" </dev/null >/dev/null 2>&1 &
        echo $! >"$home/run/$job/pid"
        set +m
        # Until nohup has replaced the forked shell, here_alive cannot recognize it.
        for _ in {1..50}; do
            here_alive || ! kill -0 "$!" 2>/dev/null && break
            sleep 0.1
        done
        echo "$job" >"$local_file"
        # Plain commands follow this server too, unless a PBS one is still in use.
        latest="$(job="$(cat "$home/current" 2>/dev/null)"; state)"
        case "$latest" in ''|F) echo "$job" >"$home/current" ;; esac
        if ((mine)); then echo "It stops when your PBS session $PBS_JOBID ends."
        else echo "Note: this runs outside PBS, so PBS may later give the same GPUs to someone else."; fi
    }
    submit() {  # submit MODE VARIANT GPUS WALLTIME
        prepare
        qsub -N "qwen4-$1" -q "${Q4_QUEUE:-gpu}" -j oe -o "$home/run/" \
            -l "select=1:ncpus=$((8 * $3)):ngpus=$3,walltime=$4" -l "place=${Q4_PLACE:-free}" \
            -v "Q4_MODE=$1,Q4_VARIANT=$2,Q4_GPUS=$3,Q4_MTP=${MTP_TOKENS:-0},Q4_REPO=$_Q4_REPO,Q4_HOME=$home,Q4_SIF=$sif,Q4_IMAGE=$image,Q4_HF_HOME=$hf" \
            "$_Q4_REPO/recipes/qwen4-35b-a3b/job.sh"
    }
    ready() {
        echo "Ready:  $(cat "$home/run/$job/endpoint")   model: qwen4-35b-a3b"
        echo "Key:    $home/api_key   (or: eval \"\$(qwen4 env)\")"
    }
    busy() {  # refuse to start a second server in the same place
        local flag=; ((!here)) || flag=' --here'
        case "$(state)" in ''|F) ;; *) die "already submitted as $job; see 'qwen4 status$flag' or 'qwen4 stop$flag'" ;; esac
    }
    running() {  # sets url and host, or exits
        [[ -s "$home/run/$job/endpoint" && "$(state)" == R ]] || die "not running; start it with 'qwen4 up'"
        url="$(cat "$home/run/$job/endpoint")"; host="${url#http://}"; host="${host%%:*}"
    }
    command="${1:-}"; [[ $# -eq 0 ]] || shift
    case "$command" in
    -h|--help|help) usage; exit 0 ;;
    up)
        variant=int4 gpus=4
        for arg in "$@"; do
            case "$arg" in
                int4|fp8) variant="$arg" ;;
                [1-4]) gpus="$arg" ;;
                *) usage >&2; die "unknown option '$arg' (a node has 4 GPUs)" ;;
            esac
        done
        [[ "$variant" != fp8 ]] || ((gpus % 2 == 0)) ||
            die "fp8 needs two GPUs per copy: use 2 or 4, or run int4 on $gpus"
        busy
        if ((here)); then start_here serve "$variant" "$gpus"
        else
            job="$(submit serve "$variant" "$gpus" "${Q4_WALLTIME:-24:00:00}")" || die "qsub failed"
            echo "$job" >"$current"
        fi
        echo "Started $job: $variant on $gpus GPU(s). Ctrl-C stops waiting, not the server."
        [[ "${Q4_NO_WAIT:-0}" != 1 ]] || exit 0
        last=
        while [[ ! -s "$home/run/$job/endpoint" ]]; do
            [[ ! -s "$home/run/$job/failed" ]] || die "$(cat "$home/run/$job/failed")"
            now="$(state)"
            case "$now" in
                ''|F)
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
            options=()
            while [[ "${1:-}" =~ ^(int4|fp8|[1-4])$ ]]; do options+=("$1"); shift; done
            if [[ -s "$home/run/$job/endpoint" && "$(state)" == R ]]; then
                echo "Using the server that is already running: $(cat "$home/run/$job/endpoint")"
            else
                Q4_NO_WAIT=0 qwen4 up --here "${options[@]}" || exit 1
                job="$(cat "$current")"
            fi
        fi
        running
        python3 "$_Q4_REPO/recipes/qwen4-35b-a3b/pi_config.py" "$url" "$home/api_key" || die "could not configure pi"
        export no_proxy="${no_proxy:+$no_proxy,}$host"
        export NO_PROXY="$no_proxy"
        exec pi --model qwen4/qwen4-35b-a3b "$@" ;;
    logs) exec tail -F "$home/run/$job/job.log" ;;
    stop)
        case "$(state):$job" in
            :*|F:*) echo "Not running." ;;
            *:here-*)
                [[ "$(here_host)" == "$(hostname -s)" ]] || die "it runs on $(here_host); run 'qwen4 stop' there"
                kill "$(cat "$home/run/$job/pid")" && echo "Stopping $job." ;;
            *) qdel "$job" && echo "Stopped $job." ;;
        esac ;;
    bench)
        if ((here)); then
            busy
            start_here bench all 4
            for _ in {1..20}; do  # long enough to learn whether the GPUs were refused
                [[ ! -s "$home/run/$job/failed" ]] || die "$(cat "$home/run/$job/failed")"
                ! grep -q 'mode=bench' "$home/run/$job/job.log" 2>/dev/null || break
                sleep 0.5
            done
            echo "Started $job. Follow it with 'qwen4 logs --here'; results go to $home/run/$job/results"
        else submit bench all 4 "${Q4_WALLTIME:-06:00:00}"; fi ;;
    *) usage ;;
    esac
)
