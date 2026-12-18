#!/usr/bin/env bash
# Build nemo-chonk-llamacpp.sif: llama.cpp (pinned merge commit with NemoChonk
# support) compiled for A100 (SM80) and A6000 (SM86).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if command -v apptainer >/dev/null 2>&1; then
	CONTAINER_RUNTIME=apptainer
elif command -v singularity >/dev/null 2>&1; then
	CONTAINER_RUNTIME=singularity
else
	echo "ERROR: apptainer or singularity is required" >&2
	exit 1
fi

OUT="${1:-/davinci-1/work/$USER/llama-images/nemo-chonk-llamacpp.sif}"
mkdir -p "$(dirname "$OUT")"

# The fakeroot build's scratch lives in TMPDIR; the local /tmp is only 10 GB,
# which a two-arch CUDA build of llama.cpp outgrows. Keep it on the big FS.
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/davinci-1/work/$USER/apptainer-tmp}"
export TMPDIR="$APPTAINER_TMPDIR"
mkdir -p "$APPTAINER_TMPDIR"

echo "Building $OUT with ${CONTAINER_RUNTIME} (this compiles llama.cpp; ~10 min)..."
# The build container inherits the host environment, including http(s)_proxy,
# which the node needs for apt and git.
"${CONTAINER_RUNTIME}" build --fakeroot --force "$OUT" nemo-chonk.def
echo "Built: $OUT"