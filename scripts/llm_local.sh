#!/usr/bin/env bash
# Local LLM server (free, no API key) used as the LLM of conditions E and F.
#   scripts/llm_local.sh install   download llama.cpp (36 MB) + Qwen3-4B-Instruct-2507 Q4_K_M (2.4 GB)
#   scripts/llm_local.sh [serve]   OpenAI-compatible server on http://127.0.0.1:8089 (Ctrl+C stops)
# Files go to ~/.cache/igbc4nav (override with LLM_HOME). Versions and SHA-256 are pinned, because the
# cached responses in data/llm_cache/ are tied to this exact model file.
set -euo pipefail
HOME_DIR="${LLM_HOME:-$HOME/.cache/igbc4nav}"
TAG=b13171
BIN="llama-$TAG-bin-ubuntu-vulkan-x64.tar.gz"
BIN_SHA=40233e459624654c2d05cc4e43df51c3072be4ac255e3d83e69380fe1a2708b0
MODEL=Qwen3-4B-Instruct-2507-Q4_K_M.gguf
MODEL_SHA=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
fetch() {  # url file sha256
  [[ -f "$2" ]] || { curl -fL --retry 3 -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }
  echo "$3  $2" | sha256sum -c -
}
case "${1:-serve}" in
  install)
    mkdir -p "$HOME_DIR/llama.cpp" && cd "$HOME_DIR"
    fetch "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/$BIN" "$BIN" "$BIN_SHA"
    tar -xzf "$BIN" -C llama.cpp --strip-components=1
    fetch "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/$MODEL" \
      "$MODEL" "$MODEL_SHA" ;;
  serve)
    cd "$HOME_DIR"
    # one slot and a fixed context: the same request gives the same greedy output
    exec env LD_LIBRARY_PATH="$HOME_DIR/llama.cpp" ./llama.cpp/llama-server -m "$MODEL" \
      --host 127.0.0.1 --port "${LLM_PORT:-8089}" -c 6144 -np 1 -ngl "${LLM_NGL:-99}" --seed 0 ;;
  *) echo "usage: $0 [install | serve]"; exit 2 ;;
esac
