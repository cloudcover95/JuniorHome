#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
# Loopback-only Ollama launch helper for 16 GB Apple Silicon / JuniorHome M4 budget.
# Never pulls weights automatically (model_pull=false). Operator runs `ollama pull <tag>` manually.
# Validated tags: qwen3.5:9b | gemma4:12b | bonsai-2:27b | qwen3:14b (NOT qwen:12b).
set -eu

export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_FLASH_ATTENTION="1"
export OLLAMA_KV_CACHE_TYPE="q8_0"
export OLLAMA_CONTEXT_LENGTH="32768"

case "${1:---print-env}" in
  --print-env)
    printf 'OLLAMA_HOST=%s\n' "$OLLAMA_HOST"
    printf 'OLLAMA_FLASH_ATTENTION=%s\n' "$OLLAMA_FLASH_ATTENTION"
    printf 'OLLAMA_KV_CACHE_TYPE=%s\n' "$OLLAMA_KV_CACHE_TYPE"
    printf 'OLLAMA_CONTEXT_LENGTH=%s\n' "$OLLAMA_CONTEXT_LENGTH"
    printf 'MODEL_PULL=false\n'
    ;;
  --check)
    command -v ollama >/dev/null 2>&1 || { echo "ollama: not installed"; exit 1; }
    echo "ollama: $(command -v ollama)"
    lsof -nP -iTCP:11434 -sTCP:LISTEN || echo "port 11434: not listening"
    ollama ps || true
    ;;
  serve)
    command -v ollama >/dev/null 2>&1 || { echo "ollama binary not found"; exit 1; }
    exec ollama serve
    ;;
  *)
    echo "Usage: $0 [--print-env|--check|serve]" >&2
    exit 2
    ;;
esac
