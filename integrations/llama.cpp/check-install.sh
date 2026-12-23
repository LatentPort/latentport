#!/usr/bin/env bash
# Exercise the archive from a clean, temporary HOME. No model download.
set -euo pipefail
src=$(readlink -f -- "${1:?supply the folder containing lptune and its matching tar.gz}")
export HOME
HOME=$(mktemp -d)
export XDG_DATA_HOME="$HOME/data dir"
export LPTUNE_BIN_DIR="$HOME/bin dir"
export HF_HUB_OFFLINE=1
before="$HOME/ordinary"
mkdir -p "$before"
printf '%s\n' '#!/bin/bash' 'printf "stock %s\\n" "$1"' > "$before/llama-server"
chmod +x "$before/llama-server"
export PATH="$LPTUNE_BIN_DIR:$before:$PATH"
bash "$src/lptune" install llama.cpp
bash "$src/lptune" install llama.cpp
[[ $(llama-server "two words") == "stock two words" ]]
llama-server --lptune latentport/LPTune-Qwen4-35b-Efficient --help > "$HOME/help"
grep -F 'LPTune-Qwen4-35b-Efficient' "$HOME/help"
if llama-server --lptune=one --lptune=two > "$HOME/dup" 2>&1; then exit 1; fi
grep -qi 'duplicate' "$HOME/dup"
bash "$src/lptune" uninstall llama.cpp
[[ ! -L "$LPTUNE_BIN_DIR/llama-server" ]]
# Check PATH in a fresh process. Bash caches a command that this test just ran.
[[ $(bash -c 'command -v llama-server') == "$before/llama-server" ]]
# Check that a prior executable at the desired link path remains intact.
export LPTUNE_BIN_DIR="$before"
bash "$src/lptune" install llama.cpp
[[ $(bash -c 'llama-server untouched') == "stock untouched" ]]
echo 'PASS offline install, quoting, idempotence, LPTune, uninstall, conflict handling'
