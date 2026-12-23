#!/usr/bin/env bash
# Generated alongside the Linux archive. Never modify shell profiles or system directories.
set -euo pipefail
[[ $# == 2 && "$2" == llama.cpp && ( "$1" == install || "$1" == uninstall ) ]] ||
    { echo 'Usage: ./lptune install|uninstall llama.cpp' >&2; exit 2; }
expected='@ARCHIVE_HASH@'
base="${XDG_DATA_HOME:-$HOME/.local/share}/latentport/llama.cpp"
root="$base/${expected:0:16}"
bin="${LPTUNE_BIN_DIR:-$HOME/.local/bin}"
link="$bin/llama-server"
target="$root/bin/llama-server"
[[ "$base" == /* && "$bin" == /* ]] || { echo 'Expected absolute paths.' >&2; exit 1; }
if [[ $1 == uninstall ]]; then
    if [[ -L "$link" && $(readlink -- "$link") == "$target" ]]; then unlink -- "$link"; fi
    echo "Files retained in $root. If Bash has cached the old location, run hash -r."
    exit 0
fi
check() {
    (cd "$1" && printf '%s  %s\n' '@INDEX_HASH@' SHA256SUMS | sha256sum -c --status - &&
        sha256sum -c --status SHA256SUMS) ||
        { echo 'LPTune file verification failed.' >&2; exit 1; }
}
if [[ -d "$root" ]]; then
    check "$root"
else
    folder=$(dirname -- "$(readlink -f -- "$0")")
    archive="$folder/@ARCHIVE@"
    if [[ ! -f "$archive" ]]; then
        [[ "${HF_HUB_OFFLINE:-0}" != 1 ]] || { echo "Missing local archive $archive" >&2; exit 1; }
        partial=$(mktemp "$folder/.lptune-download-XXXXXXXX")
        curl -q -fSL --proto '=https' --proto-redir '=https' \
            "https://github.com/LatentPort/latentport/releases/download/lptune-v1.1.0/@ARCHIVE@" -o "$partial"
        [[ $(sha256sum < "$partial") == "$expected  -" ]] ||
            { echo 'LPTune archive verification failed.' >&2; exit 1; }
        mv -n -- "$partial" "$archive"
    fi
    [[ $(sha256sum < "$archive") == "$expected  -" ]] ||
        { echo 'Wrong or incomplete LPTune archive.' >&2; exit 1; }
    mkdir -p -- "$base"
    temp=$(mktemp -d "$base/.install-XXXXXXXX")
    tar --no-same-owner -xzf "$archive" -C "$temp"
    check "$temp/@FOLDER@"
    mv -T -- "$temp/@FOLDER@" "$root"
    rmdir -- "$temp"
fi
mkdir -p -- "$bin"
if [[ ! -e "$link" && ! -L "$link" ]]; then ln -s -- "$target" "$link"; fi
if [[ $(type -P llama-server || true) -ef "$target" ]]; then
    echo "Installed LPTune-Qwen4-35b-Efficient. Ready to run llama-server"
    printf 'If the shell has cached an older server, use %q directly.\n' "$link"
else
    printf 'Existing commands preserved. Run this server directly: %q\n' "$target"
fi
