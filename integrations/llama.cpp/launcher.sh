#!/usr/bin/env bash
set -eu
self=$(readlink -f -- "$0")
root=$(dirname -- "$(dirname -- "$self")")
for arg in "$@"; do
    case "$arg" in
        --lptune|--lptune=*|--lptune-strength|--lptune-strength=*)
            export LATENTPORT_HOME="$root/cache"
            exec "$root/llama-server" "$@"
            ;;
    esac
done
# Leave existing llama.cpp installations and their environment alone.
IFS=: read -ra dirs <<< "$PATH"
for dir in "${dirs[@]}"; do
    [[ "$dir" == /* && -x "$dir/llama-server" && -f "$dir/llama-server" ]] || continue
    candidate=$(readlink -f -- "$dir/llama-server") || continue
    [[ "$candidate" != "$self" ]] || continue
    [[ ! -f "$(dirname -- "$(dirname -- "$candidate")")/.lptune-install" ]] || continue
    exec "$candidate" "$@"
done
exec "$root/llama-server" "$@"
