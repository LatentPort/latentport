#!/usr/bin/env bash
set -euo pipefail
base="$(cd -- "$(dirname -- "$0")" && pwd)"
dir="${1:?Provide a separate build folder}"
mkdir -p "$dir"
cd "$dir"
pin=80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7
if [ ! -e llama.tar.gz ]; then
  curl --fail --location --proto '=https' --proto-redir '=https' "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$pin" -o llama.tar.gz
fi
echo "d238011a44862d4c160cccbd4929a4174d6d76f061298cbc001e8568e9abd43c  llama.tar.gz" | sha256sum -c -
mkdir -p llama
tar -xzf llama.tar.gz --strip-components=1 -C llama
python3 "$base/patch.py" llama
cmake -S llama -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-89}" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
cmake --build build --parallel "${JOBS:-6}" --target llama-server
build/bin/llama-server --help 2>&1 | grep -- '--lptune'
