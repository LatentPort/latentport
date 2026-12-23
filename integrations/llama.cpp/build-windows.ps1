param([Parameter(Mandatory)][string]$BuildFolder, [int]$Arch=120, [int]$Jobs=6)
# Run from an x64 Visual Studio developer PowerShell with CUDA 13 and Ninja available.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
New-Item -ItemType Directory -Force -Path $BuildFolder | Out-Null
Push-Location $BuildFolder
try {
    $pin='80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7'
    if (-not (Test-Path -LiteralPath llama.tar.gz)) {
        Invoke-WebRequest "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$pin" -OutFile llama.tar.gz
    }
    if ((Get-FileHash llama.tar.gz).Hash -ne 'd238011a44862d4c160cccbd4929a4174d6d76f061298cbc001e8568e9abd43c') { throw 'Wrong source archive digest' }
    New-Item -ItemType Directory -Force -Path llama | Out-Null
    tar.exe -xzf llama.tar.gz --strip-components=1 -C llama
    if ($LASTEXITCODE){throw 'Source extraction failed'}
    python "$PSScriptRoot/patch.py" llama
    if ($LASTEXITCODE){throw 'Incompatible checkout'}
    cmake -S llama -B win -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$Arch" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF
    if ($LASTEXITCODE){throw 'Configure failed'}
    cmake --build win --parallel $Jobs --target llama-server
    if ($LASTEXITCODE){throw 'Server build failed'}
    cl /nologo /std:c++17 /EHsc /O2 /MT /W4 /utf-8 "$PSScriptRoot/launcher.cpp" /Fe:launcher.exe
    if ($LASTEXITCODE){throw 'LPTune launcher build failed'}
    & ./win/bin/llama-server.exe --help | Select-String -Pattern 'lptune'
} finally { Pop-Location }
