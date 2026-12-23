# Use a fresh test directory. No user PATH writes and no model downloads.
param([Parameter(Mandatory)][string] $Package, [Parameter(Mandatory)][string] $TestFolder)
$ErrorActionPreference = 'Stop'
$installer = Join-Path $Package 'lptune.ps1'
$base = Join-Path $TestFolder 'isolated install'
$mock = Join-Path $TestFolder 'existing server'
$start = $env:Path
$offline = $env:HF_HUB_OFFLINE
if (Test-Path -LiteralPath $TestFolder) { throw 'Supply a new test directory' }
try {
    $env:HF_HUB_OFFLINE = '1'
    $mock = (New-Item -ItemType Directory -Path $mock -Force).FullName
    $original = Join-Path $mock 'llama-server.exe'
    Copy-Item -LiteralPath "$env:WINDIR\System32\where.exe" -Destination $original
    $env:Path = "$mock;$start"
    & $installer install llama.cpp -InstallBase $base -SessionOnly
    $installed = (Get-Command llama-server).Source
    $plain = & llama-server where.exe
    if ($LASTEXITCODE -or !($plain -match 'where.exe')) { throw 'Stock forwarding failed' }
    $info = & llama-server --lptune latentport/LPTune-Qwen4-35b-Efficient --help
    if ($LASTEXITCODE -or !($info -match 'LPTune-Qwen4-35b-Efficient')) { throw 'LPTune startup failed' }
    $path1 = $env:Path
    & $installer install llama.cpp -InstallBase $base -SessionOnly
    if ($env:Path -ne $path1 -or (Get-Command llama-server).Source -ne $installed) { throw 'Duplicate install' }
    & $installer uninstall llama.cpp -InstallBase $base -SessionOnly
    if ((Get-Command llama-server).Source -ne $original) { throw 'Stock command was not restored' }
    Write-Output 'PASS offline install, idempotence, LPTune, uninstall and stock forwarding'
} finally {
    $env:Path = $start
    $env:HF_HUB_OFFLINE = $offline
}
