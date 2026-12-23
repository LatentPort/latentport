# Generated alongside the Windows ZIP. No administrator privileges required.
[CmdletBinding()]
param(
    [Parameter(Position=0, Mandatory)][ValidateSet('install','uninstall')][string] $Action,
    [Parameter(Position=1, Mandatory)][ValidateSet('llama.cpp')][string] $Runtime,
    [string] $InstallBase = (Join-Path $env:LOCALAPPDATA 'LatentPort\llama.cpp'),
    [switch] $SessionOnly
)
$ErrorActionPreference = 'Stop'
$expected = '@ARCHIVE_HASH@'
$base = [IO.Path]::GetFullPath($InstallBase)
if ($base.Contains(';')) { throw 'Choose an installation path without semicolons.' }
$root = Join-Path $base $expected.Substring(0,16)
$bin = Join-Path $root 'bin'
$exe = Join-Path $bin 'llama-server.exe'

function Test-LPTunePayload([string] $Folder) {
    $index = Join-Path $Folder 'checksums.json'
    if ((Get-FileHash -LiteralPath $index -Algorithm SHA256).Hash -ne '@INDEX_HASH@') {
        throw 'LPTune file index verification failed.'
    }
    $files = Get-Content -LiteralPath $index -Raw | ConvertFrom-Json
    foreach ($file in $files.PSObject.Properties) {
        $path = Join-Path $Folder $file.Name
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $file.Value.sha256) {
            throw "LPTune integrity check failed for $($file.Name)"
        }
    }
}

function Get-LPTuneUpdatedPath([string] $Old) {
    $entries = @($Old.Split(';') | Where-Object { $_ -ne $bin })
    if ($Action -eq 'install') { $entries = @($bin) + $entries }
    return ($entries -join ';').TrimEnd(';')
}

if ($Action -eq 'install') {
    if (Test-Path -LiteralPath $root) {
        Test-LPTunePayload $root
    } else {
        $archive = Join-Path $PSScriptRoot '@ARCHIVE@'
        if (-not (Test-Path -LiteralPath $archive)) {
            if ($env:HF_HUB_OFFLINE -eq '1') { throw "Missing local archive $archive" }
            $partial = Join-Path $PSScriptRoot ([Guid]::NewGuid().ToString('N') + '.part')
            Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/LatentPort/latentport/releases/download/lptune-v1.1.0/@ARCHIVE@' -OutFile $partial
            if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $expected) {
                throw 'LPTune archive verification failed.'
            }
            [IO.File]::Move($partial, $archive)
        }
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
            throw 'Wrong or incomplete LPTune ZIP. No commands were installed.'
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Directory]::CreateDirectory($base) | Out-Null
        $temp = Join-Path $base ([Guid]::NewGuid().ToString('N'))
        [IO.Compression.ZipFile]::ExtractToDirectory($archive, $temp)
        $payload = Join-Path $temp '@FOLDER@'
        Test-LPTunePayload $payload
        [IO.Directory]::Move($payload, $root)
        [IO.Directory]::Delete($temp, $false)
    }
}
# Changes are confined to this user's command search path. Never replace a
# pre-existing server, edit a PowerShell profile, or add the DLL directory.
if (-not $SessionOnly) {
    $userPath = [Environment]::GetEnvironmentVariable('Path','User')
    $newPath = Get-LPTuneUpdatedPath $userPath
    if ($newPath -ne $userPath) { [Environment]::SetEnvironmentVariable('Path',$newPath,'User') }
}
$env:Path = Get-LPTuneUpdatedPath $env:Path
if ($Action -eq 'uninstall') {
    Write-Output "Removed the LPTune command path. Files retained in $root"
    return
}
$command = Get-Command llama-server -ErrorAction SilentlyContinue
if ($command.Source -ne $exe) { Write-Warning "A command has priority. Use the full path $exe" }
if (-not $SessionOnly -and (Get-Command llama-server -All -CommandType Application | Where-Object {
    $_.Source -ne $exe -and ([Environment]::GetEnvironmentVariable('Path','Machine') -split ';') -contains $_.DirectoryName
})) { Write-Warning "A system server may take priority in future terminals. Use $exe in that case." }
Write-Output "Installed LPTune-Qwen4-35b-Efficient. Ready to run $exe"
