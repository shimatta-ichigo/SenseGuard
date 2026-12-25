<#
.SYNOPSIS
    Deploy SenseGuard from Windows Command Prompt / PowerShell to a Raspberry Pi 4B over SSH/SCP.
.DESCRIPTION
    Packages only runnable code, config, tests, Examiner Proof metrics/figures, AI models, and
    compact demo replay clips (~93 MB total), strictly excluding the 1.15 GB Windows .venv and
    8.85 GB offline training datasets. Transfers via native Windows tar.exe + scp.exe + ssh.exe.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target pi@raspberrypi.local
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target pi@192.168.1.50 -CodeOnly
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\deploy_pi_ssh.ps1 -Target pi@192.168.1.50 -RunSetup
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$Target = "",

    [string]$RemoteDir = "~/SenseGuard",

    [int]$Port = 22,

    [switch]$CodeOnly,

    [switch]$RunSetup,

    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if (-not $DryRun -and [string]::IsNullOrWhiteSpace($Target)) {
    Write-Error "Missing -Target (example: -Target pi@raspberrypi.local or -Target pi@192.168.1.50). Use -DryRun to preview payload."
    exit 1
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ManifestItems = New-Object System.Collections.Generic.List[string]
$TotalBytes = [int64]0

function Add-RelFile {
    param([string]$RelPath)
    $full = Join-Path $RepoRoot $RelPath
    if (Test-Path -LiteralPath $full -PathType Leaf) {
        $norm = $RelPath.Replace("\", "/")
        $ManifestItems.Add($norm)
        $script:TotalBytes += (Get-Item -LiteralPath $full).Length
    }
}

function Add-FilteredTree {
    param(
        [string]$RelDir,
        [string[]]$ExcludeDirNames = @("__pycache__", ".pytest_cache", ".venv", "senseguard.egg-info"),
        [string[]]$ExcludeExts = @(".pyc", ".pyo", ".joblib")
    )
    $rootFull = Join-Path $RepoRoot $RelDir
    if (-not (Test-Path -LiteralPath $rootFull -PathType Container)) {
        return
    }
    $files = Get-ChildItem -LiteralPath $rootFull -Recurse -File -ErrorAction SilentlyContinue
    foreach ($f in $files) {
        $rel = $f.FullName.Substring($RepoRoot.Length).TrimStart("\", "/")
        $parts = $rel -split "[\\/]"
        $skip = $false
        foreach ($p in $parts) {
            if ($ExcludeDirNames -contains $p) {
                $skip = $true
                break
            }
        }
        if ($skip) { continue }
        if ($ExcludeExts -contains $f.Extension.ToLowerInvariant()) { continue }
        $ManifestItems.Add($rel.Replace("\", "/"))
        $script:TotalBytes += $f.Length
    }
}

# 1. Core runnable application, config, scripts, tests, and Examiner Proof figures/metrics
Add-RelFile "pyproject.toml"
Add-RelFile "README.md"
Add-FilteredTree "config"
Add-FilteredTree "src"
Add-FilteredTree "scripts"
Add-FilteredTree "tests"
Add-FilteredTree "docs\figures"
Add-FilteredTree "data\prompts"

# Portable cross-platform JSON calibrators (~20 KB)
$modelsDir = Join-Path $RepoRoot "models"
if (Test-Path -LiteralPath $modelsDir -PathType Container) {
    foreach ($jf in (Get-ChildItem -LiteralPath $modelsDir -Filter "*.json" -File -ErrorAction SilentlyContinue)) {
        Add-RelFile ("models\" + $jf.Name)
    }
}

# Root Examiner Proof metrics JSON/CSV files only (~90 KB; excludes 8.85 GB raw training archives)
$datasetsDir = Join-Path $RepoRoot "data\datasets"
if (Test-Path -LiteralPath $datasetsDir -PathType Container) {
    foreach ($mf in (Get-ChildItem -LiteralPath $datasetsDir -File -ErrorAction SilentlyContinue)) {
        if ($mf.Extension -in @(".json", ".csv")) {
            Add-RelFile ("data\datasets\" + $mf.Name)
        }
    }
}

# 2. Full offline demo assets: pre-downloaded MediaPipe/Silero models + compact replay clips (~91 MB)
if (-not $CodeOnly) {
    foreach ($m in @("models\face_landmarker.task", "models\pose_landmarker_lite.task", "models\silero_vad.onnx")) {
        Add-RelFile $m
    }
    Add-FilteredTree "data\datasets\av_asd_clips"
    Add-FilteredTree "data\datasets\ssbd_plus_clips"
    Add-FilteredTree "data\datasets\stimasd"
}

$TotalMB = [math]::Round($TotalBytes / 1MB, 2)
$ModeLabel = if ($CodeOnly) { "CODE-ONLY FAST SYNC" } else { "FULL OFFLINE DEMO PAYLOAD" }

Write-Host "============================================================"
Write-Host " SenseGuard SSH Deployer ($ModeLabel)"
Write-Host " Source     : $RepoRoot"
Write-Host " Files      : $($ManifestItems.Count) files ($TotalMB MB uncompressed)"
if (-not $DryRun) {
    Write-Host " Target     : ${Target}:${RemoteDir} (SSH port $Port)"
}
Write-Host "============================================================"

if ($DryRun) {
    Write-Host "[DRY-RUN] Manifest preview (first 20 entries):"
    $ManifestItems | Select-Object -First 20 | ForEach-Object { Write-Host "  $_" }
    if ($ManifestItems.Count -gt 20) {
        Write-Host "  ... ($($ManifestItems.Count - 20) more files)"
    }
    Write-Host "[DRY-RUN] No network transfer performed."
    exit 0
}

foreach ($tool in @("tar.exe", "scp.exe", "ssh.exe")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Error "Required Windows tool '$tool' not found on PATH."
        exit 1
    }
}

$Stamp = Get-Date -Format "yyyyMMddHHmmss"
$TmpManifest = Join-Path $env:TEMP "senseguard_manifest_${Stamp}.txt"
$TmpArchive = Join-Path $env:TEMP "senseguard_pi_deploy_${Stamp}.tar.gz"
$RemoteArchive = "/tmp/senseguard_pi_deploy_${Stamp}.tar.gz"

try {
    # Write UTF-8 (no BOM) Unix-LF manifest file for native Windows bsdtar
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($TmpManifest, ($ManifestItems -join "`n") + "`n", $utf8NoBom)

    Write-Host "[1/3] Packing filtered archive..."
    & tar.exe -czf $TmpArchive -C $RepoRoot -T $TmpManifest
    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe failed with exit code $LASTEXITCODE"
    }
    $ArcMB = [math]::Round((Get-Item -LiteralPath $TmpArchive).Length / 1MB, 2)
    Write-Host "      Archive size: $ArcMB MB"

    Write-Host "[2/3] Uploading archive to $Target via SCP..."
    & scp.exe -P $Port $TmpArchive "${Target}:${RemoteArchive}"
    if ($LASTEXITCODE -ne 0) {
        throw "scp.exe failed with exit code $LASTEXITCODE"
    }

    Write-Host "[3/3] Extracting into $RemoteDir on Raspberry Pi..."
    $RemoteCmd = "mkdir -p $RemoteDir && tar -xzf $RemoteArchive -C $RemoteDir && rm -f $RemoteArchive && chmod +x $RemoteDir/scripts/*.sh"
    if ($RunSetup) {
        $RemoteCmd = "$RemoteCmd && cd $RemoteDir && bash scripts/setup_pi.sh"
        & ssh.exe -t -p $Port $Target $RemoteCmd
    } else {
        & ssh.exe -p $Port $Target $RemoteCmd
    }
    if ($LASTEXITCODE -ne 0) {
        throw "ssh.exe failed with exit code $LASTEXITCODE"
    }

    Write-Host ""
    Write-Host "[DONE] SenseGuard deployed cleanly to ${Target}:${RemoteDir}."
    if (-not $RunSetup) {
        Write-Host "Next on Raspberry Pi (first time only):"
        Write-Host "  ssh -t -p $Port $Target `"cd $RemoteDir && bash scripts/setup_pi.sh`""
    }
    Write-Host "Launch SenseGuard:"
    Write-Host "  ssh -t -p $Port $Target `"cd $RemoteDir && bash scripts/run_pi.sh --kiosk`""
}
finally {
    if (Test-Path -LiteralPath $TmpManifest) { Remove-Item -LiteralPath $TmpManifest -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $TmpArchive) { Remove-Item -LiteralPath $TmpArchive -Force -ErrorAction SilentlyContinue }
}
