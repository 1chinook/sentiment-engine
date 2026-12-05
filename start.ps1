param(
    [switch]$NoBrowser,
    [switch]$StopOnly
)

$ErrorActionPreference = 'Stop'
try {
    [Console]::InputEncoding = [System.Text.Encoding]::UTF8
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
} catch {}

$ProjectName = 'sentiment-engine'
$OpenUrl = 'http://localhost:8001/dashboard'
$ProjectDir = $PSScriptRoot
. (Join-Path (Split-Path -Parent $ProjectDir) '.araclar\launcher-common.ps1')

function Test-DockerDaemon {
    $dockerCmd = Get-Command docker.exe -ErrorAction SilentlyContinue
    if (-not $dockerCmd) { return $false }
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $dockerCmd.Source info *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally { $ErrorActionPreference = $prevEap }
}

function Resolve-VenvPython {
    foreach ($venvDir in @('.venv', 'venv')) {
        $candidate = Join-Path $ProjectDir "$venvDir\Scripts\python.exe"
        if (Test-Path -LiteralPath $candidate) {
            $hasUvicorn = (Test-Path -LiteralPath (Join-Path $ProjectDir "$venvDir\Scripts\uvicorn.exe")) -or
                          (Test-Path -LiteralPath (Join-Path $ProjectDir "$venvDir\Lib\site-packages\uvicorn"))
            $hasFastApi = Test-Path -LiteralPath (Join-Path $ProjectDir "$venvDir\Lib\site-packages\fastapi")
            if ($hasUvicorn -and $hasFastApi) { return $candidate }
        }
    }
    return $null
}

function Resolve-SystemPython {
    $candidates = @()
    $pyCmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pyCmd) { $candidates += @{ Exe = $pyCmd.Source; Prefix = @() } }
    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($pyLauncher) { $candidates += @{ Exe = $pyLauncher.Source; Prefix = @('-3') } }
    foreach ($glob in @("$env:LOCALAPPDATA\Programs\Python\Python*\python.exe", "C:\Python*\python.exe")) {
        foreach ($match in (Get-Item -Path $glob -ErrorAction SilentlyContinue)) {
            $candidates += @{ Exe = $match.FullName; Prefix = @() }
        }
    }

    foreach ($cand in $candidates) {
        $prevEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $argsList = @($cand.Prefix) + @('-c', 'import sys; assert sys.version_info >= (3,11)')
            & $cand.Exe @argsList *> $null
            if ($LASTEXITCODE -eq 0) { return $cand }
        } catch {
        } finally { $ErrorActionPreference = $prevEap }
    }
    return $null
}

try {
    Write-Host "=== $ProjectName ===" -ForegroundColor Cyan

    $dockerCleanup = {
        if (Test-DockerDaemon) {
            $prevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                $runningContainer = & docker.exe ps --filter "name=sentiment-engine-app" --filter "status=running" -q 2>$null
                if ($runningContainer) {
                    Write-Host "  [Temizlik] Docker konteyneri (sentiment-engine-app) durduruluyor..." -ForegroundColor Yellow
                    Push-Location $ProjectDir
                    try { & docker.exe compose stop sentiment-engine *> $null } finally { Pop-Location }
                }
            } finally { $ErrorActionPreference = $prevEap }
        }
    }

    Stop-PortProcess -Port 8001 -OnBusyPort $dockerCleanup
    if ($StopOnly) {
        Write-Host "[OK] $ProjectName durduruldu (Port: 8001)." -ForegroundColor Green
        exit 0
    }

    $venvPython = Resolve-VenvPython
    $useDocker = $false

    if (-not $venvPython) {
        if (Test-DockerDaemon) {
            $useDocker = $true
        } else {
            $sysPy = Resolve-SystemPython
            if ($null -ne $sysPy) {
                Write-Host "[Kurulum] .venv olusturuluyor ve requirements.txt yukleniyor..." -ForegroundColor Yellow
                Push-Location $ProjectDir
                try {
                    $venvArgs = @($sysPy.Prefix) + @('-m', 'venv', '.venv')
                    & $sysPy.Exe @venvArgs
                    if ($LASTEXITCODE -ne 0) { throw ".venv olusturulamadi." }
                    & (Join-Path $ProjectDir '.venv\Scripts\python.exe') -m pip install -r requirements.txt
                    if ($LASTEXITCODE -ne 0) { throw "requirements.txt kurulumu basarisiz oldu." }
                } finally { Pop-Location }
                $venvPython = Resolve-VenvPython
            }
        }
    }

    if ($venvPython) {
        $svc = @{
            Name         = 'Sentiment Engine API & Dashboard (Uvicorn)'
            Port         = 8001
            WorkDir      = $ProjectDir
            HealthUrl    = 'http://127.0.0.1:8001/api/v1/health'
            TimeoutSec   = 60
            StartCommand = "`"$venvPython`" -m uvicorn app.main:app --host 127.0.0.1 --port 8001"
            IsDocker     = $false
        }
    } elseif ($useDocker) {
        $svc = @{
            Name         = 'Sentiment Engine API & Dashboard (Docker Compose)'
            Port         = 8001
            WorkDir      = $ProjectDir
            HealthUrl    = 'http://127.0.0.1:8001/api/v1/health'
            TimeoutSec   = 120
            StartCommand = "docker compose up -d && docker compose logs -f sentiment-engine"
            IsDocker     = $true
        }
    } else {
        throw "Ne calisan bir Python 3.11+ ortami (.venv) ne de calisan bir Docker Desktop bulundu. Lutfen Python 3.11+ kurun veya Docker Desktop'i baslatin."
    }

    $item = Start-HiddenService -Service $svc
    Write-Host "[Bekleniyor] $($svc.Name) saglik kontrolu ($($svc.HealthUrl))..." -ForegroundColor Cyan
    $wrapper = if ($svc.IsDocker) { $null } else { $item.Process }
    Wait-ServiceReady -Name $svc.Name -Port $svc.Port -HealthUrl $svc.HealthUrl -TimeoutSec $svc.TimeoutSec -WrapperProcess $wrapper -LogFile $item.LogFile
    Write-Host "[Hazir] $($svc.Name) -> $($svc.HealthUrl)" -ForegroundColor Green

    if (-not $NoBrowser) {
        Write-Host "[Tarayici] Aciliyor: $OpenUrl" -ForegroundColor Cyan
        Start-Process $OpenUrl
    }
    exit 0
} catch {
    Write-Host "[HATA] $($_.Exception.Message)" -ForegroundColor Red
    if (-not $NoBrowser -and [Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
        try { $null = Read-Host 'Cikmak icin Enter tusuna basin' } catch {}
    }
    exit 1
}
