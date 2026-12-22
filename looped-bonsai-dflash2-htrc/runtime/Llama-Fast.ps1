[CmdletBinding()]
param(
    [ValidateSet('working','working-mtp','deepthink','looped','lowvram','live','exp-dense','exp-nvfp4','exp-4br','exp-1m')][string]$Mode = 'working',
    [ValidateRange(1024,65535)][int]$Port = 18091,
    [int]$EnginePort = 0,
    [int]$Context = 0,
    [ValidateSet('auto','dflash2','dflash2-stock','mtp','none')][string]$Drafter = 'auto',
    [ValidateSet('harness','handoff','off')][string]$HandoverPolicy = 'harness',
    [int]$ThinkBudget = -1,
    [ValidateSet('auto','on','off')][string]$Thinking = 'auto',
    [ValidateSet(16,32,64,128)][int]$HtrcPage = 64,
    [int]$HtrcBudget = 8192,
    [ValidateSet(0,1,2)][int]$Nvfp4 = 0,
    [ValidateRange(1,8)][int]$DeepThinkBranches = 4,
    [ValidateRange(1,6)][int]$DeepThinkRounds = 2,
    [ValidateRange(1,3)][int]$LoopPasses = 2,
    [switch]$NoLoopThinking,
    [switch]$NoDFlashOpt,
    [switch]$NoHandover,
    [switch]$OpenCodeLora,
    [switch]$Live,
    [switch]$Check,
    [switch]$DeepAssets
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Runtime.Common.ps1')
$cfg = Get-RuntimeProfile 'Llama'
Assert-RuntimeProfile $cfg -DeepAssets:$DeepAssets

$root = 'D:\Bonsai-Elastic-20261211'
$binDir = Join-Path $root 'build\bin'
$exe = Join-Path $binDir 'llama-server.exe'
$handoverPy = Join-Path $PSScriptRoot 'Bonsai-Handover.py'
$deepThinkPy = Join-Path $PSScriptRoot 'Bonsai-DeepThink-Handover.py'
$engineLog = Join-Path $PSScriptRoot 'bonsai-engine.log'
$model = 'C:\Bonsai-2.5\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf'
$dflashB16 = 'E:\Qwen3.8-27B-GGUF\Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf'
$dflashStock = 'E:\Qwen3.8-27B-GGUF\Qwen3.8-27B-DFlash2-Q4_K_M.gguf'
$opencodeLoraPath = 'C:\Bonsai-2.5\bonsai25-opencode-v2-8k-r16-lr1e5-f16.gguf'
$cudaBin = 'E:\CUDA Tollkit\bin\x64'
$vcLib = 'E:\Visual Studio\18\BuildTools\VC\Redist\MSVC\14.51.36231\x64'

if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing llama-server.exe: $exe" }
if (!(Test-Path -LiteralPath $model -PathType Leaf)) { throw "Missing Bonsai MTP model: $model" }

# Mode defaults (single Bonsai install, no extra directories on D:\)
$effContext = 65536
$nParallel = 1
$nGpuLayers = 99
$ctk = 'q8_0'
$ctv = 'q4_0'
$batch = 512
$ubatch = 512
$htrcOn = $true
$elastic = $false
$elasticDev = 2048
$elasticHost = 4096
$nvfp4Eff = $Nvfp4
$liveOn = [bool]$Live
$modeDrafter = 'dflash2'
$dflashMax = 7
$handoverOn = $true
$deepThinkOn = $false
$useChatTemplate = $true
$extraArgs = @()

switch ($Mode) {
    'working' {
        $effContext = 65536
        $elastic = $false
        $modeDrafter = 'dflash2'
        $handoverOn = $true
    }
    'working-mtp' {
        $effContext = 65536
        $elastic = $false
        $modeDrafter = 'mtp'
        $handoverOn = $true
    }
    'deepthink' {
        $effContext = 32768
        $nParallel = $DeepThinkBranches
        $batch = 512
        $ubatch = 256
        $elastic = $false
        $modeDrafter = 'dflash2'
        $dflashMax = 5
        $handoverOn = $false
        $deepThinkOn = $true
    }
    'looped' {
        $binDir = 'E:\Qwen3.8-27B-GGUF\prismml-looped-build\bin'
        $exe = Join-Path $binDir 'llama-server.exe'
        $model = 'E:\Qwen3.8-27B-GGUF\Looped-v3.1\Bonsai-2.5-27B-PTQ1_0-Looped-v3.1.gguf'
        if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing looped llama-server.exe: $exe" }
        if (!(Test-Path -LiteralPath $model -PathType Leaf)) { throw "Missing Looped Bonsai model: $model" }
        $effContext = 32768
        $nGpuLayers = 999
        $elastic = $false
        $modeDrafter = 'dflash2'
        $handoverOn = $true
        $extraArgs = @('--slot-prompt-similarity', '1.0')
    }
    'lowvram' {
        $effContext = 262144
        $ctk = 'q4_0'
        $ctv = 'q4_0'
        $ubatch = 256
        $elastic = $true
        $elasticDev = 1024
        $elasticHost = 4096
        $modeDrafter = 'mtp'
        $handoverOn = $false
        $useChatTemplate = $false
        $extraArgs = @('--spec-draft-window', '8192')
    }
    'live' {
        $effContext = 65536
        $ubatch = 256
        $elastic = $true
        $modeDrafter = 'mtp'
        $handoverOn = $false
        $useChatTemplate = $false
        $liveOn = $true
    }
    'exp-dense' {
        $effContext = 24576
        $htrcOn = $false
        $elastic = $false
        $modeDrafter = 'dflash2'
        $handoverOn = $false
    }
    'exp-nvfp4' {
        $effContext = 65536
        $batch = 2048
        $ubatch = 512
        $elastic = $false
        $modeDrafter = 'dflash2'
        $handoverOn = $true
        $nvfp4Eff = if ($Nvfp4 -gt 0) { $Nvfp4 } else { 1 }
    }
    'exp-4br' {
        $effContext = 32768
        $nParallel = 4
        $batch = 512
        $ubatch = 256
        $elastic = $false
        $modeDrafter = 'dflash2'
        $dflashMax = 5
        $handoverOn = $false
    }
    'exp-1m' {
        $effContext = 1048576
        $ctk = 'q4_0'
        $ctv = 'q4_0'
        $batch = 128
        $ubatch = 64
        $elastic = $true
        $elasticDev = 4096
        $elasticHost = 15360
        $modeDrafter = 'mtp'
        $handoverOn = $false
        $useChatTemplate = $false
        $extraArgs = @(
            '--rope-scaling', 'yarn',
            '--rope-scale', '4',
            '--yarn-orig-ctx', '262144',
            '--spec-draft-window', '8192',
            '--ctx-checkpoints', '0'
        )
    }
}

if ($Context -gt 0) { $effContext = $Context }
if ($NoHandover) { $handoverOn = $false }

# HTRC-aware Handover budgets: when HTRC v5 is active and user didn't specify -ThinkBudget,
# do NOT artificially cap thinking — use Handover purely as window-overflow protection.
$effThinkBudget = if ($ThinkBudget -ge 0) {
    $ThinkBudget
} elseif ($htrcOn) {
    0
} else {
    50000
}
$clipAt  = if ($htrcOn) { [int]($effContext * 0.72) } else { 16000 }
$clipTo  = if ($htrcOn) { [int]($effContext * 0.35) } else { 6000 }
$recapAt = if ($htrcOn) { [int]($effContext * 0.72) } else { 18000 }

# Resolve drafter
$effDrafter = if ($Drafter -eq 'auto') { $modeDrafter } else { $Drafter }
if ($Drafter -eq 'auto' -and $effDrafter -eq 'dflash2' -and !(Test-Path -LiteralPath $dflashB16 -PathType Leaf)) {
    Write-Warning "Bonsai25-DFlash2-b16 not found at $dflashB16; falling back to Adaptive MTP."
    $effDrafter = 'mtp'
}

if ($elastic -and $effDrafter -in @('dflash2','dflash2-stock')) {
    throw "Mode '$Mode' enables Elastic KV, which is incompatible with DFlash2 (draft model is 'dflash' arch). Use -Drafter mtp or pick a non-Elastic mode (working, deepthink, exp-dense, exp-nvfp4, exp-4br)."
}

$dflashOpt = !$NoDFlashOpt
$drafterArgs = @()
switch ($effDrafter) {
    'dflash2' {
        if (!(Test-Path -LiteralPath $dflashB16 -PathType Leaf)) { throw "Missing DFlash2-b16 drafter: $dflashB16" }
        $drafterArgs = @('--spec-type', 'draft-dflash', '-md', $dflashB16, '-ngld', '99', '--spec-draft-n-max', [string]$dflashMax)
        if ($dflashOpt) {
            $drafterArgs += @('--spec-draft-p-min', '0.05', '--spec-draft-type-k', 'q8_0', '--spec-draft-type-v', 'q4_0')
        }
    }
    'dflash2-stock' {
        if (!(Test-Path -LiteralPath $dflashStock -PathType Leaf)) { throw "Missing stock DFlash2 drafter: $dflashStock" }
        $drafterArgs = @('--spec-type', 'draft-dflash', '-md', $dflashStock, '-ngld', '99', '--spec-draft-n-max', '7')
        if ($dflashOpt) {
            $drafterArgs += @('--spec-draft-p-min', '0.05', '--spec-draft-type-k', 'q8_0', '--spec-draft-type-v', 'q4_0')
        }
    }
    'mtp' {
        $mtpMax = if ($Mode -eq 'looped') { '4' } else { '8' }
        $drafterArgs = @(
            '--spec-type', 'draft-mtp',
            '--spec-draft-n-min', '0',
            '--spec-draft-n-max', $mtpMax,
            '--spec-draft-p-min', '0.1',
            '--spec-draft-type-k', 'q8_0',
            '--spec-draft-type-v', 'q4_0'
        )
    }
    'none' {
        $drafterArgs = @('--spec-type', 'none')
    }
}

if ($OpenCodeLora) {
    if (!(Test-Path -LiteralPath $opencodeLoraPath -PathType Leaf)) { throw "Missing OpenCode v2 LoRA: $opencodeLoraPath" }
    # Note: use --lora (default scale 1.0) instead of --lora-scaled C:\...:1.0 to avoid drive-letter colon parsing bug.
    $extraArgs += @('--lora', $opencodeLoraPath)
}

$useProxy = $handoverOn -or $deepThinkOn
if ($handoverOn -and !(Test-Path -LiteralPath $handoverPy -PathType Leaf)) {
    throw "Missing handover proxy: $handoverPy"
}
if ($deepThinkOn -and !(Test-Path -LiteralPath $deepThinkPy -PathType Leaf)) {
    throw "Missing DeepThink proxy: $deepThinkPy"
}

$effEnginePort = if ($useProxy) {
    if ($EnginePort -gt 0) { $EnginePort } else { $Port + 1 }
} else {
    $Port
}

$envMap = @{
    CUDA_VISIBLE_DEVICES = '0'
    GGML_CUDA_PTQ1_NVFP4 = [string]$nvfp4Eff
    GGML_CUDA_ARN_PRE = '1'
    LLAMA_HTRC = $(if ($htrcOn) { '1' } else { '0' })
    PATH = (@(
        $cudaBin,
        'E:\CUDA Tollkit\bin',
        (Join-Path $vcLib 'Microsoft.VC145.CRT'),
        (Join-Path $vcLib 'Microsoft.VC145.OpenMP'),
        $binDir
    ) -join ';') + ';' + $env:PATH
}

if ($effDrafter -eq 'mtp' -and $Mode -ne 'looped') {
    $envMap['LLAMA_MTP_ADAPTIVE'] = '1'
    $envMap['LLAMA_MTP_PREFILL_LEAN'] = '1'
    $envMap['LLAMA_MTP_KV_ONLY'] = '1'
}

if ($Mode -eq 'looped') {
    $envMap['LLAMA_LOOPED_PASSES'] = [string]$LoopPasses
    $envMap['LLAMA_LOOPED_THINKING'] = $(if ($NoLoopThinking) { '0' } else { '1' })
    $envMap['LLAMA_DFLASH_DEV'] = '0'
}

if ($effDrafter -in @('dflash2','dflash2-stock') -and $dflashOpt) {
    $envMap['LLAMA_DFLASH_LOOKUP'] = '1'
    $envMap['LLAMA_DFLASH2_BEAM_WIDTH'] = '2'
}

if ($htrcOn) {
    $envMap['LLAMA_HTRC_PAGE'] = [string]$HtrcPage
    $envMap['LLAMA_HTRC_BUDGET'] = [string]$HtrcBudget
    $envMap['LLAMA_HTRC_SINK'] = '128'
    $envMap['LLAMA_HTRC_RECENT'] = '1024'
    $envMap['LLAMA_HTRC_HALO'] = '0.12'
    $envMap['LLAMA_HTRC_LAMBDA'] = '1'
    $envMap['LLAMA_HTRC_MAX_Q'] = '16'
}

if ($elastic) {
    $envMap['LLAMA_KV_ELASTIC'] = '1'
    $envMap['LLAMA_KV_ELASTIC_DEVICE_MIB'] = [string]$elasticDev
    $envMap['LLAMA_KV_ELASTIC_HOST_MIB'] = [string]$elasticHost
    $envMap['GGML_CUDA_DISABLE_GRAPHS'] = '1'
} else {
    $envMap['LLAMA_KV_ELASTIC'] = '0'
}

if ($liveOn) {
    $liveKey = if ($env:BONSAI_LIVE_KEY) { $env:BONSAI_LIVE_KEY } else { [guid]::NewGuid().ToString('N') }
    $envMap['BONSAI_LIVE_KEY'] = $liveKey
}

$serverArgs = @(
    '-m', $model,
    '--alias', 'bonsai-25-27b-256k',
    '--host', '127.0.0.1',
    '--port', [string]$effEnginePort,
    '-np', [string]$nParallel,
    '-c', [string]$effContext,
    '-ngl', [string]$nGpuLayers,
    '-fa', 'on',
    '-ctk', $ctk,
    '-ctv', $ctv,
    '-b', [string]$batch,
    '-ub', [string]$ubatch,
    '--fit', 'off',
    '--cache-ram', '0',
    '--no-context-shift',
    '--no-webui',
    '--temp', '0'
)
if ($useChatTemplate) {
    $serverArgs += @('--jinja', '--no-reasoning-preserve')
} else {
    $serverArgs += @('--reasoning-budget', '0')
}
$serverArgs += $drafterArgs + $extraArgs

Invoke-RuntimeEnvironment $envMap @('LLAMA_','GGML_','BONSAI_') {
    if ($Check) {
        $prior = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $ver = @(& $exe '--version' 2>&1)
            $code = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prior
        }
        if ($code -ne 0) { throw 'Bonsai Llama-Fast binary/DLL version preflight failed.' }
        if ($handoverOn) {
            & python -m py_compile $handoverPy
            if ($LASTEXITCODE -ne 0) { throw 'Bonsai-Handover.py syntax check failed.' }
        }
        if ($deepThinkOn) {
            & python -m py_compile $deepThinkPy
            if ($LASTEXITCODE -ne 0) { throw 'Bonsai-DeepThink-Handover.py syntax check failed.' }
        }
        $ver | ForEach-Object { Write-Host $_ }
        Write-Host "Llama-Fast preflight OK [Mode=$Mode] (Context=$effContext, np=$nParallel, KV=$ctk/$ctv, Drafter=$effDrafter dflashOpt=$dflashOpt max=$dflashMax, LoRA=$([bool]$OpenCodeLora), Handover=$handoverOn policy=$HandoverPolicy budget=$effThinkBudget clip=$clipAt/$clipTo, DeepThink=$deepThinkOn ${DeepThinkBranches}x${DeepThinkRounds}, Nvfp4=$nvfp4Eff, HTRC=$htrcOn page=$HtrcPage budget=$HtrcBudget max_q=16, Elastic=$elastic, Live=$liveOn, b/ub=$batch/$ubatch, Port=$Port, EnginePort=$effEnginePort). Weights not loaded."
        return
    }
    Invoke-RuntimeGpuSlot {
        if (Test-RuntimePort $Port) { throw "Port $Port is occupied. No duplicate server was started." }
        if ($useProxy -and (Test-RuntimePort $effEnginePort)) { throw "EnginePort $effEnginePort is occupied. No duplicate llama-server was started." }
        Push-Location -LiteralPath $cfg.cwd
        try {
            Write-Host "Bonsai Llama-Fast [Mode=$Mode] | Context=$effContext | np=$nParallel | KV=$ctk/$ctv | Drafter=$effDrafter (opt=$dflashOpt) | LoRA=$([bool]$OpenCodeLora) | Handover=$handoverOn ($HandoverPolicy, budget=$effThinkBudget, clip=$clipAt/$clipTo) | DeepThink=$deepThinkOn (${DeepThinkBranches}x${DeepThinkRounds}) | Elastic=$elastic | HTRC=$htrcOn (p=$HtrcPage, max_q=16) | Nvfp4=$nvfp4Eff | http://127.0.0.1:$Port"
            if ($liveOn) { Write-Host "POST /bonsai/settings local key: $($envMap['BONSAI_LIVE_KEY'])" }
            if ($useProxy) {
                $quotedArgs = $serverArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
                $engineErrLog = Join-Path $PSScriptRoot 'bonsai-engine.err.log'
                $engineProc = Start-Process -FilePath $exe -ArgumentList $quotedArgs -NoNewWindow -PassThru -RedirectStandardOutput $engineLog -RedirectStandardError $engineErrLog
                try {
                    $deadline = (Get-Date).AddSeconds(120)
                    $ready = $false
                    while ((Get-Date) -lt $deadline) {
                        if ($engineProc.HasExited) {
                            throw "Internal llama-server exited early (code $($engineProc.ExitCode)). See $engineLog / $engineErrLog"
                        }
                        try {
                            $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$effEnginePort/health" -TimeoutSec 2
                            if ($r.StatusCode -eq 200) { $ready = $true; break }
                        } catch {}
                        Start-Sleep -Milliseconds 500
                    }
                    if (!$ready) { throw "Internal llama-server did not become ready on port $effEnginePort within 120s." }
                    if ($deepThinkOn) {
                        $proxyArgs = @(
                            '-u', $deepThinkPy,
                            '--serve',
                            '--port', [string]$Port,
                            '--engine-port', [string]$effEnginePort,
                            '--branches', [string]$DeepThinkBranches,
                            '--rounds', [string]$DeepThinkRounds
                        )
                        Write-Host "Internal engine ready on :$effEnginePort (logs: $engineLog). Starting DeepThink-Handover proxy on :$Port..."
                    } else {
                        $proxyArgs = @(
                            '-u', $handoverPy,
                            '--port', [string]$Port,
                            '--engine-port', [string]$effEnginePort,
                            '--context-policy', $HandoverPolicy,
                            '--think-budget', [string]$effThinkBudget,
                            '--thinking', $Thinking,
                            '--max-context', [string]$effContext,
                            '--clip-at', [string]$clipAt,
                            '--clip-to', [string]$clipTo,
                            '--recap-at', [string]$recapAt
                        )
                        Write-Host "Internal engine ready on :$effEnginePort (logs: $engineLog). Starting Handover proxy on :$Port..."
                    }
                    & python @proxyArgs
                    if ($LASTEXITCODE -ne 0) { throw "Proxy exited with code $LASTEXITCODE" }
                } finally {
                    if ($engineProc -and !$engineProc.HasExited) {
                        Stop-Process -Id $engineProc.Id -Force -ErrorAction SilentlyContinue
                        $engineProc.WaitForExit(5000) | Out-Null
                    }
                }
            } else {
                & $exe @serverArgs
                if ($LASTEXITCODE -ne 0) { throw "Bonsai Llama-Fast exited with code $LASTEXITCODE" }
            }
        } finally {
            Pop-Location
        }
    }
}
