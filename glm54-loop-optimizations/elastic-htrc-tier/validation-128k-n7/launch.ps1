param([ValidateSet('pinned','tier')][string]$Arm)
$ErrorActionPreference='Stop'
$d='D:\GLM54-Loop-P0-20261224\validation'; $root=Split-Path $d; $bin=if($Arm-eq'pinned'){'D:\Runtime\internal\llama'}else{"$root\tier-capture\bin"}
foreach($k in (Get-ChildItem Env: | Where-Object {$_.Name -match '^(LLAMA_|GGML_|BONSAI_)'})){Remove-Item "Env:$($k.Name)"}
$map=@{CUDA_VISIBLE_DEVICES='0';GGML_CUDA_PTQ1_NVFP4='0';GGML_CUDA_ARN_PRE='1';LLAMA_HTRC='1';LLAMA_LOOPED_PASSES='2';LLAMA_LOOPED_THINKING='1';LLAMA_DFLASH_DEV='0';LLAMA_DFLASH_LOOKUP='1';LLAMA_DFLASH2_BEAM_WIDTH='2';LLAMA_HTRC_PAGE='64';LLAMA_HTRC_BUDGET='8192';LLAMA_HTRC_SINK='128';LLAMA_HTRC_RECENT='1024';LLAMA_HTRC_HALO='0.12';LLAMA_HTRC_LAMBDA='1';LLAMA_HTRC_MAX_Q='16';LLAMA_KV_ELASTIC='1';LLAMA_KV_ELASTIC_DEVICE_MIB='1536';LLAMA_KV_ELASTIC_HOST_MIB='6144'}
if($Arm-eq'tier'){$map['LLAMA_HTRC_ELASTIC_OPT']='baseline';$map['LLAMA_HTRC_ELASTIC_OPT_FILE']="$d\tier-mode.txt";$map['LLAMA_HTRC_ELASTIC_CAPTURE_SAFE']='1';'baseline' | Set-Content "$d\tier-mode.txt" -Encoding ascii}
foreach($k in $map.Keys){Set-Item "Env:$k" $map[$k]}
$env:PATH='E:\CUDA Tollkit\bin\x64;E:\CUDA Tollkit\bin;E:\Visual Studio\18\BuildTools\VC\Redist\MSVC\14.51.36231\x64\Microsoft.VC145.CRT;E:\Visual Studio\18\BuildTools\VC\Redist\MSVC\14.51.36231\x64\Microsoft.VC145.OpenMP;'+$bin+';'+$env:PATH
$args=@('-m','C:\Bonsai-2.5\Bonsai-2.5-27B-PTQ1_0-Looped-v3.1.gguf','--alias','bonsai-25-27b-256k','--host','127.0.0.1','--port','18932','-np','1','-c','131072','-ngl','999','-fa','on','-ctk','q8_0','-ctv','q4_0','-b','512','-ub','256','--fit','off','--cache-ram','0','--no-context-shift','--no-webui','--temp','0','--jinja','--no-reasoning-preserve','--spec-type','draft-dflash','-md','E:\Qwen3.8-27B-GGUF\Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf','-ngld','99','--spec-draft-n-max','7','--spec-draft-p-min','0.05','--spec-draft-type-k','q8_0','--spec-draft-type-v','q4_0','--slot-prompt-similarity','1.0','--lora','C:\Bonsai-2.5\bonsai25-opencode-v2-looped-f16.gguf')
$map | ConvertTo-Json | Set-Content "$d\$Arm-env.json"; $args | ConvertTo-Json | Set-Content "$d\$Arm-args.json"
Get-FileHash -Algorithm SHA256 -LiteralPath @("$bin\llama-server.exe","$bin\llama-server-impl.dll","$bin\llama-common.dll","$bin\llama.dll","$bin\ggml-cuda.dll") | ConvertTo-Json | Set-Content "$d\$Arm-hashes.json"
if(Get-NetTCPConnection -LocalPort 18931,18932 -State Listen -ErrorAction SilentlyContinue){throw 'Port occupied'}
$p=Start-Process -FilePath "$bin\llama-server.exe" -ArgumentList $args -WorkingDirectory $d -WindowStyle Hidden -PassThru -RedirectStandardOutput "$d\$Arm-out.log" -RedirectStandardError "$d\$Arm-err.log"
$p.Id | Set-Content "$d\$Arm.pid"; Write-Output "ENGINE $($p.Id)"
$deadline=(Get-Date).AddSeconds(120);$ready=$false
while((Get-Date)-lt$deadline){if($p.HasExited){throw "Engine exited $($p.ExitCode)"};try{if((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:18932/health -TimeoutSec 2).StatusCode-eq200){$ready=$true;break}}catch{};Start-Sleep -Milliseconds 500}
if(!$ready){throw 'Readiness timeout'}
$h=Start-Process -FilePath (Get-Command python).Source -ArgumentList @('-u','D:\Runtime\Bonsai-Handover.py','--port','18931','--engine-port','18932','--context-policy','harness','--think-budget','0','--thinking','auto','--max-context','131072','--clip-at','94372','--clip-to','45875','--recap-at','94372','--no-cache-prompt') -WorkingDirectory $d -WindowStyle Hidden -PassThru -RedirectStandardOutput "$d\$Arm-proxy-out.log" -RedirectStandardError "$d\$Arm-proxy-err.log"
$h.Id | Set-Content "$d\$Arm-proxy.pid"; Write-Output "PROXY $($h.Id)"
