<#
Interactive replay of saved PPO checkpoints (src/trilevel_v1/rl/replay_view.py), worktree TrilevelOptTrader-rlc.
  scripts\run_rl_replay_view.ps1                      # server on http://127.0.0.1:8765/ (choose checkpoint + period)
  scripts\run_rl_replay_view.ps1 -Replay <dir name>   # server + open that stored replay in the browser
Replays are stored under data\rl\runs\replay_view\<id>. Development only (periods end by 2026-08-01).
#>
param([int]$Port = 8765, [string]$Replay = "")
$ErrorActionPreference = "Stop"
$wt = Split-Path -Parent $PSScriptRoot
Set-Location $wt
$env:PYTHONPATH = "$wt\.cache\pylib;$wt\src"; $env:PYTHONIOENCODING = "utf-8"
$env:TMP = "$wt\data\rl\tmp"; $env:TEMP = $env:TMP
$py = "$wt\..\TrilevelOptTrader-rl\.venv-rl\Scripts\python.exe"
$url = "http://127.0.0.1:$Port/" + $(if ($Replay) { "?replay=$Replay" } else { "" })
Start-Job -ScriptBlock { param($u) Start-Sleep -Seconds 8; Start-Process $u } -ArgumentList $url | Out-Null
& $py -u -m trilevel_v1.rl.replay_view serve --port $Port
