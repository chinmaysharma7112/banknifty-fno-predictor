# Live paper sim: plain-English NEW trades only (no history dump).
#   .\scripts\watch_paper_sim.ps1

param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [int]$PollMs = 400
)

$events = Join-Path $Root "output\paper\live_events.txt"

Write-Host "PAPER SIM - new trades only (plain English)" -ForegroundColor Cyan
Write-Host "Listening for BUY / SELL...  Ctrl+C to stop" -ForegroundColor DarkGray
Write-Host ("-" * 60) -ForegroundColor DarkGray

# Start at end of file so past trades are not reprinted
$offset = 0
if (Test-Path -LiteralPath $events) {
    $offset = @(Get-Content -LiteralPath $events -Encoding UTF8 -ErrorAction SilentlyContinue).Count
}
Write-Host ("Ready at {0:HH:mm:ss} - waiting for next transaction..." -f (Get-Date)) -ForegroundColor DarkGray

function Write-PlainTrade {
    param([string]$Line)

    # [12:05:24] BUY  PE  BANKNIFTY...  @ Rs272.1 x 30  (cost ~ Rs8,163)  |  predict ...  |  balance Rs14,483
    if ($Line -match '^\[(?<t>[^\]]+)\]\s+BUY\s+(?<side>\w+)\s+(?<sym>\S+)\s+@\s+Rs(?<px>[\d.]+)\s+x\s+(?<qty>\d+).*balance\s+Rs(?<bal>[\d,]+)') {
        $sym = $Matches.sym
        $side = $Matches.side
        $px = $Matches.px
        $qty = $Matches.qty
        $bal = $Matches.bal
        $t = $Matches.t
        $pred = ""
        if ($Line -match 'Prediction\s+(\d+)%') { $pred = " Prediction: $($Matches[1])% Bank Nifty move." }
        elseif ($Line -match 'predict\s+([^|]+)') { $pred = " Prediction: $($Matches[1].Trim())." }
        Write-Host ""
        Write-Host ("[{0}] Bought {1} ({2}) at Rs{3} x {4}.{5} Balance Rs{6}." -f $t, $sym, $side, $px, $qty, $pred, $bal) -ForegroundColor Green
        return
    }

    # [12:05:27] SELL PE  BANKNIFTY...  @ Rs271.4  (held 2s, longer_flip)  |  gross -22  charges Rs67  net -89  |  balance Rs14,394
    if ($Line -match '^\[(?<t>[^\]]+)\]\s+SELL\s+(?<side>\w+)\s+(?<sym>\S+)\s+@\s+Rs(?<px>[\d.]+)\s+\((?<why>[^)]+)\).*gross\s+(?<g>[+\-\d.]+).*charges\s+Rs(?<c>[\d.]+).*net\s+(?<n>[+\-\d.]+).*balance\s+Rs(?<bal>[\d,]+)') {
        $t = $Matches.t
        $sym = $Matches.sym
        $side = $Matches.side
        $px = $Matches.px
        $why = $Matches.why
        $g = $Matches.g
        $c = $Matches.c
        $n = $Matches.n
        $bal = $Matches.bal
        $color = if ([double]$n -ge 0) { "Green" } else { "Yellow" }
        Write-Host ""
        Write-Host ("[{0}] Sold {1} ({2}) at Rs{3} ({4}). Gross {5}, charges Rs{6}, net {7}. Balance Rs{8}." -f $t, $sym, $side, $px, $why, $g, $c, $n, $bal) -ForegroundColor $color
        return
    }

    # Fallback if format drifts
    if ($Line -match '\]\s+BUY\s+') {
        Write-Host ""
        Write-Host $Line -ForegroundColor Green
    } elseif ($Line -match '\]\s+SELL\s+') {
        Write-Host ""
        Write-Host $Line -ForegroundColor Yellow
    }
}

while ($true) {
    if (Test-Path -LiteralPath $events) {
        $all = @(Get-Content -LiteralPath $events -Encoding UTF8 -ErrorAction SilentlyContinue)
        if ($all.Count -lt $offset) {
            # file rewritten/truncated
            $offset = $all.Count
        }
        if ($all.Count -gt $offset) {
            for ($i = $offset; $i -lt $all.Count; $i++) {
                $line = $all[$i]
                if ($line -match '\]\s+(BUY|SELL)\s+') {
                    # skip journal replay lines
                    if ($line -match '\|\s+replay\s+\|') { continue }
                    Write-PlainTrade -Line $line
                }
            }
            $offset = $all.Count
        }
    }
    Start-Sleep -Milliseconds $PollMs
}
