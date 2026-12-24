param(
    [Parameter(Mandatory=$true)][string]$Config,
    [int]$WorldSize = 2
)

$jobs = @()
for ($rank = 0; $rank -lt $WorldSize; $rank++) {
    $env:WORLD_SIZE = "$WorldSize"
    $env:RANK = "$rank"
    $env:LOCAL_RANK = "$rank"
    $jobs += Start-Process dotnet -ArgumentList "run --project src/FrontierForge -- train --config `"$Config`"" -PassThru -NoNewWindow
}
$jobs | ForEach-Object { $_.WaitForExit() }
