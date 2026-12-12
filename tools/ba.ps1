[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Position = 0)]
    [ValidateSet('setup', 'doctor', 'smoke', 'run', 'materialize', 'assets', 'clean')]
    [string]$Command = 'doctor',
    [Parameter(Position = 1)]
    [ValidateSet('base', 'research-dtr-r0', 'research-l10-r0', 'research-ue', 'android', 'device', 'export')]
    [string]$Profile = 'base',
    [string]$Python,
    [string]$Docker,
    [string]$EventInput,
    [string]$ResultOutput,
    [string]$CanaryManifest,
    [string]$CanaryOutput,
    [string]$RunId,
    [string]$RunSpec,
    [string]$RunQuestion,
    [string]$EvidenceBoundary,
    [string[]]$AssetInput,
    [string[]]$CacheInput,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Arguments
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$DtrActiveRoot = Join-Path $RepoRoot 'research/active/dtr-r0'
$L10ActiveRoot = Join-Path $RepoRoot 'research/active/l10-r0'
$LocalConfigPath = Join-Path $RepoRoot 'config/local.toml'

function Stop-Ba {
    param([string]$Code, [string]$Detail, [string]$Fix)
    Write-Output $Code
    Write-Output "profile: $Profile"
    Write-Output "detail: $Detail"
    Write-Output "fix: $Fix"
    exit 2
}

function Invoke-NativeChecked {
    param([string]$FilePath, [string[]]$NativeArguments)
    & $FilePath @NativeArguments
    if ($LASTEXITCODE -ne 0) {
        Stop-Ba 'BA_COMMAND_FAILED' "'$FilePath' exited with $LASTEXITCODE" "rerun the reported command after fixing its first error"
    }
}

function Read-LocalConfig {
    $values = @{}
    if (-not (Test-Path -LiteralPath $LocalConfigPath -PathType Leaf)) { return $values }
    foreach ($line in Get-Content -LiteralPath $LocalConfigPath) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith('#') -or $trimmed.StartsWith('[')) { continue }
        if ($trimmed -match '^([A-Za-z0-9_-]+)\s*=\s*"(.*)"\s*$') {
            $values[$Matches[1]] = $Matches[2]
        }
    }
    return $values
}

function Resolve-ConfiguredPath {
    param([string]$Explicit, [string]$ConfigKey, [string]$EnvironmentKey, [string]$Default)
    $local = Read-LocalConfig
    $value = $Explicit
    if ([string]::IsNullOrWhiteSpace($value) -and $local.ContainsKey($ConfigKey)) { $value = $local[$ConfigKey] }
    if ([string]::IsNullOrWhiteSpace($value)) { $value = [Environment]::GetEnvironmentVariable($EnvironmentKey) }
    if ([string]::IsNullOrWhiteSpace($value)) { $value = $Default }
    if ([string]::IsNullOrWhiteSpace($value)) { return $null }
    if ([System.IO.Path]::IsPathRooted($value)) { return [System.IO.Path]::GetFullPath($value) }
    return [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $value))
}

function Resolve-ResearchPython {
    $local = Read-LocalConfig
    $profileKey = if ($Profile -eq 'research-l10-r0') { 'l10_r0_python' } else { 'dtr_r0_python' }
    $profileEnvironment = if ($Profile -eq 'research-l10-r0') { 'BLINDASSIST_L10_R0_PYTHON' } else { 'BLINDASSIST_DTR_R0_PYTHON' }
    $candidate = $Python
    if ([string]::IsNullOrWhiteSpace($candidate) -and $local.ContainsKey($profileKey)) { $candidate = $local[$profileKey] }
    if ([string]::IsNullOrWhiteSpace($candidate)) { $candidate = [Environment]::GetEnvironmentVariable($profileEnvironment) }
    if ([string]::IsNullOrWhiteSpace($candidate) -and $local.ContainsKey('research_python')) { $candidate = $local['research_python'] }
    if ([string]::IsNullOrWhiteSpace($candidate)) { $candidate = $env:BLINDASSIST_RESEARCH_PYTHON }
    if (-not [string]::IsNullOrWhiteSpace($candidate)) {
        $candidate = Resolve-ConfiguredPath $candidate '__unused__' '__UNUSED__' ''
    }
    if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { return $candidate }
    $launcher = Get-Command 'blindassist-python.cmd' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($launcher) { return $launcher.Source }
    $pythonCommand = Get-Command 'python' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($pythonCommand) { return $pythonCommand.Source }
    return $candidate
}

function Resolve-ExportPython {
    $local = Read-LocalConfig
    $value = if ($local.ContainsKey('export_python')) { $local['export_python'] } else { '' }
    if ([string]::IsNullOrWhiteSpace($value)) { $value = $env:BLINDASSIST_EXPORT_PYTHON }
    if ([string]::IsNullOrWhiteSpace($value)) { $value = '.venv-export/Scripts/python.exe' }
    return Resolve-ConfiguredPath $value '__unused__' '__UNUSED__' $value
}

function Write-Selection {
    param([string]$ResearchPython, [string]$OutputPath)
    Write-Host "repo: $RepoRoot"
    if ($ResearchPython) { Write-Host "python: $ResearchPython" }
    if ($OutputPath) { Write-Host "output: $OutputPath" }
}

function Get-ResearchSelection {
    $selectedPython = Resolve-ResearchPython
    $selectedOutput = if ($Profile -eq 'research-l10-r0') {
        Resolve-ConfiguredPath '' 'l10_r0_output' 'BLINDASSIST_L10_R0_OUTPUT' 'artifacts.local/evidence/l10-r0'
    } else {
        Resolve-ConfiguredPath '' 'dtr_r0_output' 'BLINDASSIST_DTR_R0_OUTPUT' 'artifacts.local/evidence/dtr-r0'
    }
    return @{ Python = $selectedPython; Output = $selectedOutput }
}

function Invoke-DoctorBase {
    if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot '.git'))) {
        Stop-Ba 'BA_ENV_REPO_INVALID' "Git metadata is missing below $RepoRoot" 'open the command from a BlindAssist checkout or worktree'
    }
    Write-Output 'PASS base'
    Write-Output "repo: $RepoRoot"
    Write-Output "powershell: $($PSVersionTable.PSVersion)"
    Write-Output "git: $(& git --version)"
}

function Invoke-DoctorResearch {
    $selection = Get-ResearchSelection
    Write-Selection $selection.Python $selection.Output
    if (-not $selection.Python -or -not (Test-Path -LiteralPath $selection.Python -PathType Leaf)) {
        Stop-Ba 'BA_ENV_PYTHON_MISSING' "research Python is unavailable: $($selection.Python)" 'install Python 3.11+ or set research_python in config/local.toml'
    }
    $activeRoot = if ($Profile -eq 'research-l10-r0') { $L10ActiveRoot } else { $DtrActiveRoot }
    $requiredFiles = if ($Profile -eq 'research-l10-r0') {
        @('README.md', 'l10_r0.py', 'benchmark.py', 'artvideo_replay.py')
    } else {
        @(
            'README.md', 'dtr_r0.py', 'evaluate.py', 'generate_smoke.py',
            'real_observation_adapter.py', 'test_dtr_r0.py',
            'test_real_observation_adapter.py'
        )
    }
    foreach ($required in $requiredFiles) {
        if (-not (Test-Path -LiteralPath (Join-Path $activeRoot $required) -PathType Leaf)) {
            Stop-Ba 'BA_ENV_ACTIVE_ROUTE_INCOMPLETE' "missing $required below $activeRoot" "restore the tracked $Profile active route"
        }
    }
    $probe = 'import json,platform,sys; print(json.dumps(dict(python=platform.python_version(),supported=sys.version_info >= (3, 11))))'
    $probeOutput = @(& $selection.Python -c $probe 2>&1)
    if ($LASTEXITCODE -ne 0) {
        Stop-Ba 'BA_ENV_RESEARCH_IMPORT_FAILED' ($probeOutput -join ' ') 'install Python 3.11+ or set research_python in config/local.toml'
    }
    $runtimeLine = $probeOutput | ForEach-Object { $_.ToString() } | Where-Object { $_.TrimStart().StartsWith('{') } | Select-Object -Last 1
    if (-not $runtimeLine) {
        Stop-Ba 'BA_ENV_RESEARCH_PROBE_INVALID' ($probeOutput -join ' ') 'install Python 3.11+ or set research_python in config/local.toml'
    }
    $runtime = $runtimeLine | ConvertFrom-Json
    Write-Host "runtime: $($runtime | ConvertTo-Json -Compress)"
    if (-not $runtime.supported) {
        Stop-Ba 'BA_ENV_PYTHON_UNSUPPORTED' "Python $($runtime.python) is older than 3.11" 'install Python 3.11+ or set research_python in config/local.toml'
    }
    $gpuProbe = Join-Path $RepoRoot 'tools/probe_research_gpu.py'
    $gpuProbeOutput = @(& $selection.Python $gpuProbe '--profile' $Profile 2>&1)
    if ($LASTEXITCODE -ne 0) {
        Stop-Ba 'BA_ENV_RESEARCH_GPU_UNAVAILABLE' ($gpuProbeOutput -join ' ') "set $profileKey to the shared BlindAssist GPU launcher"
    }
    $gpuRuntimeLine = $gpuProbeOutput | ForEach-Object { $_.ToString() } | Where-Object { $_.TrimStart().StartsWith('{') } | Select-Object -Last 1
    if (-not $gpuRuntimeLine) {
        Stop-Ba 'BA_ENV_RESEARCH_GPU_PROBE_INVALID' ($gpuProbeOutput -join ' ') "run $($selection.Python) tools/probe_research_gpu.py --profile $Profile"
    }
    $gpuRuntime = $gpuRuntimeLine | ConvertFrom-Json
    if ($gpuRuntime.status -ne 'PASS') {
        Stop-Ba 'BA_ENV_RESEARCH_GPU_PROBE_FAILED' ($gpuRuntimeLine) 'repair the shared GPU runtime before launching GPU-capable work'
    }
    Write-Host "gpu_runtime: $gpuRuntimeLine"
    Write-Host "PASS $Profile"
    return $selection
}

function Invoke-DoctorAndroid {
    $gradle = Join-Path $RepoRoot 'scripts/run_android_gradle.ps1'
    & $gradle -PreflightOnly -RequireDevice:($Profile -eq 'device')
    if ($LASTEXITCODE -ne 0) {
        $code = if ($Profile -eq 'device') { 'BA_ENV_DEVICE_UNAVAILABLE' } else { 'BA_ENV_ANDROID_UNAVAILABLE' }
        Stop-Ba $code 'Android preflight failed' "pwsh -NoProfile -File tools/ba.ps1 doctor $Profile"
    }
    Write-Output "PASS $Profile"
}

function Invoke-DoctorExport {
    $selected = Resolve-ExportPython
    Write-Output "repo: $RepoRoot"
    Write-Output "python: $selected"
    if (-not (Test-Path -LiteralPath $selected -PathType Leaf)) {
        Stop-Ba 'BA_ENV_EXPORT_PYTHON_MISSING' "export Python is unavailable: $selected" 'pwsh -NoProfile -File tools/ba.ps1 setup export'
    }
    & $selected -c 'import ai_edge_litert, onnx, onnxruntime, tensorflow, ultralytics; print("PASS export imports")'
    if ($LASTEXITCODE -ne 0) {
        Stop-Ba 'BA_ENV_EXPORT_IMPORT_FAILED' 'one or more export packages are unavailable' 'pwsh -NoProfile -File tools/ba.ps1 setup export'
    }
}

function Invoke-Setup {
    switch ($Profile) {
        'base' { Invoke-DoctorBase }
        'research-dtr-r0' { Invoke-DoctorResearch | Out-Null }
        'research-l10-r0' { Invoke-DoctorResearch | Out-Null }
        'android' { Invoke-DoctorAndroid }
        'device' { Invoke-DoctorAndroid }
        'export' {
            $uv = Get-Command uv -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $uv) { Stop-Ba 'BA_ENV_UV_MISSING' 'uv was not found' 'install uv, then rerun setup export' }
            $venv = Join-Path $RepoRoot '.venv-export'
            if (-not (Test-Path -LiteralPath (Join-Path $venv 'Scripts/python.exe'))) {
                Invoke-NativeChecked $uv.Source @('venv', $venv, '--python', '3.12')
            }
            Invoke-NativeChecked $uv.Source @('pip', 'install', '--python', (Join-Path $venv 'Scripts/python.exe'), '-r', (Join-Path $RepoRoot 'requirements-export.txt'))
            Invoke-DoctorExport
        }
    }
}

function Invoke-Doctor {
    switch ($Profile) {
        'base' { Invoke-DoctorBase }
        'research-dtr-r0' { Invoke-DoctorResearch | Out-Null }
        'research-l10-r0' { Invoke-DoctorResearch | Out-Null }
        'android' { Invoke-DoctorAndroid }
        'device' { Invoke-DoctorAndroid }
        'export' { Invoke-DoctorExport }
    }
}

function Invoke-Smoke {
    $selection = Invoke-DoctorResearch
    if ($Profile -eq 'research-dtr-r0') {
        Invoke-NativeChecked $selection.Python @('-m', 'unittest', 'discover', '-s', $DtrActiveRoot, '-p', 'test_*.py')
        return
    }
    if ($Profile -eq 'research-l10-r0') {
        Invoke-NativeChecked $selection.Python @((Join-Path $L10ActiveRoot 'benchmark.py'), '--episodes', '25')
        return
    }
    Stop-Ba 'BA_USAGE' 'smoke is defined only for research profiles' 'choose research-dtr-r0 or research-l10-r0'
}

function ConvertTo-StableId {
    param([string]$Value)
    $stable = ($Value.ToLowerInvariant() -replace '[^a-z0-9]+', '-').Trim('-')
    if ([string]::IsNullOrWhiteSpace($stable)) {
        Stop-Ba 'BA_USAGE' "value cannot form a stable id: $Value" 'use letters, numbers, dots, underscores, or hyphens'
    }
    return $stable
}

function ConvertTo-AliasValue {
    param([string]$Value, [string]$Label)
    $parts = $Value -split '=', 2
    if ($parts.Count -ne 2 -or [string]::IsNullOrWhiteSpace($parts[0]) -or [string]::IsNullOrWhiteSpace($parts[1])) {
        Stop-Ba 'BA_USAGE' "$Label must use alias=value: $Value" "pass -$Label alias=value"
    }
    return @{ Alias = $parts[0]; Value = $parts[1] }
}

function Invoke-GovernedResearchRun {
    param(
        [hashtable]$Selection,
        [string[]]$NativeArguments,
        [object[]]$Inputs,
        [string]$Question,
        [string]$Boundary,
        [string]$Route,
        [string]$Evaluator
    )
    $artifactRoot = Join-Path $RepoRoot 'artifacts.local'
    $effectiveRunId = $RunId
    if ([string]::IsNullOrWhiteSpace($effectiveRunId)) {
        $effectiveRunId = "$Route-$([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))-$([Guid]::NewGuid().ToString('N').Substring(0, 8))"
    }
    $stableRunId = ConvertTo-StableId $effectiveRunId
    $effectiveQuestion = if ([string]::IsNullOrWhiteSpace($RunQuestion)) { $Question } else { $RunQuestion }
    $effectiveBoundary = if ([string]::IsNullOrWhiteSpace($EvidenceBoundary)) { $Boundary } else { $EvidenceBoundary }
    $resultPath = if ([string]::IsNullOrWhiteSpace($ResultOutput)) {
        Join-Path $artifactRoot "evidence/resource-fabric/experiments/$Route/$stableRunId/result.json"
    } else {
        Resolve-ConfiguredPath $ResultOutput '__unused__' '__UNUSED__' ''
    }
    $declaredInputs = @($Inputs)
    foreach ($value in @($AssetInput)) {
        $pair = ConvertTo-AliasValue $value 'AssetInput'
        $declaredInputs += @{
            alias = $pair.Alias
            asset = $pair.Value
            purpose = 'declared-master-asset-input'
        }
    }
    $declaredCaches = @()
    foreach ($value in @($CacheInput)) {
        $pair = ConvertTo-AliasValue $value 'CacheInput'
        $declaredCaches += @{
            alias = $pair.Alias
            cache_key = $pair.Value
            purpose = 'declared-shared-cache-input'
        }
    }
    $commandLine = @($Selection.Python) + @($NativeArguments | ForEach-Object {
        if ($_ -eq '__BA_RESULT_OUTPUT__') { '{{output:result}}' } else { $_ }
    })
    $spec = [ordered]@{
        schema = 'blindassist-asset-run-v1'
        id = $effectiveRunId
        route = $Route
        question = $effectiveQuestion
        evaluator = $Evaluator
        evidence_boundary = $effectiveBoundary
        command = $commandLine
        inputs = $declaredInputs
        cache_inputs = $declaredCaches
        outputs = @(@{
            alias = 'result'
            path = $resultPath
            role = 'result'
            required = $true
        })
        result_output = 'result'
        cache_outputs = @()
        parameters = @{
            profile = $Profile
            forwarded_arguments = @($Arguments | Where-Object { $_ -ne '--' })
        }
    }
    $temporaryRoot = Join-Path $artifactRoot "tmp/asset-runs/$([Guid]::NewGuid().ToString('N'))"
    $specPath = Join-Path $temporaryRoot 'run.json'
    $runtime = Join-Path $RepoRoot 'tools/data/asset_runtime.py'
    $runtimeExit = 2
    try {
        [IO.Directory]::CreateDirectory($temporaryRoot) | Out-Null
        [IO.File]::WriteAllText(
            $specPath,
            (($spec | ConvertTo-Json -Depth 12) + [Environment]::NewLine),
            [Text.UTF8Encoding]::new($false)
        )
        & $Selection.Python $runtime 'run' '--spec' $specPath '--repo-root' $RepoRoot '--artifact-root' $artifactRoot
        $runtimeExit = $LASTEXITCODE
    } finally {
        if (Test-Path -LiteralPath $temporaryRoot) {
            Remove-Item -LiteralPath $temporaryRoot -Recurse -Force
        }
        if (Test-Path -LiteralPath $temporaryRoot) {
            Stop-Ba 'BA_ASSET_RUN_CLEANUP_FAILED' "temporary run spec remains: $temporaryRoot" 'close the process holding the temporary run directory and remove it'
        }
    }
    if ($runtimeExit -ne 0) { exit $runtimeExit }
}

function Invoke-Run {
    $forward = @($Arguments | Where-Object { $_ -ne '--' })
    switch ($Profile) {
        'research-ue' {
            $selected = Resolve-ResearchPython
            if ($RunSpec) {
                $resolvedSpec = Resolve-ConfiguredPath $RunSpec '__unused__' '__UNUSED__' ''
                Invoke-NativeChecked $selected @((Join-Path $RepoRoot 'tools/data/asset_runtime.py'), 'run', '--spec', $resolvedSpec, '--require-ue-reuse')
            } else {
                $native = @((Join-Path $RepoRoot 'tools/data/ue_reuse_run.py'), 'run')
                if ($RunId) { $native += @('--run-id', $RunId) }
                Invoke-NativeChecked $selected $native
            }
        }
        'research-dtr-r0' {
            $selection = Invoke-DoctorResearch
            if ([string]::IsNullOrWhiteSpace($EventInput)) {
                Stop-Ba 'BA_USAGE' 'DTR-R0 run needs -EventInput' 'tools/ba.ps1 run research-dtr-r0 -EventInput <events.jsonl> -ResultOutput <result.json>'
            }
            $resolvedInput = Resolve-ConfiguredPath $EventInput '__unused__' '__UNUSED__' ''
            $evaluationArguments = @(
                (Join-Path $DtrActiveRoot 'evaluate.py'),
                '--input', '{{input:event-input}}',
                '--output', '__BA_RESULT_OUTPUT__'
            ) + $forward
            Invoke-GovernedResearchRun `
                -Selection $selection `
                -NativeArguments $evaluationArguments `
                -Inputs @(@{ alias = 'event-input'; path = $resolvedInput; purpose = 'dtr-event-stream' }) `
                -Question 'Can DTR-R0 pass the declared event stream under its frozen Development contract?' `
                -Boundary 'Development/mechanism evidence only; no deployment safety, source-disjoint confirmation, or user-benefit claim.' `
                -Route 'dtr-r0' `
                -Evaluator 'research/active/dtr-r0/evaluate.py'
        }
        'research-l10-r0' {
            $selection = Invoke-DoctorResearch
            $benchmarkArguments = @(
                (Join-Path $L10ActiveRoot 'benchmark.py'),
                '--output', '__BA_RESULT_OUTPUT__'
            ) + $forward
            Invoke-GovernedResearchRun `
                -Selection $selection `
                -NativeArguments $benchmarkArguments `
                -Inputs @() `
                -Question 'Can L10-R0 pass its declared Development benchmark?' `
                -Boundary 'Development geometry/action evidence only; no portal ownership, access, arrival, safety, or user-benefit claim.' `
                -Route 'l10-r0' `
                -Evaluator 'research/active/l10-r0/benchmark.py'
        }
        'android' { & (Join-Path $RepoRoot 'scripts/run_android_gradle.ps1') @forward; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
        'device' { & (Join-Path $RepoRoot 'scripts/run_android_gradle.ps1') -RequireDevice @forward; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
        'export' {
            Invoke-DoctorExport
            if ($forward.Count -lt 1) { Stop-Ba 'BA_USAGE' 'export run needs a script and its arguments' 'tools/ba.ps1 run export -- <script> <arguments>' }
            $selected = Resolve-ExportPython
            Invoke-NativeChecked $selected $forward
        }
        default { Stop-Ba 'BA_USAGE' 'base has no run target' 'choose a research, android, device, or export profile' }
    }
}

function Invoke-Materialize {
    if ($Profile -ne 'research-dtr-r0') {
        Stop-Ba 'BA_USAGE' 'materialize is currently defined only for research-dtr-r0' 'choose the research-dtr-r0 profile'
    }
    $selection = Invoke-DoctorResearch
    if ([string]::IsNullOrWhiteSpace($CanaryManifest) -or [string]::IsNullOrWhiteSpace($CanaryOutput)) {
        Stop-Ba 'BA_USAGE' 'real-input materialization needs -CanaryManifest and -CanaryOutput' 'tools/ba.ps1 materialize research-dtr-r0 -CanaryManifest <manifest.json> -CanaryOutput <ignored-output-dir>'
    }
    $resolvedManifest = Resolve-ConfiguredPath $CanaryManifest '__unused__' '__UNUSED__' ''
    $resolvedOutput = Resolve-ConfiguredPath $CanaryOutput '__unused__' '__UNUSED__' ''
    $adapterArguments = @(
        (Join-Path $DtrActiveRoot 'real_observation_adapter.py'),
        '--manifest', $resolvedManifest,
        '--output-dir', $resolvedOutput,
        '--sample-hz', '5.0'
    )
            Invoke-NativeChecked $selection.Python $adapterArguments
}

function Invoke-Assets {
    if ($Profile -ne 'base') {
        Stop-Ba 'BA_USAGE' 'asset maintenance uses the base profile' 'tools/ba.ps1 assets base'
    }
    # The catalog only needs the standard library, not the optional export venv.
    $pythonCommand = Get-Command 'python' -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pythonCommand) {
        $pythonCommand = Get-Command 'blindassist-python.cmd' -ErrorAction SilentlyContinue | Select-Object -First 1
    }
    if (-not $pythonCommand) {
        Stop-Ba 'BA_ENV_PYTHON_MISSING' 'Python is unavailable for asset maintenance' 'install Python 3.11+ or add it to PATH'
    }
    $catalog = Join-Path $RepoRoot 'tools/data/asset_catalog.py'
    $artifactRoot = Join-Path $RepoRoot 'artifacts.local'
    $policy = Join-Path $RepoRoot 'data/asset-management-policy.json'
    $action = 'reconcile'
    if ($Arguments.Count -eq 1 -and $Arguments[0] -ceq '--full') {
        $action = 'discover'
        $Arguments = @()
    }
    for ($i = 0; $i -lt $Arguments.Count; $i += 2) {
        if ($Arguments[$i] -cne '--path' -or [string]::IsNullOrWhiteSpace($Arguments[$i + 1]) -or
            $Arguments[$i + 1].StartsWith('-')) {
            Stop-Ba 'BA_USAGE' 'expected --full or repeated --path <asset>' 'pwsh -File tools/ba.ps1 assets base --path artifacts.local/models/<name>'
        }
    }
    $catalogArguments = @($catalog, $action, '--artifact-root', $artifactRoot, '--policy', $policy, '--repo-root', $RepoRoot)
    Invoke-NativeChecked $pythonCommand.Source ($catalogArguments + [string[]]$Arguments)
}

function Invoke-Clean {
    $target = switch ($Profile) {
        'export' { Join-Path $RepoRoot '.venv-export' }
        default { $null }
    }
    if (-not $target) {
        Stop-Ba 'BA_CLEAN_REFUSED' "$Profile has no profile-owned disposable environment" 'clean only export'
    }
    $resolvedParent = (Resolve-Path -LiteralPath (Split-Path -Parent $target)).Path
    if (-not $target.StartsWith($resolvedParent + '\', [StringComparison]::OrdinalIgnoreCase)) {
        Stop-Ba 'BA_CLEAN_REFUSED' "target escaped its owned parent: $target" 'inspect the profile configuration'
    }
    if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force }
    if (Test-Path -LiteralPath $target) { Stop-Ba 'BA_CLEAN_FAILED' "target remains: $target" 'close processes using the profile environment and retry' }
    Write-Output "PASS cleaned $target"
}

try {
    switch ($Command) {
        'setup' { Invoke-Setup }
        'doctor' { Invoke-Doctor }
        'smoke' { Invoke-Smoke }
        'run' { Invoke-Run }
        'materialize' { Invoke-Materialize }
        'assets' { Invoke-Assets }
        'clean' { Invoke-Clean }
    }
} catch {
    Stop-Ba 'BA_INTERNAL_ERROR' $_.Exception.Message 'fix the first reported project entrypoint error and rerun the same command'
}
