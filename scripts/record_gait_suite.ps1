# 학습 실행 하나에 대해 표준 보행 기록(직진 4종, 선택 시 회전 2종)을 차례로 만든다.
# 사용법 (C:\ARES에서):
#   .\scripts\record_gait_suite.ps1 -Task ARES-H1-Walk-Speed-Range-v0 -RunDir <실행 폴더> [-Checkpoint model_4496.pt] [-Turn] [-Stand] [-StandOnly] [-OutDir <저장 폴더>]
# RunDir은 logs\rsl_rl\ARES_h1_walk 아래 폴더 이름이나 전체 경로다. Checkpoint를 빼면 번호가 가장 큰 model_*.pt를 쓴다.
# -Stand: 0.8 m/s 걷기 5초 → 정지 5초를 60초 동안 반복하는 기록 2종(seed 42·43)을 추가한다.
# -StandOnly: 직진·회전 기록 없이 걷기·정지 반복 기록만 만든다.
# OutDir을 주면 기록을 실행 폴더 대신 그 폴더(logs\rsl_rl\ARES_h1_walk 아래 이름 또는 전체 경로)에 저장한다. 평가 전용 Task로 기록할 때 원래 기록을 덮어쓰지 않게 한다.
param(
    [Parameter(Mandatory = $true)][string]$Task,
    [Parameter(Mandatory = $true)][string]$RunDir,
    [string]$Checkpoint = "",
    [string]$OutDir = "",
    [switch]$Turn,
    [switch]$Stand,
    [switch]$StandOnly
)

# 폴더 이름만 주면 표준 학습 로그 폴더 아래에서 찾는다.
if (-not (Test-Path $RunDir)) { $RunDir = Join-Path "logs\rsl_rl\ARES_h1_walk" $RunDir }
if (-not (Test-Path $RunDir)) { throw "실행 폴더가 없습니다: $RunDir" }

# 체크포인트를 지정하지 않으면 마지막 모델을 고른다.
if ($Checkpoint -eq "") {
    $Checkpoint = (Get-ChildItem $RunDir -Filter "model_*.pt" |
        Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1).Name
}
$model = Join-Path $RunDir $Checkpoint
if (-not (Test-Path $model)) { throw "체크포인트가 없습니다: $model" }
# 저장 폴더를 정한다. 지정하지 않으면 실행 폴더에 저장한다.
if ($OutDir -eq "") { $OutDir = $RunDir }
elseif (-not [IO.Path]::IsPathRooted($OutDir)) { $OutDir = Join-Path "logs\rsl_rl\ARES_h1_walk" $OutDir }
New-Item -ItemType Directory -Force $OutDir | Out-Null
Write-Host "[기록] Task $Task, 모델 $model, 저장 $OutDir"

# (전진 속도, 회전 속도, 기록 seed, 파일 이름). compare_gait_records.py가 같은 이름을 읽는다.
$cases = @(
    @("0.8", "0.0", 42, "gait_fixed_0p8_physx.csv"),
    @("0.8", "0.0", 43, "gait_fixed_0p8_physx_seed43.csv"),
    @("0.6", "0.0", 42, "gait_fixed_0p6_physx.csv"),
    @("1.0", "0.0", 42, "gait_fixed_1p0_physx.csv")
)
# 정지 기록만 원하면 직진·회전 기록 목록을 비운다.
if ($StandOnly) {
    $Stand = $true
    $cases = @()
}
elseif ($Turn) {
    $cases += , @("0.8", "0.3", 42, "gait_turn_left_0p3_physx.csv")
    $cases += , @("0.8", "-0.3", 42, "gait_turn_right_0p3_physx.csv")
}

foreach ($c in $cases) {
    Write-Host "[기록] 전진 $($c[0]) m/s, 회전 $($c[1]) rad/s, seed $($c[2]) -> $($c[3])"
    C:\isaacsim\python.bat .\scripts\record_h1_gait.py --task $Task --checkpoint $model `
        --seed $c[2] --fixed_lin_vel_x $c[0] --fixed_lin_vel_y 0.0 --fixed_ang_vel_z $c[1] `
        --output (Join-Path $OutDir $c[3]) physics=isaacsim_physx
    if ($LASTEXITCODE -ne 0) { throw "기록 실패: $($c[3])" }
}

# 걷기·정지 반복 기록 (기록 seed, 파일 이름). 3000스텝(60초)에 정지가 6번 들어가고, 기록 끝에서 잘리는 마지막 정지를 뺀 5번을 분석한다.
# 학습 에피소드 길이(20초)로는 20초마다 시간 초과 리셋이 나므로, 이 기록에만 에피소드 길이를 70초로 늘린다.
if ($Stand) {
    $standCases = @(
        @(42, "gait_stand_cycle_0p8_physx.csv"),
        @(43, "gait_stand_cycle_0p8_physx_seed43.csv")
    )
    foreach ($c in $standCases) {
        Write-Host "[기록] 걷기 0.8 m/s 5초 / 정지 5초 반복, seed $($c[0]) -> $($c[1])"
        C:\isaacsim\python.bat .\scripts\record_h1_gait.py --task $Task --checkpoint $model `
            --seed $c[0] --fixed_lin_vel_x 0.8 --fixed_lin_vel_y 0.0 --fixed_ang_vel_z 0.0 `
            --stand_cycle 5 5 --max_steps 3000 --episode_length_s 70 `
            --output (Join-Path $OutDir $c[1]) physics=isaacsim_physx
        if ($LASTEXITCODE -ne 0) { throw "기록 실패: $($c[1])" }
    }
}
Write-Host "[기록] 완료: $OutDir"
