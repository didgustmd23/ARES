# 채택 정책을 MuJoCo에서 실행해 PhysX 표준 기록과 같은 8개 기록(직진 4, 회전 2, 걷기·정지 반복 2)을 만든다.
# 사용법 (C:\ARES에서, 사용자 실행):
#   .\scripts\record_mujoco_suite.ps1 [-OutDir <저장 폴더>] [-Policy <policy.pt>]
# 저장 폴더 기본값: logs\rsl_rl\ARES_h1_walk\sim2sim_mujoco_v52s43
# 파일 이름은 compare_gait_records.py가 읽는 표준 이름(…_physx.csv)을 그대로 쓴다.
# 물리엔진이 MuJoCo라는 정보는 각 CSV 옆 .meta.json(engine: mujoco)에 남는다.
param(
    [string]$OutDir = "sim2sim_mujoco_v52s43",
    [string]$Policy = ""
)

# 상대 이름이면 표준 학습 로그 폴더 아래에 만든다.
if (-not [IO.Path]::IsPathRooted($OutDir)) { $OutDir = Join-Path "logs\rsl_rl\ARES_h1_walk" $OutDir }
New-Item -ItemType Directory -Force $OutDir | Out-Null

# 정책을 지정하지 않으면 실행기 기본값(채택 v52 s43 exported\policy.pt)을 쓴다.
$policyArgs = @()
if ($Policy -ne "") { $policyArgs = @("--policy", $Policy) }
Write-Host "[MuJoCo 기록] 저장 $OutDir"

# (전진 속도, 회전 속도, seed, 파일 이름). record_gait_suite.ps1 -Turn과 같은 조건이다.
$cases = @(
    @("0.8", "0.0", 42, "gait_fixed_0p8_physx.csv"),
    @("0.8", "0.0", 43, "gait_fixed_0p8_physx_seed43.csv"),
    @("0.6", "0.0", 42, "gait_fixed_0p6_physx.csv"),
    @("1.0", "0.0", 42, "gait_fixed_1p0_physx.csv"),
    @("0.8", "0.3", 42, "gait_turn_left_0p3_physx.csv"),
    @("0.8", "-0.3", 42, "gait_turn_right_0p3_physx.csv")
)

foreach ($c in $cases) {
    Write-Host "[MuJoCo 기록] 전진 $($c[0]) m/s, 회전 $($c[1]) rad/s, seed $($c[2]) -> $($c[3])"
    C:\isaacsim\python.bat .\scripts\sim2sim_mujoco.py @policyArgs `
        --seed $c[2] --fixed_lin_vel_x $c[0] --fixed_lin_vel_y 0.0 --fixed_ang_vel_z $c[1] `
        --output (Join-Path $OutDir $c[3])
    if ($LASTEXITCODE -ne 0) { throw "기록 실패: $($c[3])" }
}

# 걷기 5초 → 정지 5초 반복, 3000스텝(60초), 기록용 에피소드 70초(record_gait_suite.ps1 -Stand와 같음)
$standCases = @(
    @(42, "gait_stand_cycle_0p8_physx.csv"),
    @(43, "gait_stand_cycle_0p8_physx_seed43.csv")
)
foreach ($c in $standCases) {
    Write-Host "[MuJoCo 기록] 걷기 0.8 m/s 5초 / 정지 5초 반복, seed $($c[0]) -> $($c[1])"
    C:\isaacsim\python.bat .\scripts\sim2sim_mujoco.py @policyArgs `
        --seed $c[0] --fixed_lin_vel_x 0.8 --fixed_lin_vel_y 0.0 --fixed_ang_vel_z 0.0 `
        --stand_cycle 5 5 --max_steps 3000 --episode_length_s 70 `
        --output (Join-Path $OutDir $c[1])
    if ($LASTEXITCODE -ne 0) { throw "기록 실패: $($c[1])" }
}
Write-Host "[MuJoCo 기록] 완료: $OutDir"
