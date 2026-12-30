# 본 계산 입력 초안 (`cases/`)

`PLAN.md`의 결정을 반영한 solver.xml 초안이다. **고치지 않은 표준 빌드**(upstream 5977d9d, 클러스터 `SVMP_VERSION=2026-12`)를 기준으로 했고
(FSI `2_fsi`만 같은 소스를 PETSc로 빌드한 `SVMP_VERSION=2026-12-petsc`, 아래 실행의 PETSc 빌드),
우회 방법은 `checks/prestrain_tube/README.md`와 같다. 값을 바꿀 곳은 XML 안에 `수정:` 주석으로 표시했다.

설정 정리 그림(경계조건, 입구 파형, RCR, MULF prestrain)은 `../figures/`, 같은 내용의 슬라이드는 `../docs/graft_fsi_setup.pptx`에 있다
(그림은 `scripts/make_figures.py`로 만든다).

| 폴더 | 내용 |
|---|---|
| `inflow/` | 입구 유량 `inlet_flow.dat`와 요약 `inflow_summary.txt` (`scripts/make_inflow.py`로 만듦) |
| `v1_poiseuille/` | 검증 1: 강체벽 정상 유동 0.45 mL/s. WSS 해석해 7.30 Pa |
| `calib/` | E\* 보정: 균일 관 MULF(`1_prestrain`) → 109→156 mmHg 팽창(`2_inflate`) |
| `v3_rigid_pulsatile/` | 검증 3: 강체벽 맥동 유동 + RCR. graft 중앙 압력 109/156 mmHg 확인 |
| `A_host/`, `B_cm/`, `C_st/` | 본 계산. `1_prestrain`(MULF Step A, 고체 단독) → `2_fsi`(Step B, FSI. 지금은 작동 확인용 2주기, 1주기는 버림) |

세 케이스는 graft(DOMAIN_ID 2)의 E\*만 다르다.

**선형해법**: 클러스터 빌드(trilinos 구성, Trilinos 16.0.0)용이다. 로컬에서는 고치지 않은 표준 코드 + Trilinos 18로 level 1.0 mesh, 4코어로 확인했다.
Trilinos 버전에 따라 동작이 다를 수 있어 trilinos는 유체에만 쓰고, 고체는 Trilinos와 상관없는 fsils로 둔다.
FSI는 Trilinos·fsils로 쓸 만한 것이 없어 PETSc 구성 빌드(`SVMP_VERSION=2026-12-petsc`, 아래 실행)로 돌린다.

| 방정식 | LS | 로컬 확인 |
|---|---|---|
| struct (Step A, calib) | fsils GMRES 1e-6, 재시작 2,000 × Krylov 250 | 1,000–3,000회/해로 1e-6 수렴(1 step 223 s). Newton 잔차는 `trilinos-ml`과 같음 |
| 유체 (v1, v3) | `trilinos-ilut`, GMRES 1e-4, 최대 1,000회 | v1 3 step: 52–77회/해 |
| FSI (`2_fsi`) | PETSc GMRES 1e-4, 최대 600회, ASM(overlap 1) + 부분영역 MUMPS LU(`petscrc`). **PETSc 빌드** | 짧은 관 16분할: 42–52회/해, Newton 3회에 −61 dB |
| FSI 대안(주석) | fsils GMRES 1e-4, 재시작 10 × Krylov 250(최대 2,500회). 기존 빌드로 돈다 | 줄지만 느림: 전체 mesh 2,500회/해에 잔차 약 5e-3, Newton 반복당 약 7.5분. 짧은 관 502회/해에 7e-2, Newton 3회에 −15 dB |
| mesh | fsils CG 1e-8 | |

- 표준 코드의 `trilinos-ilut`·`trilinos-ilu`·`trilinos-riluk0/1`은 fill·drop 값을 Schwarz 파라미터 목록 맨 위에 둔다. Ifpack2는 안쪽 ILU에
  `schwarz: inner preconditioner parameters` sublist만 넘기므로 이 값들은 무시되고 ILU가 기본값으로 돈다
  (`trilinos_impl.cpp` `setPreconditioner`, Ifpack2 `AdditiveSchwarz::innerPrecParams`). 유체는 이것으로 되지만 고체·FSI는 안 된다
- 고체: `trilinos-ilut`·`riluk0`는 2,000회에도 잔차가 그대로였다(클러스터 Step A 로그도 같음). `trilinos-ml`은 로컬 Trilinos 18에서 670–1,000회/해로 수렴했지만,
  클러스터 Trilinos 16의 MueLu는 표준 코드의 내장 설정 중 `aggregation: strength-of-connection: measure`를 모르는 파라미터로 거부해 시작하자마자 멈춘다
- FSI에서 `trilinos-ml`은 발산한다(Trilinos 16에서는 위와 같이 시작도 못 한다). `trilinos-ml`은 실행 폴더에 `mueluOptions.xml`이 있으면 그 파일로 전처리를 만든다. 이 파일로 ILUT(fill 2, drop 1e-2)이나
  RILUK(1)을 제대로 넘기면 짧은 관(3 mm) FSI는 120–180회/해로 수렴했지만, 전체 mesh에서는 ILU에 zero pivot이 생겨(NaN) 쓸 수 없었다.
  부분영역 정확 LU(KLU2)는 고체에서 65–112회/해로 수렴했지만 분해가 4코어에서 해마다 7분이 걸렸다
- fsils(`trilinos-diagonal`과 잔차가 같다)는 FSI에서 줄기는 하지만 느리다(클러스터 3000 step에 1주 넘게 걸린다고 추정했다). 그래서 FSI는 PETSc로 돌리고 fsils 블록은 주석으로 남겼다.
  fsils GMRES의 `Max_iterations`는 재시작 횟수이고, 로그의 LS dB는 마지막 재시작 한 번의 감소량이다.
  전체 감소량은 첫 괄호의 네 번째 열(`R/Ri`)이다. 2,500회에 닿으면 `has not converged` 경고가 나지만 Newton은 계속 줄어든다
- FSI PETSc 확인은 로컬 Ubuntu PETSc 3.19(MUMPS 5.6, OpenBLAS)와 표준 코드로 했다. 짧은 관(3 mm, level 1.0 mesh) 16분할에서 GMRES 42–52회/해,
  Newton 1-3에서 Ri/R1 8.4e-4였다. 4분할과 전체 mesh는 부분영역 LU가 커서 로컬 메모리(15 GB)를 넘었다. 분할이 많을수록 부분영역이 작아져 메모리가 준다.
  전체 mesh 64분할 반복 수는 클러스터 첫 실행에서 확인한다(로그 오른쪽 `lsIt`가 600이면 최대 반복에 닿은 것이다)
- MUMPS 순서(ordering)는 PORD로 고정한다(`petscrc`의 `..._mat_mumps_icntl_7 4`). svMultiPhysics 실행 파일이 자체 METIS 5.2.1의 내부 함수
  (`libmetis__*`, `gk_*`)를 동적 심볼로 내보내서, 클러스터 PETSc 빌드의 MUMPS가 부르는 METIS(5.1.0) 호출이 이쪽으로 섞여 들어간다.
  클러스터 첫 FSI(2026-12-16)는 시작 7초 만에 PETSc SEGV(`double free or corruption`)로 멈췄고, 이것이 원인으로 보인다.
  로컬 Ubuntu MUMPS는 METIS 없이 빌드되어 자동으로 PORD를 골랐으므로, PORD 고정은 로컬에서 확인한 설정과 같다
- 고체·유체 LS 바로 아래에는 PETSc 블록이 주석으로 있다. FSI는 반대로 PETSc가 켜져 있고 fsils가 주석이다.
  옵션은 같은 폴더의 `petscrc`에 있다(PETSc는 시작할 때 현재 폴더의 `.petscrc`와 `petscrc`를 둘 다 읽는다. 점으로 시작하는 숨김 파일은
  Windows나 업로드 도구에서 빠지기 쉬워 점 없는 이름을 쓴다. 표준 빌드는 XML의 `<Configuration_file>`을 PETSc에 넘기지 않는다. `PETSC_OPTIONS` 환경변수도 된다).
  FSI 행렬은 고체 절점의 압력 행이 비어 있어 PETSc는 MUMPS `icntl_24`가 필요하다. RCR 결합항은 모든 해법에 들어간다
- 클러스터에서 처음 돌릴 때 로그 오른쪽 `[lsIt dB %t]`를 본다. trilinos LS가 최대 반복에 닿거나 `has not converged`가 나오면 해가 틀린 것이다(솔버는 그래도 정상 종료한다)

## mesh

입력은 `studies/graft_fsi_full/mesh/base`를 상대 경로로 읽는다(케이스 단계 폴더에서 `../../../mesh/base`, `v1`·`v3`에서 `../../mesh/base`).

```bash
cd studies/graft_fsi_full
python scripts/make_mesh.py mesh/base
```

level 1.0 기준 고체 81,480 절점 / 69,600 hex(DOMAIN_ID 1/2/3), 유체 209,811 절점이다. 다른 곳에 두면 XML의 `mesh/base` 경로를 바꾼다.
`Domain_file_path`는 고체 vtu 자체(셀 배열 `DOMAIN_ID`)를 가리킨다. coarse C_st에서 영역이 나뉜 것을 확인했다(Step A 후 det F0 평균 host 1.0159, graft 1.0024).
같은 내용의 `solid/domain_id.dat`(HANDOFF_3 방식)도 만들어지므로 그 경로로 바꿔도 된다.
폴더를 복사해 여러 번 돌릴 때(예: `calib` → `calib_st`)는 `cases/` 바로 아래에 두어야 상대 경로가 맞는다.

## 순서

1. mesh 생성
2. `v1_poiseuille`: 벽 WSS가 7.30 Pa 대비 2% 이내인지 본다(양끝 연장 구간 제외, z 2–16 mm)
3. `calib`: 재료마다 E\*를 맞춘다(아래)
4. `v3_rigid_pulsatile`: 3주기째 graft 중앙(z = 9 mm) 압력이 109/156 mmHg인지 본다. 벗어나면 RCR을 고친다(아래)
5. 맞춘 E\*와 RCR을 `A_host`, `B_cm`, `C_st`에 넣는다
6. 케이스마다 `1_prestrain` 실행 → `prestrain.vtu` 만들기(복사 또는 재저장) → `2_fsi` 실행

모든 실행 후 로그(작업 출력 `<job 이름>.out`)를 확인한다. **솔버는 NaN이나 선형해 실패가 나도 경고만 내고 정상 종료한다.**

```bash
grep -c "has not converged" *.out
```

```bash
grep -ci nan *.out
```

둘 다 0이어야 한다.

## 클러스터에서 python 없이 확인

모든 입력에 `Boundary_integral` 출력이 있다. 매 step 면마다 한 줄씩 `N-procs/B_<방정식>_<변수>_<average|flux>.txt`에 쓴다
(방정식 기호 ST = struct, NS = 유체, FS = FSI). 앞 8줄은 `#` 설명, 9줄 `face areas:`, 10줄 `step time 면이름...`, 11줄부터 값이다.
면 순서는 10줄의 이름을 따른다. restart로 이어 돌리면 같은 파일에 덧붙이므로, 마지막 restart 이후 step이 두 번 나올 수 있다(나중 값이 맞다).

| 파일 | 값 | 쓰는 곳 |
|---|---|---|
| `B_NS_Pressure_average.txt`, `B_FS_Pressure_average.txt` | 면 평균 압력(Pa). `lumen_wall` 열은 관 전체 벽 평균이라 관 중간(z ≈ 8.75 mm) 압력, 곧 graft 중앙 압력에 가깝다 | v3 RCR 확인, FSI 압력 |
| `B_NS_Velocity_flux.txt`, `B_FS_Velocity_flux.txt` | 면 유량(mm³/s, 바깥 법선 기준이라 inlet은 음수). FSI의 `lumen_wall`은 벽이 움직이는 속도의 적분 = 내강 부피 변화율 | 입출구 유량 |
| `B_FS_FS_Displacement_flux.txt` | 변위의 면 적분(mm³). 고체 `wall_lumen` 열을 면적(9줄)으로 나누고 부호를 바꾸면 내면 평균 반경 변위 | 벽 팽창 |
| `B_ST_Displacement_flux.txt` | 위와 같음(struct 단독) | calib 빠른 확인, Step A |

v3: 3주기째(2001–3000 step) graft 중앙 압력 최저·최고(mmHg). `lumen_wall`은 v3 파일의 다섯째 열이다.

```bash
awk '$1 ~ /^[0-9]+$/ && $1 > 2000 {p = $5/133.322; if (n++ == 0 || p < lo) lo = p; if (p > hi) hi = p} END {print lo, hi}' 64-procs/B_NS_Pressure_average.txt
```

FSI: 같은 명령을 `B_FS_Pressure_average.txt`에 쓴다(`lumen_wall`이 다섯째 열). 벽 평균 반경 변위(µm)는 `wall_lumen`(여섯째 열)과 그 면적으로 본다.

```bash
awk 'NR == 9 {a = $6} $1 ~ /^[0-9]+$/ {print $1, -1000*$6/a}' 64-procs/B_FS_FS_Displacement_flux.txt | tail -5
```

- Step B 시작 확인(HANDOFF_3 9-4): 처음 몇 step의 벽 평균 변위가 반경(650 µm)의 0.5–1% 이하. coarse C_st에서 step 1·2가 0.15·0.33 µm였다
- Step A 잔차: `N-procs/prestrain_residual.csv`(`step,residual_force`). 마지막/첫 값이 1e-6 이하면 통과(HANDOFF_3 9-4). coarse C_st는 2.06e4 → 1.33e-9

```bash
awk -F, 'NR == 2 {r0 = $2} NR > 1 {r = $2} END {print r0, r, r/r0}' 64-procs/prestrain_residual.csv
```

- calib 빠른 확인: `B_ST_Displacement_flux.txt`의 `wall_lumen`(셋째 열) ÷ 면적, 부호 반대. 관 끝과 면의 다각형 근사 때문에
  `calib_dr.py`의 중앙부 값보다 조금 작다(coarse: 4.54 vs 4.61 µm, 0.985배). 이 배율은 mesh마다 달라서 최종 E\*는 `calib_dr.py`(로컬)로 정한다

```bash
awk 'NR == 9 {a = $3} $1 ~ /^[0-9]+$/ {r = -1000*$3/a} END {print r}' 64-procs/B_ST_Displacement_flux.txt
```

## 실행

실행 폴더(solver.xml이 있는 폴더)마다 클러스터 작업 템플릿을 고친 `svmultiphysics.sbatch`를 둔다(개인 경로가 들어 있어 저장소에는 넣지 않는다).
job 이름·출력 파일·`--chdir`(그 실행 폴더)만 케이스마다 다르고, 64코어, `node01`, 빌드 `SVMP_VERSION=2026-12`다.
`2_fsi`의 sbatch만 `SVMP_VERSION=2026-12-petsc`(PETSc 구성 빌드)다.
MULF Prestrain(upstream #785, 2026-11-24)이 들어간 빌드여야 한다. 결과 폴더 이름은 코어 수를 따른다(`64-procs/` 등). 아래는 64코어 기준이다.

```bash
sbatch cases/C_st/1_prestrain/svmultiphysics.sbatch
```

Step A 마지막 결과(15 step)를 `1_prestrain/prestrain.vtu`로 둔다. 클러스터 빌드가 솔버가 쓴 VTU(raw appended)를 그대로 읽으면 복사만 하면 된다.

```bash
cd cases/C_st/1_prestrain && cp 64-procs/result_015.vtu prestrain.vtu
```

VTK < 9.3.1 + expat ≥ 2.6 조합은 이 파일을 읽지 못하고 Step B 로그에 `The file has no points`가 나오며 멈춘다. 그때는 `result_015.vtu`를
python+VTK가 있는 곳(Windows PC 등)으로 가져와 다시 저장하고 `1_prestrain/prestrain.vtu`로 올린다(ParaView에서 binary로 저장해도 된다).

```bash
python ../../../scripts/resave.py 64-procs/result_015.vtu prestrain.vtu
```

```bash
sbatch cases/C_st/2_fsi/svmultiphysics.sbatch
```

**이어서 제출(`submit_chain.sh`)**: `graft_fsi_full` 폴더에서 케이스 폴더 이름을 주면 Step A → Step B를 SLURM 의존성(`afterok`)으로 묶어 제출한다.
각 폴더의 `svmultiphysics.sbatch`를 그대로 쓰고 `--chdir`만 실제 위치로 넘기며, Step B 작업은 시작할 때 `result_015.vtu`를 `prestrain.vtu`로 복사한다
(더 새 `prestrain.vtu`가 있으면 그대로 둔다). Step A가 실패하면 Step B는 취소된다. `AFTER=<작업 번호>`를 주면 그 작업이 정상 종료한 뒤 시작한다.
E\*·RCR을 정하는 calib·v3와 본 계산은 나눠서 제출한다.

```bash
./submit_chain.sh calib v3_rigid_pulsatile
```

```bash
./submit_chain.sh A_host B_cm C_st
```

Step A가 이미 끝났으면 `<케이스>/2_fsi`를 주어 Step B만 제출한다(같은 복사 줄이 들어간다). Step A 결과가 없으면 제출하지 않는다.

```bash
./submit_chain.sh A_host/2_fsi B_cm/2_fsi C_st/2_fsi
```

**PETSc 빌드(`SVMP_VERSION=2026-12-petsc`)**: FSI용. 클러스터에서 따로 빌드했다(2026-12-16). 소스는 `2026-12`와 같은 commit 108abee이고
선형대수 구성만 다르다(`configuration petsc`, Trilinos 없음): PETSc 3.26.1(최적화) + MUMPS 5.9.1(ScaLAPACK 2.2.3, METIS, ParMETIS) + OpenBLAS 0.3.34
(단일 스레드, env가 `OPENBLAS_NUM_THREADS=1`). 입력의 `<Linear_algebra type>`과 빌드가 맞지 않으면 시작하자마자
`has not been built with ...` 오류로 멈춘다. `2_fsi`는 `petsc`(+ mesh 방정식 fsils)라 이 빌드로, 나머지는 `2026-12`로 돌린다.
PETSc는 현재 폴더의 `petscrc`를 읽는다(sbatch의 `--chdir`가 실행 폴더다). 옵션이 실제로 쓰였는지 보려면 짧은 시험에서만
`petscrc`에 `-fs_ksp_view`를 넣는다(FSI 옵션은 `fs_` 접두사가 붙는다. 매 선형해마다 출력하므로 본 계산에서는 뺀다).
본 계산에서는 로그 오른쪽 `lsIt`가 수십 회면 ASM + MUMPS가 쓰인 것이다(옵션이 안 읽히면 XML의 Jacobi로 돌아 600회에 닿거나 실패한다).

`2_fsi`는 지금 작동 확인용이다(발표에는 쓰지 않는다): 2000 step(2주기, dt = T/1000). 1주기는 시작 과도 상태가 섞여 있어(아래) 버리고,
1000 step부터 10 step마다 저장한다(2주기 101장, 장당 약 28 MB로 케이스당 약 2.8 GB). restart 파일은 step 1000과 2000에 남는다.
A_host 첫 실행(클러스터 64코어, 허용오차 1e-4)은 1주기에 30.7시간이었다. 지금 설정(1e-3)이면 1주기 약 22시간, 케이스당 약 2일로 추정한다. 3주기로 늘리려면 `Number_of_time_steps`를 3000으로 바꾼다.
이어서 돌리려면 `<Continue_previous_simulation> 1`로 바꾸고 `Number_of_time_steps`를 늘린다.
중간에 멈추려면 실행 폴더에 `STOP_SIM` 파일을 만든다. 빈 파일이면 그 step이 끝난 뒤, 숫자를 쓰면(`echo 500 > STOP_SIM`) 그 step에서 멈추고 restart를 남긴다.

## E\* 보정 (`calib/`)

균일 관(모든 요소가 같은 재료)에 MULF로 109 mmHg prestrain을 준 뒤 156 mmHg까지 올려, 중앙부(z 6–11.5 mm) 내면 반경 변위를 목표에 맞춘다.
목표(내면): host 39.6, CM 36.7, ST 4.6 µm. `1_prestrain`과 `2_inflate`의 `Elasticity_modulus`를 같은 값으로 둔다.

```bash
sbatch cases/calib/1_prestrain/svmultiphysics.sbatch
```

`prestrain.vtu`는 위와 같이 복사하거나, 읽지 못하면 다시 저장한다.

```bash
cd cases/calib/1_prestrain && cp 64-procs/result_015.vtu prestrain.vtu
```

```bash
sbatch cases/calib/2_inflate/svmultiphysics.sbatch
```

```bash
python ../../../scripts/calib_dr.py 64-procs/result_005.vtu 0.875e6 39.6
```

마지막 줄의 `next E`로 두 XML을 고쳐 다시 돌린다. 변위가 1/E에 비례한다고 보고 고르는 값이라 1–2번이면 맞는다.
재료마다 폴더를 복사해 두면 편하다(`cp -r calib calib_st`, `cases/` 바로 아래).

coarse mesh(level 0.6)에서 얻은 값(표준 빌드, 4코어). 초안 E\*는 이 값이다. level 1.0 mesh에서 한 번 더 확인한다.

| 재료 | E\* (Pa) | 내면 / 외면 u_r (µm) | 목표 |
|---|---|---|---|
| host | 0.877e6 | 39.52 / 35.23 | 39.6 → 초안 0.875e6 |
| CM | 0.946e6 | 35.71 / 31.82 | 36.7 |
| CM | 0.920e6 | 37.06 / 33.03 | 36.7 → 초안 0.927e6 (두 점 할선) |
| ST | 6.0e6 | 4.41 / 3.91 | 4.6 |
| ST | 5.75e6 | 4.61 / 4.09 | 4.6 → 초안 5.75e6 |

## 입구 유량과 RCR

- 입구(`inflow/inlet_flow.dat`): Greve 2006(doi:10.1152/ajpheart.00274.2006) Fig. 4B 쥐 평균 파형. 그림에서 12점(t/T = k/12)을 읽어
  주기 PCHIP으로 잇고, T = 0.172 s, 평균 450 mm³/s로 스케일했다. 최대 1478.7, 최소 56.5 mm³/s(역류 없음).
  시간 0은 graft 중앙 압력이 최소(이완기)인 때로 옮겼다(그림의 t/T = 0.25). 그래서 Step A의 109 mmHg 상태에서 시작한다.
  파일 형식: 첫 줄 `점 수  Fourier 계수 수`(401, 64), 이후 시간·유량. 유입이라 값이 음수다. 64계수 재구성 오차는 최대 0.89 mm³/s
- 출구 RCR(`v3`, `A/B/C 2_fsi` 네 곳에 같은 값): Rp 3.6478, Rd 32.8301 Pa·s/mm³, C 2.29539e-2 mm³/Pa, 원위압 0, 초기압 14072.1 Pa.
  관의 저항·관성까지 넣은 0D 모델로 graft 중앙 109/156 mmHg에 맞췄다. Rp/(Rp+Rd) = 0.10으로 정했다
  (Rp = 특성 임피던스 5.6이면 이 파형으로 맥압이 60 mmHg 이상이 되어 맞출 수 없다). 0D 평균압 124.6 mmHg
- `v3` 결과로 고치는 방법: 평균압은 Rp+Rd에 비례하므로 둘을 같은 비율로, 맥압은 C를 키우면 준다.
  `Initial_pressure`는 t = 0의 커패시터 압력(출구 압력 − Rp·Q)이다. 3주기째 시작 시점 값으로 바꾸면 주기 수렴이 빨라진다
- 강체벽 `v3`로 맞춰도 FSI에서 크게 달라지지 않는다. 관 전체의 벽 compliance(약 4.5e-4 mm³/Pa)는 C의 약 2%다

## 시작 과도 상태

모든 계산은 정지 유체(속도 0, 압력 109 mmHg)에서 시작한다. 첫 step에 입구 유량이 0에서 Q(0)으로 뛰므로 과도 상태가 생긴다. 1주기째는 버린다.
- 강체벽(v1, v3): 비압축 유동이 한 step에 가속되어 압력이 step마다 부호를 바꾸며 진동한다(coarse v1 입구 +10.7, −12.0, +11.8, −8.4, +6.8 kPa).
  유량이 일정한 v1은 300 step 중 250 step부터 저장하므로 영향이 없다
- FSI: 벽이 늘어나므로 수 mmHg의 압력파가 입구(Zc·Q(0) ≈ 4.7 mmHg)와 출구(RCR 출구압 105.6 vs 초기 109 mmHg)에서 들어온다.
  coarse C_st 5 step에서 입구 면 110–118 mmHg, graft 중앙 109.0–109.5 mmHg

## coarse mesh 시험 (표준 빌드, 4코어, PETSc 블록)

이 표는 PETSc 블록으로 한 것이다. 클러스터 LS(trilinos·fsils)의 확인은 위 선형해법 표에 있다.

level 0.6 mesh(고체 21,000 절점, 유체 46,375 절점)에서 단계별로 실행만 확인했다. 미수렴 경고와 NaN은 모두 0이다.
`Boundary_integral` 출력은 calib/2_inflate, v3 3 step, C_st/2_fsi 2 step으로 확인했다.

| 입력 | 결과 |
|---|---|
| `C_st/1_prestrain` 15 step | 2분 24초. 잔차 Ri/R0 → 7e-14 |
| `C_st/2_fsi` 5 step, LU 재사용 | 4분 3초(시작 약 70 s + step당 약 32 s). 결합 반복 5회/step, GMRES 15–20회/해, mesh CG 약 135회 |
| `C_st/2_fsi` 3 step, LU 매번 분해(현재 설정) | 16분 46초(step당 약 5분). 결합 반복 5–6회/step, GMRES 15–20회/해 |
| `v1_poiseuille` 5 step, LU 재사용(현재 설정) | 4분 55초. GMRES 약 60회/해 |
| `v3_rigid_pulsatile`, LU 재사용 | 5 step 1분 37초(반복 3회/step, GMRES 11–14회/해). 75 step까지 GMRES 60회로 증가, 압력 진동은 약 12 step 후 사라짐 |
| `calib` (각 재료) | 1_prestrain 약 2분, 2_inflate 약 1분 40초 |

level 1.0 mesh는 절점이 약 4.3배다. 결과 파일은 coarse에서 한 장 6.4 MB였으므로 level 1.0에서 약 28 MB, `2_fsi` 200장이면 케이스당 약 6 GB다.
실행 시간은 처음 몇 step의 로그 시간(`T` 열)으로 가늠한다.

## 그 밖의 설정

- prestrain(`1_prestrain`): MULF, 109 mmHg dead load(`Follower_pressure_load false`), 15 step, adaptive time step.
  잔차 Ri/R0가 1e-10 아래로 떨어지는지 로그에서 본다(coarse mesh에서 15 step 후 2.6e-14)
- FSI: 결합 반복은 FSI와 mesh 방정식 중 큰 `Max_iterations`까지 돈다. 상대 수렴은 그 실행의 첫 잔차 기준이라 둘을 같게(8, 1e-3) 두었다.
  판정(`Integrator.cpp`): 방정식마다 Ri/R0 ≤ tol 또는 Ri/R1 ≤ tol이면 통과, `Max_iterations`에 닿아도 경고 없이 통과한다.
  A_host 첫 실행(1e-4)은 1주기 30.7시간, step의 60%가 상한 8회에서 끝났다(끝난 잔차 Ri/R0 중앙값 1.9e-4). 반복당 약 −8 dB.
  그 로그로 다시 세면 1e-3에서 step당 반복이 약 2회 줄어 1주기 약 22시간이다. 1e-4와 결과 차이는 restart(step 1000)에서 짧게 비교해 확인한다
- 유체 초기 압력은 `<Initial_homogeneous_pressure> 14532.1`(109 mmHg)이다. 파일이 필요 없다
- 고체 `Add_mesh`의 `<Fiber_direction_constant> (0,0,1)`은 표준 빌드의 prestrain NaN 우회다. 지우지 않는다
- 벽 끝: 축방향 고정, `end_*_fixx`는 x, `end_*_fixy`는 y도 고정(강체 운동 제거)
- PETSc 블록을 쓸 때(`petscrc`): FSI(`-fs_` 접두사)와 v1·v3(접두사 없음)는 GMRES + ASM, 부분영역 MUMPS LU, null pivot 검출(`icntl_24`).
  FSI는 고체 절점의 빈 압력 행 때문에 이렇게 해야 한다. Step A·calib는 MUMPS 직접해법
- 강체벽 유체(v1·v3)를 fsils NS로 풀면 이 mesh(벽 쪽 첫 층 3 µm)에서 GMRES 15회 상한에 걸려 수렴하지 않았다(반복당 27 s). 그래서 trilinos/PETSc로 둔다
- PETSc LU 재사용(`-ksp_reuse_preconditioner`, FSI는 `-fs_ksp_reuse_preconditioner`): 켜면 첫 해에서 만든 LU를 계산 끝까지 쓴다.
  솔버가 해마다 `KSPSetOperators`를 부르므로 끄면 해마다 LU를 다시 만든다.
  - v1(정상 유동)은 켰다. 시작 후 행렬이 거의 변하지 않는다. coarse에서 GMRES 약 60회·반복당 10 s, 끄면 8–12회·40 s
  - v3·FSI(맥동)는 껐다. 켜면 coarse v3에서 GMRES가 step 1 13회 → step 50 35회 → step 75 60회로 늘었다(유량이 수축기로 오르며 행렬이
    첫 LU와 멀어짐. step 시간 8 s → 28 s). 3000 step 동안 600회 상한에 닿을 수 있다
  - 대신 비용이 크다. coarse FSI(4코어)에서 결합 반복당 켜면 약 6 s, 끄면 약 60 s(대부분 LU 분해)이고 GMRES는 둘 다 17–20회였다.
    64코어·level 1.0에서는 코어당 절점이 coarse 4코어의 약 0.27배라 분해 비용이 크게 줄 것이다(분해량이 대략 크기² 비례면 0.07배. 추정).
    처음 몇 step의 로그 시간(`T` 열)을 보고 정한다
  - 너무 느리면 `petscrc`에 재사용 줄을 넣고 로그 오른쪽 `[lsIt dB %t]`의 lsIt를 감시한다. 크게 늘거나 `has not converged`가 나오면
    그 줄을 지우고 restart 파일에서 이어서 돌린다. restart는 RCR 상태도 파일에서 읽는다(`initialize.cpp`, `baf_ini.cpp`의 `rcr_init` 생략)
- mesh 방정식(`MS` 줄)은 fsils CG다. dB가 −1 근처로 찍히는 것은 fsils CG가 마지막 반복 한 번의 감소량만 기록하기 때문이고(`cgrad.cpp`),
  lsIt가 `Max_iterations` 1000보다 작으면 수렴한 것이다
- 출력: 변위, 속도, 압력, WSS, Cauchy 응력, von Mises. WSS는 솔버 출력을 쓴다(입출구 고리 제외하고 유효, `PLAN.md` 5절)
