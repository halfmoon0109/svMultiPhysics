# 본 계산 입력 초안 (`cases/`)

`PLAN.md`의 결정을 반영한 solver.xml 초안이다. **고치지 않은 표준 빌드**(upstream 5977d9d, 클러스터 `SVMP_VERSION=2026-12`)를 기준으로 했고,
우회 방법은 `checks/prestrain_tube/README.md`와 같다. 값을 바꿀 곳은 XML 안에 `수정:` 주석으로 표시했다.

| 폴더 | 내용 |
|---|---|
| `inflow/` | 입구 유량 `inlet_flow.dat`와 요약 `inflow_summary.txt` (`scripts/make_inflow.py`로 만듦) |
| `v1_poiseuille/` | 검증 1: 강체벽 정상 유동 0.45 mL/s. WSS 해석해 7.30 Pa |
| `calib/` | E\* 보정: 균일 관 MULF(`1_prestrain`) → 109→156 mmHg 팽창(`2_inflate`) |
| `v3_rigid_pulsatile/` | 검증 3: 강체벽 맥동 유동 + RCR. graft 중앙 압력 109/156 mmHg 확인 |
| `A_host/`, `B_cm/`, `C_st/` | 본 계산. `1_prestrain`(MULF Step A, 고체 단독) → `2_fsi`(Step B, FSI 3주기) |

세 케이스는 graft(DOMAIN_ID 2)의 E\*만 다르다. 각 실행 폴더에는 PETSc 옵션 `.petscrc`가 같이 있다(표준 빌드는 XML의 `<Configuration_file>`을 PETSc에 넘기지 않는다).

## mesh

입력은 `studies/graft_fsi_full/mesh/base`를 상대 경로로 읽는다(케이스 단계 폴더에서 `../../../mesh/base`, `v1`·`v3`에서 `../../mesh/base`).

```bash
cd studies/graft_fsi_full
python scripts/make_mesh.py mesh/base
```

level 1.0 기준 고체 81,480 절점 / 69,600 hex(DOMAIN_ID 1/2/3), 유체 209,811 절점이다. 다른 곳에 두면 XML의 `mesh/base` 경로를 바꾼다.
폴더를 복사해 여러 번 돌릴 때(예: `calib` → `calib_st`)는 `cases/` 바로 아래에 두어야 상대 경로가 맞는다.

## 순서

1. mesh 생성
2. `v1_poiseuille`: 벽 WSS가 7.30 Pa 대비 2% 이내인지 본다(양끝 연장 구간 제외, z 2–16 mm)
3. `calib`: 재료마다 E\*를 맞춘다(아래)
4. `v3_rigid_pulsatile`: 3주기째 graft 중앙(z = 9 mm) 압력이 109/156 mmHg인지 본다. 벗어나면 RCR을 고친다(아래)
5. 맞춘 E\*와 RCR을 `A_host`, `B_cm`, `C_st`에 넣는다
6. 케이스마다 `1_prestrain` 실행 → 마지막 결과 재저장 → `2_fsi` 실행

모든 실행 후 로그를 확인한다. **솔버는 NaN이나 선형해 실패가 나도 경고만 내고 정상 종료한다.**

```bash
grep -c "has not converged" log.txt
```

```bash
grep -ci nan log.txt
```

둘 다 0이어야 한다.

## 실행

결과 폴더 이름은 코어 수를 따른다(`64-procs/` 등). 아래는 64코어 기준이다.

```bash
cd cases/C_st/1_prestrain && mpirun -np 64 svmultiphysics solver.xml > log.txt
```

Step A 마지막 결과(15 step)를 `1_prestrain/prestrain.vtu`로 둔다. 솔버가 쓴 VTU(raw appended)를 VTK < 9.3.1 + expat ≥ 2.6 조합은 읽지 못하므로
python+VTK가 있는 곳에서 다시 저장한다(ParaView에서 binary로 저장해도 된다). 클러스터 빌드가 그대로 읽을 수 있으면 복사만 해도 된다.
읽지 못하면 Step B 로그에 `The file has no points`가 나온다.

```bash
python ../../../../graft_fsi/scripts/resave.py 64-procs/result_015.vtu prestrain.vtu
```

```bash
cd ../2_fsi && mpirun -np 64 svmultiphysics solver.xml > log.txt
```

`2_fsi`는 3000 step(3주기, dt = T/1000)이고 1000 step 이후 10 step마다 저장한다(주기당 100장, 2·3주기). restart 파일은 1000 step마다 남는다.
이어서 돌리려면 `<Continue_previous_simulation> 1`로 바꾸고 `Number_of_time_steps`를 늘린다. 중간에 멈추려면 실행 폴더에 `STOP_SIM` 파일을 만든다.

## E\* 보정 (`calib/`)

균일 관(모든 요소가 같은 재료)에 MULF로 109 mmHg prestrain을 준 뒤 156 mmHg까지 올려, 중앙부(z 6–11.5 mm) 내면 반경 변위를 목표에 맞춘다.
목표(내면): host 39.6, CM 36.7, ST 4.6 µm. `1_prestrain`과 `2_inflate`의 `Elasticity_modulus`를 같은 값으로 둔다.

```bash
cd cases/calib/1_prestrain && mpirun -np 64 svmultiphysics solver.xml > log.txt
```

```bash
python ../../../../graft_fsi/scripts/resave.py 64-procs/result_015.vtu prestrain.vtu
```

```bash
cd ../2_inflate && mpirun -np 64 svmultiphysics solver.xml > log.txt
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

## coarse mesh 시험 (표준 빌드, 4코어)

level 0.6 mesh(고체 21,000 절점, 유체 46,375 절점)에서 단계별로 실행만 확인했다. 미수렴 경고와 NaN은 모두 0이다.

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
- FSI: 결합 반복은 FSI와 mesh 방정식 중 큰 `Max_iterations`까지 돈다. 상대 수렴은 그 실행의 첫 잔차 기준이라 둘을 같게(8, 1e-4) 두었다
- 유체 초기 압력은 `<Initial_homogeneous_pressure> 14532.1`(109 mmHg)이다. 파일이 필요 없다
- 고체 `Add_mesh`의 `<Fiber_direction_constant> (0,0,1)`은 표준 빌드의 prestrain NaN 우회다. 지우지 않는다
- 벽 끝: 축방향 고정, `end_*_fixx`는 x, `end_*_fixy`는 y도 고정(강체 운동 제거)
- 선형해법은 모두 PETSc이고 옵션은 `.petscrc`에 있다. FSI(`-fs_` 접두사)와 v1·v3(접두사 없음)는 GMRES + ASM, 부분영역 MUMPS LU, null pivot 검출(`icntl_24`).
  FSI는 고체 절점의 빈 압력 행 때문에 이렇게 해야 한다. v1·v3는 처음에 fsils NS로 썼으나 이 mesh(벽 쪽 첫 층 3 µm)에서
  GMRES 15회 상한에 걸려 수렴하지 않아(반복당 27 s) 같은 설정으로 바꿨다
- LU 재사용(`-ksp_reuse_preconditioner`, FSI는 `-fs_ksp_reuse_preconditioner`): 켜면 첫 해에서 만든 LU를 계산 끝까지 쓴다.
  솔버가 해마다 `KSPSetOperators`를 부르므로 끄면 해마다 LU를 다시 만든다.
  - v1(정상 유동)은 켰다. 시작 후 행렬이 거의 변하지 않는다. coarse에서 GMRES 약 60회·반복당 10 s, 끄면 8–12회·40 s
  - v3·FSI(맥동)는 껐다. 켜면 coarse v3에서 GMRES가 step 1 13회 → step 50 35회 → step 75 60회로 늘었다(유량이 수축기로 오르며 행렬이
    첫 LU와 멀어짐. step 시간 8 s → 28 s). 3000 step 동안 600회 상한에 닿을 수 있다
  - 대신 비용이 크다. coarse FSI(4코어)에서 결합 반복당 켜면 약 6 s, 끄면 약 60 s(대부분 LU 분해)이고 GMRES는 둘 다 17–20회였다.
    64코어·level 1.0에서는 코어당 절점이 coarse 4코어의 약 0.27배라 분해 비용이 크게 줄 것이다(분해량이 대략 크기² 비례면 0.07배. 추정).
    처음 몇 step의 로그 시간(`T` 열)을 보고 정한다
  - 너무 느리면 `.petscrc`에 재사용 줄을 넣고 로그 오른쪽 `[lsIt dB %t]`의 lsIt를 감시한다. 크게 늘거나 `has not converged`가 나오면
    그 줄을 지우고 restart 파일에서 이어서 돌린다. restart는 RCR 상태도 파일에서 읽는다(`initialize.cpp`, `baf_ini.cpp`의 `rcr_init` 생략)
- mesh 방정식(`MS` 줄)은 fsils CG다. dB가 −1 근처로 찍히는 것은 fsils CG가 마지막 반복 한 번의 감소량만 기록하기 때문이고(`cgrad.cpp`),
  lsIt가 `Max_iterations` 1000보다 작으면 수렴한 것이다
- 출력: 변위, 속도, 압력, WSS, Cauchy 응력, von Mises. WSS는 솔버 출력을 쓴다(입출구 고리 제외하고 유효, `PLAN.md` 5절)
