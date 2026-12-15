# 인계 4판: rat 대동맥 graft compliance FSI (svMultiPhysics)

2026-12-15. 조직공학 기말 발표 "Compliance-matched vascular graft" Figure 1용 해석이다. 뇌혈관 본 연구와는 별개다.
원래 계획은 사용자 문서 "FSI 수행 정리: compliance-matched vs stiff vascular graft"(2026-12-05)이고, 3판(HANDOFF_3)에 이후 결정과 확인을 합쳤다.

**3판 이후 바뀐 것**
- 모델: 전체 원통, 구조 hex mesh, **벽 두께 host = graft = 100 µm**(3판은 graft 150 µm + 바깥 계단). 입출구 연장 구간을 붙였다
- **솔버 코드는 고치지 않는다.** 표준 빌드(upstream 5977d9d)에 입력 우회만 쓴다(사용자 결정). 한때 넣은 코드 수정은 모두 되돌렸다
- 입구 파형(Greve 2006 Fig. 4B)과 출구 RCR을 정했다
- 단계 2 FSI 입력 초안을 만들었다(`cases/`). coarse mesh에서 모든 단계가 표준 빌드로 도는 것을 확인했다
- 100 µm 두께 기준 E\*를 coarse mesh에서 보정했다. CM·ST의 3판 값(150 µm)은 더 이상 쓰지 않는다
- FSI·유체 선형해법, LU 재사용, 로그 검사 등 솔버 동작을 새로 확인했다(7절)

## 0. 파일 위치

새 작업은 GitHub `halfmoon0109/svMultiPhysics`의 브랜치 `claude/intelligent-pasteur-yuy77h`에 있다.

| 경로 | 내용 |
|---|---|
| `studies/graft_fsi_full/PLAN.md` | 계획과 결정 근거(가장 자세함) |
| `studies/graft_fsi_full/cases/` | 본 계산 입력 초안. 실행 순서와 고칠 값은 `cases/README.md` |
| `studies/graft_fsi_full/scripts/make_mesh.py` | 고체+유체 hex mesh(numpy, vtk 필요). `python scripts/make_mesh.py mesh/base` |
| `studies/graft_fsi_full/scripts/make_inflow.py` | 입구 파형 디지털화 → `inlet_flow.dat`, 0D RCR 맞춤 |
| `studies/graft_fsi_full/scripts/calib_dr.py` | E\* 보정 결과에서 반경 변위와 다음 E 계산 |
| `studies/graft_fsi_full/checks/prestrain_tube/` | 짧은 관(3 mm) prestrain·FSI 확인 입력, `check.py`, 결과 README |
| `studies/graft_fsi/` | 이전 1/4 모델(참고용). `scripts/resave.py`(VTU 재저장), `vtuio.py`(numpy VTU 리더), `post_fsi.py` |

3판의 프로젝트 폴더 `/mnt/project-files/graft_fsi/`(tet mesh, 단계 0·1 입력, sbatch)는 이 저장소에 없다.
그중 graft 150 µm에 의존하는 것(단계 0 B·C, thin-shell 기준값)은 폐기 대상이다(4절).

## 1. 목적과 질문

Rat 복부 대동맥에 5 mm graft를 end-to-end로 이었을 때, graft 탄성만 다른 세 경우를 비교한다.
1. Stiff graft(ST)에서 junction 벽 변위가 어떻게 바뀌는가 (전이 길이, 봉합선 위치 변위)
2. Junction 벽 응력이 host 원위부 대비 얼마나 커지는가
3. Junction 주변 WSS·OSI가 compliance-matched graft(CM)와 다른가

부수 목적: svMultiPhysics MULF prestrain 기능 검증과, 전체 원통 FSI가 표준 빌드에서 도는지 확인.

## 2. 모델

### 형상과 mesh
- 직선 원통, 전체(대칭면 없음). 내반경 0.65 mm, 벽 두께 host = graft = 100 µm. 두께가 같아 접합부는 재료 경계뿐이다
- 축 배치(z 증가 = 흐름 방향): 입구 연장 1.5 | host 5 | graft 5 | host 5 | 출구 연장 1 mm, 전체 17.5 mm.
  연장 구간은 host 재료이고 분석에서 뺀다. **근위 봉합선 z = 6.5 mm, 원위 봉합선 z = 11.5 mm, graft 중앙 z = 9 mm**(3판의 z = 0 기준과 다름)
- 구조 hex mesh(`make_mesh.py`, mm 단위). 유체·고체 lumen 절점이 일치하고 `Add_projection`으로 잇는다
  - level 1.0(본 계산): 축 25 µm(접합부 ±1 mm) → 150 µm, 원주 40, 벽 6층, 유체 경계층 12층(첫 층 3 µm).
    고체 81,480 절점 / 69,600 hex, 유체 209,811 절점(약 203k hex). 사용자가 생성 중
  - level 0.6(coarse 시험용): 고체 21,000 절점 / 16,704 hex, 유체 46,375 절점
  - 격자 수렴(D4) 후보: level 1.5(유체 약 972k hex)
- 면: 고체 lumen, outer, end_in, end_out, end_in_fixx/fixy, end_out_fixx/fixy. 유체 lumen, inlet, outlet
- Domain: `DOMAIN_ID` 1 host 근위(입구 연장 포함), 2 graft, 3 host 원위(출구 연장 포함). `Domain_file_path`는 mesh vtu 자체를 가리킨다

### 재료와 하중
- 단위 mm-g-s(응력 Pa, 밀도 g/mm³). 벽 밀도 1.1e-3, 혈액 1.06e-3, 점도 3.5e-3 Pa·s
- 벽: `struct`, neoHookean + M94, ν 0.45. 고체 `Add_mesh`에 `<Fiber_direction_constant> (0,0,1)`(prestrain NaN 우회, 결과에는 영향 없음)
- 압력: 이완기 109, 수축기 156 mmHg(1 mmHg = 133.322 Pa). 심박 348/min, T = 0.172 s
- 벽 끝: 축방향 고정, `end_*_fixx`는 x, `end_*_fixy`는 y도 고정(강체 운동 제거). 이 구속이 없으면 선형해법이 수렴하지 않는다

### 입구와 출구
- 입구: Greve 2006(doi:10.1152/ajpheart.00274.2006) Fig. 4B 쥐 평균 파형.
  그림에서 t/T = k/12 12점을 읽었다(mL/min: 15.9 13.0 9.0 95.8 117.8 80.1 43.3 13.4 4.5 11.2 10.5 15.7, 평균 35.85, 논문 35.7 ± 1.9).
  주기 PCHIP으로 잇고 T 0.172 s, 평균 450 mm³/s로 스케일. 최대 1478.7, 최소 56.5 mm³/s(역류 없음 → OSI는 부차 지표).
  시간 0을 graft 중앙 압력 최소 시점(그림의 t/T 0.25)으로 옮겨, Step A의 109 mmHg 상태에서 시작한다.
  파일 401점, Fourier 64계수(재구성 오차 최대 0.89 mm³/s). 속도 분포는 포물선(`Profile Parabolic`, `Impose_flux true`)
- 출구 RCR: Rp 3.6478, Rd 32.8301 Pa·s/mm³, C 2.29539e-2 mm³/Pa(RdC 754 ms), 원위압 0, `Initial_pressure` 14072.1 Pa(t = 0 커패시터 압력).
  관 저항 0.874 Pa·s/mm³·관성 0.0140 Pa·s²/mm³를 넣은 0D 모델로 graft 중앙 109.0/156.0 mmHg(평균 124.6)에 맞췄다.
  Rp/(Rp+Rd) = 0.10으로 정했다. Rp = 특성 임피던스(약 5.6)로 두면 이 파형으로 맥압이 60 mmHg 이상이 되어 맞출 수 없다.
  강체벽 맥동 해석(검증 3, `v3_rigid_pulsatile`)으로 확인 후 고친다. 관 전체 벽 compliance(약 4.5e-4 mm³/Pa)는 C의 약 2%라 강체벽으로 맞춰도 된다
- 유체 초기 압력: `<Initial_homogeneous_pressure> 14532.1`(GeneralSimulationParameters). 파일이 필요 없다(`initialize.cpp`가 압력 자유도를 채움)
- 참고값: Re 약 134, Womersley 약 2.2, 파속 약 7 m/s, Zc 약 5.59 Pa·s/mm³, Poiseuille WSS 7.30 Pa(0.45 mL/s)

### 시간
- dt = T/1000, 3주기(3000 step), 1000 step 이후 10 step마다 저장(2·3주기). 마지막 두 주기 차이로 주기 수렴 확인
- 일반화-α ρ∞ 0.5. 결합 반복은 FSI와 mesh 방정식 중 큰 `Max_iterations`까지 돌고, 상대 수렴은 그 실행의 첫 잔차 기준이다(둘 다 8, 1e-4)

## 3. 보정 E\*

목표 맥동 반경 변위(내면, 109→156 mmHg, prestrain 후): host 39.6, CM 36.7, ST 4.6 µm(compliance 13/12/1.5 %/100 mmHg에서 나옴, 두께와 무관).
균일 관(모든 요소 같은 재료)에 MULF prestrain 후 156 mmHg로 올려 중앙부(z 6–11.5 mm) 내면 변위를 맞춘다(`cases/calib`).

| 재료 | 3판 E\* (tet, graft 150 µm) | coarse hex 보정 (100 µm, 표준 빌드) | 초안 E\* |
|---|---|---|---|
| host | 0.877 MPa | 0.877 → 39.52 µm (외면 35.23) | 0.875 MPa |
| CM | 0.665 MPa (폐기) | 0.946 → 35.71, 0.920 → 37.06 µm | 0.927 MPa (할선) |
| ST | 4.18 MPa (폐기) | 6.0 → 4.41, 5.75 → 4.61 µm | 5.75 MPa |

- **level 1.0 mesh에서 `calib`로 다시 확인해야 한다.** 변위가 1/E에 비례한다고 보고 `calib_dr.py`가 다음 E를 낸다(보통 1–2번)
- 재료별로 따로 맞추는 이유(3판과 같음): 두꺼운 벽 효과와 MULF 후 접선 강성 저하(이완기 λ ≈ 1.10, 약 1/λ²)가 재료·변형 수준마다 달라 한 비율로 맞출 수 없다
- 무응력 E(단계 0용)는 100 µm graft로 아직 다시 맞추지 않았다

## 4. 수행 상태

| 항목 | 상태 |
|---|---|
| thin-shell 기준값 | graft 150 µm 기준 → **100 µm로 재계산 필요**(안 함) |
| 단계 0 A (균일 host, 정적 0→47) | 유효(두께 변경 영향 없음). 클러스터 결과 미확인 |
| 단계 0 B·C | graft 150 µm → **폐기**. hex mesh로 다시 하려면 입력 새로 필요(안 만듦) |
| 단계 1 (가)(나)(다) | 균일 host 관이라 유효(tet). (가) E\* 0.877 → 39.6 µm, (나) 39.6 µm, (다) 맥동 88.8 µm. 클러스터 결과 미확인 |
| 짧은 관 prestrain·FSI 확인 (`checks/prestrain_tube`) | 표준 빌드 로컬 통과(5절). 클러스터에서 먼저 돌려 우회·선형해법 확인 권장 |
| 입구 파형, 0D RCR | 완료 |
| E\* 보정 | coarse 완료, level 1.0 미실행 |
| 검증 1 Poiseuille (`v1_poiseuille`), 검증 3 강체벽 맥동 (`v3_rigid_pulsatile`) | 입력 완료, coarse에서 짧게 실행 확인 |
| 단계 2 FSI A·B·C (`cases/*/1_prestrain`, `2_fsi`) | 입력 초안 완료. coarse에서 C_st Step A 전체 + Step B 5 step 확인. 본 계산 안 함 |
| mesh level 1.0 | 사용자 생성 중 |
| 선택 D1–D4 | 안 함 |

3판의 단계 0 비교표(B·C 3D vs shell, 봉합선 38.8/11.6 µm 등)는 graft 150 µm + 바깥 계단 기준이라 발표에 쓰지 않는다.

## 5. 표준 빌드 확인 결과 (로컬 컨테이너, 4코어)

짧은 관(3 mm, host E 0.877 MPa, `checks/prestrain_tube`):

| 실행 | 결과 |
|---|---|
| Step A (struct, MUMPS LU) | Ri/R0 → 3e-19, 변위 0, Cauchy hoop 내면 101.2 / 외면 85.8 kPa vs Lamé 102.2 / 87.7 |
| Step B FSI 정지(109 mmHg 양끝) | 잔차가 처음부터 0(prestrain과 유체 압력 평형). 변위 0 |
| Step B FSI 유동(출구 −50 Pa) | 미수렴 0, GMRES 11–13회/해, p −49 Pa, 벽 −0.02 ~ −0.26 µm 수축(compliance로 예상 0.38 µm) |

전체 길이 coarse mesh(`cases`, 미수렴 경고·NaN 모두 0):

| 실행 | 결과 |
|---|---|
| `C_st/1_prestrain` 15 step | 2분 24초, 잔차 7e-14 |
| `C_st/2_fsi` 5 step, LU 재사용 | step당 약 32 s, 결합 반복 5회, GMRES 15–20회/해, mesh CG 약 135회 |
| `C_st/2_fsi` 3 step, LU 매번 분해(현재 설정) | step당 약 5분(결합 반복당 약 60 s, 대부분 LU 분해), GMRES 15–20회/해 |
| `v1_poiseuille` 5 step | GMRES 약 60회/해(LU 재사용), 반복당 약 10 s |
| `v3_rigid_pulsatile` | 5 step 1분 37초. LU 재사용 시 GMRES가 step 1 13회 → step 75 60회로 증가 |
| `calib` 재료당 | 1_prestrain 약 2분 + 2_inflate 약 1분 40초 |

- 시작 과도 상태: 정지 유체에서 시작해 첫 step에 유량이 0 → Q(0)으로 뛴다. 강체벽은 압력이 step마다 부호를 바꾸며 진동하다
  약 12 step(2 ms) 뒤 사라지고, FSI는 입구 면에서 110–118 mmHg 정도의 압력파만 생긴다. 1주기째는 저장하지 않는다
- 결과 파일: coarse 한 장 6.4 MB → level 1.0 약 28 MB, `2_fsi` 200장이면 케이스당 약 6 GB

## 6. 단계 2 입력 (`cases/`)

| 폴더 | 내용 |
|---|---|
| `v1_poiseuille/` | 강체벽 정상 0.45 mL/s, 300 step(dt 2 ms). WSS 7.30 Pa 대비 2% 이내 확인(z 2–16 mm) |
| `calib/` | `1_prestrain`(균일 관 MULF 15 step) → `2_inflate`(dt 1 s, ρ∞ 0, follower 156 mmHg, 5 step) |
| `v3_rigid_pulsatile/` | 강체벽 + 파형 + RCR, 3주기. graft 중앙 109/156 mmHg 확인 |
| `A_host/`, `B_cm/`, `C_st/` | `1_prestrain`: MULF Step A(109 mmHg dead load, 15 step, adaptive, 도메인 3개). `2_fsi`: FSI + mesh, 3주기 |
| `inflow/` | `inlet_flow.dat`, `inflow_summary.txt` |

- 순서: mesh → v1 → calib(재료 3개) → v3(RCR 확인) → A·B·C 각각 `1_prestrain` → 마지막 결과 재저장 → `2_fsi`
- 고칠 값: E\*(케이스마다 `1_prestrain`과 `2_fsi`의 Domain 1–3, `calib` 두 XML), RCR(v3와 `2_fsi` 세 개, 네 곳). XML에 `수정:` 주석
- 각 실행 폴더에 `.petscrc`가 있다(7절). 모든 실행 후 `log.txt`에서 `has not converged`와 NaN 개수가 0인지 본다
- Step A 결과(`N-procs/result_015.vtu`)는 python+VTK에서 `resave.py`로 `1_prestrain/prestrain.vtu`에 다시 저장한다(7절)
- restart: 1000 step마다 저장. `<Continue_previous_simulation> 1`로 이어 돌리며, RCR 상태도 restart 파일에서 읽는다
  (`initialize.cpp`가 `cplBC.xo`를 읽고, `baf_ini.cpp`는 restart이면 `rcr_init`을 건너뜀)
- 출력: 변위, 속도, 압력, WSS, Cauchy 응력, von Mises. `Alias`로 `FS_Displacement`

## 7. 환경·솔버 메모

### 클러스터
- 사용 가능: 64코어, 메모리 1 TB(사용자). 3판의 sbatch 형식은 72 tasks, all.q, node01, `SVMP_VERSION=2026-12`, 경로 `/home/kimsh0109/ssd1/graft_fsi`
- python 패키지 없음 → 클러스터에서 도는 것에 vtk·numpy를 넣지 않는다. `resave.py`, `calib_dr.py`, `make_mesh.py`는 로컬에서 돌리고 파일만 옮긴다
- `SVMP_VERSION=2026-09` 빌드에는 MULF가 없다. 2026-12 빌드 사용

### 표준 빌드 우회 (모두 `checks/prestrain_tube`와 coarse `cases`에서 확인)

| 문제 | 우회 |
|---|---|
| 섬유 없는 재료 + prestrain이면 첫 step부터 NaN(`sv_struct.cpp` 섬유 정규화 0/0) | 고체 `Add_mesh`에 `<Fiber_direction_constant> (0,0,1)` |
| XML `<Configuration_file>`이 PETSc에 전달되지 않음(`ls.config` 미설정) | 실행 폴더의 `.petscrc` 또는 `PETSC_OPTIONS`. 방정식 1개면 접두사 없음, FSI처럼 여러 개면 FSI 옵션에 `-fs_` |
| 솔버가 쓴 VTU(raw appended)를 다시 읽지 못함(`The file has no points`). VTK < 9.3.1 + expat ≥ 2.6 조합 문제(이 컨테이너 VTK 9.1 + expat 2.6.1) | `resave.py`(inline binary) 또는 ParaView binary 저장. 클러스터 빌드가 그대로 읽으면 복사만 |
| FSI 행렬에서 고체 절점의 압력 행이 비어 PETSc LU/ILU가 0 pivot으로 실패(BAIJ라 `shift_type nonzero` 거부, `inblocks`도 실패) | ASM + 부분영역 MUMPS LU + null pivot 검출(`-fs_sub_mat_mumps_icntl_24 1`) |

### 선형해법
- Step A(struct 단독): `.petscrc`에 MUMPS 직접해법(`-ksp_type preonly -pc_type lu -pc_factor_mat_solver_type mumps`)
- FSI와 강체벽 유체(v1·v3): GMRES(restart 200, right PC, rtol 1e-4, max 600) + ASM overlap 1 + 부분영역 MUMPS LU + `icntl_24`
- fsils: FSI에서는 수렴하지만 GMRES 약 1,450회/해(짧은 관 반복당 23 s vs ASM+MUMPS 2 s). 강체벽 유체 NS(Schur CG)는
  전체 길이 mesh(벽 쪽 첫 층 3 µm)에서 GMRES 15회 상한에 걸려 수렴하지 않았다(반복당 27 s). 그래서 v1·v3도 PETSc로 바꿨다
- mesh 방정식은 fsils CG(약 135회로 수렴). 로그 dB가 −1 근처인 것은 fsils CG가 마지막 반복 한 번의 감소량만 기록하기 때문이다(`cgrad.cpp`의 `errO = err`)
- LU 재사용(`-ksp_reuse_preconditioner`, FSI는 `-fs_` 접두사): 솔버가 해마다 `KSPSetOperators`를 부르므로 켜면 첫 LU를 끝까지 쓴다.
  맥동 유동에서 GMRES가 계속 늘어(위 v3) v3·FSI는 끄고 정상 유동인 v1만 켰다. 끄면 coarse 4코어 FSI가 약 10배 느리다.
  64코어·level 1.0에서는 코어당 절점이 약 0.27배라 분해 비용이 크게 줄 것으로 추정(미측정). 너무 느리면 켜고 로그의 lsIt를 감시하다가 커지면 끄고 restart로 잇는다
- trilinos-ilut(3판의 클러스터 설정)는 로컬에서 돌려 보지 못했다. FSI에서 같은 빈 압력 행 문제를 겪을 수 있다

### 꼭 알아둘 동작
- **솔버는 NaN이나 선형해 실패가 나도 경고(`The linear system solution has not converged`)만 내고 exit 0으로 끝난다.**
  선형해가 실패하면 해가 0으로 남아 정지 상태 시험은 통과한 것처럼 보인다. 제출 스크립트·체인 검사에서 로그를 grep한다
- WSS: 이전 1/4 모델에서 "약 1/3"로 나온 것은 `post.cpp` `bpost`에서 한 절점이 여러 면에 속하면 마지막 면의 법선으로 덮어쓰는 문제였다(대칭면 근처만).
  전체 원통에서는 lumen과 inlet·outlet이 만나는 양끝 고리에서만 생기고 그곳은 분석에서 뺀다. 솔버 `WSS` 출력을 쓴다
- 저장소 `.gitattributes`가 `*.dat`을 Git LFS로 보낸다. 이 연구 폴더에서는 `.gitattributes`로 일반 파일로 둔다(작업 환경에서 LFS 서버 접근 불가)
- Ubuntu apt의 Trilinos 13.2로는 svMultiPhysics가 빌드되지 않는다(Tpetra 헤더 없음)

## 8. 이 해석으로 시험하는 svMultiPhysics 기능

기준 코드: upstream 5977d9d(MULF Prestrain #785 포함), 수정 없음. 소스 경로는 `Code/Source/solver/`.
상태: ✓ 표준 빌드로 확인 / △ 동작하지만 우회·주의 필요 / ✗ 버그 / ? 아직 안 돌려 봄.

### 8-1. MULF prestrain

| 항목 | XML | 내용 | 상태 |
|---|---|---|---|
| Step A | `<Prestrain> true` + `<Adaptive_time_step><Maximum_time_step>` | Newton마다 `F0 ← (I+∇u)F0`, u = 0으로 되돌림. 결과 VTU에 cell array `Prestrain_F_g<g>` | ✓ hex8, 짧은 관 3e-19, coarse 전체 관 7e-14 |
| Step A 제약 | | struct 1개·mesh 1개, dead load만, Dirichlet 정상 0만, line search·restart·초기값 파일 불가, equal-order 요소만 | ✓ 이 안에서 작성 |
| Step B FSI | `Add_mesh`의 `Prestrain_file_path` + FSI | `fsi.cpp`가 struct 영역 Gauss점마다 F0 적용 | ✓ 짧은 관 정지 잔차 0, 유동 정상. coarse 전체 관 5 step |
| 섬유 없는 재료 + prestrain | | 섬유 벡터 0 정규화로 NaN | ✗ 버그(upstream 미보고). 우회 ✓ |
| Step A 결과 재사용 | | raw appended VTU 재읽기 실패(VTK·expat 조합) | △ 재저장 필요 |
| 접선 강성 변화 | | MULF 후 맥동 변위 +30%(물리) | △ E\* 보정 |
| S0 prestress | `<Prestress>` | 뇌혈관 관에서 발산·느림 | △ 쓰지 않음 |

### 8-2. 구조·유체 기반 기능

| 기능 | XML | 이 해석에서 | 상태 |
|---|---|---|---|
| 구간별 물성 | `Domain_file_path` + `<Domain id="1..3">` | ID는 비트마스크라 작은 번호만. 정의 안 된 ID는 경고 없이 마지막 Domain | △ |
| 준정적 struct | `Time_step_size 1`, ρ∞ 0 | `calib/2_inflate` | ✓ |
| follower 압력 | `<Follower_pressure_load>` | Step A false, 팽창 true | ✓ |
| 방향별 Dirichlet | `<Effective_direction>` | 끝 축방향 + 강체 모드 x/y | ✓ |
| hex mesh FSI | 별도 유체·고체 mesh + `Add_projection` | lumen 절점 일치 | ✓ coarse |
| 유체 초기 압력 | `<Initial_homogeneous_pressure>` | 109 mmHg, 파일 없이 | ✓ |
| 입구 박동 유량 | Dir `Unsteady` + `Temporal_values_file_path`, `Parabolic`, `Impose_flux` | 파일 첫 줄 `점 수  Fourier 계수 수`, 유입은 음수, 주기 = 마지막 − 첫 시간 | ✓ |
| 출구 RCR | Neu `RCR` + `RCR_values` | RK4 적분, restart에 상태 저장 | ✓ coarse 짧게. 주기 압력은 v3에서 확인 예정 |
| mesh 이동 | `type="mesh"`, 입출구 축방향 고정 | | ✓ |
| WSS 출력 | `<WSS>` | `bpost` 다중 면 절점 문제(입출구 고리만) | △ |
| PETSc 선형해법 | `.petscrc` | 7절 | △ `Configuration_file` 미전달 |
| 실패 처리 | | NaN·선형해 실패에도 계속 진행 | △ 로그 검사 필수 |

### 8-3. 선택 케이스

- D1 봉합 고리: domain 하나 추가(junction 폭 0.2 mm, 높은 E). DOMAIN_ID 4
- D2 축방향 사전 신장: Step A는 Dirichlet 0만 허용 → 끝단 축력(Neu/traction)으로 줘야 함. 방법 미정
- D3 native compliance 16%, D4 mesh level 1.5·dt 절반

### 8-4. 코드 수정 후보 (이 연구에서는 하지 않음)

이 브랜치에서 한때 고쳤다가 사용자 결정으로 되돌렸다(121fd7b). upstream 보고나 별도 작업 때 참고할 커밋:
1. 섬유 없는 재료 + prestrain NaN: 섬유 벡터가 0이면 정규화 건너뜀 (7da1358)
2. PETSc `Configuration_file` 전달: `ls.config`에 XML 값을 넣고 MPI로 broadcast (7da1358. broadcast 없이 넣으면 MPI 실행에서 죽음)
3. 결과 VTU/VTP를 inline binary로 써서 재읽기 가능하게 (97c2e0d)
4. PETSc 빈 행 대각에 1 (4abe425). 우회는 MUMPS `icntl_24`
5. S0 prestress 실행에서 응력 출력에 prestress를 두 번 더하는 문제 (7b4e4c4)
6. 새로 찾았으나 손대지 않은 것: `bpost` 다중 면 절점 법선, 선형해 실패·NaN 시 계속 진행, fsils CG dB 기록, MULF Step A 축방향 사전 신장(D2)

## 9. 뇌혈관 ASAtoCoW: struct + MULF prestrain 워크플로우 (별도 작업)

3판 9절 그대로 유효하다(워크플로우 문서 https://claude.ai/artifact/TxT4VXNpccwD5jMUmRvEq7, 파일 `/mnt/project-files/prestrain_mulf/`,
클러스터 `/home/kimsh0109/ssd1/ASAtoCoW_prestrain`). graft 작업에서 확인한 것 중 그쪽에 해당하는 것:
- **"The file has no points"**: 솔버가 쓴 raw appended VTU를 VTK < 9.3.1 + expat ≥ 2.6 조합이 읽지 못해서 생긴다.
  inline binary로 다시 쓴 파일(`resave.py`)은 표준 빌드 Step B가 읽었다. `gate_nodeps.py check --out` 출력도 inline binary면 같을 것으로 보지만 확인하지 않았다
- 유체 초기압이 균일하면 `<Initial_homogeneous_pressure>`로 `make_uniform_pressure.py`(vtk 필요)를 대신할 수 있다. `Initial_pressures_file_path`와 같이 쓰면 오류
- FSI Step B를 PETSc로 풀면 고체 절점 빈 압력 행 때문에 LU/ILU가 실패한다 → ASM + MUMPS `icntl_24`. trilinos-ilut는 미확인
- 솔버가 선형해 실패·NaN에도 exit 0으로 끝나므로, 체인 검사(`gate_nodeps.py`)에 Step B 로그의 `has not converged`·NaN 검사를 넣는 것이 좋다
- `Configuration_file` 대신 실행 폴더 `.petscrc`도 된다(`PETSC_OPTIONS`와 같은 효과)
