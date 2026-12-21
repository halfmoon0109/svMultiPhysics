# 계획: rat 대동맥 graft compliance FSI (전체 원통)

조직공학 기말 발표 Figure 1("Compliance-matched vascular graft")용 해석으로 시작했다.
2026-12-17부터는 발표에 쓰지 않고, 전체 원통 FSI와 MULF가 클러스터에서 잘 도는지만 확인한다(FSI 2주기 중 2주기째만 저장, calib·v3 생략).
기존 계획(사용자 문서 "FSI 수행 정리", 2026-12-05)과 다른 대화의 인계 문서(HANDOFF_1.md)를 바탕으로,
이후 결정한 내용을 합쳤다. 이전 1/4 모델 결과는 `studies/graft_fsi/`에 참고용으로 남아 있다.

## 1. 질문

1. Stiff graft(ST)에서 접합부 벽 변위가 어떻게 바뀌는가 (전이 길이, 봉합선 변위)
2. 접합부 벽 응력이 원위 host 대비 얼마나 커지는가
3. 접합부 주변 WSS·OSI가 compliance-matched graft(CM)와 다른가

부수 목적: svMultiPhysics MULF prestrain 기능 검증, 전체 원통 FSI 동작 확인.

## 2. 결정된 사항

### 형상과 mesh
- 전체 원통(대칭면 없음), 내반경 0.65 mm, **벽 두께 host = graft = 100 µm** (단차 없음)
  - 이전에는 graft 150 µm였다(Martinet 2026의 graft 두께). 다른 두께로 둘 이유가 없어 맞췄다
- 축 배치: 입구 연장 1.5 mm | host 5 mm | graft 5 mm | host 5 mm | 출구 연장 1 mm (전체 17.5 mm).
  연장 구간은 host 재료이고 분석에서 뺀다(입구 끝단 벽 구속, 출구 경계 영향)
- 위치 기준: 근위 봉합선은 파일 좌표 z = 6.5 mm, 원위 봉합선은 z = 11.5 mm
- 구조 hex mesh: `scripts/make_mesh.py` (단위 mm, 면 이름은 인계 문서 입력과 같음)
  - 고체 면: lumen, outer, end_in, end_out, end_in_fixx/fixy, end_out_fixx/fixy
  - 유체 면: lumen, inlet, outlet. 유체·고체 lumen 절점 일치
  - `solid/domain_id.dat`: 1 host 근위(입구 연장 포함), 2 graft, 3 host 원위(출구 연장 포함)
- 해상도(level 1.0, 본 계산용): 축 25 µm(접합부 ±1 mm) → 150 µm, 원주 40, 벽 6층(16.7 µm),
  유체 경계층 12층(첫 층 3 µm). 고체 70k hex, 유체 203k hex
- 격자 수렴(D4): level 1.0 vs 1.5 (972k hex). 클러스터 64코어, 1 TB 기준으로 감당 가능

### 재료
- `struct`, neoHookean + M94, ν = 0.45, 벽 밀도 1.1e-3, 혈액 1.06e-3 g/mm³, 점도 3.5e-3 Pa·s
- **고체 `Add_mesh`에 `<Fiber_direction_constant> (0,0,1)`** (Step A, B 모두). 섬유 없는 재료 + prestrain이면
  표준 빌드에서 첫 step부터 NaN이 된다(`sv_struct.cpp`의 섬유 정규화 0/0). neoHookean은 섬유를 쓰지 않아 결과는 같다
- 목표 맥동 반경 변위(109→156 mmHg, prestrain 후): host 39.6, CM 36.7, ST 4.6 µm
  (compliance 13/12/1.5 %/100 mmHg에서 나옴. 두께와 무관해서 바뀌지 않음)
- 설계 E(얇은 벽 역산, 100 µm): host 0.67, CM 약 0.73, ST 약 5.8 MPa
- **보정 E\*는 재료별로 다시 맞춘다.** prestrain 후 접선 강성이 변형 수준에 따라 달라서
  (인계 문서: host 0.727 → 0.877 MPa, ST 4.07 → 4.18 MPa) 한 비율로 맞출 수 없다.
  인계 문서의 host E\* 0.877은 tet mesh 값이라 hex mesh에서 확인만 하고, CM·ST는 새로 맞춘다
- coarse mesh(level 0.6) 보정 결과(표준 빌드, `cases/calib`): host 0.877 → 39.52 µm, CM 0.920 → 37.06 µm,
  ST 5.75 → 4.61 µm. 초안 E\*는 host 0.875, CM 0.927, ST 5.75 MPa. level 1.0에서 다시 확인한다(`cases/README.md`)

### prestress
- MULF Prestrain (upstream #785, 표준 빌드에 포함). Step A: 고체 단독, 109 mmHg dead load, E\*.
  Step B: FSI, 고체 `Add_mesh`에 `Prestrain_file_path`(Step A 마지막 결과, `Prestrain_F_g0..7` 셀 배열)
  - **Step A 결과는 다시 저장해서 넣는다**(`scripts/resave.py` 또는 ParaView binary 저장).
    솔버가 쓰는 raw appended VTU를 VTK < 9.3.1 + expat ≥ 2.6 조합은 읽지 못한다(`The file has no points`).
    클러스터에 python이 없으므로 Step A 결과 파일만 내려받아 변환 후 올린다. 클러스터 빌드가 읽을 수 있으면 그대로 복사
  - Step A 제약(코드 확인): struct 방정식 1개, mesh 1개, `Follower_pressure_load false`, Dir 경계는 정상 0,
    line search·restart·초기값 파일 불가, equal-order 요소만(`nFs == 1`). **hex8 가능**
  - hex mesh 확인(표준 빌드, 짧은 관 3 mm, E 0.877 MPa, `checks/prestrain_tube/`): Step A 잔차 Ri/R0 → 3e-19, 변위 0,
    Cauchy hoop 내면 101.2 / 외면 85.8 kPa vs Lamé 102.2 / 87.7 kPa. FSI Step B 정지 상태에서 잔차가 처음부터 0(평형)
- 유체 초기 압력 109 mmHg: `GeneralSimulationParameters`의 `<Initial_homogeneous_pressure> 14532.1 </...>`.
  파일이 필요 없어 클러스터에서 python 없이 된다(`Initial_pressures_file_path`와 함께 쓰지 않는다)

### 경계조건
- 입구: Greve 2006(doi:10.1152/ajpheart.00274.2006) Fig. 4B 쥐 평균 파형의 모양을
  T = 0.172 s, 평균 0.45 mL/s(평균 유속 0.34 m/s)로 스케일(`scripts/make_inflow.py`).
  그림의 12점을 주기 PCHIP으로 잇고(Fourier로 직접 맞추면 점 사이가 흔들림), 파일에는 401점·64계수로 넣는다.
  시간 0은 graft 중앙 압력 최소(이완기) 시점으로 옮겨 Step A의 109 mmHg에서 시작한다.
  역류 없음 → OSI는 부차 지표. 속도 분포는 포물선(`Impose_flux`)
- 출구: RCR. 관의 저항·관성을 넣은 0D 모델로 graft 중앙 109/156 mmHg에 맞췄다:
  Rp 3.6478, Rd 32.8301 Pa·s/mm³, C 2.29539e-2 mm³/Pa(RdC 754 ms), 원위압 0, 초기 커패시터 압력 14072.1 Pa.
  Rp/(Rp+Rd) = 0.10(Rp = 특성 임피던스 5.6이면 이 파형으로 맥압이 60 mmHg 이상). 강체벽 해석(검증 3)으로 확인.
  `Backflow_stabilization_coefficient` 0.2
- 벽 끝: 축방향 고정, end_*_fixx는 x, end_*_fixy는 y도 고정(강체 운동 제거, 반경 방향은 자유).
  인계 문서: 이 구속이 없으면 선형해법이 수렴하지 않음
- 파동 반사: 파장 c·T ≈ 7 m/s × 0.172 s ≈ 1.2 m로 관 길이(17.5 mm)보다 훨씬 길어 관 안 반사는 무시할 수준.
  압력 파형은 RCR이 정한다. 관 양끝 압력차만 확인한다

### 시간
- dt = T/1000 (0.172 ms), 3주기 이상, 마지막 두 주기 차이로 주기 수렴 확인

## 3. 기존 결과 중 다시 해야 하는 것

| 항목 | 상태 |
|---|---|
| thin-shell 기준값(봉합선 변위 38.1/11.0 µm, 전이 길이, bending 43/44 kPa) | graft 150 µm 기준 → **100 µm로 재계산 필요** |
| 단계 0 B·C (클러스터 제출분 포함) | graft 150 µm → **폐기, 새 mesh로 다시** |
| 단계 0 A, 단계 1 (가)(나)(다) | 균일 host 관이라 두께 변경 영향 없음 → prestrain 검증 결과로 유효. FSI와 같은 hex mesh로 한 번 더 확인 권장 |
| 보정 E\* | host는 확인, CM·ST는 새로 |

## 4. 검증 단계 (FSI 전)

1. 강체벽 정상 Poiseuille: WSS가 해석해 7.3 Pa(0.45 mL/s, R 0.65 mm) 대비 2% 이내
2. 구조 단독 Lamé: 균일 관 변위·응력
3. 강체벽 맥동 유동: 입구 파형 + RCR로 109/156 mmHg 재현 (0D 튜닝 확인)
4. MULF Step A 잔차 수렴과 이완기 직경 1.300 mm 유지
5. 짧은 관 prestrain·FSI 확인(`checks/prestrain_tube/`): Step A → 재저장 → FSI 정지(B_static)·유동(B_flow).
   표준 빌드 + 우회로 통과(값은 그 README). 클러스터에서 먼저 돌려 우회와 선형해법 설정을 확인한다

## 5. 후처리

- WSS는 **솔버 `WSS` 출력을 쓴다.** 이전 1/4 모델에서 "약 1/3"로 나온 것은 대칭면 근처 절점만의 문제였다
  (z = 2.5 mm 고리: θ 22.5–67.5°는 16.27 vs Poiseuille 16.46, −1.2%; 0°/90°는 3.28, 11.25°/78.75°는 10.86).
  원인은 `post.cpp` `bpost`: 한 절점이 여러 면에 속하면 마지막 면의 법선으로 덮어쓰고 다른 면의 적분이 섞인다.
  전체 원통에서는 lumen이 inlet·outlet과 만나는 양끝 고리에서만 생기고, 그곳은 분석에서 빼는 연장 구간이다.
  확인용으로 한 단면에서 벽 근처 속도 기울기 값과 비교한다(`studies/graft_fsi/scripts/post_fsi.py`)
- 이전 1/4 모델 TAWSS(5.9 Pa) < Poiseuille(7.3 Pa)는 출력 오류가 아니라 벽 팽창·맥동 효과일 가능성이 크다. 검증 3(강체벽 맥동)에서 확인
- 뽑을 결과: 수축기 반경 변위 축방향 분포(A·B·C 겹침), 원주·축·von Mises 응력 분포와 접합부/원위 host 비,
  TAWSS·OSI 분포(접합부 ±1 mm, graft 중앙 평균), 구간별 P–D compliance, prestress (가)(나)(다) 비교표
- 접합부 응력은 재료 경계가 표면과 만나는 모서리에 약한 집중이 있으므로 내면 hoop와 격자 수렴 결과로 보고

## 6. 환경 메모 (인계 문서)

- 클러스터: python 없음 → sbatch는 python 없이 동작해야 함. 검사·보정은 표준 라이브러리만 쓰는 `prestrain_mulf/gate_nodeps.py` 재사용
- `SVMP_VERSION=2026-12` 빌드 사용(MULF 포함)
- **코드는 고치지 않은 표준 빌드를 쓰고 입력으로 우회한다.** 이 브랜치의 솔버 코드는 upstream 5977d9d와 같다
  (예전 코드 수정 커밋은 모두 되돌렸다). 우회는 모두 이 표준 빌드로 `checks/prestrain_tube/`에서 확인했다
- FSI(`2_fsi`)는 같은 소스를 PETSc 3.26.1(MUMPS 5.9.1, OpenBLAS)로 빌드한 `SVMP_VERSION=2026-12-petsc`로 돌린다. 나머지는 `2026-12`
- `cases/`의 LS(클러스터 trilinos 빌드, Trilinos 16.0.0): struct fsils GMRES, 유체 `trilinos-ilut`. 로컬 Trilinos 18 + 표준 코드로 확인했다.
  내장 `trilinos-ml`은 Trilinos 16 MueLu가 설정 하나(`aggregation: strength-of-connection: measure`)를 거부해 클러스터에서 바로 멈췄다
  (`cases/README.md` 선형해법). 처음 둔 `trilinos-ilut`는 클러스터 Step A에서 잔차가 전혀 줄지 않았다. 표준 코드는 ILU의 fill·drop 값을
  Schwarz 안쪽 sublist에 넣지 않아 Ifpack2가 무시하고 기본값으로 돈다. 유체는 되지만 고체·FSI는 안 된다
- PETSc 옵션: XML `<Configuration_file>`은 전달되지 않는다. 실행 폴더의 `petscrc`(PETSc는 `.petscrc`와 점 없는 `petscrc`를 둘 다 읽는다. 숨김 파일이 업로드에서 빠져 점 없는 이름을 쓴다. 또는 `PETSC_OPTIONS` 환경변수)로 넘긴다.
  struct 단독(Step A)은 접두사 없음, FSI처럼 방정식이 여러 개면 FSI 방정식 옵션 앞에 `-fs_`
- FSI 선형해법(표준 빌드에서 확인): 고체 절점의 압력 행이 비어 있어 PETSc 자체 LU/ILU는 0 pivot으로 실패한다
  (BAIJ 행렬이라 `shift_type nonzero`도 거부됨). ASM 부분영역을 MUMPS로 풀고 null pivot 검출을 켠다:
  `-fs_ksp_type gmres -fs_ksp_gmres_restart 200 -fs_ksp_pc_side right -fs_ksp_rtol 1e-4 -fs_ksp_max_it 600
  -fs_pc_type asm -fs_pc_asm_overlap 1 -fs_sub_pc_type lu -fs_sub_pc_factor_mat_solver_type mumps -fs_sub_mat_mumps_icntl_24 1`
  (짧은 관 확인에서는 `-fs_ksp_reuse_preconditioner`도 썼다). 짧은 관에서 GMRES 11–13회/해, 반복당 약 2 s(4코어).
  대안 fsils는 수렴하지만 GMRES 약 1,450회/해(반복당 23 s). Trilinos 전처리는 위와 같이 안 되고 fsils는 전체 mesh에서 너무 느려서
  FSI는 PETSc 빌드로 돌린다. level 1.0 짧은 관 16분할(로컬 PETSc 3.19, OpenBLAS): 42–52회/해, Newton 3회에 −61 dB
  (fsils는 502회/해, −15 dB). 4분할·전체 mesh는 로컬 메모리 15 GB를 넘었다. 전체 mesh 64분할은 클러스터 첫 실행에서 확인
- 클러스터 첫 FSI는 7초 만에 PETSc SEGV. svMultiPhysics 실행 파일이 내보내는 자체 METIS 5.2.1 심볼과 PETSc 빌드 MUMPS의 METIS 5.1.0이 섞인 것으로 보고,
  MUMPS 순서를 PORD로 고정했다(`-fs_sub_mat_mumps_icntl_7 4`, 로컬 확인 때와 같은 순서)
- 강체벽 유체 단독(검증 1·3)도 같은 PETSc 설정(접두사 없음)을 쓴다. fsils NS는 전체 길이 mesh(벽 쪽 첫 층 3 µm)에서 수렴하지 않았다.
  LU 재사용(`-ksp_reuse_preconditioner`)은 첫 LU를 끝까지 쓴다. 맥동 유동에서는 GMRES가 계속 늘어(coarse v3: 75 step에 13 → 60회)
  v3·FSI에서는 끄고, 정상 유동인 v1에서만 켰다. 끄면 FSI 결합 반복당 비용이 coarse 4코어에서 약 10배(`cases/README.md`)
- **솔버는 NaN이나 선형해 실패가 나도 경고만 내고 정상 종료(exit 0)한다.** 선형해가 실패하면 해가 0으로 남아
  정지 상태 시험은 통과한 것처럼 보인다. 제출 스크립트에서 로그의 `has not converged`와 NaN을 검사한다
- Step A 결과 재저장(prestress 절 참고). 이전 1/4 모델에서 `resave.py`가 필요했던 이유도 같다

## 7. 순서

입력 초안은 `cases/`에 있다(실행 방법과 고칠 값은 `cases/README.md`).

1. thin-shell 기준값 재계산 (100 µm)
2. 검증 5(짧은 관 prestrain·FSI)를 클러스터에서 먼저 돌려 우회·선형해법 확인, 검증 1·2 (Poiseuille, Lamé) — hex mesh 확인
3. E\* 보정 (균일 관: host, CM, ST) — coarse 완료, level 1.0에서 재확인
4. 단계 0 B·C 재실행, 단계 1 hex mesh 확인
5. 입구 파형 디지털화, 0D RCR 튜닝(완료) → 검증 3
6. FSI A·B·C (MULF Step A → Step B), 3주기 이상. 지금은 작동 확인용 2주기(`cases/README.md`)
7. 선택: D4(mesh 1.5, dt 절반), D1 봉합 고리, D2 축방향 사전신장, D3 native compliance 16%
