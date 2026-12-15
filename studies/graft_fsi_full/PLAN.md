# 계획: rat 대동맥 graft compliance FSI (전체 원통)

조직공학 기말 발표 Figure 1("Compliance-matched vascular graft")용 해석이다.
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
- 모든 Add_mesh에 `Fiber_direction_constant (0,0,1)` (섬유 없는 neoHookean + prestrain NaN 버그 우회, 인계 문서)
- 목표 맥동 반경 변위(109→156 mmHg, prestrain 후): host 39.6, CM 36.7, ST 4.6 µm
  (compliance 13/12/1.5 %/100 mmHg에서 나옴. 두께와 무관해서 바뀌지 않음)
- 설계 E(얇은 벽 역산, 100 µm): host 0.67, CM 약 0.73, ST 약 5.8 MPa
- **보정 E\*는 재료별로 다시 맞춘다.** prestrain 후 접선 강성이 변형 수준에 따라 달라서
  (인계 문서: host 0.727 → 0.877 MPa, ST 4.07 → 4.18 MPa) 한 비율로 맞출 수 없다.
  인계 문서의 host E\* 0.877은 tet mesh 값이라 hex mesh에서 확인만 하고, CM·ST는 새로 맞춘다

### prestress
- MULF Prestrain (이 브랜치에 #785 포함). Step A: 고체 단독, 109 mmHg dead load, E\*.
  Step B: FSI, `Add_mesh`에 `Prestrain_file_path`, follower 압력
- 유체 초기 압력 109 mmHg (`Initial_pressures_file_path`)

### 경계조건
- 입구: Greve 2006(doi:10.1152/ajpheart.00274.2006) Fig. 4B 쥐 평균 파형의 모양을
  T = 0.172 s, 평균 0.45 mL/s(평균 유속 0.34 m/s)로 스케일. 점이 12개라 Fourier 5–6 모드.
  역류 없음 → OSI는 부차 지표. 속도 분포는 포물선(또는 Womersley, α ≈ 2.2)
- 출구: RCR, 0D Windkessel로 109/156 mmHg에 맞춘 뒤 강체벽 해석으로 확인. 원위압 0, 초기압 109 mmHg.
  `Backflow_stabilization_coefficient` 유지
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

## 5. 후처리

- WSS는 솔버의 FSI 경계 `WSS` 출력을 쓰지 않고 벽 근처 속도 기울기로 계산
  (이전 1/4 모델에서 솔버 출력이 약 1/3로 나옴. `studies/graft_fsi/scripts/post_fsi.py` 참고)
- 뽑을 결과: 수축기 반경 변위 축방향 분포(A·B·C 겹침), 원주·축·von Mises 응력 분포와 접합부/원위 host 비,
  TAWSS·OSI 분포(접합부 ±1 mm, graft 중앙 평균), 구간별 P–D compliance, prestress (가)(나)(다) 비교표
- 접합부 응력은 재료 경계가 표면과 만나는 모서리에 약한 집중이 있으므로 내면 hoop와 격자 수렴 결과로 보고

## 6. 환경 메모 (인계 문서)

- 클러스터: python 없음 → sbatch는 python 없이 동작해야 함. 검사·보정은 표준 라이브러리만 쓰는 `prestrain_mulf/gate_nodeps.py` 재사용
- `SVMP_VERSION=2026-12` 빌드 사용(MULF 포함)
- 선형해법: trilinos-ilut 또는 PETSc+MUMPS. PETSc 옵션은 `PETSC_OPTIONS` 환경변수(XML `Configuration_file`이 전달되지 않음)
- **확인 필요**: PETSc로 FSI를 풀면 고체 영역의 비어 있는 압력 행 때문에 전처리기가 실패한 적이 있다.
  이 브랜치 커밋 4abe425(`petsc_impl.cpp`)에서 고쳤는데 클러스터 빌드에는 없을 수 있다. 없으면 trilinos로 풀거나 이 수정을 넣는다
- `Prestress`(S0 방식) 사용 시 Stress 출력이 2배가 되는 버그는 커밋 7b4e4c4에서 고침. MULF Prestrain 경로에서 같은 문제가 있는지는 Step A 출력으로 확인

## 7. 순서

1. thin-shell 기준값 재계산 (100 µm)
2. 검증 1·2 (Poiseuille, Lamé) — hex mesh 확인
3. E\* 보정 (균일 관: host, CM, ST)
4. 단계 0 B·C 재실행, 단계 1 hex mesh 확인
5. 입구 파형 디지털화 → Fourier, 0D RCR 튜닝 → 검증 3
6. FSI A·B·C (MULF Step A → Step B), 3주기 이상
7. 선택: D4(mesh 1.5, dt 절반), D1 봉합 고리, D2 축방향 사전신장, D3 native compliance 16%
