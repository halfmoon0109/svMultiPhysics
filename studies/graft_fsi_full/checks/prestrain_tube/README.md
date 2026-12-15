# 짧은 관으로 하는 prestrain 확인

본 계산 전에 빌드와 입력을 확인하는 작은 시험이다. host 재료(neoHookean + M94, E 0.877 MPa, ν 0.45)로 만든
3 mm 균일 관을 쓴다. 내반경은 0.65 mm, 벽은 100 µm다.

| 폴더 | 내용 | 확인할 것 |
|---|---|---|
| `A_struct/` | MULF Step A: 고체 단독, 109 mmHg dead load, 8 step, **섬유 방향 없음** | 잔차가 1e-10 근처까지 내려가고 NaN이 없어야 한다. 변위 0, Cauchy hoop이 Lamé(내면 102.2, 외면 87.7 kPa)와 1–2% 이내 |
| `B_fsi/` | Step B: FSI, 정지 유체, 109 mmHg(`Initial_homogeneous_pressure`, 입출구 Neu 109 mmHg), `Prestrain_file_path` | 벽 변위가 0 근처, 유체 압력은 109 mmHg 유지, 속도는 0 근처 |

이 브랜치 빌드(4코어)에서 얻은 값:

| | 벽 변위 최대 | 유체 p − 109 mmHg | 유체 속도 최대 | hoop 내면 / 외면 (Lamé 102.2 / 87.7) |
|---|---|---|---|---|
| A step 8 | 0 | – | – | 101.2 / 85.8 kPa |
| B step 2 | 3.6e-13 µm | ±1e-10 Pa | 2e-10 mm/s | 101.2 / 85.8 kPa |
| B step 4 | 2.4e-13 µm | ±7e-11 Pa | 2e-10 mm/s | 101.2 / 85.8 kPa |
Step A 잔차는 4.2e3 → 2.1e-3 → 2e-10으로 내려갔다(수정 전 빌드는 첫 step 두 번째 반복부터 NaN).

`A_struct`는 이 브랜치의 수정이 들어간 빌드인지도 확인해 준다. 수정이 없으면(커밋 7da1358 이전)
첫 step에서 잔차가 NaN이 된다. 이때 솔버는 멈추지 않고 정상 종료한다.
`<Configuration_file>`도 그 수정이 있어야 PETSc에 전달된다. 로그에 `use linear solver config. from file.`이 나오면 전달된 것이다.

## 실행

```bash
cd studies/graft_fsi_full
python scripts/make_mesh.py mesh/tube3mm --Lin 0 --Lh 0.1 --Lg 0.1 --Lout 0 --level 0.6 --hzmax 0.01
```

```bash
cd checks/prestrain_tube/A_struct && mpirun -np 1 svmultiphysics solver.xml
```

```bash
cd checks/prestrain_tube/B_fsi && mpirun -np 4 svmultiphysics solver.xml
```

```bash
python checks/prestrain_tube/check.py checks/prestrain_tube/A_struct/1-procs
```

```bash
python checks/prestrain_tube/check.py checks/prestrain_tube/B_fsi/4-procs
```

- `B_fsi/solver.xml`의 `Prestrain_file_path`는 `../A_struct/1-procs/result_008.vtu`다. Step A를 다른 프로세스 수로 돌렸으면 폴더 이름을 바꾼다
- Step A 결과를 그대로 읽는다(python 재저장 불필요). 단, 커밋 97c2e0d 이후 빌드가 쓴 파일이어야 한다.
  그 전 빌드는 raw appended 형식으로 쓰는데, VTK < 9.3.1 + expat ≥ 2.6 조합(예: Ubuntu 24.04)은 이 형식을 읽지 못해
  `The file has no points`로 멈춘다. 이때는 `studies/graft_fsi/scripts/resave.py`로 다시 저장한다
- 관 전체가 host 재료다. Step A는 재료를 하나만 정의하고, Step B는 고체 `Add_mesh`의 `<Domain> 1`로 mesh의 DOMAIN_ID(1/2/3)를 덮어쓴다
- 정지 상태에서 시작하므로 첫 잔차가 거의 0이다. 상대 수렴 기준(`Tolerance`)에 닿지 않아 매 step `Max_iterations`까지 돈다. 정상이다.
  결합(coupled) 반복은 FSI와 mesh 방정식 중 큰 `Max_iterations`까지 돌기 때문에 둘 다 3으로 둔다
- 선형해법은 전체 행렬 MUMPS LU라 4코어에서 반복당 약 50 s 걸린다(미지수 11만). 본 계산에는 PLAN.md 6절의 ASM 설정을 쓴다
