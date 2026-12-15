# 짧은 관으로 하는 prestrain·FSI 확인 (표준 빌드 + 우회)

본 계산 전에 빌드, 입력, 우회 방법을 확인하는 작은 시험이다. 재료는 host(neoHookean + M94, E 0.877 MPa, ν 0.45)이고,
3 mm 균일 관(내반경 0.65 mm, 벽 100 µm)을 쓴다.
입력은 **코드를 고치지 않은 표준 빌드**(upstream 5977d9d, 클러스터 `SVMP_VERSION=2026-12`와 같은 계열)를 기준으로 썼다.

| 폴더 | 내용 | 확인할 것 |
|---|---|---|
| `A_struct/` | MULF Step A: 고체 단독, 109 mmHg dead load, 8 step | 로그에 NaN·미수렴 없음, 잔차 감소, 변위 0, Cauchy hoop이 Lamé(내면 102.2, 외면 87.7 kPa)와 1–2% 이내 |
| `B_static/` | Step B: FSI, 정지 유체, 입출구 모두 109 mmHg | prestrain이 하중과 평형이면 잔차가 0이다. 벽 변위 0, 압력 109 mmHg 유지, hoop 응력은 Step A와 같음 |
| `B_flow/` | Step B: 출구만 50 Pa 낮춤, 4 step | 선형해법 확인. 미수렴 경고 없음, step마다 비선형 잔차 감소, 압력이 떨어진 만큼 벽이 조금 수축 |

## 우회 (표준 빌드에서 필요한 것)

| 문제 | 우회 | 넣은 곳 |
|---|---|---|
| 섬유 없는 재료 + prestrain이면 첫 step부터 NaN (`sv_struct.cpp`의 섬유 정규화 0/0) | 고체 `Add_mesh`에 `<Fiber_direction_constant> (0,0,1)`. neoHookean은 섬유를 쓰지 않아 결과는 같다 | A, B 모두 |
| XML `<Configuration_file>`이 PETSc에 전달되지 않음 | 실행 폴더의 `.petscrc`(PETSc가 시작할 때 읽는다). 방정식이 여러 개인 FSI는 옵션 앞에 `-fs_` | 각 폴더 `.petscrc` |
| 솔버가 쓴 결과 VTU(raw appended)를 다시 읽지 못함(`The file has no points`). VTK < 9.3.1 + expat ≥ 2.6 조합의 문제 | Step A 결과를 python+VTK로 다시 저장(`resave.py`)하거나 ParaView에서 binary로 저장 | `prestrain.vtu` |
| FSI 행렬에서 고체 절점의 압력 행이 비어 있어 LU가 0 pivot으로 실패 | ASM 부분영역 LU를 MUMPS로 풀고 null pivot 검출: `-fs_sub_pc_factor_mat_solver_type mumps -fs_sub_mat_mumps_icntl_24 1` | `B_*/.petscrc` |

- PETSc 자체 LU에 `-fs_sub_pc_factor_shift_type nonzero`를 주면 `Only MAT_SHIFT_NONE and MAT_SHIFT_INBLOCKS are supported for BAIJ matrix`로 거부된다.
  `inblocks`도 PC가 실패했다. 둘 다 선형해가 0으로 남는데 **솔버는 경고만 내고 계속 돈다.**
  정지 상태 시험(`B_static`)은 이때도 변위 0이 나와 통과한 것처럼 보이므로, `check.py`는 로그의 미수렴 경고와 NaN을 먼저 센다
- fsils(XML `<Linear_algebra type="fsils">`)도 수렴했지만 GMRES가 선형해 한 번에 약 1,450회 돌았다(반복당 23 s, ASM+MUMPS는 2 s). PETSc가 없는 빌드에서의 대안이다
- 이 브랜치에는 위 문제들을 코드에서 고친 커밋이 있지만(7da1358, 97c2e0d, 4abe425) 이 연구에서는 쓰지 않는다

## 표준 빌드에서 얻은 값 (4코어)

| | 로그 | 벽 변위 | 유체 p − 109 mmHg | 유체 속도 최대 | hoop 내면 / 외면 (kPa) |
|---|---|---|---|---|---|
| A step 8 | NaN·미수렴 0, Ri/R0 1e-2 → 5e-13 → 3e-19 | 0 | – | – | 101.2 / 85.8 |
| B_static step 4 | 미수렴 0 (잔차가 처음부터 0) | 0 | 0 | 0 | 101.2 / 85.8 |
| B_flow step 4 | 미수렴 0, GMRES 11–13회/해, step 끝 Ri/R0 1.7e-3–5.9e-3 | u_r −0.02 ~ −0.26 µm | −49 Pa | 12 mm/s | 100.8 / 85.5 |

B_flow의 수축은 크기가 맞는다. 압력이 약 60 Pa 떨어지면 host compliance(47 mmHg당 39.6 µm)로 0.38 µm다.

## 실행

```bash
cd studies/graft_fsi_full
python scripts/make_mesh.py mesh/tube3mm --Lin 0 --Lh 0.1 --Lg 0.1 --Lout 0 --level 0.6 --hzmax 0.01
```

```bash
cd checks/prestrain_tube/A_struct && mpirun -np 1 svmultiphysics solver.xml > log.txt
```

Step A 결과를 다시 저장한다. 클러스터에 python이 없으면 `result_008.vtu`를 가져와 python+VTK가 있는 곳에서 돌리고 `prestrain.vtu`를 다시 올린다.

```bash
cd checks/prestrain_tube && python ../../../graft_fsi/scripts/resave.py A_struct/1-procs/result_008.vtu prestrain.vtu
```

```bash
cd checks/prestrain_tube/B_static && mpirun -np 4 svmultiphysics solver.xml > log.txt
```

```bash
cd checks/prestrain_tube/B_flow && mpirun -np 4 svmultiphysics solver.xml > log.txt
```

```bash
cd checks/prestrain_tube && for d in A_struct/1-procs B_static/4-procs B_flow/4-procs; do python check.py $d; done
```

- 클러스터 빌드가 raw appended VTU를 읽을 수 있으면(VTK ≥ 9.3.1 또는 expat < 2.6) 재저장 없이 `cp A_struct/1-procs/result_008.vtu prestrain.vtu`로 된다.
  읽지 못하면 B가 시작하자마자 `The file has no points`로 멈추니 바로 알 수 있다
- Step A를 다른 프로세스 수로 돌렸으면 결과 폴더 이름(`N-procs`)이 바뀐다
- 관 전체가 host 재료다. Step B는 고체 `Add_mesh`의 `<Domain> 1`로 mesh의 DOMAIN_ID(1/2/3)를 덮어쓴다
- 상대 수렴 기준은 run 첫 잔차 기준이라 정지 상태에서 시작하면 닿지 않고 매 step `Max_iterations`까지 돈다. 정상이다.
  결합 반복은 FSI와 mesh 방정식 중 큰 `Max_iterations`까지 돌기 때문에 둘을 같게 둔다
