#!/usr/bin/env python3
"""Generate svMultiPhysics input decks (CGS units) for the graft study.

  make_case.py RUNDIR --mesh mesh/graft150 --E 6.7e6 3.85e7 6.7e6 [--Ering 0] STAGE [options]

STAGE:
  struct     structure only, pressure ramp p0 -> p1 on the inner wall (quasi-static)
  rigid      rigid-wall steady diastolic flow (initial condition + prestress load)
  prestress  prestress computation, loaded with the rigid-wall pressure field
  fsi        ALE FSI, prestressed wall, pulsatile inflow + outlet pressure waveform
"""
import argparse
import os
import numpy as np

MMHG = 1333.22
T_CYCLE = 0.172
P_DIA, P_SYS = 109.0, 156.0
Q_MIN, Q_MAX = 0.10, 1.50            # mL/s, full vessel (mean = 0.45 mL/s)
RHO_F, MU_F, RHO_S, NU_S = 1.06, 0.035, 1.1, 0.45
R_IN = 0.065


def bump(phi, peak, end):
    """C1 periodic bump: 0 at phi=0, 1 at phi=peak, back to 0 at phi=end, 0 until 1."""
    phi = np.mod(phi, 1.0)
    return np.where(phi < peak, np.sin(0.5 * np.pi * phi / peak) ** 2,
                    np.where(phi < end, np.cos(0.5 * np.pi * (phi - peak) / (end - peak)) ** 2, 0.0))


def p_wave(t):      # mmHg
    return P_DIA + (P_SYS - P_DIA) * bump(t / T_CYCLE, 0.28, 1.0)


def q_wave(t):      # mL/s, full vessel
    return Q_MIN + (Q_MAX - Q_MIN) * bump(t / T_CYCLE, 0.18, 0.50)


HEAD = """<?xml version="1.0" encoding="UTF-8" ?>
<svMultiPhysicsFile version="0.1">
<GeneralSimulationParameters>
  <Continue_previous_simulation> 0 </Continue_previous_simulation>
  <Number_of_spatial_dimensions> 3 </Number_of_spatial_dimensions>
  <Number_of_time_steps> {nts} </Number_of_time_steps>
  <Time_step_size> {dt} </Time_step_size>
  <Spectral_radius_of_infinite_time_step> {rho} </Spectral_radius_of_infinite_time_step>
  <Save_results_to_VTK_format> 1 </Save_results_to_VTK_format>
  <Name_prefix_of_saved_VTK_files> result </Name_prefix_of_saved_VTK_files>
  <Increment_in_saving_VTK_files> {save} </Increment_in_saving_VTK_files>
  <Start_saving_after_time_step> 1 </Start_saving_after_time_step>
  <Increment_in_saving_restart_files> {restart} </Increment_in_saving_restart_files>
  <Verbose> 1 </Verbose>
  <Warning> 0 </Warning>
  <Debug> 0 </Debug>
</GeneralSimulationParameters>
"""


def face(name, path):
    return f'  <Add_face name="{name}"> <Face_file_path> {path} </Face_file_path> </Add_face>\n'


def fluid_mesh(m, extra=""):
    s = f'<Add_mesh name="lumen" >\n  <Mesh_file_path> {m}/fluid/mesh-complete.mesh.vtu </Mesh_file_path>\n'
    for f_, v in (("lumen_inlet", "start"), ("lumen_outlet", "end"), ("lumen_wall", "interface"), ("lumen_symx", "symx"), ("lumen_symy", "symy")):
        s += face(f_, f"{m}/fluid/mesh-surfaces/{v}.vtp")
    return s + "  <Domain> 0 </Domain>\n" + extra + "</Add_mesh>\n\n"


def solid_mesh(m, extra=""):
    s = f'<Add_mesh name="wall" >\n  <Mesh_file_path> {m}/solid/mesh-complete.mesh.vtu </Mesh_file_path>\n'
    for f_, v in (("wall_start", "start"), ("wall_end", "end"), ("wall_inner", "interface"), ("wall_symx", "symx"), ("wall_symy", "symy")):
        s += face(f_, f"{m}/solid/mesh-surfaces/{v}.vtp")
    return s + f"  <Domain_file_path> {m}/solid/mesh-complete.mesh.vtu </Domain_file_path>\n" + extra + "</Add_mesh>\n\n"


def solid_domains(E, eq="", ind="   "):
    s = ""
    for i, e in enumerate(E, start=1):
        s += f"""{ind}<Domain id="{i}" >
{ind}   {eq}<Constitutive_model type="neoHookean"> </Constitutive_model>
{ind}   <Dilational_penalty_model> ST91 </Dilational_penalty_model>
{ind}   <Density> {RHO_S} </Density>
{ind}   <Elasticity_modulus> {e:.6e} </Elasticity_modulus>
{ind}   <Poisson_ratio> {NU_S} </Poisson_ratio>
{ind}</Domain>
"""
    return s


def dir0(name, d):
    return f'   <Add_BC name="{name}" > <Type> Dir </Type> <Value> 0.0 </Value> <Effective_direction> {d} </Effective_direction> <Zero_out_perimeter> false </Zero_out_perimeter> </Add_BC>\n'


WALL_BC = dir0("wall_start", "(0, 0, 1)") + dir0("wall_end", "(0, 0, 1)") + dir0("wall_symx", "(1, 0, 0)") + dir0("wall_symy", "(0, 1, 0)")
FLUID_SYM = dir0("lumen_symx", "(1, 0, 0)") + dir0("lumen_symy", "(0, 1, 0)")
SOLID_OUT = """   <Output type="Spatial" >
     <Displacement> true </Displacement>
     <Stress> true </Stress>
     <Cauchy_stress> true </Cauchy_stress>
     <VonMises_stress> true </VonMises_stress>
   </Output>
"""


def struct_ls(tol="1e-8"):
    return f"""   <LS type="GMRES" >
      <Linear_algebra type="petsc" > <Preconditioner> petsc-jacobi </Preconditioner> </Linear_algebra>
      <Tolerance> {tol} </Tolerance>
      <Max_iterations> 1000 </Max_iterations>
   </LS>
"""


PETSCRC = """# PETSc options (read from .petscrc in the run directory; the XML Configuration_file is not forwarded)
# single-equation runs use no prefix, the FSI equation of a multi-equation run uses the fs_ prefix
# right preconditioning (true residual) + additive Schwarz with exact subdomain solves:
# ILU subdomain solves were not reliable for the solid (false convergence, Newton diverged)
{0}ksp_type gmres
{0}ksp_gmres_restart 200
{0}ksp_pc_side right
{0}ksp_rtol {1}
{0}ksp_max_it 600
{0}pc_type asm
{0}pc_asm_overlap 1
{0}sub_pc_type {2}
"""


def write_profile(m, d):
    """Parabolic inlet profile on the quarter inlet face (0-based mesh node index, value)."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(os.path.join(d, m, "fluid/mesh-surfaces/start.vtp"))
    r.Update()
    pd = r.GetOutput()
    X = vtk_to_numpy(pd.GetPoints().GetData())
    gid = vtk_to_numpy(pd.GetPointData().GetArray("GlobalNodeID"))
    v = np.clip(1 - (X[:, 0] ** 2 + X[:, 1] ** 2) / R_IN ** 2, 0, None)
    v[v < 1e-9] = 0.0
    with open(os.path.join(d, "inlet_profile.dat"), "w") as f:
        for g, val in zip(gid, v):
            f.write(f"{g - 1} {val:.10e}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("stage", choices=["struct", "rigid", "prestress", "fsi"])
    ap.add_argument("--mesh", default="../../mesh/graft150")
    ap.add_argument("--E", type=float, nargs="+", default=[6.7e6, 3.85e7, 6.7e6])
    ap.add_argument("--p0", type=float, default=0.0)        # struct: start pressure (mmHg)
    ap.add_argument("--p1", type=float, default=47.0)       # struct: end pressure (mmHg)
    ap.add_argument("--nsteps", type=int, default=10)
    ap.add_argument("--prestress", default="")              # vtu with nodal Stress
    ap.add_argument("--rigid", default="")                  # rigid-wall result vtu
    ap.add_argument("--traction", default="")               # vtp with Traction on wall_inner
    ap.add_argument("--dt", type=float, default=T_CYCLE / 1000)
    ap.add_argument("--cycles", type=float, default=3)
    ap.add_argument("--save", type=int, default=10)
    ap.add_argument("--subpc", default="lu")
    ap.add_argument("--no_prestress_wave", action="store_true",
                    help="fsi: outlet pressure is the increment (0..47 mmHg) instead of 109..156")
    a = ap.parse_args()
    os.makedirs(a.rundir, exist_ok=True)
    m = a.mesh
    d = a.rundir

    if a.stage == "struct":
        with open(os.path.join(d, "load.dat"), "w") as f:
            f.write(f"2 1\n0.0 {a.p0 * MMHG:.6e}\n{float(a.nsteps):.1f} {a.p1 * MMHG:.6e}\n")
        pre = f"  <Prestress_file_path> {a.prestress} </Prestress_file_path>\n" if a.prestress else ""
        x = HEAD.format(nts=a.nsteps, dt=1.0, rho=0.0, save=1, restart=1000)
        x += solid_mesh(m, pre)
        x += '<Add_equation type="struct" >\n   <Coupled> true </Coupled>\n   <Min_iterations> 1 </Min_iterations>\n   <Max_iterations> 12 </Max_iterations>\n   <Tolerance> 1e-8 </Tolerance>\n'
        x += solid_domains(a.E) + struct_ls() + SOLID_OUT + WALL_BC
        x += """   <Add_BC name="wall_inner" >
      <Type> Neu </Type>
      <Time_dependence> Unsteady </Time_dependence>
      <Temporal_values_file_path> load.dat </Temporal_values_file_path>
      <Ramp_function> true </Ramp_function>
      <Follower_pressure_load> true </Follower_pressure_load>
   </Add_BC>
</Add_equation>
</svMultiPhysicsFile>
"""

    elif a.stage == "rigid":
        write_profile(m, d)
        x = HEAD.format(nts=150, dt=2e-3, rho=0.2, save=150, restart=1000)
        x += fluid_mesh(m)
        x += f"""<Add_equation type="fluid" >
   <Coupled> true </Coupled>
   <Min_iterations> 1 </Min_iterations>
   <Max_iterations> 8 </Max_iterations>
   <Tolerance> 1e-6 </Tolerance>
   <Density> {RHO_F} </Density>
   <Viscosity model="Constant" > <Value> {MU_F} </Value> </Viscosity>
   <Backflow_stabilization_coefficient> 0.2 </Backflow_stabilization_coefficient>
   <LS type="GMRES" >
      <Linear_algebra type="petsc" > <Preconditioner> petsc-jacobi </Preconditioner> </Linear_algebra>
      <Tolerance> 1e-6 </Tolerance>
      <Max_iterations> 400 </Max_iterations>
   </LS>
   <Output type="Spatial" >
     <Velocity> true </Velocity>
     <Pressure> true </Pressure>
     <WSS> true </WSS>
     <Traction> true </Traction>
   </Output>
   <Add_BC name="lumen_inlet" >
      <Type> Dir </Type>
      <Value> {-Q_MIN / 4:.8e} </Value>
      <Profile> User_defined </Profile>
      <Spatial_profile_file_path> inlet_profile.dat </Spatial_profile_file_path>
      <Impose_flux> true </Impose_flux>
      <Zero_out_perimeter> false </Zero_out_perimeter>
   </Add_BC>
   <Add_BC name="lumen_outlet" > <Type> Neu </Type> <Value> {P_DIA * MMHG:.6e} </Value> </Add_BC>
   <Add_BC name="lumen_wall" > <Type> Dir </Type> <Value> 0.0 </Value> </Add_BC>
{FLUID_SYM}</Add_equation>
</svMultiPhysicsFile>
"""

    elif a.stage == "prestress":
        x = HEAD.format(nts=a.nsteps, dt=1.0, rho=0.0, save=a.nsteps, restart=1000)
        x += solid_mesh(m)
        x += '<Add_equation type="struct" >\n   <Coupled> true </Coupled>\n   <Min_iterations> 1 </Min_iterations>\n   <Max_iterations> 12 </Max_iterations>\n   <Tolerance> 1e-8 </Tolerance>\n   <Prestress> true </Prestress>\n'
        x += solid_domains(a.E) + struct_ls() + SOLID_OUT + WALL_BC
        # uniform diastolic pressure (mean wall pressure of the rigid-wall solution), ramped, then held
        with open(os.path.join(d, "load.dat"), "w") as f:
            f.write(f"2 1\n0.0 0.0\n{float(a.nsteps - 5):.1f} {a.p1 * MMHG:.6e}\n")
        x += """   <Add_BC name="wall_inner" >
      <Type> Neu </Type>
      <Time_dependence> Unsteady </Time_dependence>
      <Temporal_values_file_path> load.dat </Temporal_values_file_path>
      <Ramp_function> true </Ramp_function>
      <Follower_pressure_load> true </Follower_pressure_load>
   </Add_BC>
</Add_equation>
</svMultiPhysicsFile>
"""

    elif a.stage == "fsi":
        write_profile(m, d)
        nper = int(round(T_CYCLE / a.dt))
        nts = int(round(a.cycles * nper))
        t = np.linspace(0, T_CYCLE, 401)
        poff = P_DIA if a.no_prestress_wave else 0.0
        with open(os.path.join(d, "inlet_flow.dat"), "w") as f:
            f.write("401 32\n" + "".join(f"{ti:.8e} {-qi / 4:.8e}\n" for ti, qi in zip(t, q_wave(t))))
        with open(os.path.join(d, "outlet_pressure.dat"), "w") as f:
            f.write("401 32\n" + "".join(f"{ti:.8e} {(pi - poff) * MMHG:.8e}\n" for ti, pi in zip(t, p_wave(t))))
        fl_extra = ""
        if a.rigid:
            fl_extra = f"  <Initial_velocities_file_path> {a.rigid} </Initial_velocities_file_path>\n"
            if not a.no_prestress_wave:
                fl_extra += f"  <Initial_pressures_file_path> {a.rigid} </Initial_pressures_file_path>\n"
        so_extra = f"  <Prestress_file_path> {a.prestress} </Prestress_file_path>\n" if a.prestress else ""
        x = HEAD.format(nts=nts, dt=f"{a.dt:.8e}", rho=0.5, save=a.save, restart=nper)
        x += fluid_mesh(m, fl_extra) + solid_mesh(m, so_extra)
        x += '<Add_projection name="wall_inner" >\n   <Project_from_face> lumen_wall </Project_from_face>\n</Add_projection>\n\n'
        x += f"""<Add_equation type="FSI" >
   <Coupled> true </Coupled>
   <Min_iterations> 1 </Min_iterations>
   <Max_iterations> 8 </Max_iterations>
   <Tolerance> 1e-4 </Tolerance>

   <Domain id="0" >
      <Equation> fluid </Equation>
      <Density> {RHO_F} </Density>
      <Viscosity model="Constant" > <Value> {MU_F} </Value> </Viscosity>
      <Backflow_stabilization_coefficient> 0.2 </Backflow_stabilization_coefficient>
   </Domain>
{solid_domains(a.E, eq="<Equation> struct </Equation> ")}
   <LS type="GMRES" >
      <Linear_algebra type="petsc" > <Preconditioner> petsc-jacobi </Preconditioner> </Linear_algebra>
      <Tolerance> 1e-6 </Tolerance>
      <Max_iterations> 400 </Max_iterations>
   </LS>

   <Output type="Spatial" >
     <Displacement> true </Displacement>
     <Velocity> true </Velocity>
     <Pressure> true </Pressure>
     <WSS> true </WSS>
     <Stress> true </Stress>
     <Cauchy_stress> true </Cauchy_stress>
     <VonMises_stress> true </VonMises_stress>
   </Output>
   <Output type="Alias" >
     <Displacement> FS_Displacement </Displacement>
   </Output>

   <Add_BC name="lumen_inlet" >
      <Type> Dir </Type>
      <Time_dependence> Unsteady </Time_dependence>
      <Temporal_values_file_path> inlet_flow.dat </Temporal_values_file_path>
      <Profile> User_defined </Profile>
      <Spatial_profile_file_path> inlet_profile.dat </Spatial_profile_file_path>
      <Impose_flux> true </Impose_flux>
      <Zero_out_perimeter> false </Zero_out_perimeter>
   </Add_BC>
   <Add_BC name="lumen_outlet" >
      <Type> Neu </Type>
      <Time_dependence> Unsteady </Time_dependence>
      <Temporal_values_file_path> outlet_pressure.dat </Temporal_values_file_path>
   </Add_BC>
{FLUID_SYM}{WALL_BC}</Add_equation>

<Add_equation type="mesh" >
   <Coupled> true </Coupled>
   <Min_iterations> 1 </Min_iterations>
   <Max_iterations> 8 </Max_iterations>
   <Tolerance> 1e-2 </Tolerance>
   <Poisson_ratio> 0.3 </Poisson_ratio>
   <LS type="CG" >
      <Linear_algebra type="fsils" > <Preconditioner> fsils </Preconditioner> </Linear_algebra>
      <Tolerance> 1e-6 </Tolerance>
      <Max_iterations> 500 </Max_iterations>
   </LS>
   <Output type="Spatial" >
     <Displacement> true </Displacement>
   </Output>
{dir0("lumen_inlet", "(0, 0, 1)")}{dir0("lumen_outlet", "(0, 0, 1)")}{FLUID_SYM}</Add_equation>
</svMultiPhysicsFile>
"""
    rtol = {"struct": "1e-8", "prestress": "1e-8", "rigid": "1e-6", "fsi": "1e-4"}[a.stage]
    with open(os.path.join(d, ".petscrc"), "w") as f:
        f.write(PETSCRC.format("-fs_" if a.stage == "fsi" else "-", rtol, a.subpc))
        if a.stage == "fsi":
            # factor once and keep the factors as preconditioner (re-factoring every Newton iteration costs ~10 s)
            f.write("-fs_ksp_reuse_preconditioner\n")
    with open(os.path.join(d, "solver.xml"), "w") as f:
        f.write(x)
    print("wrote", os.path.join(d, "solver.xml"))


if __name__ == "__main__":
    main()
