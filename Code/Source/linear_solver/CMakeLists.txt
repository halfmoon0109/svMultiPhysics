
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

include_directories(${MPI_C_INCLUDE_PATH})

if(CMAKE_Fortran_COMPILER_ID MATCHES "GNU")
  set(CMAKE_Fortran_FLAGS "-cpp -pthread")
  set(CMAKE_Fortran_FLAGS "${CMAKE_Fortran_FLAGS} -std=legacy")
else()
  # nothing for now
  # may need to reset for intel compiler or others
endif()

# Including VTK produces warnings when compiling Fortran code.
#
#   -iframe is valid for C/C++/ObjC/ObjC++ but not for Fortran
#
#find_package(VTK REQUIRED)
#include(${VTK_USE_FILE})

set(lib ${SV_LIB_LINEAR_SOLVER_NAME})

set(CSRCS 
  add_bc_mul.h add_bc_mul.cpp
  bcast.h bcast.cpp
  bc.cpp
  bicgs.h bicgs.cpp
  commu.h commu.cpp
  cgrad.h cgrad.cpp
  cput.cpp
  dot.h dot.cpp
  fsils.hpp
  fsils_api.hpp
  fils_struct.hpp fils_struct.cpp
  ge.h ge.cpp
  gmres.h gmres.cpp
  in_commu.cpp
  ls.cpp
  lhs.h lhs.cpp
  norm.h norm.cpp
  ns_solver.h ns_solver.cpp
  omp_la.h omp_la.cpp
  pc_gmres.h pc_gmres.cpp
  precond.h precond.cpp
  solve.cpp
  spar_mul.h spar_mul.cpp
)

# Device solver (device/): the Krylov solvers of FSILS on a GPU. Its host
# back end, a CPU stand-in for the device, is part of every build. The CUDA
# back end is the only file that needs the CUDA compiler (SV_USE_CUDA).
list(APPEND CSRCS
  device/fsils_dev.h
  device/fsils_dev_kernels.h
  device/fsils_dev_backend.h
  device/fsils_dev_host.cpp
  device/fsils_dev_solver.h
  device/fsils_dev_solver.cpp
)
if(SV_USE_CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED True)
  list(APPEND CSRCS device/fsils_dev_cuda.cu)
  # Without fused multiply-add the kernels do the same IEEE operations in
  # the same order as the host back end, so the two can be compared bit for
  # bit on the machine that has the GPU. The kernels are bound by memory
  # traffic, not by arithmetic.
  set_source_files_properties(device/fsils_dev_cuda.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
  # The file is told what its kernels are built for, so that a device that
  # cannot load them is refused with both named.
  string(REPLACE ";" "," FSILS_DEV_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
  set_property(SOURCE device/fsils_dev_cuda.cu APPEND PROPERTY COMPILE_DEFINITIONS "FSILS_DEV_CUDA_ARCHS=\"${FSILS_DEV_CUDA_ARCHS}\"")
endif()
# The same for the host side: on AArch64 the compiler would otherwise fuse
# a*b+c, on x86-64 this changes nothing unless FMA is enabled. The option
# depends on the compiler. For the Intel compiler SimVascularDependentOptions
# sets it for all sources. -Mnofma for the NVIDIA compilers was not tried:
# no such compiler was at hand when this was written. With a compiler for
# which no option is known the host back end and the host part of the
# solver may differ from the GPU in the last bits: the build says so.
set(FSILS_DEV_HOST_SOURCES device/fsils_dev_host.cpp device/fsils_dev_solver.cpp device/fsils_dev_test.cpp
  device/fsils_dev_test_backend.cpp device/fsils_dev_test_solver.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(${FSILS_DEV_HOST_SOURCES} PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "NVHPC|PGI")
  set_source_files_properties(${FSILS_DEV_HOST_SOURCES} PROPERTIES COMPILE_OPTIONS "-Mnofma")
elseif(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  set(FSILS_DEV_FMA_NOTE "FSILS device solver: no option is known that keeps the ${CMAKE_CXX_COMPILER_ID} compiler from "
    "fusing a*b+c in device/fsils_dev_host.cpp and device/fsils_dev_solver.cpp. If it does, the host back end does "
    "not have the bits of the CUDA back end. Add the option of this compiler to Source/linear_solver/CMakeLists.txt.")
  if(SV_USE_CUDA)
    message(WARNING ${FSILS_DEV_FMA_NOTE})
  else()
    message(STATUS ${FSILS_DEV_FMA_NOTE})
  endif()
endif()

add_library(${lib} ${SV_LIBRARY_TYPE} ${CSRCS})
target_include_directories(${lib} PRIVATE ${SV_SOURCE_DIR}/ThirdParty/eigen/include/eigen3)

target_link_libraries(${lib} ${MPI_LIBRARY} ${MPI_Fortran_LIBRARIES})
#target_link_libraries(${lib} ${MPI_LIBRARY} ${MPI_Fortran_LIBRARIES} ${VTK_LIBRARIES})

if(SV_USE_CUDA)
  # Tells the host sources that make_cuda_backend() comes from the CUDA
  # file. The CUDA runtime library needs no entry here: CMake adds it to
  # whatever links this library, because the library contains CUDA code.
  target_compile_definitions(${lib} PUBLIC FSILS_DEV_HAVE_CUDA)
endif()

# extra MPI libraries only if there are not set to NOT_FOUND or other null 
if(SV_MPI_EXTRA_LIBRARY)
  target_link_libraries(${lib} ${SV_MPI_EXTRA_LIBRARY})
endif()

# Test program of the device solver. It is not part of the default build;
# after a build through the top-level CMakeLists.txt it is made with
#   cmake --build <build directory>/svMultiPhysics-build --target fsils_dev_test
# and appears next to the solver executable. It links the FSILS library,
# which needs these four files of the solver.
add_executable(fsils_dev_test EXCLUDE_FROM_ALL
  device/fsils_dev_test.h
  device/fsils_dev_test.cpp
  device/fsils_dev_test_backend.cpp
  device/fsils_dev_test_solver.cpp
  ${SV_SOURCE_DIR}/Source/solver/Array.cpp
  ${SV_SOURCE_DIR}/Source/solver/Array3.cpp
  ${SV_SOURCE_DIR}/Source/solver/Vector.cpp
  ${SV_SOURCE_DIR}/Source/solver/utils.cpp
)
target_include_directories(fsils_dev_test PRIVATE ${SV_SOURCE_DIR}/ThirdParty/eigen/include/eigen3)
target_link_libraries(fsils_dev_test ${lib})
if(SV_MPI_EXTRA_LIBRARY)
  target_link_libraries(fsils_dev_test ${SV_MPI_EXTRA_LIBRARY})
endif()

if(SV_INSTALL_LIBS)
  install(TARGETS ${lib}
    RUNTIME DESTINATION ${SV_INSTALL_RUNTIME_DIR} COMPONENT CoreExecutables
    LIBRARY DESTINATION ${SV_INSTALL_LIBRARY_DIR} COMPONENT CoreLibraries
    ARCHIVE DESTINATION ${SV_INSTALL_ARCHIVE_DIR} COMPONENT CoreLibraries
    )
endif()
if(SV_INSTALL_HEADERS)
  install(FILES ${HDRS}
    DESTINATION ${SV_INSTALL_INCLUDE_DIR}/core COMPONENT CoreHeaders
    )
endif()
