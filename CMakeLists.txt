# Copyright (c) 2014-2015 The Regents of the University of California.
# All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject
# to the following conditions:
#
# The above copyright notice and this permission notice shall be included
# in all copies or substantial portions of the Software.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
# IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
# TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#-----------------------------------------------------------------------------
# This toplevel CMakeLists.txt should be used as the first attempt to build
# SimVascular.
# This CMakeLists.txt uses ExternalProject_Add to do two main things:
# 1. ExternalProject_Add(Externals ---> Gets all of SimVascular's externals
# 2. ExternalProject_Add(SimVascular ---> Builds SimVascular
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.22...4.4)

#-----------------------------------------------------------------------------
Project(SV_TOP)
message(STATUS "SV_TOP: ${SV_TOP}")
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# CMake module path inside of true simvascular source
set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Code/CMake"
	"${CMAKE_MODULE_PATH}")

# Add -march=native to CMAKE_C_FLAGS and CMAKE_CXX_FLAGS for Eigen performance
#set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=native")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

# CMake Includes
include(CheckLibraryExists)
include(GetPrerequisites)
include(GenerateExportHeader)
include(ExternalProject)
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# SimVascular Includes
option(SV_ENABLE_DISTRIBUTION "Build packages" OFF)
option(SV_RELEASE_PACKAGE "Require a clean tree and matching tag for an official package" OFF)
option(SV_TAG_AFTER_VALIDATION "Allow an official package to be built before its final tag is created" OFF)
include(SimVascularMacros)
include(SimVascularFunctions)
include(SimVascularSystemSetup)
include(SimVascularFunctionCheckCompilerFlags)
#-----------------------------------------------------------------------------

# Add additional variables that can be set from the cmake gui or from the command line.
#
# These variables must later be add to 'ExternalProject_Add(svMultiPhysics' as -D options. 
#
set(SV_USE_TRILINOS OFF CACHE BOOL "Build with the Trilinos linear algebra package")
#set(SV_USE_PETSC OFF CACHE BOOL "Build with the PETSc linear algebra package")
set(SV_PETSC_DIR "" CACHE STRING "Path to a local install of the PETSc linear algebra package")
set(ENABLE_COVERAGE OFF CACHE BOOL "Enable code coverage")
set(ENABLE_ARRAY_INDEX_CHECKING OFF CACHE BOOL "Enable Array index checking")
set(SV_LOCAL_VTK_PATH "" CACHE STRING "Path to a local build of VTK.")
set(ENABLE_UNIT_TEST OFF CACHE BOOL "Enable Unit Test by Google Test")
set(SV_USE_CUDA OFF CACHE BOOL "Build the CUDA back end of the FSILS device solver (needs the CUDA toolkit)")

#-----------------------------------------------------------------------------
# RPATH handling
# No objects built directly with project. Not needed!
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Externals!
set(SV_EXTERNALS_ADDITIONAL_CMAKE_ARGS "" CACHE STRING "If more options want to be provided to the sv_externals build, they can be with this string")
set(SV_EXTERNALS_APPLE_CMAKE_ARGS)
ExternalProject_Add(Externals
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Externals
  BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/Externals-build
  DOWNLOAD_COMMAND ""
  UPDATE_COMMAND ""
  INSTALL_COMMAND ""
  CMAKE_CACHE_ARGS
    -DCMAKE_CXX_COMPILER:STRING=${CMAKE_CXX_COMPILER}
    -DCMAKE_C_COMPILER:STRING=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_FLAGS:STRING=${CMAKE_CXX_FLAGS}
    -DCMAKE_C_FLAGS:STRING=${CMAKE_C_FLAGS}
    -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
    -DCMAKE_MACOSX_RPATH:BOOL=ON
    -DBUILD_TESTING:BOOL=OFF
    -DBUILD_EXAMPLES:BOOL=OFF
    ${SV_EXTERNALS_APPLE_CMAKE_ARGS}
    ${SV_EXTERNALS_ADDITIONAL_CMAKE_ARGS}
    )

set(SV_EXTERNALS_TOPLEVEL_DIR "${CMAKE_BINARY_DIR}/Externals-build/sv_externals")

# svMultiPhysics 
#
set(SV_ADDITIONAL_CMAKE_ARGS "" CACHE STRING "If more options want to be provided to the sv_externals build, they can be with this string")
set(SV_APPLE_CMAKE_ARGS)

# The CUDA settings a user gave on the command line go to the inner project,
# which is the one that enables the language. A setting that was not given
# is not passed on: an empty value would hide what CMake finds by itself.
set(SV_CUDA_CMAKE_ARGS)
if(SV_USE_CUDA)
  # A setting that was not given with -D is taken from the environment
  # variable CMake reads for it and kept in the cache, as CMake itself keeps
  # it for a project that enables CUDA. This project does not enable CUDA;
  # the inner project does, and it is configured while this one is built,
  # possibly in another environment and again later, by make when a CMake
  # file changed. A value CMake takes for false (OFF, 0 ...) counts as not
  # given.
  foreach(pair "CMAKE_CUDA_ARCHITECTURES=CUDAARCHS" "CMAKE_CUDA_COMPILER=CUDACXX" "CMAKE_CUDA_HOST_COMPILER=CUDAHOSTCXX"
      "CMAKE_CUDA_FLAGS=CUDAFLAGS")
    string(REPLACE "=" ";" pair "${pair}")
    list(GET pair 0 var)
    list(GET pair 1 env)
    if(NOT ${var} AND NOT "$ENV{${env}}" STREQUAL "")
      set(${var} "$ENV{${env}}" CACHE STRING "From the environment variable ${env} when this project was configured" FORCE)
    endif()
  endforeach()
  # The compute capability the kernels are built for must be named (see
  # Code/CMakeLists.txt). The checks are repeated here so that they fail
  # when this project is configured and not later, in the middle of the
  # build.
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "SV_USE_CUDA needs the compute capability of the GPUs the solver will run on: add "
      "-DCMAKE_CUDA_ARCHITECTURES=<number> (90 for H100 and GH200, 80 for A100; with CMake 3.24 or later "
      "'native' builds for the GPUs of the machine that builds, if it has any) or set the environment variable CUDAARCHS.")
  endif()
  if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "native" AND CMAKE_VERSION VERSION_LESS 3.24)
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES=native needs CMake 3.24 or later (this is CMake ${CMAKE_VERSION}). "
      "Name the compute capability of the GPUs the solver will run on: -DCMAKE_CUDA_ARCHITECTURES=<number> "
      "(90 for H100 and GH200, 80 for A100).")
  endif()
  foreach(var CMAKE_CUDA_COMPILER CMAKE_CUDA_HOST_COMPILER CMAKE_CUDA_ARCHITECTURES CMAKE_CUDA_FLAGS)
    if(DEFINED ${var} AND NOT "${${var}}" STREQUAL "")
      list(APPEND SV_CUDA_CMAKE_ARGS "-D${var}:STRING=${${var}}")
    endif()
  endforeach()
endif()

ExternalProject_Add(svMultiPhysics
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Code
  BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/svMultiPhysics-build
  DEPENDS Externals
  BUILD_ALWAYS TRUE
  DOWNLOAD_COMMAND ""
  UPDATE_COMMAND ""
  INSTALL_COMMAND ""
  CMAKE_CACHE_ARGS
    -DCMAKE_CXX_COMPILER:STRING=${CMAKE_CXX_COMPILER}
    -DCMAKE_C_COMPILER:STRING=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_FLAGS:STRING=${CMAKE_CXX_FLAGS}
    -DCMAKE_C_FLAGS:STRING=${CMAKE_C_FLAGS}
    -DCMAKE_PREFIX_PATH:FILEPATH=${CMAKE_PREFIX_PATH}
    -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
    -DCMAKE_MACOSX_RPATH:BOOL=ON
    -DBUILD_TESTING:BOOL=OFF
    -DBUILD_EXAMPLES:BOOL=OFF
    -DBUILD_SHARED_LIBS:BOOL=OFF
    -DSV_EXTERNALS_USE_TOPLEVEL_DIR:BOOL=ON
    -DSV_EXTERNALS_TOPLEVEL_DIR:PATH=${SV_EXTERNALS_TOPLEVEL_DIR}
    -DSV_USE_TRILINOS:BOOL=${SV_USE_TRILINOS}
    -DSV_USE_CUDA:BOOL=${SV_USE_CUDA}
    ${SV_CUDA_CMAKE_ARGS}
    #-DSV_USE_PETSC:BOOL=${SV_USE_PETSC}
    -DSV_PETSC_DIR:STRING=${SV_PETSC_DIR}
    -DENABLE_COVERAGE:BOOL=${ENABLE_COVERAGE}
    -DENABLE_UNIT_TEST:BOOL=${ENABLE_UNIT_TEST}
    -DENABLE_ARRAY_INDEX_CHECKING:BOOL=${ENABLE_ARRAY_INDEX_CHECKING}
    -DSV_LOCAL_VTK_PATH:STRING=${SV_LOCAL_VTK_PATH}
    -DSV_ENABLE_DISTRIBUTION:BOOL=${SV_ENABLE_DISTRIBUTION}
    -DSV_RELEASE_PACKAGE:BOOL=${SV_RELEASE_PACKAGE}
    -DSV_TAG_AFTER_VALIDATION:BOOL=${SV_TAG_AFTER_VALIDATION}
    # The nested build reads release.json itself; do not cache a derived version here.
    ${SV_APPLE_CMAKE_ARGS}
    ${SV_ADDITIONAL_CMAKE_ARGS}
    )
#-----------------------------------------------------------------------------
