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
cmake_minimum_required(VERSION 3.22...4.4)

#-----------------------------------------------------------------------------
Project(SV)
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# CUDA is used by one source file, the CUDA back end of the FSILS device
# solver (Source/linear_solver/device/fsils_dev_cuda.cu). The language is
# enabled here and not next to that file because the executables that link
# the FSILS library are built in other directories.
option(SV_USE_CUDA "Build the CUDA back end of the FSILS device solver (needs the CUDA toolkit)" OFF)
if(SV_USE_CUDA)
  # The kernels are built for the compute capabilities named here. Without
  # one the CUDA compiler takes its default, an old one, and a newer GPU
  # then runs the kernels only through the just-in-time compiler of its
  # driver, or not at all.
  # A value CMake takes for false (OFF, 0 ...) counts as not given: CMake
  # would then add no capability at all.
  if(NOT CMAKE_CUDA_ARCHITECTURES AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}" CACHE STRING "From the environment variable CUDAARCHS when this project was configured" FORCE)
  endif()
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "SV_USE_CUDA needs the compute capability of the GPUs the solver will run on: add "
      "-DCMAKE_CUDA_ARCHITECTURES=<number> (90 for H100 and GH200, 80 for A100; with CMake 3.24 or later "
      "'native' builds for the GPUs of the machine that builds, if it has any) or set the environment variable CUDAARCHS.")
  endif()
  if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "native" AND CMAKE_VERSION VERSION_LESS 3.24)
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES=native needs CMake 3.24 or later (this is CMake ${CMAKE_VERSION}). "
      "Name the compute capability of the GPUs the solver will run on: -DCMAKE_CUDA_ARCHITECTURES=<number> "
      "(90 for H100 and GH200, 80 for A100). The value is kept in CMakeCache.txt: the environment variable CUDAARCHS "
      "is read only where the build directory has none.")
  endif()
  # CMake takes the host compiler of the CUDA compiler from the environment
  # variable CUDAHOSTCXX before it looks at the setting
  # CMAKE_CUDA_HOST_COMPILER (CMakeDetermineCUDACompiler.cmake of CMake 3.22
  # to 4.5). A setting that is there (given with -D, handed on by the outer
  # project, or kept below) is what is meant, also when this is configured
  # in another environment: the variable of this process is made to say the
  # same.
  if(CMAKE_CUDA_HOST_COMPILER)
    set(ENV{CUDAHOSTCXX} "${CMAKE_CUDA_HOST_COMPILER}")
  endif()
  enable_language(CUDA)
  if(CMAKE_CUDA_HOST_COMPILER)
    set(SV_CUDA_HOST_COMPILER_TEXT "${CMAKE_CUDA_HOST_COMPILER}")
  else()
    set(SV_CUDA_HOST_COMPILER_TEXT "the one the CUDA compiler takes by itself")
  endif()
  # 'native' stands for the GPUs CMake found when it enabled CUDA in this
  # build directory. Where it found none (a login node, the build of an
  # image) the CUDA compiler would take its default capability after all,
  # with no more than a warning in the middle of the build.
  if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "native")
    if(NOT "${CMAKE_CUDA_ARCHITECTURES_NATIVE}" MATCHES "^[0-9]+")
      # CMake keeps what it found about the CUDA compiler in one file and
      # does not look again in this build directory. The file is removed
      # here, so that the next configure detects the compiler again, the
      # GPUs with it (on a machine where they are visible, for example).
      # One thing only that file may know is the host compiler of the CUDA
      # compiler, when it came from the environment variable CUDAHOSTCXX:
      # it goes into the cache first, or a later configure in a shell
      # without the variable would compile the kernels with another one.
      if(CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CUDA_HOST_COMPILER}" CACHE FILEPATH
          "Host compiler of the CUDA compiler, kept when what CMake stored about the CUDA compiler was removed")
      endif()
      file(REMOVE "${CMAKE_PLATFORM_INFO_DIR}/CMakeCUDACompiler.cmake")
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is 'native', but CMake found no GPU when it enabled CUDA in "
        "this build directory. It detects the CUDA compiler and the GPUs again the next time this is configured: "
        "build where the GPUs are visible, or name the compute capability of the GPUs the solver will run on: "
        "-DCMAKE_CUDA_ARCHITECTURES=<number> (90 for H100 and GH200, 80 for A100). The value is kept in "
        "CMakeCache.txt: the environment variable CUDAARCHS is read only where the build directory has none.")
    endif()
    # The compiler is given the numbers that were found, not the word. It
    # would look for GPUs again at every compilation, and a file compiled
    # later where none is visible would be built for its default capability.
    set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    message(STATUS "FSILS device solver: CUDA back end for the compute capabilities ${CMAKE_CUDA_ARCHITECTURES} "
      "('native': those of the GPUs CMake found when it enabled CUDA in this build directory); "
      "host compiler of the CUDA compiler: ${SV_CUDA_HOST_COMPILER_TEXT}")
  else()
    message(STATUS "FSILS device solver: CUDA back end for the compute capabilities ${CMAKE_CUDA_ARCHITECTURES}; "
      "host compiler of the CUDA compiler: ${SV_CUDA_HOST_COMPILER_TEXT}")
  endif()
endif()
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/CMake"
  "${CMAKE_MODULE_PATH}")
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
include(SimVascularMacros)
include(SimVascularFunctions)
include(SimVascularSystemSetup)
include(SimVascularFunctionCheckCompilerFlags)
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# RPATH handling
# Skip the full RPATH for the build tree
set(CMAKE_SKIP_BUILD_RPATH  TRUE)
# Use the install RPATH
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
# The RPATH that will be used when installing
set(CMAKE_INSTALL_RPATH "")
# Automatically add determined parts of the RPATH which point to
# directories outside the build tree to the install tree
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Include Initial Options
include(SimVascularOptions)
include(SimVascularDependentOptions)
include(SimVascularInstallSetup)

#set(SV_USE_TRILINOS {SV_USE_TRILINOS} PARENT_SCOPE)
#set(SV_USE_TRILINOS OFF CACHE INTERNAL BOOL "Use Trilinos Library with svMultiPhysics")
#set(SV_USE_TRILINOS OFF CACHE BOOL INTERNAL)

#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Set EXE names for the executables
set(SV_MULTIPHYSICS_EXE "svmultiphysics")
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Include SimVascular Internals
include(SimVascularInternals)
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Externals
include(SimVascularExternals)
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# ThirdParty
include(SimVascularThirdParty)
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Add GLOBAL_DEFINES to definitions
dev_message(" Global Flags: ${GLOBAL_DEFINES}")
if(GLOBAL_DEFINES)
  list(REMOVE_DUPLICATES GLOBAL_DEFINES)
endif()
add_definitions(${GLOBAL_DEFINES})
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Add Local Includes
set(LOCAL_LIBDIR Lib)
set(SV_SCRIPT_TARGETS "" CACHE INTERNAL "" FORCE)
set(INDENTS "")
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Include the Core subdirs
# These are handled here because other sub directories depend on them
# set
set(SV_INCLUDE_DIRS "")
set(SV_INCLUDE_DIRS ${SV_INCLUDE_DIRS}
  "Source/Include"
  )

foreach(dir ${SV_INCLUDE_DIRS})
  add_subdirectory(${dir})
  include_directories(${SV_SOURCE_DIR}/${dir} ${SV_BINARY_DIR}/${dir})
endforeach()
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Add directories
# Modules
add_subdirectory(Source)
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Enable distribution if turned on
if(SV_ENABLE_DISTRIBUTION)
  add_subdirectory(${SV_DISTRIBUTION_DIR} ${SV_BINARY_DISTRIBUTION_DIR})
endif()
#-----------------------------------------------------------------------------

