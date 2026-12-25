cmake_minimum_required(VERSION 3.24)

project(catan_agent LANGUAGES CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CATAN_ENABLE_TORCH "Build the LibTorch network and AlphaZero trainer" ON)
option(CATAN_BUILD_TESTS "Build native tests" ON)
option(CATAN_ENABLE_LTO "Use link-time optimization for Release builds" ON)
set(CATAN_TORCH_ROOT "" CACHE PATH "Torch package root (site-packages/torch of a CUDA wheel)")

if(CATAN_ENABLE_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT CATAN_LTO_SUPPORTED LANGUAGES CXX)
  if(CATAN_LTO_SUPPORTED)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  endif()
endif()

set(CATAN_WARNINGS -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)

add_library(catan_core
  src/board.cpp
  src/board_text.cpp
  src/game.cpp
  src/heuristic.cpp
  src/snapshot.cpp
  src/json.cpp
  src/az_search.cpp
  src/rollout_search.cpp
  src/symmetry.cpp
  src/az_selfplay.cpp
  src/library_export.cpp
)
target_include_directories(catan_core PUBLIC include)
target_compile_options(catan_core PRIVATE ${CATAN_WARNINGS})
find_package(Threads REQUIRED)
target_link_libraries(catan_core PUBLIC Threads::Threads)

if(CATAN_ENABLE_TORCH)
  if(CATAN_TORCH_ROOT)
    set(TORCH_INCLUDE_DIRS
      "${CATAN_TORCH_ROOT}/include"
      "${CATAN_TORCH_ROOT}/include/torch/csrc/api/include")
    set(CATAN_TORCH_LIBS
      "${CATAN_TORCH_ROOT}/lib/libtorch.so"
      "${CATAN_TORCH_ROOT}/lib/libtorch_cpu.so"
      "${CATAN_TORCH_ROOT}/lib/libtorch_cuda.so"
      "${CATAN_TORCH_ROOT}/lib/libtorch_global_deps.so"
      "${CATAN_TORCH_ROOT}/lib/libc10.so"
      "${CATAN_TORCH_ROOT}/lib/libc10_cuda.so")
    if(EXISTS "${CATAN_TORCH_ROOT}/lib/libtorch_cuda_linalg.so")
      list(APPEND CATAN_TORCH_LIBS "${CATAN_TORCH_ROOT}/lib/libtorch_cuda_linalg.so")
    endif()
    set(TORCH_LIBRARIES stdc++ "-Wl,--push-state,--no-as-needed" ${CATAN_TORCH_LIBS} "-Wl,--pop-state")
    file(GLOB CATAN_TORCH_NVIDIA_LIB_DIRS "${CATAN_TORCH_ROOT}/../nvidia/*/lib" "${CATAN_TORCH_ROOT}/../nvidia/*/*/lib")
  else()
    find_package(Torch REQUIRED)
  endif()
  target_sources(catan_core PRIVATE src/az_network.cpp src/az_trainer.cpp src/az_library.cpp src/az_calibration.cpp src/az_diag.cpp src/az_belief.cpp src/az_compare.cpp src/az_noise.cpp)
  target_compile_definitions(catan_core PUBLIC CATAN_ENABLE_TORCH=1)
  target_include_directories(catan_core SYSTEM PUBLIC ${TORCH_INCLUDE_DIRS})
  if(CATAN_TORCH_ROOT)
    target_compile_definitions(catan_core PUBLIC _GLIBCXX_USE_CXX11_ABI=1)
    target_link_directories(catan_core PUBLIC ${CATAN_TORCH_NVIDIA_LIB_DIRS})
    target_link_options(catan_core PUBLIC "-Wl,-rpath,${CATAN_TORCH_ROOT}/lib" "-Wl,-rpath-link,${CATAN_TORCH_ROOT}/lib")
    foreach(dir IN LISTS CATAN_TORCH_NVIDIA_LIB_DIRS)
      target_link_options(catan_core PUBLIC "-Wl,-rpath-link,${dir}")
    endforeach()
  endif()
  target_link_libraries(catan_core PUBLIC "${TORCH_LIBRARIES}")
endif()

add_executable(catan_agent src/main.cpp)
target_link_libraries(catan_agent PRIVATE catan_core)
target_compile_options(catan_agent PRIVATE ${CATAN_WARNINGS})

if(CATAN_BUILD_TESTS)
  enable_testing()
  add_executable(catan_tests tests/test_main.cpp)
  target_link_libraries(catan_tests PRIVATE catan_core)
  target_compile_options(catan_tests PRIVATE ${CATAN_WARNINGS})
  add_test(NAME catan_tests COMMAND catan_tests)
endif()
