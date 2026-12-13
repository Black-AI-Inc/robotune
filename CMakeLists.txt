# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.16)
project(robotune VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ROBOTUNE_BUILD_PYTHON "Build the Python extension robotune._core" ON)
option(ROBOTUNE_BUILD_TESTS "Build the C++ unit tests" ON)
option(ROBOTUNE_BUILD_EXAMPLES "Build the C++ examples" ON)
set(ROBOTUNE_WITH_DDS "AUTO" CACHE STRING "DEX1 DDS gripper backend via unitree_sdk2: AUTO, ON or OFF")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

add_library(robotune_core STATIC
  src/config.cpp
  src/protocol.cpp
  src/serial_port.cpp
  src/serial_baud.cpp
  src/transport.cpp
  src/unitree_serial.cpp
  src/mit_can.cpp
  src/piper_can.cpp
  src/model.cpp
  src/trajectory.cpp
  src/ik.cpp
  src/gripper.cpp
  src/sim.cpp
  src/controller.cpp
  src/factory.cpp)
set_target_properties(robotune_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(robotune_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(TARGET yaml-cpp::yaml-cpp)
  set(ROBOTUNE_YAML yaml-cpp::yaml-cpp)
else()
  set(ROBOTUNE_YAML yaml-cpp)
endif()
target_link_libraries(robotune_core PUBLIC Eigen3::Eigen ${ROBOTUNE_YAML} Threads::Threads)
target_compile_options(robotune_core PRIVATE -Wall -Wextra)

if(NOT ROBOTUNE_WITH_DDS STREQUAL "OFF")
  find_package(unitree_sdk2 QUIET)
  if(unitree_sdk2_FOUND)
    target_sources(robotune_core PRIVATE src/dex1_dds.cpp)
    target_link_libraries(robotune_core PRIVATE unitree_sdk2)
    target_compile_definitions(robotune_core PUBLIC ROBOTUNE_WITH_DDS=1)
    message(STATUS "robotune: DEX1 DDS gripper backend enabled (unitree_sdk2)")
  elseif(ROBOTUNE_WITH_DDS STREQUAL "ON")
    message(FATAL_ERROR "ROBOTUNE_WITH_DDS=ON but unitree_sdk2 was not found")
  else()
    message(STATUS "robotune: unitree_sdk2 not found, DEX1 DDS backend disabled")
  endif()
endif()

if(ROBOTUNE_BUILD_TESTS)
  enable_testing()
  add_executable(robotune_tests tests/cpp/test_core.cpp)
  target_link_libraries(robotune_tests PRIVATE robotune_core)
  add_test(NAME robotune_tests COMMAND robotune_tests WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

if(ROBOTUNE_BUILD_EXAMPLES)
  add_executable(robotune_example examples/cpp/example.cpp)
  target_link_libraries(robotune_example PRIVATE robotune_core)
endif()

if(ROBOTUNE_BUILD_PYTHON)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
  if(NOT pybind11_DIR)
    execute_process(COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
                    OUTPUT_VARIABLE _pybind11_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_pybind11_dir)
      set(pybind11_DIR "${_pybind11_dir}")
    endif()
  endif()
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core bindings/py_core.cpp)
  target_link_libraries(_core PRIVATE robotune_core)
  if(SKBUILD)
    install(TARGETS _core LIBRARY DESTINATION robotune)
  else()
    # In-tree build: drop the extension next to the Python sources so PYTHONPATH=python works.
    set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/robotune)
  endif()
endif()
