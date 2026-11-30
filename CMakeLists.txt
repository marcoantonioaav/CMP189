cmake_minimum_required(VERSION 3.16)
project(vortex LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -march=native -Wall -Wextra -fPIC)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(Python3 3.8 COMPONENTS Development REQUIRED)
include_directories(${Python3_INCLUDE_DIRS})

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found: enabling multi-threaded HCNNG support")
endif()

find_library(FLANN_CPP_LIB NAMES flann_cpp REQUIRED)
find_library(LZ4_LIB NAMES lz4 REQUIRED)

# Native Python Extension Module: _vortex
Python3_add_library(_vortex MODULE src/bindings.cpp)
target_link_libraries(_vortex PRIVATE ${FLANN_CPP_LIB} ${LZ4_LIB} pthread)
if(OpenMP_CXX_FOUND)
    target_link_libraries(_vortex PRIVATE OpenMP::OpenMP_CXX)
endif()
target_include_directories(_vortex PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${Python3_INCLUDE_DIRS})

# Automatically copy the compiled module into python/vortex/ for immediate local usage
add_custom_command(TARGET _vortex POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:_vortex> ${CMAKE_CURRENT_SOURCE_DIR}/python/vortex/
    COMMENT "Copying _vortex extension to python/vortex/"
)

# C++ Unit Tests
add_executable(vortex_tests tests/test_vortex.cpp)
target_link_libraries(vortex_tests PRIVATE ${FLANN_CPP_LIB} ${LZ4_LIB} pthread)
if(OpenMP_CXX_FOUND)
    target_link_libraries(vortex_tests PRIVATE OpenMP::OpenMP_CXX)
endif()

enable_testing()
add_test(NAME vortex_tests COMMAND vortex_tests)
