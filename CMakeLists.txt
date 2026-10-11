cmake_minimum_required(VERSION 3.16)
project(vbtree LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -march=native -Wall -Wextra)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(PkgConfig QUIET)
find_library(FLANN_CPP_LIB NAMES flann_cpp)
find_library(LZ4_LIB NAMES lz4)

if(NOT FLANN_CPP_LIB)
    message(FATAL_ERROR "libflann_cpp not found! Please ensure libflann-dev is installed.")
endif()

# Main canonical VB-Tree benchmark executable
add_executable(vbtree_bench src/main.cpp)
target_link_libraries(vbtree_bench PRIVATE ${FLANN_CPP_LIB} ${LZ4_LIB} pthread)

# Canonical VB-Tree unit tests executable
add_executable(vbtree_tests tests/test_vbtree.cpp)
target_link_libraries(vbtree_tests PRIVATE pthread)

# VB-Tree-Graph benchmark executable
add_executable(vbtree_graph_bench src/main_graph.cpp)
target_link_libraries(vbtree_graph_bench PRIVATE ${FLANN_CPP_LIB} ${LZ4_LIB} pthread)

# VB-Tree-Graph unit tests executable
add_executable(vbtree_graph_tests tests/test_graph.cpp)
target_link_libraries(vbtree_graph_tests PRIVATE pthread)

enable_testing()
add_test(NAME vbtree_unit_tests COMMAND vbtree_tests)
add_test(NAME vbtree_graph_unit_tests COMMAND vbtree_graph_tests)
