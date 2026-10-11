cmake_minimum_required(VERSION 3.16)
project(vbtree LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -march=native -Wall -Wextra -fPIC)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(Python3 3.8 COMPONENTS Development REQUIRED)
include_directories(${Python3_INCLUDE_DIRS})

find_library(FLANN_CPP_LIB NAMES flann_cpp REQUIRED)
find_library(LZ4_LIB NAMES lz4 REQUIRED)

# Native Python Extension Module: _vbtree
Python3_add_library(_vbtree MODULE src/bindings.cpp)
target_link_libraries(_vbtree PRIVATE ${FLANN_CPP_LIB} ${LZ4_LIB} pthread)
target_include_directories(_vbtree PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${Python3_INCLUDE_DIRS})

# Automatically copy the compiled module into python/vbtree/ for immediate local usage
add_custom_command(TARGET _vbtree POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:_vbtree> ${CMAKE_CURRENT_SOURCE_DIR}/python/vbtree/
    COMMENT "Copying _vbtree extension to python/vbtree/"
)

# C++ Unit Tests
add_executable(vbtree_tests tests/test_vbtree.cpp)
target_link_libraries(vbtree_tests PRIVATE ${FLANN_CPP_LIB} ${LZ4_LIB} pthread)

add_executable(vbtree_graph_tests tests/test_graph.cpp)
target_link_libraries(vbtree_graph_tests PRIVATE ${FLANN_CPP_LIB} ${LZ4_LIB} pthread)

enable_testing()
add_test(NAME vbtree_tests COMMAND vbtree_tests)
add_test(NAME vbtree_graph_tests COMMAND vbtree_graph_tests)
