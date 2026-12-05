cmake_minimum_required(VERSION 3.26)
project(b70_engine LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# Ahead-of-time compile for Battlemage G31 (Arc Pro B70) only.
add_compile_options(-fsycl -fsycl-targets=spir64_gen -Wall)
add_link_options(-fsycl -fsycl-targets=spir64_gen "SHELL:-Xs \"-device bmg-g31\"")

add_library(b70_kernels STATIC src/kernels/moe_decode.cpp src/kernels/gemv_small.cpp)
target_include_directories(b70_kernels PUBLIC include)

add_executable(test_moe_decode tests/test_moe_decode.cpp)
target_link_libraries(test_moe_decode b70_kernels)

add_library(b70_runtime STATIC src/runtime/persistent.cpp)
target_include_directories(b70_runtime PUBLIC include)

add_executable(test_persistent tests/test_persistent.cpp)
target_link_libraries(test_persistent b70_kernels b70_runtime)

add_executable(test_gemv_small tests/test_gemv_small.cpp)
target_link_libraries(test_gemv_small b70_kernels b70_runtime)
