cmake_minimum_required(VERSION 3.20)
project(sloserve_core VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SLOSERVE_ENABLE_MOONCAKE "Link against official Mooncake Store/TransferEngine C++ libs" OFF)
option(SLOSERVE_BUILD_TESTS "Build C++20 unit tests and microbenchmark" ON)

add_library(sloserve_core SHARED
    src/scheduler.cpp
    src/pd_router.cpp
    src/c_api.cpp
)

target_include_directories(sloserve_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(sloserve_core PRIVATE
    -O3 -Wall -Wextra -Wpedantic
)

if(SLOSERVE_ENABLE_MOONCAKE)
    target_compile_definitions(sloserve_core PUBLIC SLOSERVE_ENABLE_MOONCAKE=1)
    # Expects MOONCAKE_INCLUDE_DIR and MOONCAKE_LIB_DIR to be provided when ON.
    if(DEFINED MOONCAKE_INCLUDE_DIR)
        target_include_directories(sloserve_core PUBLIC ${MOONCAKE_INCLUDE_DIR})
    endif()
    if(DEFINED MOONCAKE_LIB_DIR)
        target_link_directories(sloserve_core PUBLIC ${MOONCAKE_LIB_DIR})
        target_link_libraries(sloserve_core PUBLIC transfer_engine)
    endif()
endif()

if(SLOSERVE_BUILD_TESTS)
    enable_testing()
    add_executable(sloserve_core_tests tests/test_core.cpp)
    target_link_libraries(sloserve_core_tests PRIVATE sloserve_core)
    target_compile_options(sloserve_core_tests PRIVATE -O3 -Wall -Wextra)
    add_test(NAME sloserve_core_tests COMMAND sloserve_core_tests)
endif()
