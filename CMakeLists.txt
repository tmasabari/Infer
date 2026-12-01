cmake_minimum_required(VERSION 3.20)
project(CPUInfer VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    message(FATAL_ERROR "CPUInfer MVP requires Linux on x86-64")
endif()

set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)

add_library(cpuinfer_core
    src/cpu-infer/gguf.cpp
    src/cpu-infer/tokenizer.cpp
    src/cpu-infer/kernels.cpp
    src/cpu-infer/executor.cpp
    src/cpu-infer/system.cpp
)
target_include_directories(cpuinfer_core PUBLIC src/cpu-infer)
target_compile_features(cpuinfer_core PUBLIC cxx_std_20)
target_link_libraries(cpuinfer_core PUBLIC Threads::Threads OpenSSL::Crypto PkgConfig::PCRE2)
target_compile_options(cpuinfer_core PRIVATE -Wall -Wextra -Wpedantic)

find_package(Git QUIET)
add_custom_target(cpuinfer_build_info
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/build_info.hpp"
    COMMAND ${CMAKE_COMMAND}
        "-DROOT=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DGIT=${GIT_EXECUTABLE}"
        "-DOUT=${CMAKE_CURRENT_BINARY_DIR}/build_info.hpp"
        "-DBUILD_FLAGS=${CMAKE_CXX_FLAGS} $<$<CONFIG:Debug>:${CMAKE_CXX_FLAGS_DEBUG}>$<$<CONFIG:Release>:${CMAKE_CXX_FLAGS_RELEASE}>$<$<CONFIG:RelWithDebInfo>:${CMAKE_CXX_FLAGS_RELWITHDEBINFO}>$<$<CONFIG:MinSizeRel>:${CMAKE_CXX_FLAGS_MINSIZEREL}>"
        "-DBUILD_CONFIG=$<CONFIG>"
        "-DPROJECT_VERSION=${PROJECT_VERSION}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu-infer/build_info.cmake"
    VERBATIM
)

add_executable(cpuinfer src/cpu-infer/main.cpp)
add_dependencies(cpuinfer cpuinfer_build_info)
target_include_directories(cpuinfer PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(cpuinfer PRIVATE PCRE2_VERSION_STRING="${PCRE2_VERSION}")
target_link_libraries(cpuinfer PRIVATE cpuinfer_core)
target_compile_options(cpuinfer PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
    add_executable(cpuinfer_tests tests/cpu-infer/tests.cpp)
    target_link_libraries(cpuinfer_tests PRIVATE cpuinfer_core)
    add_test(NAME cpuinfer-unit COMMAND cpuinfer_tests)
    set(CPUINFER_TEST_MODEL "" CACHE FILEPATH "Pinned Qwen GGUF to include in the integration tests")
    if(CPUINFER_TEST_MODEL)
        add_test(NAME cpuinfer-model COMMAND cpuinfer_tests "${CPUINFER_TEST_MODEL}")
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME cpuinfer-cli COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu-infer/cli.py"
            "$<TARGET_FILE:cpuinfer>" "${CPUINFER_TEST_MODEL}")
    endif()
endif()
