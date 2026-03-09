cmake_minimum_required(VERSION 3.14)
project(emb_ai_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)

# OpenCV
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# Library: preprocess + pipeline + simple_conv
set(EMB_AI_SOURCES
    src/preprocess.cpp
    src/inference_pipeline.cpp
    src/simple_conv.cpp
)
add_library(emb_ai_lib ${EMB_AI_SOURCES})
target_include_directories(emb_ai_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(emb_ai_lib PUBLIC ${OpenCV_LIBS})

# Executable: pipeline demo
add_executable(emb_ai_main src/main.cpp)
target_link_libraries(emb_ai_main PRIVATE emb_ai_lib)

# Tests (optional: enable with -DBUILD_TESTING=ON or by default)
option(BUILD_TESTS "Build unit tests" ON)
if(BUILD_TESTS)
    find_package(GTest QUIET)
    if(GTest_FOUND)
        enable_testing()
        add_executable(emb_ai_tests
            tests/test_preprocess.cpp
            tests/test_mock_inference.cpp
            tests/test_simple_conv.cpp
        )
        target_include_directories(emb_ai_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(emb_ai_tests PRIVATE emb_ai_lib GTest::gtest GTest::gtest_main)
        add_test(NAME EmbAiTests COMMAND emb_ai_tests)
    else()
        message(STATUS "GTest not found; skip building tests. Install: sudo apt-get install libgtest-dev (Linux) or vcpkg install gtest")
    endif()
endif()
