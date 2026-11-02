cmake_minimum_required(VERSION 3.20)
project(1)
set(CMAKE_CXX_STANDARD 17)
add_library(rectangle_core regtangl.cpp)
target_include_directories(rectangle_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(main main.cpp)
target_link_libraries(main PRIVATE rectangle_core)
include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.18.0
)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(rectangle_tests tests/rectangle_test.cpp)
target_link_libraries(rectangle_tests PRIVATE rectangle_core GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(rectangle_tests)

