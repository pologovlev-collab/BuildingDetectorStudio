cmake_minimum_required(VERSION 3.20)
project(LibTorchBasics)
set(CMAKE_CXX_STANDARD 17)
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
add_executable(torch_main main.cpp)
target_link_libraries(torch_main PRIVATE "${TORCH_LIBRARIES}")
add_executable(conv_basics conv_basics.cpp)
target_link_libraries(conv_basics PRIVATE "${TORCH_LIBRARIES}")
if(MSVC)
    target_compile_options(torch_main PRIVATE
        /external:anglebrackets
        /external:W0
    )
endif()