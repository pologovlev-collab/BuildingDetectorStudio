cmake_minimum_required(VERSION 3.20)
project(LibTorchBasics)
set(CMAKE_CXX_STANDARD 17)
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
add_executable(unet_train_smoke
    unet_train_smoke.cpp
    ../../src/ml/UNet.cpp
    ../../src/ml/DoubleConv.cpp
)
target_include_directories(unet_train_smoke PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/ml"
)
target_link_libraries(unet_train_smoke PRIVATE "${TORCH_LIBRARIES}")
add_executable(conv_basics conv_basics.cpp)
target_link_libraries(conv_basics PRIVATE "${TORCH_LIBRARIES}")

if(MSVC)
    target_compile_options(unet_train_smoke PRIVATE
        /external:anglebrackets
        /external:W0
        /wd4267
    )

    target_compile_options(conv_basics PRIVATE
        /external:anglebrackets
        /external:W0
        /wd4267
    )
endif()

