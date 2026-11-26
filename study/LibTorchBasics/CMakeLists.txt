cmake_minimum_required(VERSION 3.20)
project(LibTorchBasics)
set(CMAKE_CXX_STANDARD 17)
find_package(Torch REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS
    core
    imgcodecs
    imgproc
) 
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
add_executable(dataset_smoke
    dataset_smoke.cpp
    ../../src/ml/UNet.cpp
    ../../src/ml/DoubleConv.cpp
    ../../src/ml/BuildingDataset.cpp
)



target_include_directories(dataset_smoke PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/ml"
)
target_include_directories(dataset_smoke PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/ml"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(dataset_smoke PRIVATE 
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
    
)


if(MSVC)
    target_compile_options(dataset_smoke PRIVATE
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

