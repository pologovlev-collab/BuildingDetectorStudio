cmake_minimum_required(VERSION 3.20)
project(BuildingDetectorStudio LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BDS_BUILD_GUI "Build Qt application" ON)
option(BDS_BUILD_TRAINER "Build training programs" ON)
option(BDS_BUILD_TESTS "Build smoke tests" ON)

find_package(Torch REQUIRED)
message(STATUS "Torch prefix: ${TORCH_INSTALL_PREFIX}")
message(STATUS "Torch includes: ${TORCH_INCLUDE_DIRS}")
message(STATUS "Torch libraries: ${TORCH_LIBRARIES}")

find_package(OpenCV 4 REQUIRED COMPONENTS
    core
    imgcodecs
    imgproc
)

add_library(bds_core STATIC
    src/ml/DoubleConv.cpp
    src/ml/UNet.cpp
    src/ml/BuildingDataset.cpp
    src/ml/Metrics.cpp
    src/ml/Augmentation.cpp
    src/ml/Trainer.cpp

    src/geometry/ContourExtractor.cpp
    src/geometry/BuildingExporter.cpp

    src/inference/Predictor.cpp

    src/analysis/BuildingAnalyzer.cpp
    src/analysis/MaskPostprocessor.cpp
)

target_include_directories(bds_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ml"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/inference"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/analysis"

    ${TORCH_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(bds_core PUBLIC 
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
)



if(TORCH_CXX_FLAGS)
    separate_arguments(
        TORCH_COMPILE_FLAGS
        NATIVE_COMMAND
        "${TORCH_CXX_FLAGS}"
    )
    target_compile_options(bds_core PUBLIC
        ${TORCH_COMPILE_FLAGS}
    )
endif()

if(MSVC)
    target_compile_options(bds_core PUBLIC
        /external:anglebrackets
        /external:W0
        /wd4267
        /utf-8
    )
endif()

function(bds_copy_torch_dlls target)
    if(WIN32)
        file(GLOB TORCH_DLLS
            "${TORCH_INSTALL_PREFIX}/lib/*.dll"
        )

        add_custom_command(
            TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${TORCH_DLLS}
                $<TARGET_FILE_DIR:${target}>
            VERBATIM
        )
    endif()
endfunction()

add_executable(bds_predict
    src/cli/predict.cpp
)
target_link_libraries(bds_predict PRIVATE bds_core)
bds_copy_torch_dlls(bds_predict)


add_executable(bds_evaluate
    src/cli/evaluate.cpp
)

target_link_libraries(bds_evaluate PRIVATE bds_core)
bds_copy_torch_dlls(bds_evaluate)

if(BDS_BUILD_TRAINER)
    add_executable(bds_train 
        src/cli/train.cpp
    )
    target_link_libraries(bds_train PRIVATE bds_core)
    bds_copy_torch_dlls(bds_train)
endif()

if(BDS_BUILD_GUI)

    find_package(Qt6 6.8 REQUIRED COMPONENTS
        Quick
        QuickControls2
        Concurrent
    )

    qt_standard_project_setup(REQUIRES 6.8)

    qt_add_executable(BuildingDetectorStudio
        src/gui/main.cpp
        src/gui/AnalysisController.h
        src/gui/AnalysisController.cpp
    )
    set_source_files_properties(
        src/gui/Main.qml
        PROPERTIES QT_RESOURCE_ALIAS Main.qml
    )
    qt_add_qml_module(BuildingDetectorStudio
        URI ExampleUi
        QML_FILES src/gui/Main.qml
    )

    target_link_libraries(BuildingDetectorStudio PRIVATE
        Qt6::Quick
        Qt6::QuickControls2
        Qt6::Concurrent
        bds_core
    )

    target_compile_definitions(
        BuildingDetectorStudio PRIVATE QT_NO_KEYWORDS
    )

    bds_copy_torch_dlls(BuildingDetectorStudio)

endif()

if(BDS_BUILD_TESTS)

    add_executable(dataset_smoke
        tests/dataset_smoke.cpp
    )
    target_link_libraries(dataset_smoke PRIVATE bds_core)
    bds_copy_torch_dlls(dataset_smoke)


    add_executable(unet_train_smoke
        tests/unet_train_smoke.cpp
    )
    target_link_libraries(unet_train_smoke PRIVATE bds_core)
    bds_copy_torch_dlls(unet_train_smoke)


    add_executable(geometry_smoke
        tests/geometry_smoke.cpp
    )
    target_link_libraries(geometry_smoke PRIVATE bds_core)
    bds_copy_torch_dlls(geometry_smoke)

endif()