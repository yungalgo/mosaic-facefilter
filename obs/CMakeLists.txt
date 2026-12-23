cmake_minimum_required(VERSION 3.22)
project(mosaic-camera LANGUAGES CXX)

option(BUILD_OBS_PLUGIN "Build the native OBS Studio plugin DLL" ON)
option(BUILD_TESTS "Build mosaic_core_tests" ON)

add_library(mosaic_core STATIC
    src/safety.cpp
    src/safety.hpp
    src/tracker.cpp
    src/tracker.hpp
    src/ort_loader.hpp
    src/mesh_data.hpp
)
target_compile_features(mosaic_core PUBLIC cxx_std_17)
target_include_directories(mosaic_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")

if(UNIX AND NOT APPLE)
    target_link_libraries(mosaic_core PUBLIC dl)
endif()

if(MSVC)
    target_compile_options(mosaic_core PRIVATE /W4 /EHsc)
else()
    target_compile_options(mosaic_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTS)
    add_executable(mosaic_core_tests tests/test_mosaic_core.cpp)
    target_link_libraries(mosaic_core_tests PRIVATE mosaic_core)
    if(MSVC)
        target_compile_options(mosaic_core_tests PRIVATE /W4 /EHsc)
    else()
        target_compile_options(mosaic_core_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

if(BUILD_OBS_PLUGIN)
    add_library(mosaic-camera MODULE
        src/plugin.cpp
        src/capture_win.cpp
        src/capture_win.hpp
    )
    target_compile_features(mosaic-camera PRIVATE cxx_std_17)
    set_target_properties(mosaic-camera PROPERTIES PREFIX "")
    target_link_libraries(mosaic-camera PRIVATE mosaic_core)

    if(DEFINED LIBOBS_INCLUDE_DIR AND DEFINED LIBOBS_LIBRARY)
        target_include_directories(mosaic-camera PRIVATE "${LIBOBS_INCLUDE_DIR}")
        if(DEFINED LIBOBS_CONFIG_DIR)
            target_include_directories(mosaic-camera PRIVATE "${LIBOBS_CONFIG_DIR}")
        endif()
        target_link_libraries(mosaic-camera PRIVATE "${LIBOBS_LIBRARY}")
    else()
        find_package(libobs CONFIG REQUIRED)
        target_link_libraries(mosaic-camera PRIVATE OBS::libobs)
    endif()

    if(WIN32)
        target_link_libraries(mosaic-camera PRIVATE mfplat mf mfreadwrite mfuuid ole32)
    endif()

    if(MSVC)
        target_compile_options(mosaic-camera PRIVATE /W4 /EHsc)
    else()
        target_compile_options(mosaic-camera PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()
