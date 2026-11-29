cmake_minimum_required(VERSION 3.16.3)
project(simIM)

set(CMAKE_INCLUDE_CURRENT_DIR ON)
set(CMAKE_MACOSX_RPATH 1)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Boost COMPONENTS thread REQUIRED)

# OpenCV 5.x: the drawing/geometry API moved into its own module.
find_package(OpenCV 5 QUIET COMPONENTS core imgproc highgui objdetect imgcodecs videoio geometry)
# OpenCV >= 4.7: aruco moved into the objdetect module, so the base package is enough.
if(NOT OpenCV_FOUND)
    unset(OpenCV_DIR CACHE)
    find_package(OpenCV 4.7 QUIET COMPONENTS core imgproc highgui objdetect imgcodecs videoio)
endif()
# OpenCV 4.6 and earlier: aruco is a separate module and only ships with
# opencv_contrib (vcpkg: opencv4[contrib]).
if(NOT OpenCV_FOUND)
    unset(OpenCV_DIR CACHE)
    message(STATUS "No OpenCV >= 4.7 found, falling back to OpenCV 4.6 (opencv_contrib required)")
    find_package(OpenCV 4.6 QUIET COMPONENTS core imgproc highgui objdetect imgcodecs videoio aruco)
endif()
if(NOT OpenCV_FOUND)
    message(FATAL_ERROR
        "OpenCV is required, but no OpenCV 5.x, no OpenCV >= 4.7 and no OpenCV 4.6 "
        "built with opencv_contrib could be found. Install one of them or set "
        "OpenCV_DIR / CMAKE_PREFIX_PATH.")
endif()
message(STATUS "Using OpenCV ${OpenCV_VERSION} (${OpenCV_INSTALL_PATH})")

if(NOT COPPELIASIM_INCLUDE_DIR)
    if(DEFINED ENV{COPPELIASIM_ROOT_DIR})
        set(COPPELIASIM_INCLUDE_DIR $ENV{COPPELIASIM_ROOT_DIR}/programming/include)
    else()
        set(COPPELIASIM_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../include)
    endif()
endif()
list(APPEND CMAKE_MODULE_PATH
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules
    ${COPPELIASIM_INCLUDE_DIR}/cmake)
find_package(CoppeliaSim 4.5.1.7 REQUIRED COMPONENTS simLib-2 simPlusPlus-2)
#find_package(SIMD REQUIRED)

include_directories(${CMAKE_CURRENT_BINARY_DIR}/generated)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/external)
include_directories(${OpenCV_INCLUDE_DIRS})
#include_directories(${SIMD_INCLUDE})

coppeliasim_generate_stubs(${CMAKE_CURRENT_BINARY_DIR}/generated XML_FILE ${CMAKE_CURRENT_SOURCE_DIR}/sourceCode/callbacks.xml LUA_FILE ${CMAKE_CURRENT_SOURCE_DIR}/lua/simIM.lua)

set(HAVE_CV_ARROWEDLINE 1)

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/sourceCode/config.h.in ${CMAKE_CURRENT_BINARY_DIR}/config.h)

coppeliasim_add_plugin(simIM SOURCES sourceCode/plugin.cpp)
target_link_libraries(simIM PRIVATE Boost::boost Boost::thread)
target_link_libraries(simIM PRIVATE ${OpenCV_LIBS})
#target_link_libraries(simIM PRIVATE ${SIMD_LIBRARIES})
