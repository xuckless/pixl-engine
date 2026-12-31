# SPDX-License-Identifier: MIT
#
# pixl_libraw: LibRaw 0.22.2, unmodified, and PIXL's shim over it
# (shim/pixl_libraw.{h,cpp}), built into one library that exports the shim's
# C functions (pixl_raw_*) and nothing else.
#
# This file is both the build Cargo runs (libraw-src/build.rs, through the
# `cmake` crate) and the recipe shipped beside every binary, so that anyone
# can rebuild the library from the published sources and put it in place of
# the one shipped:
#
#   cmake -S <this directory> -B build -DLIBRAW_DIR=<LibRaw-0.22.2> -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --config Release --parallel
#
# then replace libpixl_libraw.dylib (macOS), pixl_libraw.dll (Windows) or
# libpixl_libraw.so (Linux) beside the addon with the one in build/ (Windows:
# build/Release/).
#
# - No zlib, libjpeg, DNG SDK, RawSpeed, OpenMP or LCMS: what they would add
#   PIXL does itself or refuses by name.
# - LIBRAW_NOTHREADS stays undefined: without it LibRaw keeps its decoder
#   state per object, so two handles decode on two threads at once.
# - LIBRAW_NODLL: LibRaw's own classes are not exported, only the shim is.
cmake_minimum_required(VERSION 3.16)
project(pixl_libraw LANGUAGES CXX)

set(LIBRAW_DIR "${CMAKE_CURRENT_SOURCE_DIR}/LibRaw" CACHE PATH
    "LibRaw's unmodified source (the release archive, unpacked)")
option(BUILD_SHARED_LIBS "Build pixl_libraw as a shared library" ON)

# LibRaw's own Makefile.dist list: every src/**/*.cpp but the *_ph.cpp
# placeholders. 0.22.2 has 79.
file(GLOB_RECURSE LIBRAW_SOURCES CONFIGURE_DEPENDS "${LIBRAW_DIR}/src/*.cpp")
list(FILTER LIBRAW_SOURCES EXCLUDE REGEX "_ph\\.cpp$")
list(LENGTH LIBRAW_SOURCES LIBRAW_COUNT)
if(NOT LIBRAW_COUNT EQUAL 79)
  message(FATAL_ERROR
    "LibRaw 0.22.2 compiles 79 files; ${LIBRAW_DIR}/src has ${LIBRAW_COUNT}")
endif()

add_library(pixl_libraw ${LIBRAW_SOURCES} shim/pixl_libraw.cpp)
target_include_directories(pixl_libraw PRIVATE "${LIBRAW_DIR}" shim)
target_compile_definitions(pixl_libraw PRIVATE LIBRAW_NODLL PIXL_LIBRAW_BUILD)
if(NOT BUILD_SHARED_LIBS)
  target_compile_definitions(pixl_libraw PRIVATE PIXL_LIBRAW_STATIC)
endif()
set_target_properties(pixl_libraw PROPERTIES
  CXX_STANDARD 14
  CXX_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  POSITION_INDEPENDENT_CODE ON
  # macOS: the addon finds it beside itself through @rpath.
  INSTALL_NAME_DIR "@rpath"
  BUILD_WITH_INSTALL_NAME_DIR ON)

if(MSVC)
  # /EHsc: LibRaw throws inside and catches at every API entry. internal/
  # defines.h asks for _USE_MATH_DEFINES after <math.h> is already in.
  target_compile_definitions(pixl_libraw PRIVATE _USE_MATH_DEFINES)
  target_compile_options(pixl_libraw PRIVATE /EHsc /w)
else()
  target_compile_options(pixl_libraw PRIVATE -w)
endif()
if(WIN32)
  # internal/defines.h pulls in winsock2 (ntohs and friends).
  target_link_libraries(pixl_libraw PRIVATE ws2_32)
endif()

install(TARGETS pixl_libraw
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib)
