# libpixl_jni.so: the engine's static library and Java's side of it. build.sh
# puts the engine and the shared libraries it needs where this reads them.
cmake_minimum_required(VERSION 3.22)
project(pixl_jni LANGUAGES C CXX)

set(ANDROID_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(LIBS "${ANDROID_DIR}/build/pixl/${ANDROID_ABI}")

add_library(pixl STATIC IMPORTED)
set_target_properties(pixl PROPERTIES IMPORTED_LOCATION "${LIBS}/libpixl.a")
foreach(name pixl_libraw heif)
  add_library(${name} SHARED IMPORTED)
  set_target_properties(${name} PROPERTIES IMPORTED_LOCATION "${LIBS}/lib${name}.so")
endforeach()

add_library(pixl_jni SHARED pixl_jni.c)
target_compile_features(pixl_jni PRIVATE c_std_11)
target_compile_options(pixl_jni PRIVATE -Wall -Wextra)
target_include_directories(pixl_jni PRIVATE "${ANDROID_DIR}/../c/include")
# C++ links it: libjxl, inside the engine, is C++. Only the JNI functions are
# exported, and a page may be 16 KB (Android 15).
set_target_properties(pixl_jni PROPERTIES LINKER_LANGUAGE CXX)
target_link_options(pixl_jni PRIVATE -Wl,--exclude-libs,ALL -Wl,-z,max-page-size=16384)
target_link_libraries(pixl_jni PRIVATE pixl pixl_libraw heif android log m dl)
