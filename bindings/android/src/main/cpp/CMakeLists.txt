# libpixl_jni.so: Java's side of the C library. Put a release's
# libpixl.so in src/main/jniLibs/arm64-v8a.
cmake_minimum_required(VERSION 3.22)
project(pixl_jni LANGUAGES C)

set(ANDROID_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
add_library(pixl SHARED IMPORTED)
set_target_properties(pixl PROPERTIES
  IMPORTED_LOCATION "${ANDROID_DIR}/src/main/jniLibs/${ANDROID_ABI}/libpixl.so")

add_library(pixl_jni SHARED pixl_jni.c)
target_compile_features(pixl_jni PRIVATE c_std_11)
target_compile_options(pixl_jni PRIVATE -Wall -Wextra)
target_include_directories(pixl_jni PRIVATE "${ANDROID_DIR}/../c/include")
# A page may be 16 KB (Android 15).
target_link_options(pixl_jni PRIVATE -Wl,-z,max-page-size=16384)
target_link_libraries(pixl_jni PRIVATE pixl)
