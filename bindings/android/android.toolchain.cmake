# The NDK's toolchain with the ABI build.sh states: the `cmake` crate passes a
# toolchain file but no ABI.
set(ANDROID_ABI "$ENV{PIXL_ANDROID_ABI}")
set(ANDROID_PLATFORM "android-$ENV{PIXL_ANDROID_API}")
set(ANDROID_STL c++_shared)
set(ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES ON)
include("$ENV{ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake")
