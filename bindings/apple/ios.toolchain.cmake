# iOS, for the C libraries inside PIXL: the SDK ci/package.sh names, and command-line
# tools that are not app bundles (Brotli's would not install otherwise).
set(CMAKE_SYSTEM_NAME iOS)
set(CMAKE_SYSTEM_PROCESSOR arm64)
set(CMAKE_OSX_ARCHITECTURES arm64)
set(CMAKE_OSX_SYSROOT $ENV{PIXL_IOS_SDK})
set(CMAKE_OSX_DEPLOYMENT_TARGET 16.0)
set(CMAKE_MACOSX_BUNDLE OFF)
