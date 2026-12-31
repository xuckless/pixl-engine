# Read by every CMake build cargo runs in the fuzz image (CMAKE_TOOLCHAIN_FILE,
# ci/fuzz.Containerfile; the cmake crate passes it on).
#
# libjxl turns its own fuzzer targets on whenever the compiler takes
# -fsanitize=fuzzer-no-link, and links them without libFuzzer's main: PIXL's
# targets are cargo-fuzz's, so libjxl's are off.
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(JPEGXL_ENABLE_FUZZERS OFF CACHE BOOL "" FORCE)
