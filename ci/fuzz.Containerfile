# The fuzz image (Pass 59): everything `cargo fuzz` needs to build every
# target in fuzz/ with AddressSanitizer and libFuzzer's coverage in the C and
# C++ too.
#
# - clang, compiler-rt, the pinned nightly and cargo-fuzz (fuzz/README.md).
# - libde265 and aom built from their release archives (SHA-256 pinned; the
#   versions the Windows builds' vcpkg ships) as static libraries, compiled
#   by clang with the instrumentation and position-independent (the fuzz
#   binaries are PIE), installed in /usr/local with their
#   pkg-config files. libheif itself is built from libheif-sys's vendored
#   source by cargo (`embedded-libheif`), against these two.
# - No libjpeg, libwebp, x265 or dav1d development files: libheif's CMake
#   would find them and link an uninstrumented copy. libheif then reads HEVC
#   through libde265 and AV1 through aom, as every shipped build does.
#
#   podman build -t localhost/pixl-fuzz -f ci/fuzz.Containerfile ci
FROM registry.fedoraproject.org/fedora:44

RUN dnf install -y --setopt=install_weak_deps=False \
        clang compiler-rt lld cmake make ninja-build nasm perl-interpreter \
        pkgconf-pkg-config git curl ca-certificates gcc gcc-c++ \
    && dnf clean all

# Fedora's compiler-rt lives under its own triple; the cc and cmake crates
# pass --target=x86_64-unknown-linux-gnu, where clang then looks for the
# sanitizer runtimes (libheif's CMake compiler check links one).
RUN for d in /usr/lib/clang/*/lib; do \
        ln -s x86_64-redhat-linux-gnu "$d/x86_64-unknown-linux-gnu"; \
    done

ENV CC=clang CXX=clang++ \
    SANFLAGS="-fsanitize=address -fsanitize=fuzzer-no-link -g -O1"

WORKDIR /build
RUN curl -sSfL -o libde265.tar.gz \
        https://github.com/strukturag/libde265/releases/download/v1.1.1/libde265-1.1.1.tar.gz \
    && echo "fd48a927e94ed74fc7ce8829d222b9d8599fcbfe8b6448ba66705babc56ab219  libde265.tar.gz" | sha256sum -c \
    && tar xzf libde265.tar.gz \
    && cmake -S libde265-1.1.1 -B de265 -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DCMAKE_C_FLAGS="$SANFLAGS" -DCMAKE_CXX_FLAGS="$SANFLAGS" \
        -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib \
        -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DENABLE_SDL=OFF -DENABLE_ENCODER=OFF \
    && cmake --build de265 -j 8 && cmake --install de265 \
    && rm -rf de265 libde265-1.1.1 libde265.tar.gz

RUN curl -sSfL -o libaom.tar.gz \
        https://storage.googleapis.com/aom-releases/libaom-3.15.0.tar.gz \
    && echo "ea08c38ecc078bc85bb1b691020e52b06250f1a81fe7ca5b624629225081af96  libaom.tar.gz" | sha256sum -c \
    && tar xzf libaom.tar.gz \
    && cmake -S libaom-3.15.0 -B aom -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DCMAKE_C_FLAGS="$SANFLAGS" -DCMAKE_CXX_FLAGS="$SANFLAGS" \
        -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib \
        -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCONFIG_PIC=1 -DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF \
        -DENABLE_DOCS=OFF -DENABLE_TOOLS=OFF -DENABLE_APPS=OFF \
    && cmake --build aom -j 8 && cmake --install aom \
    && rm -rf aom libaom-3.15.0 libaom.tar.gz

ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    PKG_CONFIG_PATH=/usr/local/lib/pkgconfig
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal \
        --default-toolchain nightly-2026-10-02 \
    && cargo install cargo-fuzz --version 0.13.2 --locked -j 8 \
    && rm -rf /usr/local/cargo/registry

# What cargo's C and C++ builds take (libjpeg-turbo, Little CMS, libwebp,
# libjxl, libheif, LibRaw and the shim): the same instrumentation.
ENV CFLAGS="-fsanitize=address -fsanitize=fuzzer-no-link" \
    CXXFLAGS="-fsanitize=address -fsanitize=fuzzer-no-link"
# libjxl's own fuzzer targets off (the file says why).
COPY fuzz-toolchain.cmake /usr/local/share/pixl-fuzz-toolchain.cmake
ENV CMAKE_TOOLCHAIN_FILE=/usr/local/share/pixl-fuzz-toolchain.cmake
WORKDIR /work
