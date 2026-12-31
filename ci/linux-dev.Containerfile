# Linux build environment for pixl-engine and its Node binding.
# Fedora carries current libheif and libjxl; Ubuntu LTS does not. The Rust
# toolchain comes from rustup at the version pinned in rust-toolchain.toml, so
# the container, CI and the developer's machine compile with the same compiler.
#
#   podman build -t pixl-dev -f ci/linux-dev.Containerfile ci
#   podman run --rm -it -v "$PWD":/work:Z -v pixl-cargo:/usr/local/cargo/registry -w /work pixl-dev \
#       cargo test --release
#
# Keep RUST_VERSION in step with rust-toolchain.toml and .github/workflows/*.
ARG RUST_VERSION=1.101
FROM registry.fedoraproject.org/fedora:44
ARG RUST_VERSION
# Fedora ships libheif without an HEVC decoder (patents); the libde265 plugin
# comes from RPM Fusion as libheif-freeworld, which pins libheif to the
# version it was built against — hence --allowerasing.
RUN dnf install -y --setopt=install_weak_deps=False \
        "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm" \
    && dnf install -y --allowerasing --setopt=install_weak_deps=False \
        rustup \
        gcc gcc-c++ cmake make nasm pkgconf-pkg-config git curl \
        libheif-devel libheif-freeworld libjxl-devel \
        nodejs npm \
    && dnf clean all
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
# The toolchain is baked in; only the crate registry is a volume at run time.
RUN rustup-init -y --no-modify-path --profile minimal --default-toolchain "$RUST_VERSION" \
        --component clippy --component rustfmt
