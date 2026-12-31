#!/bin/sh
# Inside a throwaway Fedora container (run.sh starts it, the repository at
# /work): build rawtoaces 2.2.2's core library and idt.cpp, then fit A and
# D65 for every camera tests/colour/fetch.sh pins.
set -eu
URL=https://github.com/AcademySoftwareFoundation/rawtoaces/archive/refs/tags/v2.2.2.tar.gz
SHA=1687f12ce34c3d01d5e3d293dacf14df3d815d51d4595c12321d0262a5adc792

dnf -y -q install gcc-c++ ceres-solver-devel eigen3-devel json-devel \
    util-linux-core curl >/dev/null
work=$(mktemp -d)
curl -sSL -o "$work/rawtoaces.tar.gz" "$URL"
echo "$SHA  $work/rawtoaces.tar.gz" | sha256sum -c -
tar xzf "$work/rawtoaces.tar.gz" -C "$work"
src=$work/rawtoaces-2.2.2

# Fedora's Ceres headers name glog's LogMessageFatal in templates rawtoaces
# never instantiates; GCC refuses such a body unless told otherwise.
taskset -c 16-27 g++ -std=c++17 -O2 -DRTA_ENABLE_CERES=1 -DRTA_ENABLE_EIGEN=1 \
    -DGLOG_USE_GLOG_EXPORT -Wno-template-body \
    -I"$src/include" -I"$src/src/rawtoaces_core" -I/usr/include/eigen3 \
    "$src"/src/rawtoaces_core/*.cpp tools/colorfit/rawtoaces/idt.cpp \
    -o "$work/idt" -lceres -lglog

cameras=$(sed -n "/<<'CAMERAS'/,/^CAMERAS\$/p" tests/colour/fetch.sh | sed '1d;$d' | cut -d' ' -f1)
# shellcheck disable=SC2086 # one argument per file
taskset -c 16-27 "$work/idt" tests/colour target/rawtoaces/lights \
    tools/colorfit/rawtoaces/idt.json $cameras
echo "rawtoaces: $(echo "$cameras" | wc -l) cameras written to tools/colorfit/rawtoaces/idt.json"
