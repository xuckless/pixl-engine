# Rebuilding PIXL with a changed LibRaw

LibRaw and PIXL's shim are compiled into the library as a static archive; LibRaw is taken under CDDL-1.0 (`libraw-NOTICE.txt`).
To change it, get the PIXL source of your version, edit `libraw-src/` (every package carries it whole, as `libraw-source.tar.gz`; keep `shim/pixl_libraw.h` unless you regenerate `src/libraw_sys.rs`, and leave `LIBRAW_NOTHREADS` undefined),
then run `ci/package.sh <platform>` to build the library again.
