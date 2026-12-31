# What the second readers make of the files make.sh wrote (Pass 73). Run in
# localhost/pixl-dev-interop (Containerfile) from the repository root:
#   sh ci/avif-interop/readers.sh <out dir>
# For every AVIF: libavif 1.3.0 and libheif open and decode it at their
# default limits (the decodes go to <out>/decoded for compare.sh), and its
# EXIF, XMP and ICC are read by libavif's own API (avifmeta.c) and by
# exiftool and compared byte for byte with the source's, where PIXL copies
# them verbatim. libavif tone maps the gain-map files to 2 stops of headroom.
O=$1; D=$O/decoded; T=$O/.tools; mkdir -p $D $T
[ -x $T/avifmeta ] || gcc -O1 -o $T/avifmeta ci/avif-interop/avifmeta.c -lavif || exit 1
fail=0
bad() { echo "   FAIL: $*"; fail=1; }
h() { if [ -s "$1" ]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
# A block exiftool reads out of a file, written to $2.
block() { exiftool -b -$1 "$3" > "$2" 2>/dev/null; }

for s in road:$O/00-original-road.jpg mountain:$O/00-original-mountain.heic large:target/avif-measure/gfx.ref.png; do
  name=${s%%:*}; file=${s#*:}; [ -f "$file" ] || continue
  for t in EXIF XMP ICC_Profile; do block $t $T/src-$name.$t "$file"; done
done

for f in $O/*.avif; do
  b=$(basename $f .avif)
  case $b in 0[1246]-*) src=road ;; 1*) src=mountain ;; 2*) src=large ;; *) src= ;; esac
  echo "== $b"
  avifdec --info $f > $D/$b.avifinfo.txt 2>&1 || bad "avifdec --info: $(grep -m1 -iE 'error|fail' $D/$b.avifinfo.txt)"
  heif-info $f > $D/$b.heifinfo.txt 2>&1 || bad "heif-info: $(tail -1 $D/$b.heifinfo.txt)"
  depth="-d 16"; case $b in 2*) depth= ;; esac
  avifdec $depth --png-compress 1 $f $D/$b.avifdec.png > /dev/null 2>&1 || bad "avifdec could not decode it"
  heif-dec $f $D/$b.heifdec.png > /dev/null 2>&1 || bad "heif-dec could not decode it"
  echo "   $(grep -E 'Resolution|Bit Depth|Format|Alpha' $D/$b.avifinfo.txt | sed 's/ *\* //; s/  *:/:/' | tr '\n' ' ')"

  # Metadata: libavif's API, exiftool, and the source.
  $T/avifmeta $f $T/m > $T/m.txt 2>&1 || bad "libavif: $(cat $T/m.txt)"
  echo "   libavif: $(head -1 $T/m.txt | cut -d, -f4-)"
  for t in EXIF:exif XMP:xmp ICC_Profile:icc; do
    tag=${t%%:*}; ext=${t#*:}
    block $tag $T/x.$ext $f
    lib=$(h $T/m.$ext); exif=$(h $T/x.$ext); orig=none
    [ -n "$src" ] && orig=$(h $T/src-$src.$tag)
    if [ "$lib" != "$exif" ]; then bad "$tag: libavif $lib, exiftool $exif"
    elif [ "$lib" = none ]; then echo "   $tag: none"
    elif [ "$lib" = "$orig" ]; then echo "   $tag: the source's, byte for byte ($(wc -c < $T/m.$ext) B)"
    elif [ "$tag" = ICC_Profile ]; then echo "   $tag: PIXL's own ($(wc -c < $T/m.$ext) B; the pixels were converted)"
    else bad "$tag differs from the source's"; fi
  done
  iptc=$(exiftool -b -IPTC $f 2>/dev/null | wc -c)
  [ "$iptc" -gt 0 ] && echo "   IPTC: exiftool reads $iptc B"
  grep "gain map" $T/m.txt | sed 's/^/   /'
  case $b in *gainmap*)
    avifgainmaputil tonemap $f $D/$b.libavif-h2.avif --headroom 2 --ignore-profile \
      --cicp-output 9/16/9 -y 444 -d 12 -q 100 > /dev/null 2>&1 || bad "avifgainmaputil tonemap"
    avifdec -d 16 $D/$b.libavif-h2.avif $D/$b.libavif-h2.png > /dev/null 2>&1 || bad "the tone map does not decode"
    echo "   libavif's tone map to 2 stops: $(avifdec --info $D/$b.libavif-h2.avif | grep CLLI | sed 's/ *\* //')" ;;
  esac
done
rm -f $T/m.* $T/x.*
[ $fail = 0 ] && echo "readers: every file read" || { echo "readers: FAILURES above"; exit 1; }
