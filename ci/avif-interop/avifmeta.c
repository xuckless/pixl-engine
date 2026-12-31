/* avifmeta in.avif prefix: libavif's own reading of an AVIF's metadata.
   Writes prefix.icc, prefix.exif, prefix.xmp (as libavif hands them to a
   caller) and prints the CICP, the light level and the gain map's numbers. */
#include <avif/avif.h>
#include <stdio.h>
#include <string.h>
static void dump(const char *prefix, const char *ext, const avifRWData *d) {
    char path[4096];
    snprintf(path, sizeof path, "%s.%s", prefix, ext);
    FILE *f = fopen(path, "wb");
    if (d->size) fwrite(d->data, 1, d->size, f);
    fclose(f);
    printf("%s %zu bytes\n", ext, d->size);
}
int main(int argc, char **argv) {
    avifDecoder *dec = avifDecoderCreate();
    dec->imageContentToDecode = AVIF_IMAGE_CONTENT_ALL;
    if (avifDecoderSetIOFile(dec, argv[1]) != AVIF_RESULT_OK) return 2;
    avifResult r = avifDecoderParse(dec);
    if (r != AVIF_RESULT_OK) { printf("parse failed: %s (%s)\n", avifResultToString(r), dec->diag.error); return 1; }
    avifImage *im = dec->image;
    printf("libavif %s, %ux%u, %u-bit, cicp %u/%u/%u full %d, clli %u/%u\n", avifVersion(), im->width, im->height,
           im->depth, im->colorPrimaries, im->transferCharacteristics, im->matrixCoefficients,
           im->yuvRange == AVIF_RANGE_FULL, im->clli.maxCLL, im->clli.maxPALL);
    dump(argv[2], "icc", &im->icc);
    dump(argv[2], "exif", &im->exif);
    dump(argv[2], "xmp", &im->xmp);
    if (im->gainMap) {
        avifGainMap *g = im->gainMap;
        printf("gain map: alternate cicp %u/%u/%u, headroom %d/%u -> %d/%u, min %d/%u max %d/%u\n",
               g->altColorPrimaries, g->altTransferCharacteristics, g->altMatrixCoefficients,
               (int)g->baseHdrHeadroom.n, g->baseHdrHeadroom.d, (int)g->alternateHdrHeadroom.n, g->alternateHdrHeadroom.d,
               g->gainMapMin[0].n, g->gainMapMin[0].d, g->gainMapMax[0].n, g->gainMapMax[0].d);
    }
    avifDecoderDestroy(dec);
    return 0;
}
