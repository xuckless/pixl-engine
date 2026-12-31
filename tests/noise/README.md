# Real noise: SIDD's validation blocks

`fetch.sh` fetches the sRGB validation set of the Smartphone Image Denoising
Dataset (SIDD; Abdelrahman Abdelhamed, Stephen Lin, Michael S. Brown, "A
High-Quality Denoising Dataset for Smartphone Cameras", CVPR 2018,
https://abdokamel.github.io/sidd/): 1280 blocks of 256 × 256, each a noisy
smartphone photograph and its ground truth (the mean of many registered
frames), 32 blocks from each of 40 scenes.

**Licence:** "The dataset and the associated code repositories are under the
MIT License" (the SIDD page, read 2026-10-04). Credit: SIDD, its authors,
as above.

**Packaging:** NAFNet's (megvii-research/NAFNet, MIT, docs/SIDD.md), a zip of
two LMDB databases whose values are the blocks as PNG; `fetch.sh` takes their
`data.mdb` files out as `sidd_val_gt.mdb` and `sidd_val_noisy.mdb`, each
pinned by SHA-256. Each database stores its PNGs in its keys' order
(`ValidationBlocksSrgb_<n>`, sorted as strings), the same order in both, so
the test reads them by scanning for PNG signatures and pairs them by
position (checked against Python's `lmdb` when the files were pinned).

**Use:** chosen (2026-10-04, "Only SIDD's validation set"), to
measure NAFNet SIDD against SCUNet and DRUNet on real noise. NAFNet SIDD was
trained on SIDD's training split (the same phones and scenes), so this is
its own domain: its best case. Not committed, not shipped.
