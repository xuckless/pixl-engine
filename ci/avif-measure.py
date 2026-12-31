#!/usr/bin/env python3
"""Rate, distortion, time and memory of the HEIF sinks, one row per encode.

A measuring tool, not a test: nothing in CI runs it. It drives the CLI
(`examples/pixl.rs`, built with `--profile ci`) and
libjxl's reference `ssimulacra2` tool, and appends rows to a CSV. The tables
in docs/avif/ are made from those rows.

Run it in the dev container with the metric tool installed (Fedora:
`libjxl-devtools`, and `time`):

    podman run --rm --memory=10g --memory-swap=10g -v "$PWD":/work:z -w /work <that image> \\
        python3 ci/avif-measure.py --codec avif --out docs/avif/avif.csv

**Always cap the container's memory.** Butteraugli takes about 5.5 GB on a
24 MP picture; uncapped, two at once ran a 31 GB desktop out of memory. With
the cap the kernel kills the scorer inside the container instead, and this
script stops at the first scorer that dies on a signal: it never writes a
score it did not get.

It works in two phases.

1. **Encode**, one at a time, pinned to `--cpus` (eight by default: one
   thread on each performance core of the machine the tables were measured
   on). An encoder that picks its own thread count then finds eight; x265
   through libheif has no thread parameter. Each encode is the input's
   reference PNG -> the sink, timed by the engine's own `encode` stage, with
   `time -f %M` for the process's peak resident memory.
2. **Score**, `--jobs` at a time (one by default) on every core: the file
   -> PNG through PIXL's decoder, then `ssimulacra2 reference decoded` and
   `butteraugli_main reference decoded` (two metrics, because aom's `iq`
   tuning was made against the first). Nothing here is timed.
   `--stage encode` and `--stage score` run the phases apart, so several
   sweeps are timed back to back on a quiet machine and scored afterwards.
   A stopped scoring run resumes: rows already in the CSV are skipped.
3. **Rescore** (`--stage rescore`): rows of the CSV with no Butteraugli
   score are encoded again with their own parameters (the encoders are
   deterministic, and the byte count is held to the row's), scored, and
   the CSV rewritten. Their recorded time and memory are kept.

The reference PNG is made once per input: the pixels every encode is given,
and the picture every decode is scored against.

What a row does not say: the peak memory is the whole conversion's (the PNG
decode of the reference included), and an HDR score is the tool's reading
of a 16-bit PNG with a `cICP` chunk, comparable between codecs and not with
an SDR score.
"""

import argparse
import concurrent.futures
import csv
import json
import os
import re
import subprocess
import sys

# The CLI under test; PIXL_CLI names a copy, so a rebuild cannot swap the
# binary in the middle of a sweep.
PIXL = os.environ.get("PIXL_CLI", "target/ci/examples/pixl")

# name, source, --input, bit depth of the encode, YCbCr matrix, extra
# arguments for the reference (what the picture is reduced to before any
# codec sees it).
INPUTS = [
    ("road-jpeg-24mp-p3-8bit", "tests/images/jpeg_test.jpeg", "jpeg", 8, "601", ["--depth", "8"]),
    ("road-png-6mp-p3-16bit", "tests/images/png_test.png", "png", 10, "601", ["--depth", "16"]),
    ("screen-png-4mp-srgb-8bit", "tests/images/sfsfs.png", "png", 8, "601", ["--depth", "8", "--channels", "3"]),
    ("pq-1200x523-10bit", "tests/images/pq_test.heic", "heif", 10, "2020", ["--depth", "16"]),
    ("hlg-1200x523-10bit", "tests/images/hlg_test.heic", "heif", 10, "2020", ["--depth", "16"]),
]

FIELDS = [
    "codec", "input", "bit_depth", "chroma", "matrix", "quality", "speed",
    "threads", "tune", "bytes", "encode_ms", "peak_rss_mb", "ssimulacra2",
    "butteraugli", "butteraugli_3norm", "tile",
]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def reference(work, name, source, fmt, extra):
    """The reference PNG for an input, made once."""
    path = os.path.join(work, f"{name}.ref.png")
    if not os.path.exists(path):
        r = run([PIXL, "convert", source, path, "--input", fmt, "--encode", "png", "--threads", "8"] + extra)
        if r.returncode != 0:
            sys.exit(f"reference for {name} failed: {r.stdout}{r.stderr}")
    return path


def encode(work, ref, depth, codec_args, tag, ext):
    """One encode: the file, its size, the engine's encode time, peak memory."""
    out = os.path.join(work, f"{tag}.{ext}")
    pixel_depth = "16" if depth > 8 else "8"
    cmd = ["/usr/bin/time", "-f", "PEAK_KB %M", PIXL, "convert", ref, out,
           "--input", "png", "--depth", pixel_depth, "--bit-depth", str(depth)] + codec_args
    r = run(cmd)
    if r.returncode != 0:
        return None, " | ".join((r.stdout + r.stderr).strip().splitlines()[-2:])
    ms = re.search(r"encode (\d+)ms", r.stdout)
    peak = re.search(r"PEAK_KB (\d+)", r.stderr)
    return {
        "file": out,
        "bytes": os.path.getsize(out),
        "encode_ms": int(ms.group(1)) if ms else -1,
        "peak_rss_mb": round(int(peak.group(1)) / 1024) if peak else -1,
    }, None


class ScorerKilled(Exception):
    """A scorer died on a signal (the kernel's OOM killer, most likely)."""


def checked(cmd):
    r = run(cmd)
    if r.returncode < 0:
        raise ScorerKilled(f"{cmd[0]} was killed by signal {-r.returncode}: {' '.join(cmd)}")
    return r


def score(job):
    """The file decoded by PIXL and scored against its reference.

    SSIMULACRA2 (higher is better, 100 is identical), and Butteraugli's
    largest distance and 3-norm (lower is better, 0 is identical). A tool
    killed by a signal stops the run (`ScorerKilled`) and leaves the file.
    """
    ref, out, depth = job
    dec = out + ".dec.png"
    pixel_depth = "16" if depth > 8 else "8"
    d = checked([PIXL, "convert", out, dec, "--input", "heif", "--encode", "png",
                 "--png-compression", "fast", "--depth", pixel_depth, "--threads", "2"])
    if d.returncode != 0:
        failed = "decode failed: " + " | ".join((d.stdout + d.stderr).strip().splitlines()[-2:])
        return {"ssimulacra2": failed, "butteraugli": "", "butteraugli_3norm": ""}
    try:
        s = checked(["ssimulacra2", ref, dec])
        b = checked(["butteraugli_main", ref, dec])
    finally:
        os.remove(dec)
    os.remove(out)
    lines = b.stdout.strip().splitlines()
    norm = re.search(r"3-norm: ([0-9.]+)", b.stdout)
    return {
        "ssimulacra2": s.stdout.strip().splitlines()[-1] if s.returncode == 0 and s.stdout.strip() else "nan",
        "butteraugli": lines[0] if b.returncode == 0 and lines else "nan",
        "butteraugli_3norm": norm.group(1) if norm else "nan",
    }


KEY = ("codec", "input", "chroma", "quality", "speed", "threads", "tune", "tile")


def key(row):
    return tuple(str(row.get(k) or "") for k in KEY)


def codec_args(row):
    """The CLI arguments that make a row's file."""
    args = ["--encode", row["codec"], "--quality", str(row["quality"]),
            "--chroma", row["chroma"], "--matrix", row["matrix"], "--threads", "8"]
    if row["codec"] == "avif":
        args += ["--speed", str(row["speed"]), "--avif-threads", str(row["threads"]),
                 "--avif-tune", row["tune"]]
    if row.get("tile"):
        args += ["--avif-tile", str(row["tile"])]
    return args


def rescore(a):
    """Rows without a Butteraugli score: encoded again, scored, the CSV rewritten."""
    with open(a.out, newline="") as f:
        rows = list(csv.DictReader(f))
    sources = {name: (source, fmt, extra) for name, source, fmt, _, _, extra in INPUTS}
    missing = [r for r in rows if r.get("butteraugli") in (None, "", "nan")]
    print(f"{len(missing)} of {len(rows)} rows to score", flush=True)
    try:
        for r in missing:
            source, fmt, extra = sources[r["input"]]
            ref = reference(a.work, r["input"], source, fmt, extra)
            made, err = encode(a.work, ref, int(r["bit_depth"]), codec_args(r), "rescore", r["codec"])
            if made is None:
                sys.exit(f"encode failed for {key(r)}: {err}")
            if str(made["bytes"]) != str(r["bytes"]):
                sys.exit(f"{key(r)}: {made['bytes']} bytes now, {r['bytes']} recorded: not the same encoder")
            r.update(score((ref, made["file"], int(r["bit_depth"]))))
            print(f"{key(r)}: {r['ssimulacra2']} / {r['butteraugli']}, {r['butteraugli_3norm']}", flush=True)
    finally:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--codec", choices=["heic", "avif"], required=True)
    p.add_argument("--out", required=True, help="CSV to append to")
    p.add_argument("--work", default="target/avif-measure")
    p.add_argument("--inputs", default="", help="comma-separated input names (all by default)")
    p.add_argument("--qualities", default="30,35,40,45,50,55,60,65,70,75,80,85,90,95")
    p.add_argument("--speeds", default="6", help="AVIF only")
    p.add_argument("--chromas", default="420,444")
    p.add_argument("--threads", default="8", help="AVIF only: the encoder's own threads")
    p.add_argument("--tunes", default="ssim", help="AVIF only")
    p.add_argument("--tiles", default="", help="AVIF only: grid tile sizes, comma-separated; empty is one coded image")
    p.add_argument("--cpus", default="0,2,4,6,8,10,12,14", help="the CPUs the encodes are pinned to")
    p.add_argument("--jobs", type=int, default=1,
                   help="scores run at once; Butteraugli takes 5.5 GB at 24 MP, so more than one needs the memory for it")
    p.add_argument("--stage", choices=["both", "encode", "score", "rescore"], default="both",
                   help="`encode` leaves the files and a manifest (<out>.pending.jsonl) for a later `score`, "
                        "so several sweeps can be timed before anything else runs; `rescore` fills in rows "
                        "of the CSV that have no Butteraugli score")
    a = p.parse_args()
    if a.stage == "rescore":
        try:
            rescore(a)
        except ScorerKilled as e:
            sys.exit(f"stopped: {e}")
        return

    os.makedirs(a.work, exist_ok=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    wanted = [n for n in a.inputs.split(",") if n]
    every_cpu = os.sched_getaffinity(0)

    # The manifest of encodes waiting for their scores. It is appended to as
    # each encode ends, so a sweep that is stopped resumes where it was.
    pending = a.out + ".pending.jsonl"
    done = set()
    if os.path.exists(pending):
        with open(pending) as f:
            done = {json.loads(line)["tag"] for line in f}
    rows = []
    if a.stage == "score":
        wanted = ["\0none"]
    os.sched_setaffinity(0, {int(c) for c in a.cpus.split(",")})
    for name, source, fmt, depth, matrix, extra in INPUTS:
        if wanted and name not in wanted:
            continue
        ref = reference(a.work, name, source, fmt, extra)
        for chroma in a.chromas.split(","):
            for quality in a.qualities.split(","):
                speeds = a.speeds.split(",") if a.codec == "avif" else [""]
                tunes = a.tunes.split(",") if a.codec == "avif" else [""]
                tiles = a.tiles.split(",") if a.codec == "avif" else [""]
                for speed, tune, tile in ((s, t, g) for s in speeds for t in tunes for g in tiles):
                    if True:
                        args = ["--encode", a.codec, "--quality", quality,
                                "--chroma", chroma, "--matrix", matrix, "--threads", "8"]
                        if a.codec == "avif":
                            args += ["--speed", speed, "--avif-threads", a.threads, "--avif-tune", tune]
                        if tile:
                            args += ["--avif-tile", tile]
                        tag = f"{name}.{a.codec}.{chroma}.q{quality}.s{speed}.t{a.threads}.{tune}"
                        if tile:
                            tag += f".g{tile}"
                        if tag in done:
                            continue
                        made, err = encode(a.work, ref, depth, args, tag, a.codec)
                        if made is None:
                            print(f"FAILED {tag}: {err}", file=sys.stderr, flush=True)
                            continue
                        print(f"{tag}: {made['bytes']} bytes, {made['encode_ms']} ms, {made['peak_rss_mb']} MB", flush=True)
                        row = {
                            "codec": a.codec, "input": name, "bit_depth": depth,
                            "chroma": chroma, "matrix": matrix, "quality": quality,
                            "speed": speed, "threads": a.threads if a.codec == "avif" else "",
                            "tune": tune, "bytes": made["bytes"],
                            "encode_ms": made["encode_ms"], "peak_rss_mb": made["peak_rss_mb"],
                            "tile": tile,
                        }
                        with open(pending, "a") as f:
                            f.write(json.dumps({"tag": tag, "row": row, "job": (ref, made["file"], depth)}) + "\n")
                        rows.append(row)

    os.sched_setaffinity(0, every_cpu)
    if a.stage == "encode":
        print(f"{len(rows)} encodes -> {pending}", flush=True)
        return
    # What is already scored is skipped, so a stopped scoring run resumes.
    scored = set()
    if os.path.exists(a.out):
        with open(a.out, newline="") as f:
            scored = {key(r) for r in csv.DictReader(f)}
    rows = []
    if os.path.exists(pending):
        with open(pending) as f:
            for line in f:
                entry = json.loads(line)
                if key(entry["row"]) in scored:
                    continue
                row, (ref, out, depth) = entry["row"], entry["job"]
                if not os.path.exists(out):
                    # A file a stopped run already removed: made again (not
                    # timed; the row keeps its recorded time), same bytes.
                    made, err = encode(a.work, ref, depth, codec_args(row), entry["tag"], row["codec"])
                    if made is None or made["bytes"] != row["bytes"]:
                        sys.exit(f"{entry['tag']}: could not be made again as recorded ({err or made['bytes']})")
                rows.append((row, (ref, out, depth)))
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            try:
                for (row, _), s in zip(rows, pool.map(score, [job for _, job in rows])):
                    w.writerow({**row, **s})
                    f.flush()
            except ScorerKilled as e:
                pool.shutdown(wait=True, cancel_futures=True)
                sys.exit(f"stopped: {e}")
    if os.path.exists(pending):
        os.remove(pending)
    print(f"{len(rows)} rows -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
