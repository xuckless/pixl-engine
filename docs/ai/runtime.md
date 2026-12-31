# Runtime and DirectML findings (researched 2026-09-28)

All hashes marked "GitHub digest" come from the `digest` field of the GitHub release
asset API (`gh api repos/microsoft/onnxruntime/releases/tags/<tag>`). Hashes marked
"computed locally" were computed with `sha256sum` on files downloaded to
`a scratch download directory (not kept)`. Where both exist they agree.

---

## 1. Microsoft.AI.DirectML (NuGet)

- Versions on nuget.org (https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/index.json):
  1.15.0, 1.15.1, 1.15.2, 1.15.3, **1.15.4** (latest; published 2024-10-28). There is no 1.16.
- Package: https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg
  - 202,292,617 bytes, sha256 `4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9` (computed locally)
- nuspec: `<license type="file">LICENSE.txt</license>`, `<licenseUrl>https://aka.ms/deprecateLicenseUrl</licenseUrl>`,
  `<description>DirectML Redistributable Package.</description>`, `requireLicenseAcceptance=false`.
- The package README states the split: "**LICENSE.txt** : applies to all files under `bin/`";
  "**LICENSE-CODE.txt** : applies to all files under `include/` and `build/`" (LICENSE-CODE.txt is MIT).
- Contents (runtime libraries): `bin/x64-win/DirectML.dll` (18,527,776 bytes, sha256
  `9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1`, computed locally),
  `bin/arm64-win/DirectML.dll` (18,444,832), `bin/arm64ec-win/DirectML.dll`, `bin/x86-win/DirectML.dll`,
  `bin/arm-win/DirectML.dll`, three `bin/x64-xbox-scarlett-*/DirectML.dll`, `bin/x64-linux/libdirectml.so`
  (41,015,224; the WSL build), plus `DirectML.Debug.dll`, `.pdb`, `.lib` per arch, `include/DirectML.h`,
  `LICENSE.txt`, `LICENSE-CODE.txt`, `ThirdPartyNotices.txt` (GSL, half — MIT notices), `README.md`.

### Licence terms for `bin/` (LICENSE.txt, "MICROSOFT SOFTWARE LICENSE TERMS / MICROSOFT DIRECTX MACHINE LEARNING (DIRECTML)"), verbatim

> 1. INSTALLATION AND USE RIGHTS.
> a) General. Subject to the terms of this agreement, you may install and use any number of copies of the
> software, and solely for use on Windows and Xbox. You may copy and distribute the software (i.e. make
> available for third parties) in applications and services you develop in the build with Machine Learning
> tools and frameworks, and/or games that run on Windows and Xbox.

> 3. SCOPE OF LICENSE. ... you will not (and have no right to):
> b) reverse engineer, decompile or disassemble the software ...
> c) remove, minimize, block, or modify any notices of Microsoft or its suppliers in the software;
> ...
> e) except as expressly stated in Section 1, share, publish, distribute, or lease the software, provide the
> software as a stand-alone offering for others to use, or transfer the software or this agreement to any
> third party.

> 2. DATA. a) Data Collection. The software may collect information about you and your use of the software,
> and send that to Microsoft. ... If you use these features to enable data collection in your applications,
> you must comply with applicable law, including providing appropriate notices to users of your applications.

Also: 4 (export restrictions), 6 (updates only from Microsoft or authorized sources), 7 (US binding arbitration).

### Verdict for an Electron app distributed without its source
**Yes, it may ship `DirectML.dll` beside its binaries**, on these conditions, all stated in the licence:
1. Windows only (and Xbox) — "solely for use on Windows and Xbox". Do not put it in macOS/Linux packages
   (the `x64-linux/libdirectml.so` in the same nupkg is under the same Windows/Xbox-only grant).
2. Only as part of the application ("in applications and services you develop"), never as a
   stand-alone offering (3e). An npm platform package that exists only to deliver the app's native
   binaries is arguably part of the app; publishing it publicly as a general "DirectML runtime" package
   would be closer to a stand-alone offering — keep it in the app's private/scoped package set. (Interpretation, not legal advice.)
3. Keep Microsoft's notices (3c): ship `LICENSE.txt` and `ThirdPartyNotices.txt` from the nupkg with it.
4. No source disclosure obligation; the licence is proprietary but redistributable. Closed source is fine.
5. Section 2 (telemetry) — disclose in the app's privacy notice if applicable (unverified whether DirectML
   1.15.4 actually sends telemetry in a redistributed use).

---

## 2. Microsoft.ML.OnnxRuntime.DirectML 1.24.4 (NuGet)

- Exists: flatcontainer index https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/index.json
  lists 1.20.0 … 1.23.0, 1.24.1, 1.24.2, 1.24.3, **1.24.4** — 1.24.4 (published 2026-03-17) is the **latest
  DirectML build of ORT on NuGet**, although ORT itself is at 1.30.0. (There is no DirectML package for 1.25–1.30.)
- Package: https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg
  - 12,458,649 bytes, sha256 `57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681` (computed locally)
- nuspec: licence `<license type="file">LICENSE</license>` = **MIT License, Copyright (c) Microsoft Corporation**;
  built from branch `refs/heads/rel-1.24.4`, commit `2d924974ef147392ced8409d36bd6d2e7fcc8a74`.
- **Dependencies (every target group, including `native0.0`): `Microsoft.AI.DirectML` version `1.15.4`**
  (plus `Microsoft.ML.OnnxRuntime.Managed 1.24.4` for the .NET groups).
- **It does not bundle `DirectML.dll`.** It relies on the Microsoft.AI.DirectML package for it. `onnxruntime.dll`
  references `DirectML.dll` by name (string present in the binary), so the app must ship DirectML.dll from
  Microsoft.AI.DirectML 1.15.4 next to `onnxruntime.dll` (the System32 copy is older; the ORT docs state the DML EP
  targets "DirectML version 1.15.2" — the nuspec pins 1.15.4).

`runtimes/*/native/*` (sizes from the zip; sha256 computed locally from nupkg):

| path | bytes | sha256 |
|---|---|---|
| runtimes/win-x64/native/onnxruntime.dll | 17,328,152 | `e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40` |
| runtimes/win-x64/native/onnxruntime_providers_shared.dll | 22,040 | `265c8daf29637cb259cac8be9f08f2cd45f3883f0f0e4949cbfddd5b4cbec3b6` |
| runtimes/win-x64/native/onnxruntime.lib | 2,834 | `281d55c95107ad75ac060569c005031baf1bb7fe1011bdc07a6bef1dee8792b5` |
| runtimes/win-arm64/native/onnxruntime.dll | 17,546,784 | `939fa0be435d253eadd9e394ee94ad6b6ac1878c83b64118bb4bda669eb0e28c` |
| runtimes/win-arm64/native/onnxruntime_providers_shared.dll | 21,528 | `3923290b6fc5dcd754b4d533463a9b8b46da0889d3991ef4f9b9afa17929e3e2` |
| runtimes/win-arm64/native/onnxruntime.lib | 2,834 | `4b48f294224cdfe09ef77a6e1f5582bda16a4adba047c1b073f752fce83ae40c` |

No other `runtimes/*` directories (no linux/osx). The DML EP is compiled into `onnxruntime.dll`
(no separate `onnxruntime_providers_dml.dll`).

The plain GitHub zip `onnxruntime-win-x64-1.28.2.zip` (78,620,837 bytes) contains only `lib/onnxruntime.dll`
(15,818,040) and `lib/onnxruntime_providers_shared.dll`; its `onnxruntime.dll` has no `DirectML.dll` reference,
i.e. **the GitHub Windows zips are CPU-only; DirectML ORT comes only from the NuGet (or `onnxruntime-directml` pip) builds.**

ORT DirectML EP docs (https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html):
"DirectML is in sustained engineering" — new feature development has moved to WinML; requires Windows 10 1903+
and a DX12 GPU; sessions must set `DisableMemPattern` and sequential execution mode.

---

## 3. ONNX Runtime GitHub release assets

Release pages: https://github.com/microsoft/onnxruntime/releases/tag/v1.28.2 (published 2026-09-03),
https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2 (published 2025-10-25).
Latest releases at time of research: v1.30.0 (2026-09-10), v1.29.1 (2026-09-10); v1.28.2 is the latest 1.28.x.

| asset | bytes | sha256 (GitHub digest; locally recomputed where noted) |
|---|---|---|
| `onnxruntime-osx-arm64-1.28.2.tgz` | 32,093,967 | `c4fceacfc53765d0869dc9180c31ec91054d149017a99d1e80ffe28dc79596de` (matches local) |
| `onnxruntime-linux-x64-1.28.2.tgz` | 9,128,991 | `d7209b8751b27b862b0c76332c2e20e203396edb5dab700ecf4bb485cf147415` (matches local) |
| `onnxruntime-osx-x86_64-1.23.2.tgz` | 11,676,322 | `d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6` (matches local) |
| `onnxruntime-osx-universal2-1.23.2.tgz` | 42,818,339 | `49ae8e3a66ccb18d98ad3fe7f5906b6d7887df8a5edd40f49eb2b14e20885809` (digest only) |
| `onnxruntime-osx-arm64-1.23.2.tgz` | 9,999,931 | `b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856` (digest only) |
| `onnxruntime-linux-aarch64-1.28.2.tgz` | 8,119,456 | `f020b3d31106cc7db03889b4a5c21e7c38ce4a09ad26119c11d1ad6d3fa0ec04` (digest only) |

URL pattern: `https://github.com/microsoft/onnxruntime/releases/download/v<ver>/<asset>`.

**osx-x86_64 is gone after 1.23.2.** Every release from v1.24.1 through v1.30.0 ships only
`onnxruntime-osx-arm64-*.tgz`; v1.23.0/1.23.1/1.23.2 are the last with `osx-x86_64` and `osx-universal2`.
v1.24.1 release notes: "**x86_64 binaries for macOS/iOS are no longer provided and minimum macOS is raised to 14.0**".

Tarball layouts:
- osx-arm64-1.28.2: `lib/libonnxruntime.1.28.2.dylib` (39,332,040), `lib/libonnxruntime.dylib` — in this tarball a
  **byte-identical regular-file copy, not a symlink** (so extracting doubles the size), `lib/libonnxruntime.1.dylib`
  → symlink, a `.dSYM` (48 MB DWARF), `include/coreml_provider_factory.h`, `include/webgpu_provider_factory.h`,
  `testdata/libcustom_op_library.dylib`. GIT_COMMIT_ID `33ca9628233dc8f002435e868d4c2e9f82766ca1`.
- osx-x86_64-1.23.2: `lib/libonnxruntime.1.23.2.dylib` (39,742,608), `lib/libonnxruntime.dylib` → symlink,
  `include/coreml_provider_factory.h`. GIT_COMMIT_ID `a83fc4d58cb48eb68890dd689f94f28288cf2278`. Note the top
  directory is `./onnxruntime-osx-x86_64-1.23.2/` (leading `./`).
- linux-x64-1.28.2: `lib/libonnxruntime.so.1.28.2` (24,277,040), `.so.1` and `.so` symlinks,
  `lib/libonnxruntime_providers_shared.so`. No CoreML/CUDA.

## 4. CoreML EP in the macOS builds — confirmed by inspection

Both `libonnxruntime.1.28.2.dylib` (arm64) and `libonnxruntime.1.23.2.dylib` (x86_64), parsed locally:
- Load commands reference `/System/Library/Frameworks/CoreML.framework/Versions/A/CoreML` (also Metal, IOSurface, Foundation…).
- The export trie exports exactly `_OrtGetApiBase` and `_OrtSessionOptionsAppendExecutionProvider_CoreML`
  (plus one other), and the binaries contain `onnxruntime::CoreMLExecutionProvider` code.
- Header `include/coreml_provider_factory.h` ships in both tarballs.
- LC_BUILD_VERSION minimum macOS: **14.0** for osx-arm64 1.28.2 (SDK 26.2); **13.4** for osx-x86_64 1.23.2 (SDK 14.4).

Docs: https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html states only that
"Official macOS Python wheels include the CoreML EP" and iOS CocoaPods do; it does not mention the GitHub tgz
explicitly. The NuGet `Microsoft.ML.OnnxRuntime` README (inside the package) lists "CoreML Execution Provider on
macOS/iOS". The tgz inclusion above is established by binary inspection, not by a doc statement.

## 5. `ort` 2.0.0-rc.13 and ORT version compatibility

- crates.io: ort 2.0.0-rc.13 published 2026-07-28, depends on `ort-sys =2.0.0-rc.13`; licence MIT OR Apache-2.0.
- `ort-sys/src/version.rs`: `ORT_API_VERSION = 17 // minimum version` `+ V18 + … + V28`, one per enabled
  `api-NN` feature. `ort` default features include `api-27`; pixl-engine's Cargo.toml uses
  `ort = { version = "2.0.0-rc.13", default-features = false, features = ["std", "load-dynamic"] }` and `enhance`
  adds only `ort/coreml`, `ort/cuda`, `ort/directml` (none of which pull an `api-NN` feature). So **pixl's build has
  `ORT_API_VERSION = 17`**.
- load-dynamic check (`ort/src/lib.rs`): it reads `GetVersionString()`, takes the minor number, returns
  `LoadError::BadVersion` if it is **less than** `MINOR_VERSION` (= ORT_API_VERSION), only logs an info message if
  greater, then calls `GetApi(ORT_API_VERSION)`.
- Therefore with pixl's features: ORT **1.23.2 (API 23)**, **1.24.4 DirectML (API 24)** and **1.28.2 (API 28)** all load.
  If someone enables `ort`'s defaults (api-27), 1.23.2 and the 1.24.4 DirectML build would be **refused**
  (`BadVersion`) — keep `default-features = false` and do not enable any `api-NN` above 23 while osx-x86_64 1.23.2
  and DirectML 1.24.4 are in the matrix.
- The maximum `api-NN` rc.13 knows is `api-28`, i.e. rc.13's headers correspond to ORT 1.28. 1.29/1.30 would load
  with an info log.

## Open issues
- DirectML NuGet line stops at ORT 1.24.4 and DirectML is in sustained engineering; the Windows GPU path will lag
  macOS/Linux ORT versions (1.24.4 vs 1.28.2). WinML is Microsoft's stated successor (not evaluated here).
- macOS Intel: only ORT ≤ 1.23.2 prebuilt; min macOS 13.4 for that dylib vs 14.0 for arm64 1.28.2.
- The osx-arm64 1.28.2 tgz contains `libonnxruntime.dylib` as a full copy (39 MB) plus a 48 MB dSYM — ship only
  `libonnxruntime.1.28.2.dylib` (or one copy) to avoid +87 MB.
- DirectML licence "stand-alone offering" clause: whether a separately published npm platform package carrying
  DirectML.dll counts as part of the application is an interpretation (unverified legally).
