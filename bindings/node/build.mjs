// Compiles the addon with the system C compiler against a built libpixl.
// node build.mjs <libpixl.so|libpixl.dylib> [--include <Node's headers>]
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

// How each system links a module whose Node symbols Node itself provides.
const LINK = {
  linux: ["-shared"],
  darwin: ["-bundle", "-undefined", "dynamic_lookup"],
};

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { include: { type: "string" } },
});
const [library] = positionals;
const link = LINK[process.platform];
if (!library || !link) {
  throw new Error(
    link ? "usage: node build.mjs <libpixl> [--include <dir>]" : `no build for ${process.platform} yet`,
  );
}

const here = dirname(fileURLToPath(import.meta.url));
const lib = resolve(library);
const include = values.include ?? resolve(process.execPath, "../../include/node");

mkdirSync(resolve(here, "build"), { recursive: true });
execFileSync(
  process.env.CC ?? "cc",
  [
    ...["-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", "-fPIC"],
    ...link,
    ...["-isystem", include, "-I", resolve(here, "../c/include")],
    resolve(here, "src/addon.c"),
    lib,
    `-Wl,-rpath,${dirname(lib)}`,
    ...["-o", resolve(here, "build/pixl.node")],
  ],
  { stdio: "inherit" },
);
