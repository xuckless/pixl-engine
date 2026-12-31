#!/usr/bin/env bash
# `cargo check` of every platform's set of features, alone. The sets are the
# ones Cargo.toml's `[package.metadata]` names. Needs jq; runs in CI and here.
set -euo pipefail
cd "$(dirname "$0")/.."
sets=$(cargo metadata --format-version 1 --no-deps --locked |
  jq -r '.packages[] | select(.name == "pixl-engine") | .metadata.sets[]' | tr -d '\r')
for set in $sets; do
  echo "== $set"
  cargo check --profile ci --locked -p pixl-engine --lib --no-default-features --features "$set"
done
