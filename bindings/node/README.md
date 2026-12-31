# PIXL for Node

A thin wrapper over the C interface (`../c/include/pixl.h`). It is not published:
build it from a checkout. Node 22 or later, Linux or macOS, no npm
dependencies.

```sh
cargo build --profile ci -p pixl-c --features vendored       # libpixl
node bindings/node/build.mjs target/ci/libpixl.so            # the addon
#   --include <dir>   Node's headers (node_api.h), when not beside its binary
cd bindings/node && node --expose-gc --test                  # the tests
node bindings/node/generate.mjs                              # after the header changes
```

```js
import { call, data } from "./bindings/node/index.js";

const { report } = await call("probe", { source: { Path: "photo.jpg" } });
```

`call` runs on a worker thread of Node's pool and takes an `AbortSignal`;
`callSync` runs on the calling thread. [bindings.md](../../docs/engine/bindings.md)
lists the calls, what each takes and makes, and what is particular to Node.
