#!/usr/bin/env python3
"""The C interface's ABI, written down and held still.

    python3 bindings/c/abi.py                 write pixl.abi.json and tests/abi.c
    python3 bindings/c/abi.py --calls FILE    pixl.calls.json too, from what
                                              `cargo run -p pixl-host --example calls` printed
    python3 bindings/c/abi.py --check         exit 1 when a committed file differs
    python3 bindings/c/abi.py --self-test

A removed or changed declaration or call is refused unless PIXL_ABI_VERSION in
include/pixl.h was raised; an added one, or a field at the end of a struct whose
first field is `size`, is not.

pixl.abi.json, what a wrapper is generated from (types are C text such as
"const uint8_t *", "const uint8_t *[4]" or "void (*)(void *)"; sizes and
offsets are bytes on a 64-bit target):

    {"abi_version": 1,
     "functions": [{"name", "returns", "params": [{"name", "type"}],
                    "platform": null | "apple"}],
     "structs": [{"name", "opaque", "size", "align",
                  "fields": [{"name", "type", "offset", "size"}]}],
     "enums": [{"name", "values": [{"name", "value"}]}],
     "macros": {name: integer}}

An opaque struct has no fields, and a null size and align. PIXL_ABI_VERSION is
`abi_version`, not one of the macros.

pixl.calls.json, the calls behind `pixl_call`, each object name a whole name or
a prefix ending "/": {"calls": [{"name", "takes": [...], "makes": [...]}]}
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADER = HERE / "include/pixl.h"
RUST = HERE / "src/lib.rs"
ABI = HERE / "pixl.abi.json"
CALLS = HERE / "pixl.calls.json"
C_TEST = HERE / "tests/abi.c"

# Size, which is also alignment, on a 64-bit target.
SCALARS = {
    "bool": 1,
    "char": 1,
    "uint8_t": 1,
    "uint16_t": 2,
    "uint32_t": 4,
    "uint64_t": 8,
    "int64_t": 8,
    "size_t": 8,
    "float": 4,
}
POINTER = 8
ENUM = 4
# What a `#if` line opens: the platform of the declarations inside. "c++" holds
# only the `extern "C"` braces.
CONDITIONS = {"#ifndef PIXL_H": None, "#ifdef __cplusplus": "c++", "#ifdef __APPLE__": "apple"}


class Refused(Exception):
    pass


def segments(text):
    """The header's code, as (platform, text) runs, and its macros."""
    text = re.sub(r"//[^\n]*", "", text)
    stack, runs, macros = [], [], {}
    for line in filter(None, map(str.strip, text.splitlines())):
        inside = stack[-1] if stack else None
        if line in CONDITIONS:
            stack.append(CONDITIONS[line])
        elif line == "#endif" and stack:
            stack.pop()
        elif found := re.fullmatch(r"#define (PIXL_\w+) (\d+)", line):
            macros[found[1]] = int(found[2])
        elif line == "#define PIXL_H" or re.fullmatch(r"#include <\w+\.h>", line):
            pass
        elif line.startswith("#") or "/*" in line:
            raise Refused(f"not understood: {line}")
        elif inside == "c++":
            if line not in ('extern "C" {', "}"):
                raise Refused(f"not understood inside __cplusplus: {line}")
        elif runs and runs[-1][0] == inside:
            runs[-1][1].append(line)
        else:
            runs.append((inside, [line]))
    if stack:
        raise Refused("a #if is not closed")
    return [(platform, " ".join(lines)) for platform, lines in runs], macros


def declarations(code):
    """`code` cut at each `;` that is in no braces."""
    depth, start = 0, 0
    for i, c in enumerate(code):
        depth += (c == "{") - (c == "}")
        if c == ";" and depth == 0:
            yield code[start:i].strip()
            start = i + 1
    if code[start:].strip():
        raise Refused(f"not understood: {code[start:].strip()}")


def ctype(text, names):
    """A type as normalised C text."""
    found = re.fullmatch(r"(const )?(\w+)((?: ?\*(?: ?const\b)?)*)", " ".join(text.split()))
    if not found or (found[2] != "void" and found[2] not in SCALARS and found[2] not in names):
        raise Refused(f"not a type: {text.strip()!r}")
    stars = found[3].replace(" ", "").replace("const", "const ").strip()
    return (found[1] or "") + found[2] + (f" {stars}" if stars else "")


def variable(text, names, macros):
    """A parameter or a field: its name and its type."""
    text = text.strip()
    if found := re.fullmatch(r"(.+?)\(\s*\*\s*(\w+)\)\s*\((.*)\)", text):
        args = ", ".join(p["type"] for p in parameters(found[3], names, macros))
        return {"name": found[2], "type": f"{ctype(found[1], names)} (*)({args or 'void'})"}
    found = re.fullmatch(r"(.*?[\s*])(\w+)(?:\s*\[(\w+)\])?", text)
    if not found or not (found[3] is None or found[3] in macros or found[3].isdigit()):
        raise Refused(f"not understood: {text!r}")
    of = ctype(found[1], names)
    if length := found[3]:
        gap = "" if of.endswith("*") else " "
        of += f"{gap}[{macros.get(length, length)}]"
    return {"name": found[2], "type": of}


def parameters(text, names, macros):
    if text.strip() == "void":
        return []
    # A comma inside a function pointer's own parentheses does not split.
    return [variable(p, names, macros) for p in re.split(r",(?![^()]*\))", text)]


def layout(fields, names):
    """Gives each field its offset and size; returns the struct's size and alignment."""
    end, widest = 0, 1
    for field in fields:
        of, count = re.fullmatch(r"(.*?) ?(?:\[(\d+)\])?", field["type"]).groups()
        if "*" in of:
            size = align = POINTER
        elif of in SCALARS:
            size = align = SCALARS[of]
        elif names.get(of):
            size, align = names[of]
        else:
            raise Refused(f"no size for a field of type {of}")
        field["offset"] = -(-end // align) * align
        field["size"] = size * int(count or 1)
        end, widest = field["offset"] + field["size"], max(widest, align)
    return -(-end // widest) * widest, widest


def parse(text):
    """The header as the description `pixl.abi.json` holds."""
    runs, macros = segments(text)
    version = macros.pop("PIXL_ABI_VERSION", None)
    if version is None:
        raise Refused("no PIXL_ABI_VERSION")
    out = {"abi_version": version, "functions": [], "structs": [], "enums": [], "macros": macros}
    # A declared type's name to its (size, alignment); None when opaque.
    names = {}
    for platform, code in runs:
        for one in declarations(code):
            if found := re.fullmatch(r"typedef (struct|enum) (\w+) (?:\{(.*)\} )?(\w+)", one):
                kind, tag, body, name = found.groups()
                if tag != name or platform or (kind == "enum" and body is None):
                    raise Refused(f"not understood: {one}")
                if kind == "enum":
                    values = []
                    for item in filter(None, map(str.strip, body.split(","))):
                        value = re.fullmatch(r"(\w+) = (\d+)", item)
                        if not value:
                            raise Refused(f"an enum value is stated: {item!r} in {name}")
                        values.append({"name": value[1], "value": int(value[2])})
                    names[name] = (ENUM, ENUM)
                    out["enums"].append({"name": name, "values": values})
                    continue
                names[name] = None
                fields = [variable(f, names, macros) for f in declarations(body or "")]
                size, align = (None, None) if body is None else layout(fields, names)
                if body is not None:
                    names[name] = (size, align)
                struct = {"name": name, "opaque": body is None, "size": size, "align": align, "fields": fields}
                # A forward declaration is filled by its definition.
                out["structs"] = [s for s in out["structs"] if s["name"] != name] + [struct]
            elif found := re.fullmatch(r"(.+?[\s*])(pixl_\w+)\s*\((.*)\)", one):
                out["functions"].append(
                    {
                        "name": found[2],
                        "returns": ctype(found[1], names),
                        "params": parameters(found[3], names, macros),
                        "platform": platform,
                    }
                )
            else:
                raise Refused(f"not understood: {one}")
    return out


def exported(rust):
    """Each `#[no_mangle]` function of `rust`, with its platform."""
    found = re.findall(
        r'((?:#\[cfg[^\n]*\]\n)?)#\[unsafe\(no_mangle\)\]\npub (?:unsafe )?extern "C" fn (\w+)', rust
    )
    if len(found) != rust.count("no_mangle"):
        raise Refused("a #[no_mangle] item is not an exported function written the usual way")
    platforms = {"": None, '#[cfg(target_vendor = "apple")]\n': "apple"}
    for cfg, name in found:
        if cfg not in platforms:
            raise Refused(f"{name}: not a platform this script knows: {cfg.strip()}")
    return {name: platforms[cfg] for cfg, name in found}


def disagreements(abi, rust):
    header = {f["name"]: f["platform"] for f in abi["functions"]}
    both = header.keys() & rust.keys()
    return (
        [f"{n}: in pixl.h, not exported by src/lib.rs" for n in sorted(header.keys() - rust.keys())]
        + [f"{n}: exported by src/lib.rs, not in pixl.h" for n in sorted(rust.keys() - header.keys())]
        + [f"{n}: on another platform in pixl.h" for n in sorted(both) if header[n] != rust[n]]
    )


def items(abi, calls):
    """Everything a caller can depend on, each under its own key."""
    out = {f"macro {n}": v for n, v in abi.get("macros", {}).items()}
    for f in abi.get("functions", []):
        out[f"function {f['name']}"] = (f["returns"], [p["type"] for p in f["params"]], f["platform"])
    for s in abi.get("structs", []):
        out[f"struct {s['name']}"] = [(f["name"], f["type"], f["offset"]) for f in s["fields"]]
    for e in abi.get("enums", []):
        out |= {f"value {e['name']}.{v['name']}": v["value"] for v in e["values"]}
    for c in calls.get("calls", []):
        out[f"call {c['name']}"] = True
        out |= {f"call {c['name']} {way} {n!r}": True for way in ("takes", "makes") for n in c[way]}
    return out


def breaks(old, new):
    """The keys of `old` items that `new` items no longer keep."""

    def kept(key, was):
        if key not in new:
            return False
        grows = key.startswith("struct ") and was and was[0][0] == "size"
        return (new[key][: len(was)] if grows else new[key]) == was

    return sorted(key for key, was in old.items() if not kept(key, was))


def refusal(old, new, old_version, new_version):
    """Why `old` may not become `new`, or None."""
    broken = breaks(old, new)
    if new_version < old_version:
        return f"PIXL_ABI_VERSION went down, {old_version} to {new_version}"
    if broken and new_version == old_version:
        return f"breaking, and PIXL_ABI_VERSION is still {old_version}:\n  " + "\n  ".join(broken)
    return None


def c_test(abi):
    """A C program that holds the header to the description."""
    claims = [f"PIXL_ABI_VERSION == {abi['abi_version']}"]
    claims += [f"{n} == {v}" for n, v in abi["macros"].items()]
    for s in abi["structs"]:
        if not s["opaque"]:
            claims.append(f"sizeof({s['name']}) == {s['size']}")
            claims += [f"offsetof({s['name']}, {f['name']}) == {f['offset']}" for f in s["fields"]]
    claims += [f"{v['name']} == {v['value']}" for e in abi["enums"] for v in e["values"]]
    lines = [
        "// Written by ../abi.py from ../pixl.abi.json; do not edit.",
        "#include <stdio.h>",
        "",
        '#include "../include/pixl.h"',
        "",
        *(f'_Static_assert({c}, "{c}");' for c in claims),
        "",
        "// The library's ABI is the header's; its version is printed for run.sh.",
        "int main(void) {",
        "    if (pixl_abi_version() != PIXL_ABI_VERSION)",
        "        return 1;",
        "    puts(pixl_version());",
        "    return 0;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def dumped(value):
    return json.dumps(value, indent=2) + "\n"


def run(check, calls_file):
    abi = parse(HEADER.read_text())
    if wrong := disagreements(abi, exported(RUST.read_text())):
        raise Refused("\n  ".join(["pixl.h and src/lib.rs disagree:", *wrong]))

    def committed(path):
        return json.loads(path.read_text()) if path.exists() else {}

    old_abi, old_calls = committed(ABI), committed(CALLS)
    calls = json.loads(Path(calls_file).read_text()) if calls_file else old_calls
    old, new = items(old_abi, old_calls), items(abi, calls)
    files = {ABI: dumped(abi), C_TEST: c_test(abi)} | ({CALLS: dumped(calls)} if calls_file else {})
    if check:
        stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
        if stale:
            said = [f"{p.relative_to(HERE)} is not what the header says; run bindings/c/abi.py" for p in stale]
            said += [f"removed or changed: {k}" for k in breaks(old, new)]
            said += [f"added: {k}" for k in sorted(new.keys() - old.keys())]
            raise Refused("\n  ".join(said))
        return
    if old_abi and (why := refusal(old, new, old_abi["abi_version"], abi["abi_version"])):
        raise Refused(why)
    for path, text in files.items():
        path.write_text(text)


def self_test():
    head = """
#define PIXL_ABI_VERSION 1
typedef struct PixlThing PixlThing;
typedef struct PixlSized {
    size_t size; // bytes
    uint8_t tag;
    void (*done)(void *user, uint32_t n);
} PixlSized;
typedef struct PixlPair { uint8_t a; uint32_t b[2]; uint16_t c; } PixlPair;
typedef enum PixlKind { PixlKindA = 0 } PixlKind;
const char *pixl_name(const PixlThing *thing, size_t *len);
"""
    base = parse(head)
    # By C's layout rules on a 64-bit target.
    assert [(s["name"], s["size"], [f["offset"] for f in s["fields"]]) for s in base["structs"]] == [
        ("PixlThing", None, []),
        ("PixlSized", 24, [0, 8, 16]),
        ("PixlPair", 16, [0, 4, 12]),
    ]
    assert base["functions"][0]["returns"] == "const char *"
    assert base["structs"][1]["fields"][2]["type"] == "void (*)(void *, uint32_t)"
    # (what is taken out of the header, what goes in, whether that breaks)
    for old, new, broken in [
        ("const char *pixl_name(const PixlThing *thing, size_t *len);", "", True),
        ("size_t *len)", "uint32_t *len)", True),
        ("const char *pixl_name", "void pixl_new(void);\nconst char *pixl_name", False),
        ("size_t *len)", "size_t *length)", False),
        ("uint8_t a; uint32_t b[2];", "uint32_t b[2]; uint8_t a;", True),
        ("uint16_t c; }", "uint16_t c; uint8_t d; }", True),
        ("(void *user, uint32_t n);", "(void *user, uint32_t n);\n    float more;", False),
        ("uint8_t tag;", "uint16_t tag;", True),
        ("PixlKindA = 0", "PixlKindA = 1", True),
        ("PixlKindA = 0", "PixlKindA = 0, PixlKindB = 1", False),
    ]:
        assert old in head, old
        was, now = items(base, {}), items(parse(head.replace(old, new)), {})
        assert bool(breaks(was, now)) == broken, (old, new)
        assert bool(refusal(was, now, 1, 1)) == broken and not refusal(was, now, 1, 2), (old, new)
    call = {"name": "a", "takes": ["x"], "makes": ["y/"]}
    for changed, broken in [
        ([], True),
        ([call | {"makes": ["z/"]}], True),
        ([call | {"takes": ["x", "w"]}], False),
    ]:
        assert bool(breaks(items({}, {"calls": [call]}), items({}, {"calls": changed}))) == broken, changed
    for unknown in [
        "unsigned long pixl_x(void);",
        "#define PIXL_MASK (1 << 2)",
        "typedef union PixlU { int a; } PixlU;",
        "typedef enum PixlE { PixlEa } PixlE;",
        "static inline void pixl_x(void) {}",
        "#ifdef _WIN32\n#endif",
    ]:
        try:
            parse(head + unknown)
        except Refused:
            continue
        raise AssertionError(f"taken: {unknown}")
    name = '#[unsafe(no_mangle)]\npub unsafe extern "C" fn pixl_name() {}\n'
    assert not disagreements(base, exported(name))
    for rust in ["", name + name.replace("pixl_name", "pixl_more"), '#[cfg(target_vendor = "apple")]\n' + name]:
        assert disagreements(base, exported(rust)), rust


def main(args):
    modes = {(): (False, None), ("--check",): (True, None)}
    try:
        if args == ["--self-test"]:
            self_test()
        elif tuple(args) in modes:
            run(*modes[tuple(args)])
        elif len(args) == 2 and args[0] == "--calls":
            run(False, args[1])
        else:
            raise Refused(__doc__)
    except Refused as why:
        sys.exit(str(why))


if __name__ == "__main__":
    main(sys.argv[1:])
