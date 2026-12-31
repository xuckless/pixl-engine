// Writes the GitHub wiki from the repository's own docs, so the two cannot
// disagree: edit a doc here, never a wiki page.
//
//   node ci/wiki.mjs <out dir>     (.github/workflows/wiki.yml pushes it)
//
// A page is a row below: [title, file, one line for Home]. A doc under docs/
// with no row fails the run. Links between pages become wiki links, links to
// any other file go to the repository, and pictures load from it.
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'

const REPO = 'https://github.com/xuckless/pixl-engine'
const RAW = 'https://raw.githubusercontent.com/xuckless/pixl-engine/main'

const SECTIONS = [
  ['Start here', [
    ['What you can build', 'docs/guide/what-you-can-build.md', 'Every medium and every node, by what you want to make'],
    ['How it works', 'docs/guide/how-it-works.md', 'The graph, colour, rounding, the GPU and the reports, in plain words'],
    ['Using it', 'docs/guide/using-it.md', 'Building it, and calling it from Rust, C, Node and the command line'],
    ['Building an app on it', 'docs/integration.md', "A host's guide: what the engine does and what stays yours"],
    ['Measured', 'docs/guide/measured.md', 'Speed and file sizes, and how they were measured'],
  ]],
  ['Bring your own', [
    ['Codecs', 'docs/guide/bring-your-own-codec.md', 'Plug in any video or audio decoder and encoder, and what does not work'],
    ['Models', 'docs/engine/model-ports.md', 'The three ports for your own AI models'],
    ['Effects', 'docs/engine/plugins.md', 'Nodes of your own'],
  ]],
  ['The engine', [
    ['The graph', 'docs/engine/graph.md', 'Values, curves, nodes, the planner, caching, edits and the GPU executor'],
    ['The request surface', 'docs/engine/surface.md', 'Every field, cancelling, limits and threads'],
    ['Errors', 'docs/engine/errors.md', 'What each refusal means'],
    ['Checks between stages', 'docs/engine/sanity-audit.md', 'How a bad sample is stopped before it is written'],
  ]],
  ['Pictures', [
    ['Formats', 'docs/engine/formats.md', 'What is read and written, encoder settings and metadata'],
    ['Colour', 'docs/engine/colour.md', 'Profiles, policies, HDR and the working space'],
    ['PixlRGB', 'docs/pixlrgb/README.md', 'The working space itself'],
    ['The master', 'docs/engine/master.md', 'One HDR master for every screen, the look and the cache'],
    ['Gain maps', 'docs/engine/gain-maps.md', 'Apple, Ultra HDR and ISO 21496-1, in and out'],
    ['Grading', 'docs/engine/grading.md', 'Every grade op, masks, overlays and sharpening'],
    ['Geometry and retouch', 'docs/engine/geometry.md', 'Lens, upright, framing, clone, heal and fill'],
    ['RAW', 'docs/engine/raw.md', 'From the sensor to colour, and the camera database'],
    ['DNG', 'docs/engine/dng.md', 'The reader, opcode lists and the writers'],
    ['AVIF measured', 'docs/avif/README.md', 'Quality, size and speed tables'],
  ]],
  ['Design, 3D and sound', [
    ['Text', 'docs/engine/text.md', 'Fonts, shaping, layout and outlines'],
    ['Import', 'docs/engine/import.md', 'SVG, PDF, AI, EPS, PSD, GIF, TIFF and Lottie'],
    ['Scenes', 'docs/engine/scene.md', 'Cameras, lights, meshes and glTF'],
    ['Audio', 'docs/engine/audio.md', 'The real-time player and FLAC'],
  ]],
  ['AI models', [
    ['Enhance and select', 'docs/engine/enhance-ai.md', 'Restoring, enlarging, selecting and the model steps'],
    ['The model roster', 'docs/ai/roster.md', 'Each model, its licence and where it came from'],
    ['ONNX Runtime', 'docs/ai/runtime.md', 'Providers, versions and limits'],
    ['SAM 3', 'docs/ai/sam3.md', 'Selecting by phrase'],
    ['SAM 2.1 and depth', 'docs/ai/sam_depth.md', 'Selecting by click, and depth'],
  ]],
  ['Bindings', [
    ['Bindings', 'docs/engine/bindings.md', 'How every language reaches the engine'],
    ['Node', 'bindings/node/README.md', 'Installing and calling the Node package'],
    ['Model packages', 'bindings/models/README.md', 'The model files as npm packages'],
    ['Agent tools', 'bindings/agent/README.md', 'The engine as tools for an AI agent'],
    ['Agent refusals', 'docs/agent/refusals.md', 'What an agent is refused, and what it does next'],
    ['Apple', 'bindings/apple/README.md', 'Swift on macOS and iOS'],
    ['Android', 'bindings/android/README.md', 'Kotlin'],
  ]],
  ['Working on PIXL', [
    ['Contributing', 'CONTRIBUTING.md', 'Before you open a pull request'],
    ['Building and testing', 'docs/engine/building.md', 'The toolchain, the suites and what CI runs'],
    ['Layout of the repository', 'docs/engine/layout.md', 'Where everything lives'],
    ['Pitfalls', 'docs/engine/pitfalls.md', 'The numbered things to know before editing'],
    ['The proofs', 'proofs/pixlrgb/README.md', 'The colour formulas, checked in Lean 4'],
    ['Fuzzing', 'fuzz/README.md', 'Every parser under a fuzzer'],
    ['Shipping', 'docs/engine/shipping.md', 'How a release is built'],
    ['Roadmap', 'TODO.md', 'What is done, what is next'],
    ['Changelog', 'CHANGELOG.md', 'Every release'],
    ['Security', 'SECURITY.md', 'Reporting a vulnerability'],
  ]],
]

const out = process.argv[2]
if (!out) throw new Error('usage: node ci/wiki.mjs <out dir>')
const pages = SECTIONS.flatMap(([, rows]) => rows)
const slug = (title) => title.replaceAll(' ', '-')
const pageOf = new Map(pages.map(([title, file]) => [file, slug(title)]))

const docs = execFileSync('git', ['ls-files', 'docs/*.md'], { encoding: 'utf8' }).trim().split('\n')
const missing = docs.filter((file) => !pageOf.has(file))
if (missing.length) throw new Error(`no wiki page for ${missing.join(', ')}: add a row to ci/wiki.mjs`)

/** Where `link`, written in `file`, leads from the wiki. */
const target = (file, link, picture) => {
  if (/^([a-z]+:|#)/i.test(link)) return link
  const [to, anchor] = link.split('#')
  const at = path.posix.normalize(path.posix.join(path.posix.dirname(file), to)).replace(/\/$/, '')
  if (!existsSync(at)) throw new Error(`${file}: ${link} leads nowhere`)
  const hash = anchor ? `#${anchor}` : ''
  if (picture) return `${RAW}/${at}`
  return pageOf.has(at) ? pageOf.get(at) + hash : `${REPO}/blob/main/${at}${hash}`
}

/** A doc's text with its links rewritten; a code block is left as it is. */
const rewritten = (file, text) =>
  text
    .split(/(^```[\s\S]*?^```)/m)
    .map((part, i) =>
      i % 2
        ? part
        : part
            .replace(/(!?)\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^()\s]+)\)/g, (_, bang, label, link) => `${bang}[${label}](${target(file, link, bang)})`)
            .replace(/\b(src|srcset)="([^"]+)"/g, (_, name, link) => `${name}="${target(file, link, true)}"`)
            .replace(/\bhref="([^"]+)"/g, (_, link) => `href="${target(file, link, false)}"`),
    )
    .join('')

mkdirSync(out, { recursive: true })
const write = (name, text) => writeFileSync(path.join(out, `${name}.md`), text)
for (const [title, file] of pages) {
  // The wiki shows the page's name as its heading.
  const text = readFileSync(file, 'utf8').replace(/^# .*\n+/, '')
  write(slug(title), `${rewritten(file, text)}\n\n---\n<sub>From [\`${file}\`](${REPO}/blob/main/${file}). Edit it there: this page is rewritten from it.</sub>\n`)
}

const list = (row) => SECTIONS.map(([name, rows]) => `### ${name}\n\n${rows.map(row).join('\n')}\n`).join('\n')
write('Home', `<img src="${RAW}/docs/readme/hero.svg" alt="PIXL Engine" width="100%"/>

**One engine. Every medium.** Photo, video, sound, vector, type, design, 3D and
effects in one graph, in Rust. You state everything; it does exactly that, and
tells you exactly what it did.

- **New here?** [What you can build](What-you-can-build), then [How it works](How-it-works).
- **Ready to try it?** [Using it](Using-it).
- **Building an app?** [Building an app on it](Building-an-app-on-it), and [Codecs](Codecs) for your own decoder.
- **Stuck?** [Errors](Errors), or [open an issue](${REPO}/issues).

${list(([title, , line]) => `- [${title}](${slug(title)}): ${line}.`)}`)
write('_Sidebar', `**[Home](Home)**\n\n${SECTIONS.map(([name, rows]) => `**${name}**\n${rows.map(([title]) => `- [${title}](${slug(title)})`).join('\n')}\n`).join('\n')}`)
write('_Footer', `[Repository](${REPO}) · [Website](https://engine.pixlfoundation.com) · [MPL-2.0](${REPO}/blob/main/LICENSE)`)
console.log(`${pages.length} pages and Home in ${out}`)
