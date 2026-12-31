'use strict';
// What the page records by itself (versions, the screen as Chromium sees it,
// whether each file decoded, what the HDR canvas was given), the marks you add per row, and the WebGPU drawing of the half-float master.

const MARKS = [
  ['H', 'H · HDR'],
  ['S', 'S · SDR'],
  ['x', 'x · nothing'],
  ['~', '~ · wrong'],
];

function media() {
  const q = (s) => matchMedia(s).matches;
  return {
    'dynamic-range: high': q('(dynamic-range: high)'),
    'video-dynamic-range: high': q('(video-dynamic-range: high)'),
    'color-gamut: p3': q('(color-gamut: p3)'),
    'color-gamut: rec2020': q('(color-gamut: rec2020)'),
    devicePixelRatio: devicePixelRatio,
    'screen.colorDepth': screen.colorDepth,
  };
}

function addMarks(row) {
  const id = row.dataset.row;
  const div = document.createElement('div');
  div.className = 'marks';
  for (const [value, label] of MARKS) {
    const l = document.createElement('label');
    const r = document.createElement('input');
    r.type = 'radio';
    r.name = `mark-${id}`;
    r.value = value;
    l.append(r, ` ${label}`);
    div.append(l);
  }
  const note = document.createElement('input');
  note.type = 'text';
  note.placeholder = 'a few words, if anything looks wrong';
  note.name = `note-${id}`;
  div.append(note);
  row.append(div);
}

function show(span, ok, text) {
  span.textContent = text;
  span.classList.add(ok ? 'ok' : 'no');
}

// The picture as Chromium renders it into an SDR Display P3 canvas, 256
// pixels wide: its mean code per channel. A PQ file read as PQ lands near
// its AVIF control; one whose colour description was ignored does not.
function meanOf(img) {
  const w = 256;
  const h = Math.max(1, Math.round((img.naturalHeight * w) / img.naturalWidth));
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { colorSpace: 'display-p3' });
  ctx.drawImage(img, 0, 0, w, h);
  const d = ctx.getImageData(0, 0, w, h).data;
  const sum = [0, 0, 0];
  for (let i = 0; i < d.length; i += 4) {
    sum[0] += d[i];
    sum[1] += d[i + 1];
    sum[2] += d[i + 2];
  }
  return sum.map((v) => Math.round((v / (w * h)) * 10) / 10);
}

async function decodeImage(img) {
  const span = img.parentElement.querySelector('.auto');
  img.src = img.dataset.file;
  try {
    await img.decode();
    const text = `decoded ${img.naturalWidth} × ${img.naturalHeight}, SDR mean (${meanOf(img).join(', ')})`;
    if (span) show(span, true, text);
    return text;
  } catch (e) {
    const text = `not decoded (${e.name})`;
    if (span) show(span, false, text);
    return text;
  }
}

// Linear RGB → XYZ for primaries on D65, by the usual construction.
function toXyz(primaries) {
  const xyz = ([x, y]) => [x / y, 1, (1 - x - y) / y];
  const cols = primaries.map(xyz);
  const m = [0, 1, 2].map((r) => cols.map((c) => c[r]));
  const s = mulVec(invert(m), xyz([0.3127, 0.329]));
  return m.map((row) => row.map((v, j) => v * s[j]));
}
function invert(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
}
function mulVec(m, v) {
  return m.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
}
function mulMat(a, b) {
  return a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
}

const REC2020 = [[0.708, 0.292], [0.17, 0.797], [0.131, 0.046]];
const P3 = [[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]];
// Linear Rec.2020 → linear Display P3, as rows.
const TO_P3 = mulMat(invert(toXyz(P3)), toXyz(REC2020));

function shader() {
  // WGSL's mat3x3 is built from columns.
  const col = (j) => TO_P3.map((row) => row[j].toFixed(9)).join(', ');
  return `
@group(0) @binding(0) var master: texture_2d<f32>;
const to_p3 = mat3x3<f32>(${col(0)}, ${col(1)}, ${col(2)});
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = array(vec2<f32>(-1.0, -3.0), vec2<f32>(-1.0, 1.0), vec2<f32>(3.0, 1.0));
  return vec4<f32>(p[i], 0.0, 1.0);
}
// The sRGB curve Display P3 uses, extended past 1 and below 0 by symmetry:
// the extended-range canvas takes encoded values in its colour space.
fn encode(x: f32) -> f32 {
  let a = abs(x);
  var y = 12.92 * a;
  if (a > 0.0031308) { y = 1.055 * pow(a, 1.0 / 2.4) - 0.055; }
  return sign(x) * y;
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let c = textureLoad(master, vec2<i32>(pos.xy), 0).rgb;
  let p = to_p3 * c;
  return vec4<f32>(encode(p.r), encode(p.g), encode(p.b), 1.0);
}`;
}

async function drawPixels(canvas, info) {
  const span = canvas.parentElement.querySelector('.auto');
  const name = canvas.dataset.pixels;
  const fail = (text) => {
    show(span, false, text);
    return { drawn: false, detail: text };
  };
  const layout = info.pixels[name];
  if (!layout) return fail('no layout in pixels.json');
  if (!navigator.gpu) return fail('no WebGPU');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return fail('no WebGPU adapter');
  const device = await adapter.requestDevice();
  const { width, height } = layout;
  const bytes = await window.pixlCheck.readPixels(name);
  const src = new Uint16Array(bytes.slice().buffer);
  if (src.length !== width * height * 3) return fail(`${src.length} samples, not ${width * height * 3}`);
  // Three half floats a pixel → four, alpha 1.0 (0x3c00).
  const rgba = new Uint16Array(width * height * 4);
  for (let i = 0, j = 0, k = 0; i < width * height; i++, j += 3, k += 4) {
    rgba[k] = src[j];
    rgba[k + 1] = src[j + 1];
    rgba[k + 2] = src[j + 2];
    rgba[k + 3] = 0x3c00;
  }
  const texture = device.createTexture({
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture }, rgba, { bytesPerRow: width * 8 }, [width, height]);

  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('webgpu');
  context.configure({
    device,
    format: 'rgba16float',
    colorSpace: 'display-p3',
    toneMapping: { mode: 'extended' },
    alphaMode: 'opaque',
  });
  const configured = context.getConfiguration ? context.getConfiguration() : null;
  const module = device.createShaderModule({ code: shader() });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
  });
  const bind = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: texture.createView() }],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: context.getCurrentTexture().createView(),
      loadOp: 'clear',
      storeOp: 'store',
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
    }],
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bind);
  pass.draw(3);
  pass.end();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();

  let largest = 0;
  for (let i = 0; i < src.length; i++) {
    // Half floats compare as integers when positive; the largest is the
    // master's brightest sample.
    if (src[i] < 0x8000 && src[i] > largest) largest = src[i];
  }
  const toneMapping = configured && configured.toneMapping ? configured.toneMapping.mode : 'not reported';
  const text = `drawn ${width} × ${height}, tone mapping ${toneMapping}, brightest sample ${halfToFloat(largest).toFixed(2)} × white`;
  show(span, true, text);
  return { drawn: true, detail: text, toneMapping };
}

function halfToFloat(h) {
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return f * 2 ** -24;
  return (1 + f / 1024) * 2 ** (e - 15);
}

function collect(info, auto) {
  const rows = {};
  for (const row of document.querySelectorAll('.row')) {
    const id = row.dataset.row;
    const mark = row.querySelector(`input[name=mark-${id}]:checked`);
    const note = row.querySelector(`input[name=note-${id}]`);
    rows[id] = {
      title: row.querySelector('h3').textContent,
      auto: auto[id] || {},
      mark: mark ? mark.value : null,
      note: note && note.value ? note.value : null,
    };
  }
  return { when: new Date().toISOString(), info, media: media(), rows };
}

async function main() {
  const info = await window.pixlCheck.info();
  const env = document.getElementById('env');
  const m = media();
  env.textContent = [
    `Electron ${info.electron}, Chromium ${info.chrome}, ${info.platform}`,
    `JXLImageFormat: ${info.jxlFlag ? 'on' : 'off'}`,
    `dynamic-range: high ${m['dynamic-range: high']}, video-dynamic-range: high ${m['video-dynamic-range: high']}, ` +
      `colour gamut P3 ${m['color-gamut: p3']}, Rec.2020 ${m['color-gamut: rec2020']}`,
    ...info.displays.map((d) =>
      `screen "${d.label}"${d.internal ? ' (built in)' : ''}: ${d.size.width} × ${d.size.height} @${d.scaleFactor}x, ` +
      `${d.colorSpace}, ${d.colorDepth} bits (${d.depthPerComponent} a channel)`),
  ].join('\n');

  for (const row of document.querySelectorAll('.row')) addMarks(row);

  const auto = {};
  for (const row of document.querySelectorAll('.row')) {
    const id = row.dataset.row;
    auto[id] = {};
    for (const img of row.querySelectorAll('img[data-file]')) {
      auto[id][img.dataset.file] = await decodeImage(img);
    }
    for (const canvas of row.querySelectorAll('canvas[data-pixels]')) {
      try {
        auto[id][canvas.dataset.pixels] = await drawPixels(canvas, info);
      } catch (e) {
        const span = canvas.parentElement.querySelector('.auto');
        show(span, false, `failed: ${e.message}`);
        auto[id][canvas.dataset.pixels] = { drawn: false, detail: `failed: ${e.message}` };
      }
    }
  }

  const save = async () => {
    const file = await window.pixlCheck.save(JSON.stringify(collect(info, auto), null, 2));
    document.getElementById('saved').textContent = `saved: ${file}`;
  };
  document.getElementById('save').addEventListener('click', save);
  if (info.selftest) await save();
}

main().catch((e) => {
  document.getElementById('env').textContent = `the page failed: ${e.stack || e}`;
});
