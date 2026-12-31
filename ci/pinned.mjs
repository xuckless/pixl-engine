// Pinned downloads, shared by the release scripts: fetch a file once into a
// cache, hold it to its SHA-256, and read single entries out of a .tgz or a
// .zip (a .nupkg is one) without a system tar or unzip — Git Bash on Windows
// puts GNU tar first on PATH, and GNU tar cannot read a zip.
//
// Nothing here chooses anything: every URL and digest comes from a pins file
// (ci/onnxruntime.json, bindings/models/roster.json).

import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'
import { gunzipSync, gzipSync, inflateRawSync } from 'node:zlib'

export function sha256(buf) {
  return createHash('sha256').update(buf).digest('hex')
}

/**
 * `url` into `cacheDir` under `name` (the URL's last segment by default),
 * checked against `digest`. A cached file with the right digest is reused;
 * one with the wrong digest is fetched again. Returns the path.
 *
 * `gh://owner/repo/tag/asset` is short for a GitHub release asset.
 */
export async function download(url, digest, cacheDir, name = basename(new URL(url).pathname)) {
  mkdirSync(cacheDir, { recursive: true })
  const path = join(cacheDir, name)
  if (existsSync(path) && sha256(readFileSync(path)) === digest) return path
  const part = `${path}.part`
  rmSync(part, { force: true })
  console.log(`fetching ${name}`)
  const web = url.replace(/^gh:\/\/([^/]+\/[^/]+)\/([^/]+)\//, 'https://github.com/$1/releases/download/$2/')
  const res = await fetch(web, { redirect: 'follow' })
  if (!res.ok) throw new Error(`${web}: HTTP ${res.status}`)
  writeFileSync(part, Buffer.from(await res.arrayBuffer()))
  const got = sha256(readFileSync(part))
  if (got !== digest) {
    rmSync(part, { force: true })
    throw new Error(`checksum mismatch for ${name}: got ${got}, pinned ${digest}`)
  }
  renameSync(part, path)
  return path
}

/** An archive entry's path as the pins name it: no leading `./`. */
function tidy(name) {
  return name.replace(/^(\.\/)+/, '')
}

/** Every regular file in a gzipped ustar/pax/GNU tar, as `name → Buffer`. */
export function readTarGz(buf) {
  const tar = gunzipSync(buf)
  const files = new Map()
  let off = 0
  let longName = null
  let paxPath = null
  const field = (at, len) => tar.subarray(at, at + len).toString('utf8').replace(/\0.*$/s, '')
  while (off + 512 <= tar.length) {
    const header = tar.subarray(off, off + 512)
    if (header.every((b) => b === 0)) break
    const size = parseInt(field(off + 124, 12).trim() || '0', 8)
    const type = String.fromCharCode(header[156] || 48)
    const prefix = field(off + 345, 155)
    let name = field(off, 100)
    if (prefix && header.subarray(257, 262).toString() === 'ustar') name = `${prefix}/${name}`
    const body = tar.subarray(off + 512, off + 512 + size)
    off += 512 + Math.ceil(size / 512) * 512
    if (type === 'L') {
      longName = body.toString('utf8').replace(/\0.*$/s, '')
      continue
    }
    if (type === 'x') {
      const m = body.toString('utf8').match(/\d+ path=([^\n]*)\n/)
      paxPath = m ? m[1] : null
      continue
    }
    const path = tidy(paxPath ?? longName ?? name)
    longName = null
    paxPath = null
    if (type === '0' || type === '\0') files.set(path, Buffer.from(body))
  }
  return files
}

/**
 * A .tar.gz of `files` (path → Buffer, in the order given): ustar regular
 * files, mode 0644, owner 0, mtime 0 and no gzip timestamp, so the same files
 * make the same bytes on any machine. Paths must fit ustar's 100-byte name.
 */
export function writeTarGz(files) {
  const blocks = []
  for (const [path, data] of files) {
    if (Buffer.byteLength(path) > 100) throw new Error(`tar path too long for ustar: ${path}`)
    const header = Buffer.alloc(512)
    const put = (at, len, text) => header.write(text, at, len, 'utf8')
    put(0, 100, path)
    put(100, 8, '0000644\0')
    put(108, 8, '0000000\0')
    put(116, 8, '0000000\0')
    put(124, 12, data.length.toString(8).padStart(11, '0') + '\0')
    put(136, 12, '00000000000\0')
    header.fill(0x20, 148, 156) // the checksum counts its own field as spaces
    header[156] = 0x30 // '0': a regular file
    put(257, 6, 'ustar\0')
    put(263, 2, '00')
    let sum = 0
    for (const b of header) sum += b
    put(148, 8, sum.toString(8).padStart(6, '0') + '\0 ')
    blocks.push(header, data, Buffer.alloc((512 - (data.length % 512)) % 512))
  }
  blocks.push(Buffer.alloc(1024))
  // gzip's MTIME is 0 unless set; the OS byte is the only other variable,
  // and zlib writes the build platform's: pin it to 255 ("unknown").
  const gz = gzipSync(Buffer.concat(blocks), { level: 9 })
  gz[9] = 255
  return gz
}

/** One entry of a zip (stored or deflated), located through the central directory. */
export function readZipEntry(buf, wanted) {
  // The end-of-central-directory record: signature 0x06054b50, within the
  // last 64 KiB + 22 bytes.
  let eocd = -1
  for (let i = buf.length - 22; i >= Math.max(0, buf.length - 65557); i--) {
    if (buf.readUInt32LE(i) === 0x06054b50) {
      eocd = i
      break
    }
  }
  if (eocd < 0) throw new Error('not a zip: no end of central directory')
  const count = buf.readUInt16LE(eocd + 10)
  let at = buf.readUInt32LE(eocd + 16)
  for (let n = 0; n < count; n++) {
    if (buf.readUInt32LE(at) !== 0x02014b50) throw new Error('corrupt zip central directory')
    const method = buf.readUInt16LE(at + 10)
    const compressed = buf.readUInt32LE(at + 20)
    const nameLen = buf.readUInt16LE(at + 28)
    const extraLen = buf.readUInt16LE(at + 30)
    const commentLen = buf.readUInt16LE(at + 32)
    const local = buf.readUInt32LE(at + 42)
    const name = buf.subarray(at + 46, at + 46 + nameLen).toString('utf8')
    at += 46 + nameLen + extraLen + commentLen
    if (tidy(name) !== wanted) continue
    if (buf.readUInt32LE(local) !== 0x04034b50) throw new Error(`corrupt zip local header for ${name}`)
    const start = local + 30 + buf.readUInt16LE(local + 26) + buf.readUInt16LE(local + 28)
    const data = buf.subarray(start, start + compressed)
    if (method === 0) return Buffer.from(data)
    if (method === 8) return inflateRawSync(data)
    throw new Error(`${name}: zip method ${method} is neither stored nor deflated`)
  }
  return null
}

/** The named entries of a .tgz or .zip archive, each checked against its digest. */
export function extract(archivePath, entries) {
  const buf = readFileSync(archivePath)
  const isZip = buf.readUInt32LE(0) === 0x04034b50
  const tar = isZip ? null : readTarGz(buf)
  return entries.map(({ from, sha256: digest }) => {
    const data = isZip ? readZipEntry(buf, from) : tar.get(from)
    if (!data) throw new Error(`${basename(archivePath)} has no ${from}`)
    const got = sha256(data)
    if (got !== digest) throw new Error(`${from} in ${basename(archivePath)}: got ${got}, pinned ${digest}`)
    return data
  })
}
