'use strict'
// A validator for the JSON Schema subset pixl-agent's tool schemas and the
// engine's generated schema (manifest/engine.schema.json) use: type, enum,
// const, properties, required, additionalProperties: false, items, prefixItems
// (a tuple's, its length held by minItems and maxItems), pattern, minItems, maxItems, minLength, maxLength, minimum, maximum, oneOf, anyOf, $ref into
// $defs; `format`, `default` and the engine's `x-pixl` hints are annotations
// (a hint never refuses). It refuses a keyword it does not know, so a schema
// can never ask for a check that is silently skipped. No dependency.

const KNOWN = new Set([
  '$schema', '$id', '$defs', '$ref', 'title', 'description', 'type', 'enum', 'const', 'properties', 'required',
  'additionalProperties', 'items', 'minItems', 'maxItems', 'minLength', 'maxLength', 'minimum', 'maximum', 'oneOf',
  'anyOf', 'pattern', 'prefixItems', 'format', 'default', 'x-pixl', 'roots',
])

function typeOf(v) {
  if (v === null) return 'null'
  if (Array.isArray(v)) return 'array'
  if (typeof v === 'number') return Number.isInteger(v) ? 'integer' : 'number'
  return typeof v
}

function typeMatches(want, v) {
  const got = typeOf(v)
  if (want === 'number') return got === 'number' || got === 'integer'
  return want === got
}

/** `schema` with its `$ref` followed (into `root.$defs`). */
function deref(schema, root) {
  if (!schema.$ref) return schema
  const m = /^#\/\$defs\/(.+)$/.exec(schema.$ref)
  if (!m || !root.$defs || !root.$defs[m[1]]) throw new Error(`schema-check: unresolved $ref ${schema.$ref}`)
  return deref(root.$defs[m[1]], root)
}

/** Every problem with `value` under `schema`, as `{ path, message }`; empty when it holds. */
function check(schema, value, root = schema, path = '') {
  // `true`: any JSON at all.
  if (schema === true) return []
  const problems = []
  const fail = (message, at = path) => problems.push({ path: at || '/', message })
  for (const k of Object.keys(schema)) if (!KNOWN.has(k)) throw new Error(`schema-check: unsupported keyword ${k} at ${path || '/'}`)
  if (schema.$ref) {
    const m = /^#\/\$defs\/(.+)$/.exec(schema.$ref)
    if (!m || !root.$defs || !root.$defs[m[1]]) throw new Error(`schema-check: unresolved $ref ${schema.$ref}`)
    return check(root.$defs[m[1]], value, root, path)
  }
  if (schema.anyOf) {
    const branches = schema.anyOf.map((s) => check(s, value, root, path))
    if (!branches.some((b) => b.length === 0)) {
      // The branch that came closest says why (fewest problems); a value that
      // is not null is never told it must be null when another branch exists.
      const said = branches.filter((b, i) => value === null || schema.anyOf.length === 1 || !(schema.anyOf[i].type === 'null' && Object.keys(schema.anyOf[i]).length === 1))
      const closest = said.reduce((a, b) => (b.length < a.length ? b : a))
      problems.push(...closest)
    }
    return problems
  }
  if (schema.oneOf) {
    const matching = schema.oneOf.filter((s) => check(s, value, root, path).length === 0)
    if (matching.length === 1) return problems
    if (matching.length === 0) {
      // The engine's enums: a branch per variant, a string const or an object
      // with the variant's one key. Name the variant's problem, or the variants.
      const branches = schema.oneOf.map((b) => deref(b, root))
      const key = typeOf(value) === 'object' && Object.keys(value).length === 1 ? Object.keys(value)[0] : null
      const branch = key !== null && branches.find((b) => b.required && b.required.length === 1 && b.required[0] === key && b.properties && key in b.properties)
      if (branch) return check(branch, value, root, path)
      const names = branches.map((b) => ('const' in b ? JSON.stringify(b.const) : b.required && b.required.length === 1 ? `{ ${b.required[0]}: … }` : null))
      if (names.every((n) => n !== null)) fail(`must be one of ${names.join(', ')}`)
      else fail(`matches none of oneOf's ${schema.oneOf.length} branches`)
    } else fail(`matches ${matching.length} of oneOf's ${schema.oneOf.length} branches, not exactly one`)
    return problems
  }
  if ('const' in schema && JSON.stringify(schema.const) !== JSON.stringify(value)) {
    fail(`must be ${JSON.stringify(schema.const)}`)
    return problems
  }
  if (schema.enum && !schema.enum.some((e) => JSON.stringify(e) === JSON.stringify(value))) {
    fail(`must be one of ${schema.enum.map((e) => JSON.stringify(e)).join(', ')}`)
    return problems
  }
  if (schema.type) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type]
    if (!types.some((t) => typeMatches(t, value))) {
      fail(`must be ${types.join(' or ')}, is ${typeOf(value)}`)
      return problems
    }
  }
  const t = typeOf(value)
  if (t === 'number' || t === 'integer') {
    if (!Number.isFinite(value)) fail('must be finite')
    if (schema.minimum !== undefined && value < schema.minimum) fail(`must be >= ${schema.minimum}`)
    if (schema.maximum !== undefined && value > schema.maximum) fail(`must be <= ${schema.maximum}`)
  }
  if (t === 'string') {
    if (schema.minLength !== undefined && value.length < schema.minLength) fail(`must be at least ${schema.minLength} characters`)
    if (schema.maxLength !== undefined && value.length > schema.maxLength) fail(`must be at most ${schema.maxLength} characters`)
  }
  if (t === 'string' && schema.pattern !== undefined && !new RegExp(schema.pattern).test(value)) fail(`must match ${schema.pattern}`)
  if (t === 'array') {
    if (schema.minItems !== undefined && value.length < schema.minItems) fail(`must hold at least ${schema.minItems} items`)
    if (schema.maxItems !== undefined && value.length > schema.maxItems) fail(`must hold at most ${schema.maxItems} items`)
    const tuple = schema.prefixItems || []
    tuple.forEach((s, i) => i < value.length && problems.push(...check(s, value[i], root, `${path}/${i}`)))
    if (schema.items && !tuple.length) value.forEach((v, i) => problems.push(...check(schema.items, v, root, `${path}/${i}`)))
  }
  if (t === 'object') {
    const props = schema.properties || {}
    for (const r of schema.required || []) if (!Object.hasOwn(value, r)) fail(`is missing ${r}`)
    for (const [k, v] of Object.entries(value)) {
      if (Object.hasOwn(props, k)) problems.push(...check(props[k], v, root, `${path}/${k}`))
      else if (schema.additionalProperties === false) fail(`has unknown field ${k}`)
    }
  }
  return problems
}

module.exports = { check }
