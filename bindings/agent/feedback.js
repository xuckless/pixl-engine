'use strict'
// The user's notes (TODO Goal 4): their own words ("less contrast next time"),
// each scoped by scene type and camera. The host stores them and hands them in
// on every call; `describe_photo` answers the ones that apply. A scope is
// `{ scene, camera }`; null in a stored note matches any.

const matches = (itemScope, scope) => (!itemScope.scene || itemScope.scene === scope.scene) && (!itemScope.camera || itemScope.camera === scope.camera)

/** The notes that apply to `scope`, most specific first. */
function notesFor(notes, scope) {
  const weight = (n) => (n.scope.scene ? 2 : 0) + (n.scope.camera ? 1 : 0)
  return notes.filter((n) => matches(n.scope, scope)).sort((a, b) => weight(b) - weight(a)).map((n) => n.text)
}

module.exports = { notesFor }
