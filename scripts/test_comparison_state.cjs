const assert = require("assert"),
  api = require("../outputs/final/comparison_state.js");
function trajectory(t, fast = false) {
  let x, dir;
  if (t < 10) {
    x = 24 - 2.3 * t;
    dir = -1;
  } else if (fast) {
    const k = Math.floor((t - 10) / 4),
      u = (t - 10) % 4;
    dir = k % 2 ? -1 : 1;
    x = dir === 1 ? 1 + 5.75 * u : 24 - 5.75 * u;
  } else {
    const k = Math.floor((t - 10) / 10),
      u = (t - 10) % 10;
    dir = k % 2 ? -1 : 1;
    x = dir === 1 ? 1 + 2.3 * u : 24 - 2.3 * u;
  }
  return {
    position: x,
    direction: dir,
    phase: t < 9 ? 0 : -1,
    comparable: t < 9,
    q: dir === 1 ? x : 25 - x,
    ghost_anchor: null,
  };
}
function data(fast = false) {
  return {
    fps: 30,
    frames: Array.from({ length: 1201 }, (_, i) => {
      const t = i / 30;
      return {
        t,
        lanes: { 3: trajectory(t, fast), 4: trajectory(t), 5: trajectory(t) },
      };
    }),
  };
}
let d = data(),
  serialized = JSON.stringify(d),
  s = api.build(d);
assert.strictEqual(JSON.stringify(d), serialized);
assert(
  api.ghost(d, s, 14 * 30, 4, 1.65).ok,
  "Ghost must accept observed stable direction despite unknown stored pass",
);
assert(
  api.compare(s, 14 * 30, 4, 5).ok,
  "Same observed wall history must recover a false unknown-pass rejection",
);
for (const t of [9.5, 10, 10.5, 19.8, 20.2]) {
  assert(
    !api.ghost(d, s, Math.round(t * 30), 4, 1.65).ok,
    "No ghost comparison through wall/reversal",
  );
  assert(!api.compare(s, Math.round(t * 30), 4, 5).ok);
}
let missing = data();
missing.frames[7 * 30].lanes["4"].position = null;
let ms = api.build(missing);
assert(!api.ghost(missing, ms, 7 * 30, 4, 1.65).ok);
assert(!api.compare(ms, 7 * 30, 4, 3).ok);
assert(
  api.compare(ms, 8 * 30, 4, 3).ok,
  "Short missing span must recover without fake data",
);
let fast = data(true),
  fs = api.build(fast);
assert(
  fast.frames[19 * 30].lanes["3"].direction ===
    fast.frames[19 * 30].lanes["4"].direction,
);
assert(
  !api.compare(fs, 19 * 30, 4, 3).ok,
  "Same heading must not override an extra out-and-back traversal",
);
let unknown = data();
for (let i = 5 * 30; i < 8 * 30; i++)
  unknown.frames[i].lanes["3"].position = null;
let us = api.build(unknown);
assert(
  !api.compare(us, 15 * 30, 4, 3).ok,
  "Unobserved long history cannot be repaired by equal direction",
);
const g = api.ghost(d, s, 15 * 30, 4, 1.65),
  a = g.anchor,
  q = d.frames[15 * 30].lanes["4"].position;
assert(Math.abs(g.delta - (15 - a.time - (q - a.q) / 1.65)) < 1e-10);
assert(api.ghost(d, s, 15 * 30, 4, 2.0).delta > g.delta);
console.log("comparison-state synthetic guards PASS");
