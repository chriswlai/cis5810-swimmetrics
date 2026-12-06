"use strict";
const assert = require("assert"),
  fs = require("fs"),
  path = require("path");
const root = path.resolve(__dirname, ".."),
  ui = require("../outputs/final/race_state.js"),
  phase = require("../outputs/final/comparison_state.js");
const close = (a, b) => assert(Math.abs(a - b) < 1e-8, `${a} != ${b}`);
for (const direction of [-1, 1]) {
  const a = {
    time: 2,
    readyTime: 3,
    position: 9,
    direction,
    distance: 4,
    phase: direction === 1 ? 9 : 41,
  };
  close(ui.ghost(a, 2, 2, null).position, 9);
  close(ui.ghost(a, 2.1, 2, null).position, 9 + direction * 0.2);
  for (let t = 2; t < 130; t += 0.3) {
    const g = ui.ghost(a, t, 2, { position: null, distance: 20 });
    close(g.distance, 2 * (t - 2));
    assert(g.position >= 0 && g.position <= 25);
    assert.equal(g.delta, null);
  }
  const lap = ui.ghost(a, 77, 2, { position: 10, distance: 30 });
  assert(lap.distance - lap.swimmer > 100);
  const opposite = Array.from({ length: 100 }, (_, i) =>
    ui.ghost(a, 2 + i, 2, { position: 10, distance: 8 }),
  ).find((g) => g.direction !== direction);
  assert(opposite && opposite.delta != null);
}
close(ui.triangular(25 - 0.1).position, 24.9);
close(ui.triangular(25 + 0.1).position, 24.9);
assert.equal(ui.triangular(24.9).direction, 1);
assert.equal(ui.triangular(25.1).direction, -1);
assert.equal(ui.ghost(null, 10, 2, null), null);
const summaries = [];
for (const id of ["session_01", "session_02", "session_03"]) {
  const file = path.join(root, "outputs/product_demo/sessions", id, "data.js"),
    data = JSON.parse(
      fs
        .readFileSync(file, "utf8")
        .split("=")
        .slice(1)
        .join("=")
        .trim()
        .replace(/;$/, ""),
    );
  const before = JSON.stringify(data),
    state = phase.build(data),
    anchors = {};
  for (const lane of [3, 4, 5]) {
    const a = ui.initialize(data, state, lane);
    assert(a);
    anchors[lane] = a;
    const first = data.frames.find((f) => f.lanes[lane].position != null);
    close(
      ui.ghost(a, a.time, 2.5, first.lanes[lane]).position,
      first.lanes[lane].position,
    );
    let distance = -1,
      gapFrames = 0,
      oppositeFrames = 0,
      maximumLead = -Infinity,
      turns = 0,
      lastDirection = null;
    for (let i = 0; i < data.frames.length; i++) {
      const f = data.frames[i],
        row = f.lanes[lane],
        g = ui.ghost(a, f.t, 2.5, row);
      if (g) {
        assert(g.distance >= distance);
        distance = g.distance;
        close(g.distance, 2.5 * (f.t - a.time));
        if (row.position == null) {
          gapFrames++;
          assert(g.delta == null);
        }
        if (
          row.position != null &&
          row.direction &&
          row.direction !== g.direction
        ) {
          assert(g.delta != null);
          oppositeFrames++;
        }
        if (g.delta != null) maximumLead = Math.max(maximumLead, -g.delta);
        if (lastDirection && g.direction !== lastDirection) turns++;
        lastDirection = g.direction;
      }
      const view = ui.race(
        data,
        state,
        i,
        lane,
        [3, 4, 5].filter((l) => l !== lane),
        phase,
      );
      for (const r of view.rows) {
        assert(r.ok || r.progress === null);
        if (r.ok) {
          const x = f.lanes[r.lane];
          close(r.progress, x.direction === 1 ? x.position : 25 - x.position);
        }
        if (r.rank && r.gap != null) assert(r.gap >= 0);
      }
    }
    if (lane === 4) {
      assert(maximumLead > 25);
      assert(gapFrames > 0);
      assert(oppositeFrames > 0);
      assert(turns >= 3);
      summaries.push({
        session: id,
        anchor: a,
        max_ghost_lead_yd: maximumLead,
        gap_frames_with_ghost: gapFrames,
        opposite_direction_frames: oppositeFrames,
        virtual_wall_reversals: turns,
      });
    }
  }
  assert.equal(JSON.stringify(data), before);
}
assert.equal(ui.PRESETS["Michael Phelps"], 2.12);
assert.equal(ui.PRESETS["Caeleb Dressel"], 2.19);
console.log(JSON.stringify({ passed: true, summaries }, null, 2));
