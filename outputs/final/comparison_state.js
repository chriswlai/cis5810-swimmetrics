/* UI comparison state only. Does not change positions, directions, lengths or events. */
(function (root) {
  "use strict";
  const RULES = Object.freeze({
    course: 25,
    wallFraction: 0.12,
    stableSeconds: 1,
    minimumProgress: 0.5,
    maximumUnobservedSeconds: 1,
    initialSeparation: 6.25,
    sharedExitSeconds: 3,
  });
  const wall = (x) =>
    x <= 25 * RULES.wallFraction
      ? "L"
      : x >= 25 * (1 - RULES.wallFraction)
        ? "R"
        : null;
  function build(data) {
    const states = data.frames.map(() => ({})),
      memory = {};
    for (const lane of ["3", "4", "5"])
      memory[lane] = {
        candidate: 0,
        start: null,
        lastObserved: null,
        lastAccepted: 0,
        wall: null,
        exits: [],
        certain: true,
        window: [],
        anchor: null,
        initialDirection: null,
      };
    for (let i = 0; i < data.frames.length; i++) {
      const f = data.frames[i],
        t = f.t;
      for (const lane of ["3", "4", "5"]) {
        const r = f.lanes[lane],
          m = memory[lane],
          reasons = [];
        if (r.position == null) {
          states[i][lane] = {
            ok: false,
            reasons: ["focus_position_missing"],
            direction: r.direction,
            historyCertain: m.certain,
            exits: m.exits.slice(),
            anchor: m.anchor,
          };
          continue;
        }
        const dir = r.direction,
          side = wall(r.position);
        if (
          m.lastObserved != null &&
          t - m.lastObserved > RULES.maximumUnobservedSeconds
        ) {
          m.certain = false;
          m.candidate = 0;
          m.window = [];
          m.anchor = null;
        }
        m.lastObserved = t;
        if (side) m.wall = side;
        if (!dir) {
          reasons.push("direction_unknown");
          m.anchor = null;
          states[i][lane] = {
            ok: false,
            reasons,
            direction: dir,
            historyCertain: m.certain,
            exits: m.exits.slice(),
            anchor: null,
          };
          continue;
        }
        if (dir !== m.candidate) {
          m.candidate = dir;
          m.start = t;
          m.window = [];
        }
        m.window.push({ t, x: r.position });
        while (m.window.length > 1 && m.window[1].t <= t - RULES.stableSeconds)
          m.window.shift();
        const old = m.window[0],
          stable =
            t - m.start >= RULES.stableSeconds - 1e-6 &&
            t - old.t >= RULES.stableSeconds - 1e-6 &&
            dir * (r.position - old.x) >= RULES.minimumProgress;
        if (side) reasons.push("near_wall_or_reversal");
        if (!stable) reasons.push("direction_unstable");
        if (!side && stable) {
          const origin = dir === 1 ? "L" : "R";
          if (m.initialDirection == null) m.initialDirection = dir;
          if (m.lastAccepted !== dir) {
            if (m.wall === origin) {
              m.exits.push({ side: origin, time: t });
              m.wall = null;
            } else if (m.lastAccepted !== 0) m.certain = false;
            m.lastAccepted = dir;
            m.anchor = {
              time: t,
              q: dir === 1 ? r.position : 25 - r.position,
              direction: dir,
            };
          } else if (m.anchor == null)
            m.anchor = {
              time: t,
              q: dir === 1 ? r.position : 25 - r.position,
              direction: dir,
            };
        }
        const ok = reasons.length === 0;
        states[i][lane] = {
          ok,
          reasons,
          direction: dir,
          historyCertain: m.certain,
          exits: m.exits.slice(),
          initialDirection: m.initialDirection,
          anchor: m.anchor ? { ...m.anchor } : null,
        };
      }
    }
    // Relative same-length evidence, separate from immutable scientific pass IDs.
    const pairs = {};
    for (const [a, b] of [
      ["3", "4"],
      ["3", "5"],
      ["4", "5"],
    ]) {
      let seeded = false,
        baselineA = 0,
        baselineB = 0;
      const result = [];
      for (let i = 0; i < data.frames.length; i++) {
        const f = data.frames[i],
          x = f.lanes[a],
          y = f.lanes[b],
          sx = states[i][a],
          sy = states[i][b],
          reasons = [];
        if (x.position == null) reasons.push("focus_position_missing");
        if (y.position == null) reasons.push("comparison_position_missing");
        if (x.position != null && y.position != null) {
          for (const reason of [...sx.reasons, ...sy.reasons])
            if (!reasons.includes(reason)) reasons.push(reason);
          if (x.direction && y.direction && x.direction !== y.direction)
            reasons.push("incompatible_lane_phases");
          if (!sx.historyCertain || !sy.historyCertain)
            reasons.push("unobserved_length_history");
          if (
            !seeded &&
            sx.ok &&
            sy.ok &&
            x.direction === y.direction &&
            sx.historyCertain &&
            sy.historyCertain &&
            Math.abs(x.position - y.position) <= RULES.initialSeparation
          ) {
            const initial =
              sx.initialDirection === sy.initialDirection &&
              sx.exits.length <= 1 &&
              sy.exits.length <= 1 &&
              x.phase >= 0 &&
              x.phase === y.phase;
            const firstExit =
              sx.exits.length === 1 &&
              sy.exits.length === 1 &&
              sx.exits[0].side === sy.exits[0].side &&
              Math.abs(sx.exits[0].time - sy.exits[0].time) <=
                RULES.sharedExitSeconds;
            if (initial || firstExit) {
              seeded = true;
              baselineA = sx.exits.length;
              baselineB = sy.exits.length;
            }
          }
          if (!seeded) reasons.push("same_length_not_established");
          else if (sx.exits.length - baselineA !== sy.exits.length - baselineB)
            reasons.push("observed_wall_histories_disagree");
          else {
            const ah = sx.exits
                .slice(baselineA)
                .map((e) => e.side)
                .join(""),
              bh = sy.exits
                .slice(baselineB)
                .map((e) => e.side)
                .join("");
            if (ah !== bh) reasons.push("observed_wall_histories_disagree");
          }
        }
        result.push({
          ok: reasons.length === 0,
          reasons,
          lead: reasons.length ? null : x.direction * (x.position - y.position),
          seeded,
        });
      }
      pairs[a + "_" + b] = result;
    }
    return { states, pairs, rules: RULES };
  }
  function ghost(data, state, index, lane, speed) {
    const f = data.frames[index],
      r = f.lanes[String(lane)],
      s = state.states[index][String(lane)];
    if (!s.ok) return { ok: false, reasons: s.reasons };
    const a = s.anchor;
    if (!a || a.direction !== r.direction)
      return { ok: false, reasons: ["ghost_not_anchored"] };
    const q = r.direction === 1 ? r.position : 25 - r.position;
    return {
      ok: true,
      reasons: [],
      q: Math.min(25, Math.max(0, a.q + speed * (f.t - a.time))),
      delta: f.t - a.time - (q - a.q) / speed,
      anchor: a,
    };
  }
  function compare(state, index, a, b) {
    const low = Math.min(a, b),
      high = Math.max(a, b),
      r = state.pairs[low + "_" + high][index];
    return {
      ...r,
      reasons:
        a === low
          ? r.reasons
          : r.reasons.map((x) =>
              x === "focus_position_missing"
                ? "comparison_position_missing"
                : x === "comparison_position_missing"
                  ? "focus_position_missing"
                  : x,
            ),
      lead: r.lead == null ? null : a === low ? r.lead : -r.lead,
    };
  }
  const api = { RULES, build, ghost, compare };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.SwimComparison = api;
})(typeof window === "undefined" ? globalThis : window);
