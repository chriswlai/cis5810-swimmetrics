/* Presentation only: cumulative pace simulation and observed current-length race. */
(function (root) {
  "use strict";
  const PRESETS = Object.freeze({
    "Michael Phelps": 2.12,
    "Katie Ledecky": 1.92,
    "Caeleb Dressel": 2.19,
    "David Popovici": 2.12,
    "Pan Zhanle": 2.09,
    "Ariarne Titmus": 1.95,
    "Summer McIntosh": 1.92,
  });
  function initialize(data, state, lane) {
    const first = data.frames.findIndex((f) => f.lanes[lane].position != null);
    if (first < 0) return null;
    const stable = data.frames.findIndex(
      (f, i) => i >= first && state.states[i][lane].ok,
    );
    if (stable < 0) return null;
    const row = data.frames[first].lanes[lane],
      direction = data.frames[stable].lanes[lane].direction;
    return Object.freeze({
      time: data.frames[first].t,
      readyTime: data.frames[stable].t,
      position: row.position,
      direction,
      distance: row.distance,
      phase: direction === 1 ? row.position : 50 - row.position,
    });
  }
  function triangular(phase) {
    const p = ((phase % 50) + 50) % 50;
    return { position: p <= 25 ? p : 50 - p, direction: p < 25 ? 1 : -1 };
  }
  function ghost(anchor, t, speed, row) {
    if (!anchor || t < anchor.time) return null;
    const distance = speed * Math.max(0, t - anchor.time),
      mapped = triangular(anchor.phase + distance);
    const swimmer =
      row?.position != null && Number.isFinite(row.distance)
        ? Math.max(0, row.distance - anchor.distance)
        : null;
    return {
      ...mapped,
      distance,
      swimmer,
      delta: swimmer == null ? null : swimmer - distance,
      elapsed: Math.max(0, t - anchor.time),
      anchor,
    };
  }
  function race(data, state, index, focus, selected, api) {
    const frame = data.frames[index],
      lanes = [focus, ...selected].filter((v, i, a) => a.indexOf(v) === i);
    const pairs = lanes
      .filter((l) => l !== focus)
      .map((l) => api.compare(state, index, focus, l));
    const hasPeer = pairs.some((p) => p.ok),
      own = state.states[index][String(focus)];
    const rows = lanes.map((lane) => {
      const row = frame.lanes[lane],
        pair = lane === focus ? null : api.compare(state, index, focus, lane);
      const ok = lane === focus ? own.ok : pair.ok && own.ok;
      return {
        lane,
        focus: lane === focus,
        ok,
        progress: ok
          ? row.direction === 1
            ? row.position
            : 25 - row.position
          : null,
        rank: null,
        gap: null,
      };
    });
    const ranked = rows
      .filter((r) => r.ok)
      .sort((a, b) => b.progress - a.progress || a.lane - b.lane);
    let rank = 0,
      last = null;
    ranked.forEach((r, i) => {
      if (last == null || Math.abs(last - r.progress) > 0.005) rank = i + 1;
      r.rank = hasPeer || lanes.length === 1 ? rank : null;
      r.gap =
        hasPeer || lanes.length === 1 ? ranked[0].progress - r.progress : null;
      last = r.progress;
    });
    const turn =
      pairs.length &&
      pairs.every((p) => !p.ok) &&
      pairs.some((p) => p.reasons.includes("near_wall_or_reversal"));
    return { rows, hasPeer, turn, dimmed: !hasPeer && lanes.length > 1 };
  }
  const api = { PRESETS, initialize, triangular, ghost, race };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.SwimRace = api;
})(typeof window === "undefined" ? globalThis : window);
