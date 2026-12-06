"use strict";
let D = window.productData;
const $ = (id) => document.getElementById(id),
  video = $("video"),
  canvas = $("overlay"),
  ctx = canvas.getContext("2d");
let ghost = false,
  compare = false,
  focus = 4,
  selected = new Set([3, 5]);
const fmt = (v, d = 1) => (v == null ? "—" : Number(v).toFixed(d)),
  clock = (t) =>
    `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
function frameAt(t) {
  let lo = 0,
    hi = D.frames.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (D.frames[mid].t <= t + 0.00001) lo = mid;
    else hi = mid - 1;
  }
  return D.frames[lo];
}
const comparisonCache = new WeakMap();
function comparisonState() {
  if (!D) return null;
  if (!comparisonCache.has(D)) comparisonCache.set(D, SwimComparison.build(D));
  return comparisonCache.get(D);
}
function pairState(frame, a, b) {
  if (!D || !frame || !D.frames.includes(frame))
    return { ok: false, reasons: ["focus_position_missing"], lead: null };
  return SwimComparison.compare(
    comparisonState(),
    D.frames.indexOf(frame),
    a,
    b,
  );
}
function laneDelta(frame, a, b) {
  const result = pairState(frame, a, b);
  return result.ok ? result.lead : null;
}
const raceCache = new WeakMap();
function raceAnchors() {
  if (!D) return {};
  if (!raceCache.has(D)) {
    const a = {};
    for (const lane of [3, 4, 5])
      a[lane] = SwimRace.initialize(D, comparisonState(), lane);
    raceCache.set(D, a);
  }
  return raceCache.get(D);
}
function ghostState(row, t, speed) {
  return D ? SwimRace.ghost(raceAnchors()[focus], t, speed, row) : null;
}
function project(q, lane, direction) {
  const x = ((direction === 1 ? q : 25 - q) / 25) * 22.86,
    y = lane - 0.5,
    h = D.pool_to_reference;
  const p = h.map((r) => r[0] * x + r[1] * y + r[2]);
  return [(2 * p[0]) / p[2], (2 * p[1]) / p[2]];
}
function drawBox(row, lane, isFocus) {
  if (!row?.box) return;
  const [x, y, r, b] = row.box;
  ctx.strokeStyle = isFocus ? "#9ff4d3" : "#a7bdcc";
  ctx.lineWidth = isFocus ? 4 : 2;
  ctx.globalAlpha = isFocus ? 1 : 0.65;
  ctx.strokeRect(x, y, r - x, b - y);
  ctx.font = `${isFocus ? "bold " : ""}20px system-ui`;
  ctx.fillStyle = isFocus ? "#a4f4d6" : "#d1dce5";
  ctx.fillText("L" + lane, x, y - 10);
  ctx.globalAlpha = 1;
}
function checkpointView(f) {
  const panel = $("checkpoint");
  panel.replaceChildren();
  const title = document.createElement("h3");
  title.textContent = "LAST CHECKPOINT · —";
  panel.append(title);
  if (!f || !D) return;
  const shown = new Set([focus, ...selected]);
  const candidates = D.checkpoint_rankings
    .filter(
      (r) => Math.max(...r.crossings.map((c) => c.local_timestamp_s)) <= f.t,
    )
    .sort(
      (a, b) =>
        Math.max(...b.crossings.map((c) => c.local_timestamp_s)) -
        Math.max(...a.crossings.map((c) => c.local_timestamp_s)),
    );
  const checkpoint = candidates.find(
    (r) =>
      r.crossings.some((c) => c.lane_id === focus) &&
      r.crossings.filter((c) => shown.has(c.lane_id)).length >= 2,
  );
  if (!checkpoint) return;
  title.textContent =
    "LAST CHECKPOINT · " +
    checkpoint.directional_position_yd.toFixed(2) +
    " yd";
  const entries = checkpoint.crossings
      .filter((c) => shown.has(c.lane_id))
      .slice()
      .sort((a, b) => a.local_timestamp_s - b.local_timestamp_s),
    first = entries[0].local_timestamp_s;
  const list = document.createElement("div");
  list.className = "checkpointRanks";
  for (const [i, entry] of entries.entries()) {
    const item = document.createElement("div");
    item.className = "checkpointRow";
    for (const text of [
      String(i + 1),
      "L" + entry.lane_id,
      i ? "+" + (entry.local_timestamp_s - first).toFixed(2) + " s" : "",
    ]) {
      const part = document.createElement("span");
      part.textContent = text;
      item.append(part);
    }
    list.append(item);
  }
  for (const lane of shown)
    if (!entries.some((c) => c.lane_id === lane)) {
      const item = document.createElement("div");
      item.className = "checkpointRow";
      for (const text of ["—", "L" + lane, "—"]) {
        const part = document.createElement("span");
        part.textContent = text;
        item.append(part);
      }
      list.append(item);
    }
  panel.append(list);
}
function renderRace(f) {
  const container = $("comparisons");
  container.replaceChildren();
  const view = f
    ? SwimRace.race(
        D,
        comparisonState(),
        D.frames.indexOf(f),
        focus,
        [...selected],
        SwimComparison,
      )
    : null;
  container.classList.toggle("dimmed", !!view?.dimmed);
  const rows =
    view?.rows ??
    [focus, ...selected].map((lane) => ({
      lane,
      focus: lane === focus,
      ok: false,
    }));
  for (const r of rows) {
    const line = document.createElement("div");
    line.className =
      "raceRow" + (r.focus ? " focus" : "") + (!r.ok ? " unavailable" : "");
    line.dataset.lane = r.lane;
    line.dataset.progress = r.progress ?? "";
    const label = document.createElement("strong");
    label.className = "raceLane";
    label.textContent = "L" + r.lane;
    const rank = document.createElement("span");
    rank.className = "raceRank";
    rank.textContent =
      r.rank == null
        ? "—"
        : r.rank === 1
          ? "1st"
          : r.rank === 2
            ? "2nd"
            : "3rd";
    const track = document.createElement("div");
    track.className = "raceTrack";
    const dot = document.createElement("i");
    dot.className = "raceMarker";
    dot.style.left = (r.ok ? r.progress * 4 : 50) + "%";
    dot.textContent = r.ok ? "" : "?";
    track.append(dot);
    const gap = document.createElement("span");
    gap.className = "raceGap";
    gap.textContent = !r.ok
      ? "—"
      : r.gap == null
        ? "—"
        : r.gap < 0.005
          ? "LEADER"
          : r.gap.toFixed(2) + " yd";
    line.append(label, rank, track, gap);
    line.setAttribute(
      "aria-label",
      `Lane ${r.lane}, ${r.ok ? "current-length progress " + r.progress.toFixed(2) + " yards" : "temporarily unavailable"}`,
    );
    container.append(line);
  }
  const missing = rows.filter((r) => !r.ok).map((r) => "L" + r.lane);
  $("comparisonStatus").textContent = view?.turn
    ? "TURN"
    : missing.length
      ? "Waiting…"
      : view?.dimmed
        ? "Comparing…"
        : "";
  checkpointView(f);
}
function secondaryUnit(id) {
  const e = $(id),
    match = e.textContent.match(/^(.*) (yd(?:\/s)?)$/);
  if (!match) return;
  const unit = document.createElement("span");
  unit.className = "metricUnit";
  unit.textContent = " " + match[2];
  e.replaceChildren(document.createTextNode(match[1]), unit);
}
function metricDistance(value) {
  const e = $("distance");
  if (value == null) {
    e.textContent = "—";
    return;
  }
  const n = document.createElement("span"),
    unit = document.createElement("span");
  n.className = "metricValue";
  n.textContent = fmt(value);
  unit.className = "metricUnit";
  unit.textContent = " yd";
  e.replaceChildren(n, unit);
}
function displayLength(row) {
  const e = $("length");
  if (!row) {
    e.textContent = "—";
    return;
  }
  const prefix = document.createElement("span");
  prefix.className = "debugOnly";
  prefix.textContent = "Length ";
  e.replaceChildren(
    prefix,
    document.createTextNode(
      String(row.supported_length_index ?? row.length ?? 1),
    ),
  );
}
function update() {
  const ready = video.readyState >= 2 && D != null,
    f = ready ? frameAt(video.currentTime) : null,
    row = f?.lanes[String(focus)];
  $("time").textContent = clock(video.currentTime || 0);
  metricDistance(row?.distance);
  $("speed").textContent = fmt(row?.speed, 2);
  $("strokes").textContent = row?.strokes == null ? "—" : String(row.strokes);
  $("rate").textContent = row?.rate == null ? "—" : fmt(row.rate, 0);
  displayLength(row);
  $("splitDisplay").textContent =
    row?.split != null ? "· " + fmt(row.split, 2) + " s" : "";
  $("split").textContent =
    row?.split != null
      ? "6.25 yd · " + fmt(row.split, 2) + " s"
      : row && row.phase < 0
        ? "Last confirmed length"
        : "—";
  $("status").textContent =
    row?.position == null ? "Unavailable" : "Approximate";
  $("focusLabel").textContent = "Lane " + focus;
  $("supportNote").textContent =
    row?.position == null
      ? "Current metrics unavailable"
      : "Supported where observed";
  const pos = row?.position;
  $("progressFill").style.width =
    pos == null ? "0" : `${Math.max(0, Math.min(100, pos * 4))}%`;
  $("progressDot").hidden = pos == null;
  if (pos != null) {
    $("progressDot").style.left = `${Math.max(0, Math.min(100, pos * 4))}%`;
    document
      .querySelector(".progress")
      .setAttribute("aria-valuenow", String(pos));
  } else document.querySelector(".progress").removeAttribute("aria-valuenow");
  $("progressLabel").textContent =
    pos == null ? "Pool position —" : "Pool position";
  ctx.clearRect(0, 0, 1920, 1080);
  if (compare)
    for (const lane of selected)
      if (lane !== focus) drawBox(f?.lanes[String(lane)], lane, false);
  drawBox(row, focus, true);
  const speed = Number($("ghostSpeed").value);
  $("ghostSpeedLabel").textContent = speed.toFixed(2) + " yd/s";
  $("ghostPace").textContent = (25 / speed).toFixed(2) + " s / 25 yd";
  const g = ghost && f ? ghostState(row, video.currentTime, speed) : null;
  $("youDistance").textContent =
    g?.swimmer == null ? "—" : g.swimmer.toFixed(1) + " yd";
  $("ghostDistance").textContent = g ? g.distance.toFixed(1) + " yd" : "—";
  $("paceDelta").textContent = !g
    ? "Gap —"
    : g.delta == null
      ? "Gap —"
      : Math.abs(g.delta).toFixed(1) +
        " yd " +
        (g.delta >= 0 ? "ahead" : "behind");
  if (g) {
    const [x, y] = project(g.position, focus, 1);
    ctx.beginPath();
    ctx.moveTo(x, y - 23);
    ctx.lineTo(x, y + 23);
    ctx.strokeStyle = "#ffd36a";
    ctx.lineWidth = 6;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, 2 * Math.PI);
    ctx.fillStyle = "#ffdc84";
    ctx.fill();
    ctx.font = "bold 20px system-ui";
    ctx.fillText("Ghost", x + 17, y - 12);
  }
  for (const id of ["youDistance", "ghostDistance", "ghostSpeedLabel"])
    secondaryUnit(id);
  renderRace(f);
  $("splitHistory").replaceChildren(
    ...(D?.split_history[String(focus)] || [])
      .filter((s) => f && s.end_s <= f.t)
      .map((s) => {
        const p = document.createElement("p");
        p.textContent = `${s.from_axis_yd.toFixed(2)} → ${s.to_axis_yd.toFixed(2)} yd · ${s.split_s.toFixed(2)} s`;
        return p;
      }),
  );
}
function modes() {
  $("ghostToggle").setAttribute("aria-pressed", String(ghost));
  $("compareToggle").setAttribute("aria-pressed", String(compare));
  $("ghostControls").hidden = !ghost;
  $("compareControls").hidden = !compare;
  update();
}
function choices() {
  $("laneChoices").replaceChildren(
    ...[3, 4, 5]
      .filter((l) => l !== focus)
      .map((l) => {
        const label = document.createElement("label"),
          input = document.createElement("input");
        input.type = "checkbox";
        input.checked = selected.has(l);
        input.value = l;
        input.onchange = () => {
          input.checked ? selected.add(l) : selected.delete(l);
          update();
        };
        label.append(input, " L" + l);
        return label;
      }),
  );
}
$("ghostToggle").onclick = () => {
  ghost = !ghost;
  modes();
};
$("compareToggle").onclick = () => {
  compare = !compare;
  modes();
};
$("ghostPreset").replaceChildren(
  ...["Custom", ...Object.keys(SwimRace.PRESETS)].map((name) => {
    const o = document.createElement("option");
    o.value = name;
    o.textContent = name;
    return o;
  }),
);
$("ghostPreset").onchange = () => {
  const preset = SwimRace.PRESETS[$("ghostPreset").value];
  if (preset != null) $("ghostSpeed").value = String(preset);
  update();
};
$("ghostSpeed").oninput = () => {
  $("ghostPreset").value = "Custom";
  $("ghostSpeed").value = (
    Math.round(Number($("ghostSpeed").value) * 20) / 20
  ).toFixed(2);
  update();
};
$("focusLane").onchange = () => {
  const old = focus;
  focus = Number($("focusLane").value);
  selected.delete(focus);
  selected.add(old);
  choices();
  update();
};
for (const event of [
  "loadeddata",
  "timeupdate",
  "seeked",
  "emptied",
  "waiting",
  "playing",
])
  video.addEventListener(event, update);
function tick() {
  update();
  requestAnimationFrame(tick);
}
choices();
modes();
requestAnimationFrame(tick);

const sessions = window.swimSessions || [];
let activeSessionId = sessions[0]?.id,
  switchEpoch = 0;
const sessionCache = new Map(activeSessionId ? [[activeSessionId, D]] : []);
$("sessionSelect").replaceChildren(
  ...sessions.map((s) => {
    const option = document.createElement("option");
    option.value = s.id;
    option.textContent = s.name.replace(/^Swim /, "");
    return option;
  }),
);
function sessionSubtitle(s) {
  $("sessionDetail").textContent =
    s.clip_ids.map((n) => String(n).padStart(3, "0")).join(" → ") +
    " · " +
    s.duration_s.toFixed(1) +
    " s · Lane 4 + comparison lanes";
}
if (sessions.length) sessionSubtitle(sessions[0]);
function sessionData(s) {
  if (sessionCache.has(s.id)) return Promise.resolve(sessionCache.get(s.id));
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = s.data;
    script.onload = () => {
      const value = window.productData;
      sessionCache.set(s.id, value);
      script.remove();
      resolve(value);
    };
    script.onerror = () => {
      script.remove();
      reject(Error("Session data unavailable"));
    };
    document.body.append(script);
  });
}
async function switchSession(id) {
  const s = sessions.find((x) => x.id === id);
  if (!s) return;
  const epoch = ++switchEpoch;
  video.pause();
  D = null;
  video.removeAttribute("src");
  video.load();
  activeSessionId = id;
  sessionSubtitle(s);
  update();
  $("supportNote").textContent = "Loading swim…";
  try {
    const value = await sessionData(s);
    if (epoch !== switchEpoch) return;
    D = value;
    if (!s.lanes.includes(focus)) {
      focus = s.lanes.includes(4) ? 4 : s.lanes[0];
      $("focusLane").value = String(focus);
    }
    selected = new Set(
      [...selected].filter((l) => s.lanes.includes(l) && l !== focus),
    );
    choices();
    video.src = s.video;
    video.load();
    update();
  } catch (e) {
    if (epoch === switchEpoch) $("supportNote").textContent = e.message;
  }
}
$("sessionSelect").onchange = () => switchSession($("sessionSelect").value);
