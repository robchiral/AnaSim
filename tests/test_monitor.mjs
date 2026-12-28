import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { AlarmLimits } from "../anasim/web_assets/limits.js";
import { Monitor } from "../anasim/web_assets/monitor.js";
import { Trends } from "../anasim/web_assets/trends.js";
import { MockElement, createIndexDocument, resolvePython } from "./dom_harness.mjs";

const PY_FIXTURES = JSON.parse(execFileSync(resolvePython(), ["-B", "-c", `
import contextlib
import io
import json
from anasim.monitors.neuromuscular import NeuromuscularMonitor
from anasim.web import WebSession
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    session = WebSession({"age": 40, "weight": 70, "height": 170, "sex": "male", "mode": "awake"})
    info = json.loads(session.info())
    snapshots = []
    for mode, t1, ratio, baseline in [("tof", 1, 1, True), ("tof", .2, .09, True),
                                      ("tof", .1, 1, True), ("single", .125, 1, True),
                                      ("single", .4, 1, False)]:
        monitor = NeuromuscularMonitor()
        if baseline:
            monitor.establish_baseline(1)
        monitor.set_mode(mode, 0)
        for time in [0, .5, 1, 1.5]:
            monitor.step(time, t1, ratio)
        session.engine.nmb = monitor
        session.engine.state.time = 1.5
        snapshots.append(session.snapshot())

    arrest_session = WebSession({"age": 40, "weight": 70, "height": 170, "sex": "male", "mode": "awake"})
    arrest_session.engine.config.dt = 0.5
    arrest_session.command("run", json.dumps({"running": True}))
    arrest_session.command("speed", json.dumps({"value": 5}))
    arrest_session.engine.set_rhythm("VFIB")
    for _ in range(15):
        arrest_session.step(0.2)
    arrest_session.command("compressions", json.dumps({"active": True}))
    for _ in range(10):
        arrest_session.step(0.2)
    cpr = arrest_session.snapshot()
    arrest_session.command("compressions", json.dumps({"active": False}))
    for _ in range(10):
        arrest_session.step(0.2)
    stopped = arrest_session.snapshot()
print(json.dumps({"info": info, "snapshots": snapshots, "cpr": cpr, "stopped": stopped}))
`], { cwd: new URL("..", import.meta.url), encoding: "utf8" }));

const BASE_INFO = {
  ...structuredClone(PY_FIXTURES.info),
  arterial_line: true,
  sample_interval: 0.01,
  clock_start: null,
  nmb_history: [],
  trends: [],
};

function makeSnapshot(vitals = {}, lines = { arterial: true, central: false }) {
  const base = structuredClone(PY_FIXTURES.snapshots[0]);
  return {
    ...base,
    controls: { ...base.controls, lines },
    time: 1.0,
    ended: false,
    loop: [],
    alarms: {},
    nmb_trend: [],
    waves: { ecg: [], pleth: [], art: [], co2: [], paw: [], flow: [], cvp: [] },
    nmb: { mode: "tof", reading: null, measuring: false, next: null, baseline: 1, repeat: 0, wait: 0 },
    vitals: {
      ...base.vitals,
      hr: 70, st_depression_mv: 0, spo2: 98, art: [120, 80, 93], nibp: [120, 80, 93],
      nibp_age: 0, nibp_failed: false, nibp_cuff: null,
      etco2: 38, rr: 12, rr_source: "co2", bis: 45, temp: 37.0,
      net_fluid: 0, fluid_in: 0, blood_in: 0, urine_out: 0, blood_out: 0,
      ppeak: 18, pplat: 14, peep: 5, pmean: 8, vte: 500, mv: 6.0, cdyn: 50,
      fio2: 40, eto2: 36, fi_n2o: 0, et_n2o: 0, fi_sevo: 2.0, et_sevo: 1.9, et_mac: 1.0,
      ...vitals,
    },
  };
}

// Alarm chips as displayed, for patient (physiologic) and technical messages.
// Visible chip text; the screen-reader priority suffix is checked separately.
const chipText = (chip) => `${chip.textContent}${chip.children.filter((child) => child.className !== "sr-only").map((child) => child.textContent).join("")}`;
function bannerChips(elements) {
  return {
    physiologic: elements.get("alarm-banner-text").children.map(chipText),
    technical: elements.get("alarm-banner-inop").children.map(chipText),
  };
}
const allChips = (elements) => Object.values(bannerChips(elements)).flat().join(" · ");

function restoreGlobals(t, overrides) {
  const saved = {};
  for (const [name, value] of Object.entries(overrides)) {
    saved[name] = globalThis[name];
    globalThis[name] = value;
  }
  t.after(() => {
    for (const [name, value] of Object.entries(saved)) {
      if (value === undefined) delete globalThis[name];
      else globalThis[name] = value;
    }
  });
}

function makeCanvasContext() {
  return {
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    rect() {}, clip() {}, arc() {}, fill() {}, stroke() {}, fillRect() {}, fillText() {},
    save() {}, restore() {}, setLineDash() {}, measureText: () => ({ width: 0 }),
  };
}

function setupPage(t) {
  const { root, elements } = createIndexDocument();
  for (const canvas of root.querySelectorAll("canvas")) {
    canvas.clientWidth = 200;
    canvas.clientHeight = 60;
    canvas.getContext = () => makeCanvasContext();
  }
  const frames = new Map();
  let nextFrame = 0;
  restoreGlobals(t, {
    document: {
      documentElement: root,
      getElementById: (id) => elements.get(id) ?? null,
      querySelector: (selector) => root.querySelector(selector),
      querySelectorAll: (selector) => root.querySelectorAll(selector),
      createElement: (tag) => {
        const el = new MockElement(tag);
        if (tag === "canvas") el.getContext = () => makeCanvasContext();
        return el;
      },
    },
    window: { devicePixelRatio: 1 },
    ResizeObserver: class {
      constructor(callback) { this.callback = callback; }
      observe() {}
      disconnect() {}
    },
    requestAnimationFrame: (callback) => {
      const id = nextFrame++;
      frames.set(id, callback);
      return id;
    },
    cancelAnimationFrame: (id) => frames.delete(id),
    getComputedStyle: globalThis.getComputedStyle ?? (() => ({ getPropertyValue: () => "" })),
  });
  return {
    root,
    elements,
    frames,
    drawFrame() {
      assert.equal(frames.size, 1);
      const [id, callback] = frames.entries().next().value;
      frames.delete(id);
      callback();
    },
  };
}

test("monitor renders sampled TOF counts, qualified ratios, and selected single twitch", (t) => {
  const { elements } = setupPage(t);
  const { info, snapshots } = PY_FIXTURES;
  const monitor = new Monitor(info);
  monitor.update(snapshots[0]);
  assert.equal(elements.get("nmb-title").textContent, "TOF ratio");
  assert.equal(elements.get("nmb-value").textContent, "100%");
  assert.equal(elements.get("nmb-result").dataset.quality, "recovered");

  monitor.update(snapshots[1]);
  assert.equal(elements.get("nmb-title").textContent, "TOF count");
  assert.equal(elements.get("nmb-value").textContent, "2/4");
  assert.equal(elements.get("nmb-detail").textContent, "");

  monitor.update(snapshots[2]);
  assert.equal(elements.get("nmb-value").textContent, "4/4");
  assert.equal(elements.get("nmb-detail").textContent, "Low signal");
  assert.equal(elements.get("nmb-result").dataset.quality, "low");

  monitor.update(snapshots[3]);
  assert.equal(elements.get("nmb-title").textContent, "T1 / baseline");
  assert.equal(elements.get("nmb-value").textContent, "13%");
  assert.equal(elements.get("nmb-t2").hidden, true);

  monitor.update(snapshots[4]);
  assert.equal(elements.get("nmb-value").textContent, "--");
  assert.equal(elements.get("nmb-detail").textContent, "Baseline unavailable");

  // PTC mode disables repeat intervals shorter than 60 s while keeping Manual (0) and 60 s enabled.
  const ptcSnap = makeSnapshot();
  ptcSnap.nmb = { ...ptcSnap.nmb, mode: "ptc", repeat: 60 };
  monitor.update(ptcSnap);
  const repeatOpts = Object.fromEntries(elements.get("nmb-repeat").options.map((o) => [o.value, o.disabled]));
  assert.deepEqual(repeatOpts, { "0": false, "10": true, "20": true, "30": true, "60": false });

  // T1 percentage floors to match the recovery readiness gate.
  monitor.update({
    ...makeSnapshot(),
    time: 6,
    nmb: {
      mode: "tof", repeat: 0, measuring: false, pulses: 0, next: null, wait: 0, baseline: 1.0,
      reading: { time: 5, mode: "tof", count: 4, ratio: 95.0, t1: 89.6, low_signal: false, responses: [0.896, 0.89, 0.87, 0.85] },
    },
  });
  assert.equal(elements.get("nmb-detail").textContent, "T1 89%");
  monitor.destroy();
});

test("monitor blanks arterial systolic and diastolic numerics while retaining static MAP in arrest", (t) => {
  const { elements } = setupPage(t);
  const { info, cpr, stopped } = PY_FIXTURES;
  const monitor = new Monitor(info);
  monitor.update(cpr);
  assert.match(elements.get("v-art").textContent, /^\d+\/\d+$/);

  monitor.update(stopped);
  assert.equal(stopped.arrest_reason, "Ventricular fibrillation");
  assert.deepEqual(stopped.vitals.art.slice(0, 2), [null, null]);
  assert.equal(elements.get("v-art").textContent, "--/--");
  assert.match(elements.get("v-art-map").textContent, /^\d+$/);
  assert.equal(elements.get("n-art").classList.contains("alarm-critical"), true);
  monitor.destroy();
});

test("monitor coalesces updates and redraws resized loops while paused without an idle frame loop", (t) => {
  const { frames, drawFrame } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  drawFrame();
  assert.equal(frames.size, 0);
  monitor.updateNumerics = () => {};
  monitor.updateAlarms = () => {};
  monitor.nmb.update = () => {};
  let draws = 0;
  monitor.sweeps.ecg = {
    write() {}, draw() { draws++; }, destroy() {},
  };
  const snap = makeSnapshot();
  monitor.update(snap);
  assert.equal(frames.size, 0, "unchanged snapshots must leave the renderer idle");
  for (let i = 0; i < 2; i++) monitor.update({ ...snap, waves: { ...snap.waves, ecg: [0.1] } });
  drawFrame();
  assert.equal(draws, 1, "updates before the next frame share one redraw");
  assert.equal(frames.size, 0);

  monitor.update({ ...snap, loop: [{ breath: 1, paw: [5, 8], flow: [0, 10], volume: [0, 100] }] });
  drawFrame();
  assert.equal(monitor.loops.dirty, false);
  monitor.loops.observer.callback();
  assert.equal(monitor.loops.dirty, true);
  drawFrame();
  assert.equal(frames.size, 0, "a paused resize must draw once");

  monitor.update({ ...snap, loop: [{ reset: true }] });
  assert.equal(monitor.loops.previous, null);
  assert.equal(monitor.loops.current, null);
  assert.equal(monitor.loops.ranges, null);
  assert.equal(monitor.loops.dirty, true);
  drawFrame();

  monitor.update({ ...snap, waves: { ...snap.waves, ecg: [0.2] } });
  monitor.destroy();
  assert.equal(frames.size, 0, "replaced sessions must cancel their pending redraw");
});

test("neuromuscular trends follow the stimulation mode, skip low-signal ratios, and chart the latest TOF", (t) => {
  const { elements } = setupPage(t);
  const dialog = elements.get("trends-dialog");
  dialog.show = dialog.showModal = () => { dialog.open = true; };
  dialog.close = () => { dialog.open = false; };
  const trends = new Trends({
    ...BASE_INFO,
    trends: [{ time: 0, hr: 70 }, { time: 60, hr: 70 }, { time: 120, hr: 70 }],
    nmb_history: [[30, "tof", 50, false], [40, "single", 25, false], [100, "tof", 75, true]],
  });
  assert.deepEqual(trends.nmbPoints(), [{ time: 30, nmb: 50 }], "low-signal ratios stay out of the recovery trend");
  trends.update({ time: 130, trends: [], nmb_trend: [[100, "tof", 75, true], [110, "tof", 92, false]], nmb: { mode: "tof" } });
  assert.equal(trends.nmbRows.length, 4, "replayed readings are not added twice");
  assert.deepEqual(trends.nmbPoints().map((point) => point.nmb), [50, 92]);

  dialog.open = true;
  trends.update({ time: 130, trends: [], nmb: { mode: "single" } });
  assert.deepEqual(trends.nmbPoints(), [{ time: 40, nmb: 25 }]);
  trends.draw();
  assert.equal(elements.get("trend-nmb-label").textContent, "T1");
  assert.equal(elements.get("trend-nmb-unit").textContent, "% baseline");

  trends.setView("table");
  trends.draw();
  const tof = elements.get("trend-table").querySelector("tbody").children.map((row) => row.children.at(-1).textContent);
  assert.deepEqual(tof, ["92%", "50%", "--"], "each row shows the TOF ratio taken within its interval");

  // After a valid baseline, a newer low-signal or zero-twitch train in the same bucket blanks the table cell.
  const onset = new Trends({
    ...BASE_INFO,
    trends: [{ time: 0, hr: 70 }, { time: 60, hr: 70 }, { time: 300, hr: 70 }],
    nmb_history: [[5, "tof", 100, false], [22, "tof", 95, true], [42, "tof", null, false]],
  });
  dialog.open = true;
  onset.setView("table");
  onset.window.value = "900";
  onset.draw();
  const row1m = elements.get("trend-table").querySelector("tbody").children.find((r) => r.children[0].textContent === "1:00");
  assert.equal(row1m.children.at(-1).textContent, "--", "1-min table row must not show stale 100% over newer 0-twitch train");
  onset.window.value = "1800";
  onset.draw();
  const row5m = elements.get("trend-table").querySelector("tbody").children.find((r) => r.children[0].textContent === "5:00");
  assert.equal(row5m.children.at(-1).textContent, "--", "5-min table row must not show stale 100% over newer 0-twitch train");
  onset.destroy();
  trends.destroy();
});

test("monitor rounds integer numerics to nearest whole number", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  monitor.update(makeSnapshot({
    hr: 59.6, spo2: 94.6, art: [119.6, 79.4, 59.6], nibp: [120.4, 80.5, 64.6],
    etco2: 34.6, rr: 11.6, bis: 80.4,
    ppeak: 18.6, pplat: 14.4, peep: 4.6, pmean: 8.6, vte: 499.6, cdyn: 49.6, fio2: 39.6, eto2: 35.6,
  }));
  assert.equal(elements.get("v-hr").textContent, "60");
  assert.equal(elements.get("v-spo2").textContent, "95");
  assert.equal(elements.get("v-art").textContent, "120/79");
  assert.equal(elements.get("v-art-map").textContent, "60");
  assert.equal(elements.get("v-nibp").textContent, "120/81");
  assert.equal(elements.get("v-nibp-map").textContent, "(65)");
  assert.equal(elements.get("v-etco2").textContent, "35");
  assert.equal(elements.get("v-rr").textContent, "12");
  assert.equal(elements.get("v-bis").textContent, "80");
  assert.equal(elements.get("v-ppeak").textContent, "19");
  assert.equal(elements.get("v-pplat").textContent, "14");
  assert.equal(elements.get("v-peep").textContent, "5");
  assert.equal(elements.get("v-pmean").textContent, "9");
  assert.equal(elements.get("v-vte").textContent, "500");
  assert.equal(elements.get("v-cdyn").textContent, "50");
  assert.equal(elements.get("v-fio2").textContent, "40");
  assert.equal(elements.get("v-eto2").textContent, "36");
  monitor.destroy();
});

test("ecg sweep autoscales large CPR artifact and clamps drawn points inside lane bounds", (t) => {
  const { root } = setupPage(t);
  const drawnY = [];
  const ecgCanvas = root.querySelector('.wave[data-wave="ecg"] canvas');
  ecgCanvas.clientWidth = 200;
  ecgCanvas.clientHeight = 80;
  ecgCanvas.width = 200;
  ecgCanvas.height = 80;
  ecgCanvas.getContext = () => ({
    setTransform() {}, clearRect() {}, beginPath() {}, stroke() {}, fillText() {},
    moveTo(_x, y) { drawnY.push(y); }, lineTo(_x, y) { drawnY.push(y); },
  });
  globalThis.getComputedStyle = () => ({ getPropertyValue: () => "#0f0" });
  const monitor = new Monitor(BASE_INFO);
  const ecg = monitor.sweeps.ecg;
  ecg.resize();
  drawnY.length = 0;
  ecg.write([-1.2, 2.4]);
  assert.ok(ecg.range[0] <= -1.2 && ecg.range[1] >= 2.5);
  ecg.draw();
  assert.ok(drawnY.length >= 2 && drawnY.every((y) => y >= 22 && y <= 78));
  // Out-of-range samples before a scale update clamp strictly to lane bounds [22, 78].
  drawnY.length = 0;
  ecg.range = [-0.5, 1.5];
  ecg.data[0] = 5.0;
  ecg.data[1] = -5.0;
  ecg.fullRedraw = true;
  ecg.draw();
  assert.ok(drawnY.includes(22) && drawnY.includes(78));
  assert.ok(drawnY.every((y) => y >= 22 && y <= 78));
  monitor.destroy();
});

test("monitor formats alarm limits, highlights lethal rhythms on HR tile, and prioritizes banner states", (t) => {
  const { root, elements } = setupPage(t);
  const hrTile = root.querySelector('[data-alarm="HR"]');
  const hrClasses = hrTile.classList;

  // Explicit test thresholds decouple limit formatting from Python default values.
  const monitor = new Monitor({
    ...BASE_INFO,
    alarm_thresholds: {
      HR_min: 50, HR_max: 115, MAP_min: 65, MAP_max: 105,
      SpO2_min: 92, SpO2_max: 100, Ppeak_max: 35, MV_min: 3.5, VTe_min: 80, FiO2_min: 25,
    },
  });
  assert.equal(elements.get("lim-hr").textContent, "50–115");
  assert.equal(elements.get("lim-map").textContent, "65–105");
  assert.equal(elements.get("lim-spo2").textContent, "92–100");
  assert.equal(elements.get("lim-ppeak").textContent, "≤35");
  assert.equal(elements.get("lim-mv").textContent, "≥3.5");
  assert.equal(elements.get("lim-vte").textContent, "≥80%");
  assert.equal(elements.get("lim-fio2").textContent, "≥25");

  const banner = elements.get("alarm-banner");

  for (const [key, expected] of [
    ["Asystole", "ASYSTOLE"],
    ["VFIB", "VFIB"],
    ["VTACH", "VTACH"],
  ]) {
    monitor.updateAlarms({ [key]: "high", HR: "low" });
    assert.equal(hrClasses.contains("alarm-critical"), true);
    assert.equal(hrClasses.contains("alarm-high"), true);
    assert.deepEqual(bannerChips(elements), { physiologic: [expected], technical: [] });
  }

  monitor.updateAlarms({}, { o2_connected: true }, false);
  assert.equal(hrClasses.contains("alarm-critical"), false);
  assert.equal(hrClasses.contains("alarm-high"), false);
  assert.equal(banner.dataset.severity, "normal");
  assert.deepEqual(bannerChips(elements), { physiologic: [], technical: [] });

  monitor.updateAlarms({ MAP: "low", EtCO2: "high" }, { o2_connected: true }, false);
  assert.equal(banner.dataset.severity, "warning");
  assert.deepEqual(bannerChips(elements).physiologic, ["MAP LOW", "EtCO₂ HIGH"]);
  const mapChip = elements.get("alarm-banner-text").children[0];
  assert.equal(mapChip.dataset.priority, "medium", "color and flash rate show priority");
  assert.equal(mapChip.children[0].textContent, ", medium priority", "screen readers hear the priority");

  // Equipment alarms are listed apart from patient alarms.
  monitor.updateAlarms({ MAP: "low" }, { o2_connected: false }, false);
  assert.equal(banner.dataset.severity, "critical");
  assert.deepEqual(bannerChips(elements), { physiologic: ["MAP LOW"], technical: ["O₂ SUPPLY DISCONNECTED"] });

  monitor.updateAlarms({ SpO2: "low" }, { o2_connected: true }, false, { spo2: null });
  assert.equal(banner.dataset.severity, "warning");
  assert.deepEqual(bannerChips(elements), { physiologic: [], technical: ["SpO₂ NO SIGNAL"] });

  monitor.updateAlarms({ SpO2: "low" }, { o2_connected: true }, false, { spo2: 88 });
  assert.equal(banner.dataset.severity, "warning");
  assert.deepEqual(bannerChips(elements).physiologic, ["SpO₂ LOW"]);

  monitor.updateAlarms({ SpO2: "low", SpO2Desat: "low" }, { o2_connected: true }, false, { spo2: 82 });
  assert.equal(banner.dataset.severity, "critical");
  assert.deepEqual(bannerChips(elements).physiologic, ["SpO₂ DESAT"]);

  monitor.updateAlarms(
    { Asystole: "high", HR: "low", SpO2: "low", MAP: "low", EtCO2: "low", Temp: "low", BIS: "high" },
    { o2_connected: true },
    false,
    { spo2: null },
  );
  assert.equal(banner.dataset.severity, "critical");
  assert.deepEqual(bannerChips(elements), {
    physiologic: ["ASYSTOLE", "MAP LOW", "EtCO₂ LOW", "Temp LOW", "BIS HIGH"],
    technical: ["SpO₂ NO SIGNAL"],
  });
  assert.equal(banner.title, "ASYSTOLE · SpO₂ NO SIGNAL · MAP LOW · EtCO₂ LOW · Temp LOW · BIS HIGH");

  monitor.updateAlarms({}, { o2_connected: true }, true);
  assert.equal(banner.dataset.severity, "ended");
  assert.deepEqual(bannerChips(elements).physiologic, ["Session ended"]);
  monitor.destroy();
});

test("alarm chips fill the banner and collapse into a count only when they do not fit", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  const banner = elements.get("alarm-banner");
  const chipCount = () => Object.values(bannerChips(elements)).flat().length;
  banner.clientWidth = 400;
  Object.defineProperty(banner, "scrollWidth", { get: () => chipCount() * 100 });
  monitor.updateAlarms(
    { Asystole: "high", SpO2: "low", MAP: "low", EtCO2: "low", Temp: "low", BIS: "high" },
    { o2_connected: true }, false, { spo2: null },
  );
  assert.deepEqual(bannerChips(elements), {
    physiologic: ["ASYSTOLE", "MAP LOW", "+3"], technical: ["SpO₂ NO SIGNAL"],
  });
  assert.equal(elements.get("alarm-banner-text").children.at(-1).title, "EtCO₂ LOW · Temp LOW · BIS HIGH");
  banner.clientWidth = 900;
  monitor.bannerObserver.callback();
  assert.equal(bannerChips(elements).physiologic.length, 5, "a wider banner shows the hidden alarms");
  monitor.destroy();
});

test("extreme HR and MAP replace the low alarm with a high-priority one", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  monitor.updateAlarms({ HR: "low", HRExtreme: "low", MAP: "low", MAPExtreme: "low" }, { o2_connected: true });
  assert.deepEqual(bannerChips(elements).physiologic, ["EXTREME BRADY", "MAP EXTREME LOW"]);
  assert.equal(elements.get("n-art").classList.contains("alarm-critical"), true);
  monitor.updateAlarms({ Asystole: "high", HR: "low", HRExtreme: "low" }, { o2_connected: true });
  assert.deepEqual(bannerChips(elements).physiologic, ["ASYSTOLE"]);
  monitor.destroy();
});

test("without an arterial line the NIBP tile carries the MAP alarm and blanks after a failed cycle", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor({ ...BASE_INFO, arterial_line: false });
  assert.equal(elements.get("n-nibp").dataset.alarm, "MAP");
  monitor.update(makeSnapshot({ nibp: null, nibp_failed: true }));
  assert.equal(elements.get("v-nibp").textContent, "--/--");
  monitor.update(makeSnapshot({ nibp: [90, 50, 63] }));
  assert.equal(elements.get("v-nibp").textContent, "90/50");
  assert.equal(elements.get("v-nibp-map").textContent, "(63)");
  monitor.destroy();
});

test("short trends draw on the machine display while the full trends stay closed", (t) => {
  const { elements } = setupPage(t);
  dialogMethods(elements.get("trends-dialog"));
  const trends = new Trends(BASE_INFO);
  let drawn = [];
  trends.drawGraphs = (canvases) => { drawn = canvases.map((canvas) => canvas.dataset.trend); };
  trends.draw();
  assert.deepEqual(drawn, []);
  elements.get("machine-trends").hidden = false;
  trends.draw();
  assert.deepEqual(drawn, ["hr", "map", "spo2", "etco2"]);
  trends.destroy();
});

test("apnea is a high-priority alarm with a timer that replaces the RR and EtCO2 alarms it causes", (t) => {
  const { root, elements } = setupPage(t);
  const rr = root.querySelector('[data-alarm="RR"]');
  const monitor = new Monitor(BASE_INFO);
  monitor.updateAlarms({ RR: "low", EtCO2: "low" }, { o2_connected: true }, false, { spo2: 98, apnea_s: 14 });
  assert.deepEqual(bannerChips(elements).physiologic, ["RR LOW", "EtCO₂ LOW"]);
  monitor.updateAlarms({ RR: "low", EtCO2: "low", Apnea: "high" }, { o2_connected: true }, false, { spo2: 98, apnea_s: 25 });
  assert.deepEqual(bannerChips(elements).physiologic, ["APNEA 0:25"]);
  assert.equal(rr.classList.contains("alarm-critical"), true);
  const chip = elements.get("alarm-banner-text").children[0];
  const timer = chip.children.find((child) => child.className === "alarm-timer");
  assert.equal(timer.getAttribute("aria-hidden"), "true", "the timer is not announced every second");
  monitor.updateAlarms({ RR: "low", EtCO2: "low", Apnea: "high" }, { o2_connected: true }, false, { spo2: 98, apnea_s: 26 });
  assert.deepEqual(bannerChips(elements).physiologic, ["APNEA 0:26"]);
  assert.equal(elements.get("alarm-banner-text").children[0], chip, "the chip updates in place, so it is not re-announced");
  assert.equal(elements.get("alarm-banner").title, "APNEA 0:26");
  monitor.destroy();
});

test("cuff failures show as advisories without an arterial line", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor({ ...BASE_INFO, arterial_line: false });
  monitor.updateAlarms({ MAP: "low" }, { o2_connected: true }, false, { spo2: 98, nibp_failed: true });
  assert.deepEqual(bannerChips(elements), { physiologic: ["MAP LOW"], technical: ["NIBP FAILED"] });
  monitor.updateAlarms({}, { o2_connected: true }, false, { spo2: 98, nibp_failed: true });
  assert.equal(elements.get("alarm-banner").dataset.severity, "advisory");
  monitor.destroy();
});

test("monitor shows pulse rate, perfusion index, inspired CO2, CVP, BIS suppression, and NIBP timing", (t) => {
  const { elements } = setupPage(t);
  const start = new Date(2026, 11, 13, 7, 30, 0).getTime() / 1000;
  const monitor = new Monitor({ ...BASE_INFO, central_line: true, clock_start: start });
  assert.equal(elements.get("cvp-lane").hidden, false);
  monitor.update({
    ...makeSnapshot({
      pr: 64.4, pi: 1.36, fi_co2: 0, cvp: 7.6, bis_sr: 12, bis_sqi: 100, bis_emg: 42,
      nibp_age: 90, nibp_next: 210,
    }, { arterial: true, central: true }),
    time: 600,
  });
  assert.equal(elements.get("v-pr").textContent, "64");
  assert.equal(elements.get("v-pi").textContent, "1.4");
  assert.equal(elements.get("v-fico2").textContent, "0");
  assert.equal(elements.get("v-cvp").textContent, "8");
  assert.equal(elements.get("v-bis-sr").textContent, "12");
  assert.equal(elements.get("v-bis-sqi").style.getPropertyValue("--fill"), "100%");
  assert.equal(elements.get("v-bis-emg").style.getPropertyValue("--fill"), "48%");
  assert.equal(elements.get("v-nibp-status").textContent, "07:38\nnext 3:30", "reading time over countdown");
  monitor.updateNumerics(makeSnapshot({ pr: null, pi: null, nibp_cuff: 140 }).vitals);
  assert.equal(elements.get("v-pr").textContent, "--");
  assert.equal(elements.get("v-nibp-status").textContent, "Cuff 140");
  monitor.destroy();
});

test("placing or removing a line during the session changes the lanes, traces, and MAP alarm source", (t) => {
  const { root, elements } = setupPage(t);
  assert.ok(root.querySelector('.wave[data-wave="cvp"]'), "index.html exposes the cvp waveform lane");
  const monitor = new Monitor({ ...BASE_INFO, arterial_line: false });
  assert.equal(elements.get("cvp-lane").hidden, true, "CVP stays hidden without a central line");
  let changes = 0;
  monitor.onLinesChanged = () => { changes++; };
  const update = (lines, waves = {}) => {
    const snap = makeSnapshot({ cvp: 6 }, lines);
    monitor.update({ ...snap, waves: { ...snap.waves, ...waves } });
  };
  const ecg = Array(300).fill(0);
  update({ arterial: false, central: false }, { ecg });
  assert.equal(changes, 0);
  assert.equal(monitor.sweeps.art, undefined);
  assert.equal(elements.get("n-nibp").dataset.alarm, "MAP");

  update({ arterial: true, central: true }, { ecg: [0], art: [90], cvp: [6] });
  assert.equal(changes, 1);
  assert.equal(elements.get("art-lane").hidden, false);
  assert.equal(elements.get("cvp-lane").hidden, false);
  assert.equal(elements.get("n-nibp").dataset.alarm, "");
  assert.equal(elements.get("n-art").dataset.alarm, "MAP");
  assert.equal(elements.get("v-cvp").textContent, "6");
  assert.equal(monitor.sweeps.art.writeIndex, monitor.sweeps.ecg.writeIndex, "the new trace sweeps with the ECG");

  update({ arterial: false, central: true });
  assert.equal(monitor.sweeps.art, undefined);
  assert.equal(elements.get("art-lane").hidden, true);
  assert.equal(elements.get("n-nibp").dataset.alarm, "MAP");
  monitor.destroy();
});

test("ECG lead selection relabels the trace and ST, and the scale label tracks gain", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor({ ...BASE_INFO, ecg_lead: "II" });
  assert.equal(elements.get("ecg-lead").textContent, "ECG II");
  assert.equal(elements.get("v-st-title").textContent, "ST-II");
  assert.equal(elements.get("ecg-scale").textContent, "25 mm/s", "standard gain needs no label");
  monitor.setLead("V5");
  assert.equal(elements.get("ecg-lead").textContent, "ECG V5");
  assert.equal(elements.get("v-st-title").textContent, "ST-V5");
  monitor.sweeps.ecg.write([-1.4, 2.4]);
  assert.equal(elements.get("ecg-scale").textContent, "25 mm/s · ×0.5");
  monitor.destroy();
});

test("trace scales widen at once, hold near a boundary, and narrow again after a transient", (t) => {
  setupPage(t);
  const monitor = new Monitor({ ...BASE_INFO, central_line: true });
  const { sweeps } = monitor;
  const sweepOf = (sweep, lo, hi) => sweep.write(Array.from({ length: sweep.data.length }, (_, i) => (i % 40 < 12 ? hi : lo)));
  const { art, cvp, paw, flow } = sweeps;

  sweepOf(art, 70, 120);
  assert.deepEqual(art.range, [0, 150]);
  art.write([155]);
  assert.deepEqual(art.range, [0, 200], "a hypertensive beat fits immediately");
  sweepOf(art, 80, 146);
  sweepOf(art, 80, 146);
  assert.deepEqual(art.range, [0, 200], "146 mmHg is too close to 150 to narrow");
  sweepOf(art, 70, 120);
  sweepOf(art, 70, 120);
  assert.deepEqual(art.range, [0, 150]);

  // Compressions, then return of circulation.
  sweepOf(cvp, 7, 39);
  assert.deepEqual(cvp.range, [0, 45]);
  sweepOf(cvp, 4, 9);
  sweepOf(cvp, 4, 9);
  assert.deepEqual(cvp.range, [0, 15]);

  sweepOf(paw, -0.8, 18.5);
  assert.deepEqual(paw.range, [0, 20], "trigger dips do not add a negative scale");
  paw.write([-6, 41]);
  assert.deepEqual(paw.range, [-5, 60]);
  sweepOf(flow, -56, 20);
  assert.deepEqual(flow.range, [-60, 60]);
  monitor.destroy();
});

test("pacer spikes are marked only while pacing is on", (t) => {
  setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  const ecg = monitor.sweeps.ecg;
  const beat = [0, 0, 1.45, 0.02, 0.1, 0.4, 1.0, 0.4, 0.1, 0];
  ecg.write(beat);
  assert.equal(ecg.markers.reduce((sum, value) => sum + value, 0), 0);
  ecg.pacerDetect = true;
  ecg.write(beat);
  const marked = [...ecg.markers.keys()].filter((index) => ecg.markers[index]);
  assert.deepEqual(marked, [beat.length + 2], "the 1.45 mV impulse is marked, the QRS is not");
  monitor.destroy();
});

test("spirometry loops stop tracing an apneic open breath so volume drift cannot stretch the axes", (t) => {
  setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  const loops = monitor.loops;
  const breath = (n, scale = 1) => ({
    paw: Array.from({ length: n }, (_, i) => 5 + 10 * Math.sin(Math.PI * i / n)),
    flow: Array.from({ length: n }, (_, i) => 30 * Math.cos(2 * Math.PI * i / n)),
    volume: Array.from({ length: n }, (_, i) => scale * 500 * Math.sin(Math.PI * i / n)),
  });
  loops.update([{ breath: 1, ...breath(160) }, { breath: 2, ...breath(160) }]);
  loops.draw();
  assert.deepEqual(loops.ranges.volume, [0, 500]);
  const drift = { breath: 3, paw: Array(600).fill(0), flow: Array(600).fill(0), volume: Array.from({ length: 600 }, (_, i) => -2 * i) };
  loops.update([drift]);
  loops.draw();
  assert.deepEqual(loops.ranges.volume, [0, 500], "the drifting open breath is not drawn");
  loops.update([{ breath: 4, ...breath(160) }]);
  loops.draw();
  assert.deepEqual(loops.ranges.volume, [0, 500], "nor kept as the previous loop");
  monitor.destroy();
});

test("loop scales ignore one small effort, narrow after several, and make little room below zero volume", (t) => {
  setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  const loops = monitor.loops;
  let count = 0;
  const breathe = (paw, volume, end = 0) => {
    loops.update([{ breath: ++count, paw: [5, paw, 5], flow: [0, 35, -35], volume: [0, volume, end] }]);
    loops.draw();
  };
  breathe(26, 500);
  breathe(7, 80);
  breathe(7, 80);
  assert.deepEqual([loops.ranges.pressure, loops.ranges.volume], [[0, 30], [0, 500]]);
  breathe(7, 80);
  breathe(7, 80);
  assert.deepEqual([loops.ranges.pressure, loops.ranges.volume], [[0, 10], [0, 250]]);
  breathe(26, 500, -34);
  assert.deepEqual(loops.ranges.volume, [-50, 500]);
  monitor.destroy();
});

test("spirometry loop plot frame uses full canvas width and caps portrait height near 1:1", (t) => {
  const { elements } = setupPage(t);
  const rects = [];
  const pvCanvas = elements.get("loop-pv");
  pvCanvas.clientWidth = 150;
  pvCanvas.clientHeight = 260;
  pvCanvas.getContext = () => ({
    ...makeCanvasContext(),
    rect(x, y, w, h) { rects.push({ x, y, w, h }); },
  });
  const fvCanvas = elements.get("loop-fv");
  const fvLabels = [];
  let fvRect = null;
  fvCanvas.getContext = () => ({
    ...makeCanvasContext(),
    rect(x, y, w, h) { if (!fvRect) fvRect = { x, y, w, h }; },
    fillText(text, x, y) { fvLabels.push({ text, x, y }); },
  });
  const monitor = new Monitor(BASE_INFO);
  const loops = monitor.loops;
  loops.update([{ breath: 1, paw: [5, 18, 5], flow: [0, 30, -30], volume: [0, 500, 0] }]);
  loops.draw();
  const frame = rects[0];
  assert.ok(frame && frame.w >= 138, `expected near-full plot width, got ${frame?.w}`);
  assert.ok(frame.h <= Math.round(frame.w * 1.06), `expected portrait frame capped near 1:1, got ${frame.w}x${frame.h}`);

  // Compact/narrow canvases omit labels instead of overflowing the plot area.
  fvLabels.length = 0;
  fvRect = null;
  fvCanvas.clientWidth = 80;
  fvCanvas.clientHeight = 40;
  loops.resize();
  loops.dirty = true;
  loops.draw();
  assert.equal(fvLabels.length, 0, "tiny loop canvas omits labels instead of overflowing");
  assert.ok(fvRect && fvRect.x + fvRect.w <= 80 && fvRect.y + fvRect.h <= 40);

  // Wider canvas with negative volume floor shifts negative y0 clear of the x=0 zero axis and updates DPR.
  fvLabels.length = 0;
  fvCanvas.clientWidth = 140;
  fvCanvas.clientHeight = 140;
  loops.resize();
  loops.update([{ breath: 2, paw: [5, 18, 5], flow: [0, 30, -35], volume: [-40, 500, 0] }]);
  window.devicePixelRatio = 2;
  loops.dirty = true;
  loops.draw();
  assert.equal(fvCanvas.width, 280, "DPR change updates backing store width without ResizeObserver");
  assert.equal(fvCanvas.height, 280, "DPR change updates backing store height without ResizeObserver");
  const negY = fvLabels.find((l) => l.text === "-40");
  assert.ok(negY && negY.x > 16, `expected negative y0 label shifted clear of x=0 axis, got ${JSON.stringify(negY)}`);
  window.devicePixelRatio = 1;
  monitor.destroy();
});

test("trends render negative pre-case history at session start", (t) => {
  const { elements } = setupPage(t);
  const dialog = elements.get("trends-dialog");
  dialogMethods(dialog);
  const labels = [];
  const ctx = {
    ...makeCanvasContext(),
    fillText(text) { labels.push(text); },
  };
  const etco2Canvas = dialog.querySelector('[data-trend="etco2"]');
  etco2Canvas.clientWidth = 240;
  etco2Canvas.clientHeight = 100;
  etco2Canvas.getContext = () => ctx;
  dialog.open = true;
  const trends = new Trends({
    ...BASE_INFO,
    alarm_thresholds: { ...BASE_INFO.alarm_thresholds, EtCO2_min: 30, EtCO2_max: 45 },
    trends: [
      { time: -210, hr: 60, etco2: 35, bis: 45, map: 80, map_time: -210 },
      { time: -105, hr: 80, etco2: 43, bis: 45, map: 100, map_time: -105 },
      { time: 0, hr: 101, etco2: 52, bis: 45, map: 117, map_time: 0 },
    ],
  });
  trends.draw();
  assert.equal(labels.includes("-3:30"), true);
  assert.equal(labels.includes("0:00"), true);
  assert.equal(labels.includes("No readings"), false);
  trends.destroy();
});

test("the MAP trend shows cuff readings as points and arterial line readings as a line", (t) => {
  const { elements } = setupPage(t);
  const dialog = elements.get("trends-dialog");
  dialogMethods(dialog);
  let points = 0, segments = 0;
  const canvas = dialog.querySelector('[data-trend="map"]');
  canvas.clientWidth = 240;
  canvas.clientHeight = 100;
  const sample = (time, map_time) => ({ time, map: 80, map_time });
  const cuff = [10, 20, 30, 40].map((time) => sample(time, time < 30 ? 5 : 25));
  const trends = new Trends({ ...BASE_INFO, arterial_line: false, trends: cuff });
  assert.equal(elements.get("trend-map-label").textContent, "NIBP MAP");
  trends.update({ time: 70, trends: [50, 60, 70].map((time) => sample(time, time)), controls: { lines: { arterial: true } } });
  assert.equal(elements.get("trend-map-label").textContent, "ART MAP");
  let gridDone = false;
  canvas.getContext = () => ({
    ...makeCanvasContext(),
    arc() { points++; },
    set lineWidth(width) { gridDone = width > 1; },
    lineTo() { if (gridDone) segments++; },
  });
  trends.contexts.clear();
  trends.drawGraphs([canvas]);
  assert.equal(points, 2, "one point per cuff reading");
  assert.equal(segments, 2, "the line starts with the first arterial sample");
  trends.destroy();
});

function dialogMethods(dialog) {
  dialog.show = dialog.showModal = () => { dialog.open = true; };
  dialog.close = () => { dialog.open = false; };
}

test("trends open beside the monitor, mark logged actions, and tabulate readings like an anesthesia record", (t) => {
  const { elements } = setupPage(t);
  const dialog = elements.get("trends-dialog");
  dialogMethods(dialog);
  const start = new Date(2026, 11, 13, 7, 30, 0).getTime() / 1000;
  const samples = Array.from({ length: 11 }, (_, i) => ({
    time: i * 30, hr: 70 + i, etco2: 38, bis: 45, map: 80, map_time: i * 30, spo2: 99, temp: 36.6, mac: 0.9, net: i * 10 - 30,
  }));
  const trends = new Trends({
    ...BASE_INFO, clock_start: start, trends: samples, timeline: [{ time: 120, text: "Propofol 50 mg given" }],
  });
  const trigger = elements.get("show-trends");
  trigger.dispatchEvent(new Event("click"));
  assert.equal(dialog.open, true);
  assert.equal(trigger.getAttribute("aria-expanded"), "true");

  trends.draw();
  const hr = trends.canvases.find((canvas) => canvas.dataset.trend === "hr");
  const markers = trends.markers.get(hr);
  assert.equal(markers.length, 1);
  hr.getBoundingClientRect = () => ({ left: 0 });
  trends.showMarker(hr, { clientX: markers[0][0] + 2 });
  assert.equal(hr.title, "07:32 Propofol 50 mg given");
  trends.showMarker(hr, { clientX: markers[0][0] + 40 });
  assert.equal(hr.title, "");

  trends.update({ time: 300, trends: [], timeline: [{ time: 250, text: "Ventilator off" }] });
  dialog.querySelector('[data-view="table"]').dispatchEvent(new Event("click"));
  assert.equal(elements.get("trend-table").hidden, false);
  assert.equal(elements.get("trend-graphs").hidden, true);
  trends.draw();
  const rows = elements.get("trend-table").querySelector("tbody").children;
  const text = rows.map((row) => row.children.map((cell) => cell.textContent).join(" "));
  assert.deepEqual(text.slice(0, 3), [
    "07:35 80 80 99 38 45 36.6 0.9 +70 --",
    "07:34 Ventilator off",
    "07:34 78 80 99 38 45 36.6 0.9 +50 --",
  ]);
  assert.ok(text.includes("07:32 Propofol 50 mg given"));
  assert.equal(text.at(-1), "07:30 70 80 99 38 45 36.6 0.9 -30 --", "a negative balance keeps its sign");

  const escape = Object.assign(new Event("keydown"), { key: "Escape" });
  dialog.dispatchEvent(escape);
  assert.equal(dialog.open, false);
  assert.equal(trigger.getAttribute("aria-expanded"), "false");
  trends.destroy();
});

test("alarm limits open from monitor values, convert display units, and apply through the session", async (t) => {
  const { elements } = setupPage(t);
  dialogMethods(elements.get("limits-dialog"));
  const monitor = new Monitor(BASE_INFO);
  const sent = [];
  let changed = null;
  let reject = false;
  const limits = new AlarmLimits(BASE_INFO, async (name, args) => {
    sent.push([name, args]);
    if (reject) throw "The HR low limit must be below the high limit";
    return { alarm_thresholds: { ...BASE_INFO.alarm_thresholds, ...args.limits } };
  }, (thresholds) => { changed = thresholds; });
  const hrTile = globalThis.document.querySelector('[data-alarm="HR"]');
  assert.equal(hrTile.getAttribute("role"), "button");
  assert.equal(hrTile.getAttribute("aria-label"), "HR alarm limits");
  assert.equal(globalThis.document.querySelector("#n-nibp").getAttribute("role"), null, "the cuff is not the MAP source");

  limits.open("ST");
  let inputs = elements.get("limits-fields").querySelectorAll("input");
  assert.equal(inputs.length, 1);
  assert.equal(inputs[0].value, (BASE_INFO.alarm_thresholds.ST_max * 10).toFixed(1));
  inputs[0].value = "1.5";
  await limits.apply();
  assert.deepEqual(sent.at(-1), ["alarm_limits", { limits: { ST_max: 0.15 } }]);
  assert.equal(changed.ST_max, 0.15);
  assert.equal(elements.get("limits-dialog").open, false);

  limits.open("RR");
  inputs = elements.get("limits-fields").querySelectorAll("input");
  assert.deepEqual(inputs.map((input) => input.dataset.key), ["RR_min", "Apnea_max"]);

  limits.open("HR");
  inputs = elements.get("limits-fields").querySelectorAll("input");
  inputs[1].value = "130";
  reject = true;
  await limits.apply();
  assert.equal(elements.get("limits-error").hidden, false);
  assert.match(elements.get("limits-error").textContent, /below the high limit/);
  assert.equal(elements.get("limits-dialog").open, true);
  limits.destroy();
  monitor.destroy();
});

test("monitor styles critical SpO2/FiO2, extracorporeal, and ApneaBackup alarms", (t) => {
  const { root, elements } = setupPage(t);
  const spo2Tile = root.querySelector('[data-alarm="SpO2"]');
  const fio2Tile = root.querySelector('[data-alarm="FiO2"]');
  const monitor = new Monitor(BASE_INFO);
  monitor.updateAlarms({ SpO2: "low", SpO2Desat: "low", FiO2: "low" }, { o2_connected: true }, false, { spo2: 81 });
  assert.equal(spo2Tile.classList.contains("alarm-critical"), true);
  assert.equal(fio2Tile.classList.contains("alarm-critical"), true);
  monitor.updateAlarms({ SpO2: "low" }, { o2_connected: true }, false, { spo2: 88 });
  assert.equal(spo2Tile.classList.contains("alarm-critical"), false);
  assert.equal(spo2Tile.classList.contains("alarm-low"), true);

  monitor.updateAlarms({ VenousSuction: "high", RewarmGradient: "high" }, { o2_connected: true }, false, { spo2: 98 });
  const text = allChips(elements);
  assert.match(text, /VENOUS SUCTION/i);
  assert.match(text, /REWARM/i);
  assert.equal(elements.get("alarm-banner").dataset.severity, "critical");

  monitor.updateAlarms({ ApneaBackup: "low" }, { o2_connected: true }, false, { spo2: 98 });
  assert.match(allChips(elements), /APNEA BACKUP/);
  assert.equal(elements.get("alarm-banner").dataset.severity, "critical");
  monitor.destroy();
});

test("monitor O2Supply banner distinguishes flowing low pressure from zero-flow disconnect", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  monitor.updateAlarms({ O2Supply: "low" }, null, false, { spo2: 98 });
  assert.match(allChips(elements), /O₂ SUPPLY LOW/);
  monitor.updateAlarms(
    { O2Supply: "low", O2Pipeline: "low" },
    { o2_connected: false, gas_supply: { o2_pipeline: true } },
    false,
    { spo2: 98 },
  );
  assert.match(allChips(elements), /O₂ SUPPLY LOW/);
  assert.match(allChips(elements), /O₂ pipeline LOW/);
  monitor.updateAlarms(
    { O2Supply: "low" },
    {
      o2_connected: false,
      gas_supply: {
        o2_pipeline: false, o2_cylinder_open: true, o2_cylinder_psig: 15,
        o2_source: "cylinder", o2_available: false, o2_scale: 0.774,
      },
    },
    false,
    { spo2: 98 },
  );
  assert.match(allChips(elements), /O₂ SUPPLY LOW/);
  monitor.updateAlarms(
    { O2Supply: "low" },
    {
      o2_connected: false,
      gas_supply: {
        o2_pipeline: false, o2_pipeline_psig: 0, o2_cylinder_open: false,
        o2_source: "none", o2_available: false, o2_scale: 0.0,
      },
    },
    false,
    { spo2: 98 },
  );
  assert.match(allChips(elements), /O₂ SUPPLY DISCONNECTED/);
  monitor.destroy();
});

test("monitor formats net fluid balance and blood I/O", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  monitor.updateNumerics(makeSnapshot({ net_fluid: -0.2, fluid_in: 500, blood_in: 600 }).vitals);
  assert.equal(elements.get("v-net").textContent, "+0 mL");
  assert.match(elements.get("v-io").textContent, /Blood\u00a0600/);
  monitor.updateNumerics(makeSnapshot({ net_fluid: null }).vitals);
  assert.equal(elements.get("v-net").textContent, "-- mL");
  monitor.destroy();
});

test("monitor formats rhythm badge, ST limits, ST numerics, and ST alarm banner", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  monitor.populateLimits({ ...BASE_INFO.alarm_thresholds, ST_max: 0.1 });
  assert.equal(elements.get("lim-st").textContent, "≤1.0");
  monitor.updateNumerics(makeSnapshot({
    rhythm: "Sinus tachycardia",
    st_depression_mv: 0.26,
  }).vitals);
  assert.equal(elements.get("v-rhythm").textContent, "Sinus tachycardia");
  assert.equal(elements.get("v-st").textContent, "−2.6");
  monitor.updateNumerics(makeSnapshot({ st_depression_mv: null }).vitals);
  assert.equal(elements.get("v-st").textContent, "--");
  monitor.updateAlarms({ ST: "high" }, { o2_connected: true }, false, { spo2: 98 });
  assert.match(allChips(elements), /ST DEPRESSION/);
  monitor.destroy();
});

test("alarm limits enforce input bounds in display units, guard session switch, and freeze on case end", async (t) => {
  const { nudgeNumber } = await import("../anasim/web_assets/stepping.js");
  const { elements } = setupPage(t);
  dialogMethods(elements.get("limits-dialog"));

  // HR_min clamps at min from alarm_limit_ranges during stepping; ST errors render in mm.
  const [hrMinLo] = BASE_INFO.alarm_limit_ranges.HR_min;
  const [stLo, stHi] = BASE_INFO.alarm_limit_ranges.ST_max.map((v) => (v * 10).toFixed(1));
  const [apneaLo, apneaHi] = BASE_INFO.alarm_limit_ranges.Apnea_max;
  let resolveSlow;
  const limA = new AlarmLimits(BASE_INFO, () => new Promise((done) => { resolveSlow = done; }), () => {});
  limA.open("HR");
  const hrLow = elements.get("limits-fields").querySelectorAll("input")[1];
  assert.equal(hrLow.min, String(hrMinLo));
  hrLow.value = String(hrMinLo + 5);
  nudgeNumber(hrLow, -1, true);
  assert.equal(hrLow.value, String(hrMinLo));

  limA.open("ST");
  const stInput = elements.get("limits-fields").querySelectorAll("input")[0];
  assert.equal(stInput.min, stLo);
  assert.equal(stInput.max, stHi);
  stInput.value = String(Number(stHi) + 3);
  await limA.apply();
  assert.equal(elements.get("limits-error").hidden, false);
  assert.equal(elements.get("limits-error").textContent, `ST depression high limit must be between ${stLo} and ${stHi} mm.`);

  limA.open("RR");
  const apneaInput = elements.get("limits-fields").querySelectorAll("input")[1];
  apneaInput.value = String(apneaLo - 5);
  await limA.apply();
  assert.equal(elements.get("limits-error").textContent, `Apnea delay must be between ${apneaLo} and ${apneaHi} s.`);
  limA.open("ST");
  const stInput2 = elements.get("limits-fields").querySelectorAll("input")[0];

  // In-flight limA.apply() resolving after destroy must not touch Session B's open dialog or state.
  stInput2.value = "1.5";
  const inFlight = limA.apply();
  limA.destroy();
  let bChanged = false;
  const limB = new AlarmLimits(BASE_INFO, async () => ({ alarm_thresholds: BASE_INFO.alarm_thresholds }), () => { bChanged = true; });
  limB.open("HR");
  assert.equal(elements.get("limits-dialog").open, true);
  resolveSlow({ alarm_thresholds: { ...BASE_INFO.alarm_thresholds, ST_max: 0.15 } });
  await inFlight;
  assert.equal(bChanged, false);
  assert.equal(elements.get("limits-dialog").open, true);

  // setDisabled(true) closes open dialog and blocks reopening after case end.
  limB.setDisabled(true);
  assert.equal(elements.get("limits-dialog").open, false);
  limB.open("HR");
  assert.equal(elements.get("limits-dialog").open, false);
  limB.destroy();
});

test("trends reset view, clear table rows, accept empty initial updates, and draw SpO2_max guide line", (t) => {
  const { elements } = setupPage(t);
  dialogMethods(elements.get("trends-dialog"));
  const spo2Canvas = elements.get("trends-dialog").querySelector('[data-trend="spo2"]');
  const dashedY = [];
  let dashed = false;
  const ctx = makeCanvasContext();
  ctx.setLineDash = (arr) => { dashed = arr.length > 0 && arr[0] === 3; };
  ctx.moveTo = (_x, y) => { if (dashed) dashedY.push(y); };
  spo2Canvas.getContext = () => ctx;

  const trendsA = new Trends({
    ...BASE_INFO,
    alarm_thresholds: { ...BASE_INFO.alarm_thresholds, SpO2_min: 90, SpO2_max: 96 },
    trends: [{ time: 0, hr: 150, spo2: 95, temp: 39.6 }],
  });
  trendsA.open();
  trendsA.draw();
  assert.equal(dashedY.length, 2, "SpO2 chart draws both SpO2_min and SpO2_max dashed lines");

  trendsA.setView("table");
  trendsA.draw();
  assert.ok(elements.get("trend-table").querySelector("tbody").children.length > 0);
  trendsA.destroy();

  const trendsB = new Trends({ ...BASE_INFO, trends: [] });
  assert.equal(elements.get("trend-graphs").hidden, false);
  assert.equal(elements.get("trend-table").hidden, true);
  assert.equal(elements.get("trend-table").querySelector("tbody").children.length, 0);
  trendsB.update({ time: 1, trends: [{ time: 1, hr: 72, etco2: 38, bis: 50, map: 82, map_time: 1 }] });
  assert.equal(trendsB.samples.length, 1);
  trendsB.destroy();
});

test("incremental Sweep.draw redraws full cleared slice width across dense respiratory sweeps", (t) => {
  setupPage(t);
  const monitor = new Monitor({ ...BASE_INFO, sample_interval: 0.01 });
  const co2Sweep = monitor.sweeps.co2;
  // Dense 20 s sweep at 100 Hz (2000 samples across 700 px -> ~0.35 px/sample).
  const width = 736;
  const height = 120;
  co2Sweep.canvas.clientWidth = width;
  co2Sweep.canvas.clientHeight = height;

  const slices = [];
  let activeSlice = null;
  const ctx = {
    ...makeCanvasContext(),
    save() {},
    restore() { activeSlice = null; },
    rect(x, _y, w) { activeSlice = { x0: x, x1: x + w, xs: [] }; slices.push(activeSlice); },
    clip() {},
    clearRect() {},
    drawImage() {},
    beginPath() {},
    moveTo(x) { if (activeSlice) activeSlice.xs.push(x); },
    lineTo(x) { if (activeSlice) activeSlice.xs.push(x); },
    stroke() {},
    arc() {},
    fill() {},
    setTransform() {},
  };
  co2Sweep.ctx = ctx;
  co2Sweep.resize();
  // Seed an initial filled buffer across the entire sweep so both sides of every slice have real data.
  co2Sweep.write(new Array(1990).fill(35));
  co2Sweep.draw();
  slices.length = 0;

  // Incremental 5-sample ticks (50 ms at 100 Hz, crossing wrap-around at index 0) advance ~1.7 px per tick while clearing +-3 px.
  const step = (width - 36) / (co2Sweep.data.length - 1);
  for (let tick = 0; tick < 10; tick++) {
    slices.length = 0;
    co2Sweep.write([35, 35, 35, 35, 35]);
    co2Sweep.draw();
    assert.ok(slices.length >= 1, "expected incremental clip slices");
    for (const sl of slices) {
      // Every non-NaN sample whose x lies inside the cleared rect [x0, x1] must be stroked.
      const iMin = Math.max(0, Math.floor((sl.x0 - 36) / step));
      const iMax = Math.min(co2Sweep.data.length - 1, Math.ceil((sl.x1 - 36) / step));
      const drawn = new Set(sl.xs.map((x) => Math.round((x - 36) / step)));
      for (let idx = iMin; idx <= iMax; idx++) {
        if (!Number.isNaN(co2Sweep.data[idx])) {
          assert.ok(drawn.has(idx), `cleared sample ${idx} inside [${sl.x0}, ${sl.x1}] was not redrawn`);
        }
      }
    }
  }
  monitor.destroy();
});

test("monitor displays Brain transducer badge when arterial line is zeroed at brain level", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor({ ...BASE_INFO, arterial_line: true });
  const badge = elements.get("v-art-zero");
  assert.ok(badge);
  monitor.update({
    ...makeSnapshot({ art: [115, 70, 85] }, { arterial: true, central: false, arterial_zero: "heart" }),
    time: 1,
  });
  assert.equal(badge.textContent, "");
  monitor.update({
    ...makeSnapshot({ art: [92, 47, 62] }, { arterial: true, central: false, arterial_zero: "brain" }),
    time: 2,
  });
  assert.equal(badge.textContent, "Brain");
  monitor.update({
    ...makeSnapshot({ art: [115, 70, 85] }, { arterial: true, central: false, arterial_zero: "heart" }),
    time: 3,
  });
  assert.equal(badge.textContent, "");
  monitor.destroy();
});

test("trends draw whole-second NIBP dots and isolated non-null continuous points between gaps", (t) => {
  const { elements } = setupPage(t);
  const dialog = elements.get("trends-dialog");
  dialogMethods(dialog);
  const mapCanvas = dialog.querySelector('[data-trend="map"]');
  const hrCanvas = dialog.querySelector('[data-trend="hr"]');
  mapCanvas.clientWidth = hrCanvas.clientWidth = 240;
  mapCanvas.clientHeight = hrCanvas.clientHeight = 100;
  const trends = new Trends({
    ...BASE_INFO,
    arterial_line: false,
    trends: [
      { time: 10, map: 82, map_time: 10, hr: null },
      { time: 20, map: 82, map_time: 10, hr: 72 },
      { time: 30, map: null, map_time: null, hr: null },
      { time: 40, map: 78, map_time: 40, hr: 74 },
      { time: 50, map: null, map_time: null, hr: null },
    ],
  });
  let mapDots = 0;
  let hrDots = 0;
  mapCanvas.getContext = () => ({ ...makeCanvasContext(), arc() { mapDots++; } });
  hrCanvas.getContext = () => ({ ...makeCanvasContext(), arc() { hrDots++; } });
  trends.contexts.clear();
  trends.drawGraphs([mapCanvas, hrCanvas]);
  assert.equal(mapDots, 2, "whole-second NIBP readings render as dots");
  assert.equal(hrDots, 2, "isolated single HR points between gaps render as dots");
  trends.destroy();
});

test("describeAlarms excludes technical keys and suppressed non-critical child tiles", async () => {
  const { describeAlarms } = await import("../anasim/web_assets/alarms.js");
  const res = describeAlarms({
    Apnea: "high",
    EtCO2: "low",
    RR: "low",
    O2Pipeline: "low",
    VentDrive: "low",
  });
  assert.equal(res.tiles.has("O2Pipeline"), false);
  assert.equal(res.tiles.has("VentDrive"), false);
  assert.equal(res.tiles.has("EtCO2"), false);
  assert.equal(res.tiles.get("RR")?.critical, true);
});
