import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import test from "node:test";
import { Monitor } from "../anasim/web_assets/monitor.js";
import { NeuromuscularDisplay } from "../anasim/web_assets/neuromuscular.js";
import { Trends } from "../anasim/web_assets/trends.js";
import { MockElement, collectElementsById, parseFragment } from "./dom_harness.mjs";

const INDEX_HTML = readFileSync(new URL("../anasim/web_assets/index.html", import.meta.url), "utf8");

const PY_FIXTURES = JSON.parse(execFileSync("python3", ["-B", "-c", `
import json
from anasim.monitors.neuromuscular import NeuromuscularMonitor
from anasim.web import WebSession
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
  arterial_line: true, sample_interval: 0.01, nmb_history: [],
  alarm_thresholds: PY_FIXTURES.info.alarm_thresholds,
  patient: {
    age: 40, sex: "male", weight: 70, renal_status: "Normal", hepatic_status: "Normal",
    coronary_flow_reserve: 5, heart_failure: "none", surgical_site: "other",
  },
};

function makeSnapshot(vitals = {}) {
  return {
    time: 1.0, ended: false, loop: [], alarms: {}, nmb_trend: [],
    waves: { ecg: [], pleth: [], art: [], co2: [], paw: [], flow: [] },
    nmb: { mode: "tof", reading: null, measuring: false, next: null, baseline: 1, repeat: 0, wait: 0 },
    vitals: {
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
  const root = new MockElement("#document");
  root.replaceChildren(...parseFragment(INDEX_HTML));
  const elements = collectElementsById(root);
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
  assert.equal(elements.get("n-art").classList.contains("alarm-low"), true);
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
    write() {}, draw() { draws++; }, observer: { disconnect() {} }, ctx: { clearRect() {} },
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

test("neuromuscular trends scroll retained readings, expire old results, and preserve mode and signal labels", (t) => {
  const { elements } = setupPage(t);
  const group = elements.get("nmb-trend-points");
  let markup = "", replacements = 0;
  Object.defineProperty(group, "innerHTML", {
    get: () => markup,
    set(value) { markup = value; replacements++; },
  });
  const display = new NeuromuscularDisplay([
    [100, "tof", 50, false], [200, "single", 25, false], [300, "tof", 75, true],
  ]);
  const nmb = {
    mode: "tof", reading: null, measuring: false, next: null,
    baseline: 1, repeat: 20, wait: 0,
  };
  const positions = () => {
    const offset = Number(group.attributes.transform.match(/translate\(([^ ]+)/)[1]);
    return [...markup.matchAll(/M([^ ]+) ([^h]+)h0/g)].map(([, x, y]) => [Number(x) + offset, Number(y)]);
  };
  display.update(nmb, [], 900, false);
  assert.deepEqual(positions(), [[20, 20]], "low-signal ratios stay out of the recovery trend");
  display.update(nmb, [], 910, false);
  assert.deepEqual(positions(), [[18, 20]]);
  display.update(nmb, [[300, "tof", 75, true]], 910, false);
  assert.equal(replacements, 1, "clock updates and replayed readings must reuse the paths");

  display.update(nmb, [[400, "tof", 90, false]], 920, false);
  assert.equal(positions().length, 2);
  display.update({ ...nmb, mode: "single" }, [], 920, false);
  assert.deepEqual(positions(), [[36, 28.5]]);
  assert.equal(elements.get("nmb-trend-label").textContent, "T1 history");
  assert.equal(elements.get("nmb-history").dataset.mode, "single");
  assert.equal(elements.get("nmb-trend").attributes["aria-label"], "T1 as a percentage of baseline over the past 15 minutes");
  display.update({ ...nmb, mode: "single" }, [], 1100, false);
  assert.deepEqual(positions(), [[0, 28.5]], "the left boundary remains inclusive");
  display.update({ ...nmb, mode: "single" }, [], 1101, false);
  assert.equal(markup, "", "results older than fifteen minutes must disappear");
  assert.equal(elements.get("nmb-trend-body").hidden, true);
  display.update(nmb, [], 1101, false);
  assert.equal(positions().length, 1, "switching modes must retain the other mode's recent readings");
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
  assert.equal(elements.get("v-etco2").textContent, "35");
  assert.equal(elements.get("v-bis").textContent, "80");
  monitor.destroy();
});

test("ecg sweep autoscales large CPR artifact and clamps drawn points inside lane bounds", (t) => {
  setupPage(t);
  const drawnY = [];
  const ctx = {
    setTransform() {}, clearRect() {}, beginPath() {}, stroke() {}, fillText() {},
    moveTo(_x, y) { drawnY.push(y); }, lineTo(_x, y) { drawnY.push(y); },
  };
  const canvas = { clientWidth: 200, clientHeight: 80, width: 200, height: 80, getContext: () => ctx };
  globalThis.document.querySelectorAll = (selector) => {
    if (selector === ".wave") {
      return ["ecg", "pleth", "art", "co2", "paw", "flow"].map((name) => ({
        dataset: { wave: name }, hidden: false, querySelector: () => canvas,
      }));
    }
    return [];
  };
  globalThis.getComputedStyle = () => ({ getPropertyValue: () => "#0f0" });
  const monitor = new Monitor(BASE_INFO);
  const ecg = monitor.sweeps.ecg;
  ecg.resize();
  drawnY.length = 0;
  ecg.write([-1.2, 2.4]);
  assert.ok(ecg.range[0] <= -1.0 && ecg.range[1] >= 2.5);
  ecg.draw();
  assert.ok(drawnY.length >= 2 && drawnY.every((y) => y >= 22 && y <= 78));
  monitor.destroy();
});

test("monitor formats alarm limits, highlights lethal rhythms on HR tile, and prioritizes banner states", (t) => {
  const { elements } = setupPage(t);
  const hrClasses = new Set();
  const hrTile = {
    dataset: { alarm: "HR" },
    classList: {
      toggle(name, force) { force ? hrClasses.add(name) : hrClasses.delete(name); },
    },
  };
  globalThis.document.querySelectorAll = (selector) => {
    if (selector === ".monitor output") return [...elements.values()].filter((el) => el.tag === "output");
    if (selector === ".monitor [data-alarm]") return [hrTile];
    return [];
  };

  // Explicit test thresholds decouple limit formatting from Python default values.
  const monitor = new Monitor({
    ...BASE_INFO,
    alarm_thresholds: {
      HR_min: 50, HR_max: 115, MAP_min: 65, MAP_max: 105,
      SpO2_min: 92, SpO2_max: 100, Ppeak_max: 35, MV_min: 3.5, FiO2_min: 25,
    },
  });
  assert.equal(elements.get("lim-hr").textContent, "115\n50");
  assert.equal(elements.get("lim-map").textContent, "105\n65");
  assert.equal(elements.get("lim-spo2").textContent, "100\n92");
  assert.equal(elements.get("lim-ppeak").textContent, "35");
  assert.equal(elements.get("lim-mv").textContent, "3.5");
  assert.equal(elements.get("lim-fio2").textContent, "≥25");

  const banner = elements.get("alarm-banner");
  const bannerText = elements.get("alarm-banner-text");

  for (const [key, expected] of [
    ["Asystole", "ASYSTOLE"],
    ["VFIB", "VFIB"],
    ["VTACH", "VTACH"],
    ["Arrest", "CARDIAC ARREST"],
  ]) {
    monitor.updateAlarms({ [key]: "high", HR: "low" });
    assert.equal(hrClasses.has("alarm-critical"), true);
    assert.equal(hrClasses.has("alarm-high"), true);
    assert.equal(bannerText.textContent, expected);
  }

  monitor.updateAlarms({}, { o2_connected: true }, false);
  assert.equal(hrClasses.has("alarm-critical"), false);
  assert.equal(hrClasses.has("alarm-high"), false);
  assert.equal(banner.dataset.severity, "normal");
  assert.equal(bannerText.textContent, "");

  monitor.updateAlarms({ MAP: "low", EtCO2: "high" }, { o2_connected: true }, false);
  assert.equal(banner.dataset.severity, "warning");
  assert.equal(bannerText.textContent, "MAP LOW · EtCO₂ HIGH");

  monitor.updateAlarms({ MAP: "low" }, { o2_connected: false }, false);
  assert.equal(banner.dataset.severity, "critical");
  assert.equal(bannerText.textContent, "O₂ SUPPLY DISCONNECTED · +1 alarm");

  monitor.updateAlarms({ SpO2: "low" }, { o2_connected: true }, false, { spo2: null });
  assert.equal(banner.dataset.severity, "warning");
  assert.equal(bannerText.textContent, "SpO₂ NO SIGNAL");

  monitor.updateAlarms({ SpO2: "low" }, { o2_connected: true }, false, { spo2: 88 });
  assert.equal(banner.dataset.severity, "warning");
  assert.equal(bannerText.textContent, "SpO₂ LOW");

  monitor.updateAlarms({ SpO2: "low", SpO2Desat: "low" }, { o2_connected: true }, false, { spo2: 82 });
  assert.equal(banner.dataset.severity, "critical");
  assert.equal(bannerText.textContent, "SpO₂ DESAT");

  monitor.updateAlarms(
    { Asystole: "high", HR: "low", SpO2: "low", MAP: "low", EtCO2: "low" },
    { o2_connected: true },
    false,
    { spo2: null },
  );
  assert.equal(banner.dataset.severity, "critical");
  assert.equal(bannerText.textContent, "ASYSTOLE · +3 alarms");
  assert.equal(banner.title, "ASYSTOLE · SpO₂ NO SIGNAL · MAP LOW · EtCO₂ LOW");

  monitor.updateAlarms({}, { o2_connected: true }, true);
  assert.equal(banner.dataset.severity, "ended");
  assert.equal(bannerText.textContent, "Session ended");
  monitor.destroy();
});

test("trends render negative pre-case history at session start", (t) => {
  const labels = [];
  const ctx = {
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, arc() {}, fill() {}, save() {}, restore() {}, setLineDash() {},
    fillText(text) { labels.push(text); },
  };
  const canvas = {
    dataset: { trend: "etco2" }, clientWidth: 240, clientHeight: 100, width: 240, height: 100,
    getContext: () => ctx,
  };
  const dialog = {
    open: true,
    close() { this.open = false; },
    showModal() { this.open = true; },
    querySelectorAll: () => [canvas],
  };
  const windowSelect = new EventTarget();
  windowSelect.value = "900";
  const trigger = new EventTarget();
  trigger.focus = () => {};
  const mapLabel = { textContent: "" };
  restoreGlobals(t, {
    document: {
      documentElement: {},
      body: {},
      getElementById: (id) => ({
        "trends-dialog": dialog,
        "trend-window": windowSelect,
        "trend-map-label": mapLabel,
        "show-trends": trigger,
      }[id] ?? null),
    },
    getComputedStyle: () => ({ fontFamily: "sans-serif", getPropertyValue: () => "#0f0" }),
    window: { devicePixelRatio: 1 },
    ResizeObserver: class { observe() {} disconnect() {} },
  });
  const trends = new Trends({
    arterial_line: true,
    alarm_thresholds: { EtCO2_min: 30, EtCO2_max: 45 },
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
  // Empty initial trends array accepts incoming samples without throwing on at(-1).
  dialog.open = false;
  trends.samples = [];
  trends.update({ time: 1, trends: [{ time: 1, hr: 72, etco2: 38, bis: 50, map: 82, map_time: 1 }] });
  assert.equal(trends.samples.length, 1);
  trends.destroy();
});

test("monitor styles SpO2Desat and low FiO2 tiles as critical", (t) => {
  const { elements } = setupPage(t);
  const makeTile = (alarm) => {
    const classes = new Set();
    return {
      classes,
      el: {
        dataset: { alarm },
        classList: { toggle(name, force) { force ? classes.add(name) : classes.delete(name); } },
      },
    };
  };
  const spo2Tile = makeTile("SpO2");
  const fio2Tile = makeTile("FiO2");
  globalThis.document.querySelectorAll = (selector) => {
    if (selector === ".monitor output") return [...elements.values()].filter((el) => el.tag === "output");
    if (selector === ".monitor [data-alarm]") return [spo2Tile.el, fio2Tile.el];
    return [];
  };
  const monitor = new Monitor(BASE_INFO);
  monitor.updateAlarms({ SpO2: "low", SpO2Desat: "low", FiO2: "low" }, { o2_connected: true }, false, { spo2: 81 });
  assert.equal(spo2Tile.classes.has("alarm-critical"), true);
  assert.equal(fio2Tile.classes.has("alarm-critical"), true);
  monitor.updateAlarms({ SpO2: "low" }, { o2_connected: true }, false, { spo2: 88 });
  assert.equal(spo2Tile.classes.has("alarm-critical"), false);
  assert.equal(spo2Tile.classes.has("alarm-low"), true);
  monitor.destroy();
});

test("monitor O2Supply banner distinguishes flowing low pressure from zero-flow disconnect", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  monitor.updateAlarms({ O2Supply: "low" }, null, false, { spo2: 98 });
  assert.match(elements.get("alarm-banner-text").textContent, /O₂ SUPPLY LOW/);
  monitor.updateAlarms(
    { O2Supply: "low", O2Pipeline: "low" },
    { o2_connected: false, gas_supply: { o2_pipeline: true } },
    false,
    { spo2: 98 },
  );
  assert.match(elements.get("alarm-banner-text").textContent, /O₂ SUPPLY LOW/);
  assert.match(elements.get("alarm-banner-text").textContent, /O₂ pipeline LOW/);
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
  assert.match(elements.get("alarm-banner-text").textContent, /O₂ SUPPLY LOW/);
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
  assert.match(elements.get("alarm-banner-text").textContent, /O₂ SUPPLY DISCONNECTED/);
  monitor.destroy();
});

test("neuromuscular display floors T1 percentage to match readiness gate", (t) => {
  const { elements } = setupPage(t);
  const nmb = new NeuromuscularDisplay([]);
  nmb.update({
    mode: "tof", repeat: 0, measuring: false, pulses: 0, next: null, wait: 0, baseline: 1.0,
    reading: { time: 5, mode: "tof", count: 4, ratio: 95.0, t1: 89.6, low_signal: false, responses: [0.896, 0.89, 0.87, 0.85] },
  }, [], 6, false);
  assert.equal(elements.get("nmb-detail").textContent, "T1 89%");
});

test("monitor formats blood I/O and avoids negative zero on near-zero net fluid", (t) => {
  const { elements } = setupPage(t);
  const monitor = new Monitor(BASE_INFO);
  monitor.updateNumerics(makeSnapshot({ net_fluid: -0.2, fluid_in: 500, blood_in: 600 }).vitals);
  assert.equal(elements.get("v-net").textContent, "+0 mL");
  assert.match(elements.get("v-io").textContent, /Blood\u00a0600/);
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
  assert.match(elements.get("alarm-banner-text").textContent, /ST DEPRESSION/);
  monitor.destroy();
});
