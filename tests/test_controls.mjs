import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { Controls } from "../anasim/web_assets/controls.js";

const { states: DEFIB_STATES, pyState: TCI_STOP_STATE } = JSON.parse(execFileSync("python3", ["-B", "-c", `
import json
from anasim.web import WebSession
s = WebSession(dict(age=40, weight=70, height=170, sex="male", mode="awake", tci_enabled=True))
states = []
def save(): states.append(s.snapshot()["controls"]["defibrillator"])
save()
s.command("charge_defibrillator")
save()
s.engine.start()
for _ in range(50): s.engine.step(0.1)
save()
s.command("shock", '{"synchronized": true}')
save()
for _ in range(10): s.engine.step(0.1)
save()
s.command("drug_target", '{"key": "propofol", "target": 3.0}')
on_state = s.snapshot()["controls"]["drugs"]["propofol"]
s.command("drug_target", '{"key": "propofol", "target": 0}')
zero_controls = s.snapshot()["controls"]
zero_state = zero_controls["drugs"]["propofol"]
print(json.dumps({
    "states": states,
    "pyState": [on_state["is_tci"], zero_state["is_tci"], zero_state["rate"], zero_controls],
}))
`], { cwd: new URL("..", import.meta.url), encoding: "utf8" }));

test("lipid controls submit doses and clear the receipt for a new session", async () => {
  const elements = new Map();
  for (const id of ["c-lipid-bolus", "c-lipid-give", "c-lipid-feedback", "c-lipid-rate",
    "c-lipid-stop", "fluid-feedback", "c-maint"]) {
    elements.set(id, { value: "0", disabled: false, hidden: false, textContent: "" });
  }
  globalThis.document = { getElementById: id => elements.get(id), querySelectorAll: () => [] };
  const commands = [];
  const controls = Object.create(Controls.prototype);
  controls.editSettings = () => ({ cancel() {} });
  controls.send = async (name, args) => {
    commands.push([name, args]);
    return { fluid: { text: "90 mL 20% lipid emulsion over 2.5 min started" } };
  };
  controls.bindFluids(60);
  assert.equal(elements.get("c-lipid-bolus").value, "90");
  await elements.get("c-lipid-give").onclick();
  assert.deepEqual(commands[0], ["fluid", { kind: "lipid", volume_ml: 90 }]);
  assert.equal(elements.get("c-lipid-feedback").hidden, false);
  assert.match(elements.get("c-lipid-feedback").textContent, /90 mL/);
  await elements.get("c-lipid-stop").onclick();
  assert.deepEqual(commands[1], ["lipid_rate", { ml_min: 0 }]);
  controls.bindFluids(80);
  assert.equal(elements.get("c-lipid-bolus").value, "100");
  assert.equal(elements.get("c-lipid-feedback").hidden, true);
});

test("defibrillator controls follow charging, pending R waves, and actual delivery", async () => {
  const elements = new Map();
  for (const id of ["c-compressions", "c-charge", "c-shock", "c-shock-feedback", "c-defibrillator-status"]) {
    elements.set(id, { disabled: false, hidden: false, textContent: "" });
  }
  const modes = [false, true].map(value => ({
    dataset: { value: String(value) }, disabled: false,
    getAttribute() {}, setAttribute() {},
  }));
  elements.set("c-sync", { querySelectorAll: () => modes });
  globalThis.document = { getElementById: id => elements.get(id) };
  const states = DEFIB_STATES;
  const controls = Object.create(Controls.prototype);
  const commands = [];
  controls.send = async name => { commands.push(name); };
  controls.state = { defibrillator: states[0] };
  controls.bindResuscitation();
  controls.syncDefibrillator(states[0]);
  assert.equal(elements.get("c-shock").disabled, true);
  await elements.get("c-charge").onclick();
  assert.deepEqual(commands, ["charge_defibrillator"]);

  controls.state = { defibrillator: states[1] };
  controls.syncDefibrillator(states[1]);
  assert.match(elements.get("c-defibrillator-status").textContent, /Charging/);
  controls.syncDefibrillator({ ...states[1], charge_remaining: 5 + 1e-12 });
  assert.equal(elements.get("c-defibrillator-status").textContent, "Charging, 5 s remaining");
  assert.equal(elements.get("c-shock").disabled, true);
  await elements.get("c-charge").onclick();
  assert.equal(commands.at(-1), "disarm_defibrillator");

  controls.syncDefibrillator(states[2]);
  assert.equal(elements.get("c-shock").disabled, false);
  controls.synchronized = false;
  controls.syncDefibrillator(states[3]);
  assert.equal(controls.synchronized, true);
  assert.equal(elements.get("c-shock").disabled, true);
  assert.ok(modes.every(button => button.disabled));
  assert.equal(elements.get("c-shock-feedback").hidden, true);
  controls.syncDefibrillator(states[4]);
  assert.match(elements.get("c-shock-feedback").textContent, /Synchronized shock 200 J delivered/);
  assert.equal(elements.get("c-shock").disabled, true);
  assert.ok(modes.every(button => !button.disabled));
  clearTimeout(controls.shockFeedbackTimer);
});

test("stopping a TCI infusion resets target to null and clears is_tci in engine", async () => {
  const stubs = new Map();
  globalThis.document = {
    activeElement: null,
    getElementById: id => {
      if (!stubs.has(id)) {
        stubs.set(id, {
          value: "", disabled: false, hidden: false, checked: false,
          className: "", textContent: "", querySelectorAll: () => [],
          append() {}, getAttribute() { return null; }, setAttribute() {}, focus() {},
        });
      }
      return stubs.get(id);
    },
    createElement: () => {
      const children = new Map();
      return {
        className: "",
        hidden: false,
        contains: () => false,
        set innerHTML(_v) {
          children.set(".infusion-name", { textContent: "", title: "" });
          children.set(".infusion-adjust", { onclick: null, setAttribute() {} });
          children.set(".infusion-stop", { onclick: null, setAttribute() {} });
          children.set(".infusion-editor", { id: "", hidden: true, append() {} });
          children.set("output", { textContent: "" });
        },
        querySelector: sel => children.get(sel),
      };
    },
  };
  const sent = [];
  const controls = Object.create(Controls.prototype);
  controls.performAction = async (_btn, name, args) => {
    sent.push([name, args]);
    return {};
  };
  const w = {
    spec: { generic_name: "Propofol", name: "Propofol 10 mg/mL" },
    card: { open: false },
    form: {},
    mode: { value: "tci" },
    target: { value: "", disabled: false, focus() {} },
    rate: { value: "", disabled: false, focus() {} },
    editor: { pending: false, values: new Map(), cancel() {} },
  };
  controls.buildRunningInfusion("propofol", w);
  const stopBtn = w.runningRow.querySelector(".infusion-stop");
  controls.state = { drugs: { propofol: { is_tci: true } } };
  await stopBtn.onclick();
  assert.deepEqual(sent[0], ["drug_target", { key: "propofol", target: null }]);
  controls.state = { drugs: { propofol: { is_tci: false } } };
  await stopBtn.onclick();
  assert.deepEqual(sent[1], ["drug_rate", { key: "propofol", rate: 0 }]);

  const pyState = TCI_STOP_STATE;
  assert.deepEqual(pyState.slice(0, 3), [true, false, 0]);

  controls.weight = 70;
  controls.lipidMaximum = 840;
  controls.drugs = { propofol: w };
  controls.showBloodGases = () => {};
  controls.showClinicalFeedback = () => {};
  controls.maskSealEditor = { cancel() {} };
  controls.syncDefibrillator = () => {};
  controls.applyVentMode = () => {};
  controls.syncRhythm = () => {};
  controls.syncEventSection = () => {};
  controls.sync(pyState[3], 0);
  assert.equal(w.mode.value, "tci");
  assert.equal(w.target.disabled, false);
  assert.equal(w.rate.disabled, true);
  assert.equal(stubs.get("c-apl-state").textContent, "Standby", "APL stays available for presetting without an airway");
  assert.equal(stubs.get("c-bag-breath").disabled, true, "single breath disabled without airway");
  controls.sync({ ...pyState[3], airway: "Mask", bag_mask: false, vent: { ...pyState[3].vent, on: false } }, 0);
  assert.equal(stubs.get("c-apl-state").textContent, "Open", "APL applies during spontaneous breathing on mask");
  assert.equal(stubs.get("c-bag-breath").disabled, false, "single breath available on mask with vent and bagging off");
  assert.equal(stubs.get("c-bag-state").textContent, "Normal");
  controls.sync({ ...pyState[3], airway: "Mask", bag_mask: false, vent: { ...pyState[3].vent, on: true } }, 0);
  assert.equal(stubs.get("c-apl-state").textContent, "Standby", "the ventilator uses its own pressure setting");
  assert.equal(stubs.get("c-bag-breath").disabled, true, "single breath disabled while ventilator is on");
  controls.sync({ ...pyState[3], airway: "Mask", bag_mask: true, apl: 0, vent: { ...pyState[3].vent, on: false } }, 0);
  assert.equal(stubs.get("c-apl-state").textContent, "Open", "APL also limits bag ventilation");
  assert.equal(stubs.get("c-apl-state").className, "warn");
  assert.equal(stubs.get("c-bag-state").textContent, "No pressure");
  assert.equal(stubs.get("c-bag-breath").disabled, true, "single breath disabled during continuous bagging");
  controls.sync({
    ...pyState[3],
    airway: "ETT",
    bag_mask: true,
    apl: 70,
    o2_connected: false,
    o2_flush: false,
    reservoir: { fill: 1, pressure: 48, state: "high" },
    vent: { ...pyState[3].vent, on: false },
  }, 0);
  assert.equal(stubs.get("c-bag-state").textContent, "High · 48 cmH₂O");
  assert.equal(stubs.get("c-bag-state").className, "bad");
  assert.equal(stubs.get("c-o2-flush").disabled, true, "O2 flush disabled when O2 supply disconnected");
  controls.sync({
    ...pyState[3],
    airway: "Mask",
    bag_mask: false,
    o2_connected: true,
    o2_flush: true,
    reservoir: { fill: 0, pressure: 0, state: "empty" },
    vent: { ...pyState[3].vent, on: false },
  }, 0);
  assert.equal(stubs.get("c-bag-state").textContent, "Empty");
  assert.equal(stubs.get("c-o2-flush").disabled, false);
  assert.equal(stubs.get("c-o2-flush").textContent, "O₂ flushing…");

  // O2 fail-safe and 25% O2 guard cap delivered N2O in total FGF and flowmeter bar.
  for (const id of ["fgf-bar-o2", "fgf-bar-air", "fgf-bar-n2o"]) {
    const props = {};
    stubs.set(id, { style: { setProperty(k, v) { props[k] = v; } }, props, dataset: {} });
  }
  controls.sync({
    ...pyState[3],
    fgf: { o2: 6, air: 0, n2o: 4 },
    o2_connected: false,
  }, 0);
  assert.equal(stubs.get("c-total-fgf").textContent, "0.0 L/min");
  assert.equal(stubs.get("fgf-bar-n2o").props["--fill"], "0%");
  controls.sync({
    ...pyState[3],
    fgf: { o2: 1, air: 0, n2o: 6 },
    o2_connected: true,
  }, 0);
  assert.equal(stubs.get("c-total-fgf").textContent, "4.0 L/min");
  assert.equal(stubs.get("fgf-bar-n2o").props["--fill"], "20%");
});

test("defibrillator sync buttons reset per session and hemorrhage select preserves observed rates", () => {
  const pressed = new Map();
  const modes = [false, true].map(value => ({
    dataset: { value: String(value) },
    disabled: false,
    getAttribute(k) { return k === "aria-pressed" ? pressed.get(value) : null; },
    setAttribute(k, v) { if (k === "aria-pressed") pressed.set(value, v); },
  }));
  const elements = new Map([
    ["c-compressions", {}],
    ["c-charge", {}],
    ["c-shock", {}],
    ["c-shock-feedback", { hidden: false }],
    ["c-sync", { querySelectorAll: () => modes }],
  ]);
  globalThis.Option = class {
    constructor(text, value) { this.text = text; this.value = value; this.dataset = {}; }
  };
  const hemOptions = [new Option("500", "500"), new Option("1000", "1000")];
  elements.set("c-hem-rate", {
    value: "500",
    options: hemOptions,
    add(opt) { hemOptions.push(opt); },
    querySelector: () => hemOptions.find(o => o.dataset.observed === "true") ?? null,
  });
  globalThis.document = { getElementById: id => elements.get(id), activeElement: null };
  const controls = Object.create(Controls.prototype);
  controls.bindResuscitation();
  assert.equal(pressed.get(false), "true");
  assert.equal(pressed.get(true), "false");
  modes[1].onclick();
  assert.equal(controls.synchronized, true);
  controls.bindResuscitation();
  assert.equal(controls.synchronized, false);
  assert.equal(pressed.get(false), "true");
  assert.equal(pressed.get(true), "false");

  controls.syncHemorrhageRate(750);
  assert.equal(elements.get("c-hem-rate").value, "750");
  assert.equal(hemOptions.some(o => o.value === "750" && o.dataset.observed === "true"), true);

  const rhythmOptions = [new Option("Sinus rhythm", "Sinus rhythm")];
  for (const opt of rhythmOptions) opt.remove = () => rhythmOptions.splice(rhythmOptions.indexOf(opt), 1);
  globalThis.Option = class {
    constructor(text, value) {
      this.text = text;
      this.value = value;
      this.dataset = {};
      this.remove = () => rhythmOptions.splice(rhythmOptions.indexOf(this), 1);
    }
  };
  elements.set("c-rhythm", {
    value: "Sinus rhythm",
    options: rhythmOptions,
    add(opt) { rhythmOptions.push(opt); },
  });
  controls.syncRhythm("Agonal rhythm");
  assert.equal(elements.get("c-rhythm").value, "Agonal rhythm");
  assert.equal(rhythmOptions.some(o => o.value === "Agonal rhythm" && o.dataset.observed === "true"), true);
  // User manually picks Sinus rhythm in the dropdown before snapshot arrives.
  elements.get("c-rhythm").value = "Sinus rhythm";
  controls.syncRhythm("Sinus rhythm");
  assert.equal(rhythmOptions.some(o => o.dataset.observed === "true"), false);
});

test("applyVentMode disables hidden ventilator inputs so unused invalid values cannot block Apply", () => {
  const tvInput = { disabled: false };
  const psInput = { disabled: false };
  const rows = [
    { dataset: { vent: "tv" }, hidden: false, querySelectorAll: () => [tvInput] },
    { dataset: { vent: "p_support" }, hidden: false, querySelectorAll: () => [psInput] },
  ];
  const labels = new Map([
    ["c-rr-label", { textContent: "" }],
    ["c-pinsp-label", { textContent: "" }],
  ]);
  globalThis.document = {
    getElementById: id => labels.get(id),
    querySelectorAll: sel => (sel === "#c-vent-settings [data-vent]" ? rows : []),
  };
  const controls = Object.create(Controls.prototype);
  controls.ventEditor = { pending: false };
  controls.applyVentMode("CPAP");
  assert.equal(rows[0].hidden, true);
  assert.equal(tvInput.disabled, true);
  assert.equal(psInput.disabled, true);
  controls.applyVentMode("PSV");
  assert.equal(rows[0].hidden, true);
  assert.equal(tvInput.disabled, true);
  assert.equal(rows[1].hidden, false);
  assert.equal(psInput.disabled, false);
});

test("performAction does not re-enable shock after status becomes idle or session ends", async () => {
  const elements = new Map();
  for (const id of ["c-compressions", "c-charge", "c-shock", "c-shock-feedback", "c-defibrillator-status"]) {
    elements.set(id, { id, disabled: false, hidden: false, textContent: "" });
  }
  const modes = [false, true].map(value => ({
    dataset: { value: String(value) }, disabled: false,
    getAttribute() {}, setAttribute() {},
  }));
  elements.set("c-sync", { querySelectorAll: () => modes });
  globalThis.document = { getElementById: id => elements.get(id) };
  const controls = Object.create(Controls.prototype);
  controls.ended = false;
  controls.state = { defibrillator: DEFIB_STATES[2] };
  controls.send = async () => {
    controls.state = { defibrillator: DEFIB_STATES[0] };
    controls.syncDefibrillator(DEFIB_STATES[0]);
  };
  await controls.performAction(elements.get("c-shock"), "shock", { synchronized: false });
  assert.equal(elements.get("c-shock").disabled, true);

  const genericBtn = { id: "c-generic", disabled: false };
  controls.send = async () => {
    controls.ended = true;
    genericBtn.disabled = true;
  };
  await controls.performAction(genericBtn, "fluid", { kind: "crystalloid", volume_ml: 250 });
  assert.equal(genericBtn.disabled, true);
});

test("blood gas H/L flags match displayed rounded values and strict upper bounds", () => {
  const makeEl = (tag) => ({
    tag, className: "", textContent: "", children: [],
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
  });
  const tHead = makeEl("thead");
  const tBody = makeEl("tbody");
  const table = { tHead, tBodies: [tBody] };
  const elements = new Map([
    ["abg-pending", { hidden: false, textContent: "" }],
    ["abg-results", { hidden: false, querySelector: () => table }],
  ]);
  globalThis.document = {
    getElementById: (id) => elements.get(id),
    createElement: makeEl,
  };
  const controls = Object.create(Controls.prototype);
  controls.time = 120;
  controls.shownBloodGases = null;
  controls.bloodGases = [{
    drawn_at: 0, ready_at: 120,
    ph: 7.348, pa_co2: 45.4, pao2: 100, hco3: 24.0, base_excess: 0.0,
    lactate: 1.98, sodium: 140, potassium: 4.0, chloride: 104,
    ionized_calcium: 1.20, glucose: 68.4, sao2: 99.0, hb: 13.5, fio2: 0.5,
  }];
  controls.showBloodGases();
  const rowByName = new Map(tBody.children.map((tr) => [tr.children[0].textContent, tr.children[2]]));
  assert.equal(rowByName.get("pH").textContent, "7.35");
  assert.equal(rowByName.get("pH").className, "");
  assert.equal(rowByName.get("PaCO₂").textContent, "45");
  assert.equal(rowByName.get("PaCO₂").className, "");
  assert.equal(rowByName.get("Lactate").textContent, "2.0");
  assert.equal(rowByName.get("Lactate").className, "abg-high");
  assert.equal(rowByName.get("Lactate").children[0].textContent, "H");
  assert.equal(rowByName.get("Glucose").textContent, "68");
  assert.equal(rowByName.get("Glucose").className, "abg-low");
  assert.equal(rowByName.get("Glucose").children[0].textContent, "L");
});

test("defibrillator sync mode auto-resets to unsynchronized after shock delivery", () => {
  const pressed = new Map();
  const modes = [false, true].map(value => ({
    dataset: { value: String(value) },
    disabled: false,
    getAttribute(k) { return k === "aria-pressed" ? pressed.get(value) : null; },
    setAttribute(k, v) { if (k === "aria-pressed") pressed.set(value, v); },
  }));
  const badge = { hidden: true };
  const elements = new Map([
    ["c-compressions", {}],
    ["c-charge", { textContent: "" }],
    ["c-shock", { disabled: false }],
    ["c-shock-feedback", { hidden: true, textContent: "" }],
    ["c-defibrillator-status", { textContent: "" }],
    ["defib-sync-badge", badge],
    ["c-sync", { querySelectorAll: () => modes }],
  ]);
  globalThis.document = { getElementById: id => elements.get(id) ?? null };
  const controls = Object.create(Controls.prototype);
  controls.bindResuscitation();
  modes[1].onclick();
  assert.equal(controls.synchronized, true);
  assert.equal(badge.hidden, false);

  controls.syncDefibrillator({ status: "waiting_for_r", synchronized: true, charge_remaining: 0, last_shock: null });
  assert.equal(controls.synchronized, true);
  controls.syncDefibrillator({
    status: "idle",
    synchronized: false,
    charge_remaining: 0,
    last_shock: { time: 12.5, text: "Synchronized shock 200 J delivered" },
  });
  assert.equal(controls.synchronized, false);
  assert.equal(pressed.get(false), "true");
  assert.equal(pressed.get(true), "false");
  assert.equal(badge.hidden, true);
});

test("extracorporeal controls and site-tagged blood gas headers update cleanly", async () => {
  const makeEl = (tag = "div") => ({
    tag, value: "", disabled: false, hidden: false, open: false, checked: false, className: "", textContent: "",
    dataset: {}, children: [], attrs: {},
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    getAttribute(k) { return this.attrs[k] ?? null; },
    setAttribute(k, v) { this.attrs[k] = v; },
    closest: () => ({}),
    querySelectorAll: () => [],
  });
  const tHead = makeEl("thead");
  const tBody = makeEl("tbody");
  const table = { tHead, tBodies: [tBody] };
  const elements = new Map([
    ["ecmo-module", makeEl("details")],
    ["ecmo-summary", makeEl("output")],
    ["ecmo-start-panel", makeEl("div")],
    ["ecmo-active-panel", makeEl("div")],
    ["ecmo-readout", makeEl("p")],
    ["c-abg-site-row", makeEl("div")],
    ["c-abg-site", { ...makeEl("select"), value: "right_radial" }],
    ["c-abg", makeEl("button")],
    ["abg-pending", makeEl("p")],
    ["abg-results", { ...makeEl("div"), querySelector: () => table }],
    ["c-ecmo-flow", makeEl("input")],
    ["c-ecmo-sweep", makeEl("input")],
    ["c-ecmo-fio2", makeEl("input")],
    ["c-ecmo-water", makeEl("input")],
    ["c-ecmo-lv-vent", makeEl("input")],
    ["c-ecmo-sevo", makeEl("input")],
    ["c-ecmo-venous-clamp", makeEl("input")],
    ["c-ecmo-bg-strategy", makeEl("select")],
    ["ecmo-lv-vent-row", makeEl("div")],
    ["ecmo-sevo-row", makeEl("div")],
    ["ecmo-venous-row", makeEl("div")],
    ["ecmo-bg-row", makeEl("div")],
    ["ecmo-cpb-controls", makeEl("div")],
    ["c-ecmo-hc", makeEl("button")],
  ]);
  const eventSelectors = [];
  globalThis.Option = class { constructor(text, value) { this.text = text; this.value = value; } };
  globalThis.document = {
    activeElement: null,
    getElementById: (id) => {
      if (!elements.has(id)) elements.set(id, makeEl("div"));
      return elements.get(id);
    },
    createElement: makeEl,
    querySelectorAll: (sel) => {
      eventSelectors.push(sel);
      return sel === ".event-section[data-event]" ? [] : [elements.get("ecmo-module")];
    },
  };
  const sent = [];
  const controls = Object.create(Controls.prototype);
  controls.time = 120;
  controls.shownBloodGases = null;
  controls.bloodGases = [];
  controls.destroyed = false;
  controls.editSettings = () => ({ cancel() {} });
  controls.bindEvents({ disturbances: [], rhythms: [], patient: { gestational_age_weeks: 0 } });
  assert.deepEqual(eventSelectors, [".event-section[data-event]"]);
  assert.equal(controls.eventSections.size, 0);
  controls.performAction = async (_btn, name, args) => {
    sent.push([name, args]);
    return {
      blood_gas: {
        drawn_at: 60, ready_at: 120, site: args?.site ?? "arterial",
        ph: 7.38, pa_co2: 40, pao2: 65, hco3: 24, base_excess: 0,
        lactate: 1.5, sodium: 140, potassium: 4.0, chloride: 104,
        ionized_calcium: 1.2, sao2: 91.0, hb: 12.0, fio2: 0.5,
      },
    };
  };
  controls.bindLabs();
  elements.get("c-abg-site-row").hidden = false;
  elements.get("c-abg-site").value = "right_radial";
  await elements.get("c-abg").onclick();
  assert.deepEqual(sent[0], ["blood_gas", { site: "right_radial" }]);
  assert.equal(tHead.children[0].children[2].textContent, "1:00 (R rad)");

  controls.syncExtracorporeal({
    active: true, mode: "va_ecmo", target_flow: 4.0, flow: 4.0, sweep: 4.0, fio2: 100,
    water_target_c: 37.0, heater_cooler_on: true, lv_vent: 0.5,
    pre_so2: 72.0, reservoir_low: false,
  });
  assert.equal(elements.get("ecmo-module").open, true);
  assert.equal(elements.get("ecmo-start-panel").hidden, true);
  assert.equal(elements.get("ecmo-active-panel").hidden, false);
  assert.equal(elements.get("ecmo-lv-vent-row").hidden, false);
  assert.equal(elements.get("c-ecmo-lv-vent").disabled, false);
  assert.equal(elements.get("c-ecmo-sevo").disabled, true);
  assert.equal(elements.get("c-ecmo-venous-clamp").disabled, true);
  assert.equal(elements.get("c-ecmo-bg-strategy").disabled, true);
  assert.equal(elements.get("ecmo-cpb-controls").hidden, true);
  assert.equal(elements.get("c-abg-site-row").hidden, false);
  assert.match(elements.get("ecmo-readout").textContent, /VA ECMO 4\.00 L\/min · Sweep 4\.0 L\/min · FiO₂ 100% · Pre-O₂ SvO₂ 72%/);
  assert.doesNotMatch(elements.get("ecmo-readout").textContent, /R rad|Fem/);

  // CPB enables CPB-only controls and disables VA-only LV vent input
  controls.syncExtracorporeal({
    active: true, mode: "cpb", target_flow: 4.5, flow: 4.5, sweep: 3.0, fio2: 80,
    water_target_c: 37.0, heater_cooler_on: true, sevo: 1.5, venous_clamp: 100,
    blood_gas_strategy: "alpha_stat", reservoir_ml: 900, reservoir_low: false,
  });
  assert.equal(elements.get("c-ecmo-lv-vent").disabled, true);
  assert.equal(elements.get("c-ecmo-sevo").disabled, false);
  assert.equal(elements.get("c-ecmo-venous-clamp").disabled, false);
  assert.equal(elements.get("c-ecmo-bg-strategy").disabled, false);

  // Stopping support hides and resets ABG site selector back to arterial
  controls.syncExtracorporeal({ active: false, mode: "none" });
  assert.equal(elements.get("c-abg-site-row").hidden, true);
  assert.equal(elements.get("c-abg-site").value, "arterial");

  // ACT measurement display in Labs tab
  const actBody = makeEl("tbody");
  elements.set("c-act", makeEl("button"));
  elements.set("act-pending", makeEl("p"));
  elements.set("act-results", { ...makeEl("div"), querySelector: () => ({ tBodies: [actBody] }) });
  controls.acts = [];
  controls.shownActs = null;
  controls.performAction = async (_btn, name, args) => {
    sent.push([name, args]);
    return { act: { drawn_at: 60, ready_at: 120, act_s: 512 } };
  };
  controls.bindLabs();
  await elements.get("c-act").onclick();
  assert.equal(sent.at(-1)[0], "act");
  assert.equal(actBody.children.length, 1);
  assert.equal(actBody.children[0].children[1].textContent, "512");
  assert.equal(actBody.children[0].children[1].className, "abg-high");

  // Point-of-care glucose meter display and H/L flags in Labs tab
  const glucoseBody = makeEl("tbody");
  elements.set("c-glucose", makeEl("button"));
  elements.set("glucose-pending", makeEl("p"));
  elements.set("glucose-results", { ...makeEl("div"), querySelector: () => ({ tBodies: [glucoseBody] }) });
  controls.glucoses = [{ drawn_at: 10, ready_at: 20, glucose: 54 }];
  controls.shownGlucoses = null;
  controls.performAction = async (_btn, name, args) => {
    sent.push([name, args]);
    return { glucose: { drawn_at: 110, ready_at: 120, glucose: 215 } };
  };
  controls.bindLabs();
  await elements.get("c-glucose").onclick();
  assert.equal(sent.at(-1)[0], "glucose");
  assert.equal(glucoseBody.children.length, 2);
  assert.equal(glucoseBody.children[0].children[1].textContent, "215");
  assert.equal(glucoseBody.children[0].children[1].className, "abg-high");
  assert.equal(glucoseBody.children[0].children[1].children[0].textContent, "H");
  assert.equal(glucoseBody.children[1].children[1].textContent, "54");
  assert.equal(glucoseBody.children[1].children[1].className, "abg-low");
  assert.equal(glucoseBody.children[1].children[1].children[0].textContent, "L");
});

test("medications tab hosts D50W, D10W, and sodium bicarbonate while circulation has fluid and blood-product grid", async () => {
  const { readFileSync } = await import("node:fs");
  const html = readFileSync(new URL("../anasim/web_assets/index.html", import.meta.url), "utf8");
  const fluidButtons = [...html.matchAll(/data-fluid="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(fluidButtons, [
    "crystalloid", "crystalloid", "saline", "albumin", "d5w", "blood",
    "ffp", "platelets", "cryoprecipitate",
  ]);
  // Verify #c-lipid-bolus accepts fractional odd-weight defaults (e.g. 55 kg -> 82.5 mL).
  const lipidInputTag = html.match(/<input[^>]*id="c-lipid-bolus"[^>]*>/)?.[0] ?? "";
  assert.match(lipidInputTag, /step="any"/);

  const checkHtml5NumberValidity = (input) => {
    const val = Number(input.value);
    if (!Number.isFinite(val)) return false;
    if (input.min !== undefined && val < Number(input.min)) return false;
    if (input.max !== undefined && val > Number(input.max)) return false;
    if (input.step && input.step !== "any") {
      const base = input.min !== undefined ? Number(input.min) : 0;
      const step = Number(input.step);
      const steps = (val - base) / step;
      if (Math.abs(steps - Math.round(steps)) > 1e-9) return false;
    }
    return true;
  };
  const makeCard = (tag = "div") => {
    const bolusInput = {
      value: "", min: undefined, max: undefined, step: undefined,
      setAttribute() {},
      reportValidity() { return checkHtml5NumberValidity(this); },
    };
    const slots = new Map([
      [".drug-name", { textContent: "" }],
      [".drug-strength", { textContent: "" }],
      [".bolus-unit", { textContent: "" }],
      [".bolus-amount", bolusInput],
      [".bolus .btn", { onclick: null, disabled: false }],
      [".medication-feedback", { hidden: true, textContent: "" }],
    ]);
    return {
      tag, className: "", open: false, hidden: false, textContent: "", dataset: {}, children: [],
      set innerHTML(markup) {
        const tagMatch = markup.match(/<input[^>]*class="bolus-amount"[^>]*>/);
        if (tagMatch) {
          bolusInput.min = tagMatch[0].match(/min="([^"]+)"/)?.[1];
          bolusInput.max = tagMatch[0].match(/max="([^"]+)"/)?.[1];
          bolusInput.step = tagMatch[0].match(/step="([^"]+)"/)?.[1];
        }
      },
      append(...nodes) { this.children.push(...nodes); },
      replaceChildren(...nodes) { this.children = [...nodes]; },
      querySelector: (sel) => slots.get(sel) ?? { textContent: "", append() {} },
    };
  };
  const lipidCard = makeCard("details");
  lipidCard.open = true;
  const magnesiumCard = makeCard("details");
  magnesiumCard.open = true;
  const neuraxialDrawer = makeCard("details");
  const elements = new Map([
    ["drug-cards", makeCard("div")],
    ["lipid-controls", lipidCard],
    ["magnesium-controls", magnesiumCard],
    ["neuraxial-module", neuraxialDrawer],
    ["c-lipid-feedback", { hidden: true, textContent: "" }],
    ["c-magnesium-feedback", { hidden: true, textContent: "" }],
    ["running-infusion-list", makeCard("div")],
    ["running-infusions", { hidden: false }],
    ["drug-search", { value: "", oninput: null, focus() {} }],
    ["drug-search-clear", { hidden: false, onclick: null }],
    ["drug-search-empty", { hidden: false }],
  ]);
  globalThis.document = {
    getElementById: (id) => elements.get(id),
    createElement: makeCard,
    querySelectorAll: () => [],
  };
  const sent = [];
  const controls = Object.create(Controls.prototype);
  controls.performAction = async (_btn, name, args) => {
    sent.push([name, args]);
    return {};
  };
  const stubDrugs = [
    "propofol", "midazolam", "ketamine", "etomidate", "lidocaine", "amiodarone",
    "fentanyl", "remi", "hydromorphone", "morphine", "phenyl", "ephedrine", "nore",
    "epi", "vaso", "dobu", "milri", "atropine", "glyco", "esmolol", "labetalol",
    "roc", "succinylcholine", "neostigmine", "heparin", "protamine", "insulin",
    "dantrolene", "naloxone", "flumazenil", "methylene_blue",
  ].map((key) => ({
    key, generic_name: key, name: key, bolus_unit: "mg", default_bolus: 1,
    rate_unit: null, tci_unit: null,
  }));
  controls.buildDrugs(stubDrugs);
  assert.equal(lipidCard.open, false, "static lipid card resets closed on new session");
  assert.equal(magnesiumCard.open, false, "static magnesium card resets closed on new session");

  const anesthesia = controls.medicationGroups.find((g) => g.name === "Anesthesia and sedation");
  const endo = controls.medicationGroups.find((g) => g.name === "Endocrine and metabolic");
  const rescue = controls.medicationGroups.find((g) => g.name === "Rescue and antidotes");
  assert.equal(anesthesia.section.open, true, "core anesthesia group opens by default");
  assert.equal(endo.section.open, false, "specialty endocrine group starts collapsed");
  assert.equal(rescue.section.open, false, "rescue group starts collapsed");
  assert.deepEqual(endo.keys, ["insulin", "d50w", "d10w"]);
  assert.deepEqual(rescue.keys, [
    "dantrolene", "lipid", "calcium_chloride", "sodium_bicarbonate",
    "magnesium_sulfate", "naloxone", "flumazenil", "methylene_blue",
  ]);

  for (const [key, expectedCmd, expectedArgs, fractional] of [
    ["d50w", "fluid", { kind: "d50w", volume_ml: 50 }, 12.5],
    ["d10w", "fluid", { kind: "d10w", volume_ml: 100 }, 25.5],
    ["sodium_bicarbonate", "sodium_bicarbonate", { meq: 50 }, 25.5],
  ]) {
    const row = controls.medicationRows.get(key);
    assert.ok(row, `${key} card present`);
    const input = row.card.querySelector(".bolus-amount");
    const btn = row.card.querySelector(".bolus .btn");
    assert.equal(input.reportValidity(), true, `${key} default value passes HTML5 validation`);
    await btn.onclick();
    assert.deepEqual(sent.at(-1), [expectedCmd, expectedArgs]);
    input.value = String(fractional);
    assert.equal(input.reportValidity(), true, `${key} accepts fractional doses`);
    input.value = "0";
    assert.equal(input.reportValidity(), false, `${key} rejects zero`);
  }

  elements.get("drug-search").value = "hyperkalemia";
  controls.filterMedications();
  for (const k of ["calcium_chloride", "insulin", "d50w", "sodium_bicarbonate"]) {
    assert.equal(controls.medicationRows.get(k).card.hidden, false, `hyperkalemia search includes ${k}`);
  }
  elements.get("drug-search").value = "bicarb";
  controls.filterMedications();
  assert.equal(controls.medicationRows.get("sodium_bicarbonate").card.hidden, false);
  assert.equal(controls.medicationRows.get("d50w").card.hidden, true);
  assert.equal(neuraxialDrawer.hidden, true, "unrelated drug search hides neuraxial drawer");
  elements.get("drug-search").value = "spinal";
  controls.filterMedications();
  assert.equal(neuraxialDrawer.hidden, false, "neuraxial search keeps neuraxial drawer visible");
  assert.equal(neuraxialDrawer.open, true, "neuraxial-only match auto-opens the drawer");
  assert.equal(elements.get("drug-search-empty").hidden, true);
  elements.get("drug-search").value = "";
  controls.filterMedications();
  assert.equal(controls.medicationRows.get("d50w").card.hidden, false);
  assert.equal(neuraxialDrawer.hidden, false);
  assert.equal(neuraxialDrawer.open, false, "clearing search restores neuraxial collapsed state");
  assert.equal(rescue.section.open, false, "clearing search restores specialty group collapsed state");
});

test("airway tools, neuraxial block, crisis procedures, and dynamic position row bind and sync cleanly", async () => {
  const { readFileSync } = await import("node:fs");
  const html = readFileSync(new URL("../anasim/web_assets/index.html", import.meta.url), "utf8");
  assert.match(html, /data-value="SGA"/);
  for (const id of [
    "airway-tools-module", "neuraxial-module", "crisis-procedures-module",
    "c-difficult-airway", "c-pneumothorax", "c-pe", "c-vae", "c-high-spinal",
    "magnesium-controls", "c-last-crisis", "c-methb",
  ]) {
    assert.match(html, new RegExp(`id="${id}"`), `index.html contains #${id}`);
  }
  assert.match(html, /value="ropivacaine"/, "index.html includes ropivacaine neuraxial option");

  const makeEl = (extra = {}) => ({
    value: "", disabled: false, hidden: false, open: false, checked: false,
    className: "", textContent: "", dataset: {}, attrs: {},
    setAttribute(k, v) { this.attrs[k] = v; },
    getAttribute(k) { return this.attrs[k] ?? null; },
    querySelectorAll: () => [],
    ...extra,
  });
  const elements = new Map([
    ["airway-tools-module", makeEl({ open: false })],
    ["airway-tools-summary", makeEl({ hidden: true })],
    ["c-airway-technique", makeEl({ value: "vl_bougie" })],
    ["c-opa", makeEl()],
    ["c-two-hand", makeEl()],
    ["c-airway-help", makeEl()],
    ["c-fona", makeEl()],
    ["c-airway-view", makeEl({ hidden: true })],
    ["neuraxial-module", makeEl({ open: false })],
    ["neuraxial-summary", makeEl({ hidden: true })],
    ["c-spinal-drug", makeEl({ value: "bupivacaine" })],
    ["c-spinal-dose", makeEl({ value: "12.5" })],
    ["c-spinal-baricity", makeEl({ value: "hyperbaric" })],
    ["c-spinal-give", makeEl()],
    ["c-epidural-drug", makeEl({ value: "bupivacaine" })],
    ["c-epidural-vol", makeEl({ value: "10" })],
    ["c-epidural-conc", makeEl({ value: "0.5" })],
    ["c-epidural-epi", makeEl({ checked: true })],
    ["c-epidural-bolus", makeEl()],
    ["c-epidural-rate", makeEl({ value: "8" })],
    ["c-epidural-rate-apply", makeEl()],
    ["c-epidural-stop", makeEl({ hidden: true })],
    ["c-neuraxial-check", makeEl()],
    ["c-neuraxial-readout", makeEl({ hidden: true })],
    ["crisis-procedures-module", makeEl({ open: false })],
    ["crisis-proc-summary", makeEl({ hidden: true })],
    ["crisis-proc-feedback", makeEl({ hidden: true })],
    ["c-chest-decompress", makeEl()],
    ["c-vae-aspirate", makeEl()],
    ["c-pe-thrombolysis", makeEl()],
  ]);
  globalThis.document = {
    activeElement: null,
    getElementById: (id) => elements.get(id) ?? null,
  };
  const sent = [];
  const controls = Object.create(Controls.prototype);
  controls.destroyed = false;
  controls.feedbackTimers = new Map();
  controls.state = { airway_crisis: { oral_airway: false, two_hand_mask: false } };
  controls.send = async (name, args) => { sent.push([name, args]); return {}; };
  controls.performAction = async (_btn, name, args) => {
    sent.push([name, args]);
    if (name === "neuraxial_check_level") {
      return { neuraxial_check: { time: 90, note: "Sensory block to T6 (motor T9, Bromage 3)." } };
    }
    if (name === "chest_decompress") {
      return { procedure: { time: 45, text: "Chest decompression performed" } };
    }
    return {};
  };

  // Prior-session disabled state and feedback clear on re-bind.
  elements.get("c-airway-help").disabled = true;
  elements.get("c-neuraxial-readout").hidden = false;
  elements.get("c-neuraxial-readout").textContent = "Stale previous session";
  elements.get("c-epidural-epi").checked = true;
  elements.get("c-epidural-rate").value = "12";
  elements.get("crisis-proc-feedback").hidden = false;

  controls.bindAirwayTools();
  assert.equal(elements.get("c-airway-help").disabled, false);
  await elements.get("c-airway-technique").onchange();
  await elements.get("c-opa").onclick();
  await elements.get("c-two-hand").onclick();
  await elements.get("c-airway-help").onclick();
  await elements.get("c-fona").onclick();
  assert.deepEqual(sent.slice(0, 5), [
    ["airway_technique", { technique: "vl_bougie" }],
    ["oral_airway", { placed: true }],
    ["two_hand_mask", { active: true }],
    ["call_airway_help", undefined],
    ["perform_fona", undefined],
  ]);
  controls.syncAirwayTools({
    attempts: 1, last_view: "Grade III", technique: "vl_bougie",
    oral_airway: true, two_hand_mask: true, help_called: true,
  }, "Mask");
  assert.equal(elements.get("airway-tools-module").open, true, "drawer auto-opens after failed laryngoscopy");
  assert.match(elements.get("c-airway-view").textContent, /Attempts: 1 · Last view: Grade III/);
  assert.match(elements.get("airway-tools-summary").textContent, /VL\+BOUGIE · OPA · 2-hand · Help/);

  controls.bindNeuraxial();
  assert.equal(elements.get("c-neuraxial-readout").hidden, true);
  assert.equal(elements.get("c-epidural-epi").checked, false);
  assert.equal(elements.get("c-epidural-rate").value, "0");
  elements.get("c-spinal-drug").value = "lidocaine";
  elements.get("c-spinal-drug").onchange();
  assert.equal(elements.get("c-spinal-dose").value, "50");
  elements.get("c-epidural-epi").checked = true;
  elements.get("c-epidural-rate").value = "8";
  elements.get("c-epidural-rate").oninput();
  // Draft epidural rate survives snapshot sync until explicitly applied.
  controls.syncNeuraxial({ active: true, sensory_label: "T6", epidural_catheter: true, epidural_rate: 0 });
  assert.equal(elements.get("c-epidural-rate").value, "8");
  await elements.get("c-spinal-give").onclick();
  await elements.get("c-epidural-bolus").onclick();
  await elements.get("c-epidural-rate-apply").onclick();
  await elements.get("c-neuraxial-check").onclick();
  assert.deepEqual(sent.slice(5, 9), [
    ["neuraxial_spinal", { drug: "lidocaine", dose_mg: 50, baricity: "hyperbaric" }],
    ["neuraxial_epidural_bolus", { drug: "bupivacaine", volume_ml: 10, concentration_pct: 0.5, with_epinephrine: true }],
    ["neuraxial_epidural_rate", { ml_hr: 8, drug: "bupivacaine", concentration_pct: 0.125 }],
    ["neuraxial_check_level", undefined],
  ]);
  assert.equal(elements.get("c-neuraxial-readout").hidden, false);
  assert.match(elements.get("c-neuraxial-readout").textContent, /1:30 Sensory block to T6/);
  controls.syncNeuraxial({
    active: true, sensory_label: "T6", epidural_catheter: true, epidural_rate: 8,
    last_check: { time: 120, note: "Sensory block to T5 (motor T8, Bromage 3)." },
  });
  assert.equal(elements.get("neuraxial-summary").textContent, "Sensory T6 · 8 mL/hr");
  assert.equal(elements.get("c-epidural-stop").hidden, false);
  assert.match(elements.get("c-neuraxial-readout").textContent, /2:00 Sensory block to T5/);

  controls.bindCrisisProcedures();
  assert.equal(elements.get("crisis-proc-feedback").hidden, true);
  await elements.get("c-chest-decompress").onclick();
  assert.equal(elements.get("crisis-proc-feedback").hidden, false);
  assert.match(elements.get("crisis-proc-feedback").textContent, /0:45 Chest decompression performed/);
  controls.syncCrisisProcedures({ pneumothorax: { decompressed: true }, embolism: { thrombolysis: true } });
  assert.equal(elements.get("crisis-proc-summary").textContent, "Chest vented · Lysis running");
  clearTimeout(controls.crisisProcFeedbackTimer);
});

test("epidural lidocaine infusion updates concentration, VA ECMO exposes bypass alarm mode, and ACT rounds consistently", async () => {
  const elements = new Map();
  const makeEl = (extra = {}) => ({
    value: "", disabled: false, hidden: false, checked: false, open: false,
    className: "", textContent: "", dataset: {},
    attrs: {},
    setAttribute(k, v) { this.attrs[k] = v; },
    getAttribute(k) { return this.attrs[k]; },
    querySelectorAll: () => [],
    ...extra,
  });
  for (const id of [
    "neuraxial-module", "neuraxial-summary", "c-spinal-drug", "c-spinal-dose", "c-spinal-baricity",
    "c-spinal-give", "c-epidural-drug", "c-epidural-vol", "c-epidural-conc", "c-epidural-epi",
    "c-epidural-bolus", "c-epidural-rate", "c-epidural-rate-label", "c-epidural-rate-apply",
    "c-epidural-stop", "c-neuraxial-check", "c-neuraxial-readout",
    "ecmo-module", "ecmo-summary", "ecmo-start-panel", "ecmo-active-panel", "c-abg-site-row",
    "c-abg-site", "ecmo-lv-vent-row", "c-ecmo-lv-vent", "ecmo-sevo-row", "c-ecmo-sevo",
    "ecmo-venous-row", "c-ecmo-venous-clamp", "ecmo-bg-row", "c-ecmo-bg-strategy",
    "ecmo-cpb-controls", "c-ecmo-flow", "c-ecmo-sweep", "c-ecmo-fio2", "c-ecmo-water",
    "c-ecmo-hc", "c-cpb-cross-clamp", "c-cpb-cardioplegia", "c-cpb-alarm-mode", "ecmo-readout",
    "act-pending", "act-results",
  ]) {
    elements.set(id, makeEl());
  }
  elements.get("c-epidural-drug").value = "bupivacaine";
  elements.get("c-epidural-rate").value = "10";
  const tbody = { children: [], replaceChildren(...kids) { this.children = kids; } };
  elements.get("act-results").querySelector = () => ({ tBodies: [tbody] });
  globalThis.document = {
    activeElement: null,
    getElementById: id => elements.get(id),
    createElement: tag => ({ tag, scope: "", className: "", textContent: "", children: [], append(...kids) { this.children.push(...kids); } }),
  };

  const sent = [];
  const controls = Object.create(Controls.prototype);
  controls.destroyed = false;
  controls.feedbackTimers = new Map();
  controls.performAction = async (_btn, name, args) => { sent.push([name, args]); return {}; };
  controls.bindNeuraxial();
  elements.get("c-epidural-drug").value = "lidocaine";
  elements.get("c-epidural-drug").onchange();
  assert.equal(elements.get("c-epidural-conc").value, "2");
  assert.equal(elements.get("c-epidural-rate-label").textContent, "Epidural infusion (0.5%)");
  elements.get("c-epidural-rate").value = "10";
  await elements.get("c-epidural-rate-apply").onclick();
  assert.deepEqual(sent[0], ["neuraxial_epidural_rate", { ml_hr: 10, drug: "lidocaine", concentration_pct: 0.5 }]);

  // VA ECMO reveals bypass alarm mode toggle even though CPB-only controls remain hidden.
  controls.syncExtracorporeal({
    active: true, mode: "va_ecmo", flow: 4.0, target_flow: 4.0, sweep: 3.5, fio2: 100,
    water_target_c: 37, heater_cooler_on: true, lv_vent: 0, bypass_alarm_mode: true,
  });
  assert.equal(elements.get("ecmo-cpb-controls").hidden, true);
  assert.equal(elements.get("c-cpb-alarm-mode").hidden, false);
  assert.equal(elements.get("c-cpb-alarm-mode").textContent, "Bypass alarm mode: On");

  // ACT 150.4 rounds to 150 and must not be highlighted as > 150.
  controls.time = 100;
  controls.shownActs = 0;
  controls.acts = [{ drawn_at: 10, ready_at: 70, act_s: 150.4 }];
  controls.showActs();
  const row = tbody.children[0];
  assert.equal(row.children[1].textContent, "150");
  assert.equal(row.children[1].className, "");
});

test("pneumoperitoneum controls bind IAP selector and toggle, and sync stimulation badge", async () => {
  const { readFileSync } = await import("node:fs");
  const html = readFileSync(new URL("../anasim/web_assets/index.html", import.meta.url), "utf8");
  assert.match(html, /id="c-pneumo-iap"/);
  assert.match(html, /id="c-pneumoperitoneum"/);

  const elements = new Map();
  for (const id of [
    "c-o2-supply", "c-disturbance", "c-disturb", "c-obstruction", "c-bronchospasm",
    "c-ards-shunt", "c-auto-laryngo", "c-hem-rate", "c-hemorrhage", "c-rhythm",
    "c-position-row", "c-position", "c-anaphylaxis", "c-sepsis", "c-protamine-reaction",
    "c-difficult-airway", "c-arm-esophageal", "c-esophageal-now", "c-pneumothorax",
    "c-pneumoperitoneum", "c-pneumo-iap", "c-pe", "c-vae", "c-high-spinal", "c-mh",
  ]) {
    elements.set(id, {
      value: id === "c-pneumo-iap" ? "14" : "",
      disabled: false, hidden: false, checked: false, textContent: "",
      attrs: {}, children: [],
      setAttribute(k, v) { this.attrs[k] = v; },
      getAttribute(k) { return this.attrs[k]; },
      replaceChildren(...kids) { this.children = kids; },
      append(...kids) { this.children.push(...kids); },
      closest: () => null,
      querySelectorAll: () => [],
    });
  }
  globalThis.Option = function Option(text, value) { this.text = text; this.value = value; };
  globalThis.document = {
    getElementById: (id) => elements.get(id),
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  const sent = [];
  const controls = Object.create(Controls.prototype);
  controls.editSettings = () => ({ cancel() {} });
  controls.send = async (name, args) => { sent.push([name, args]); };
  controls.state = { pneumoperitoneum: { active: false, iap: 0 }, disturbance: { active: false } };
  controls.bindEvents({ disturbances: [], rhythms: ["SINUS"], patient: { gestational_age_weeks: 0 } });
  await elements.get("c-pneumoperitoneum").onclick();
  assert.deepEqual(sent[0], ["pneumoperitoneum", { active: true, iap_mmhg: 14 }]);
  controls.state.pneumoperitoneum = { active: true, iap: 14 };
  elements.get("c-pneumo-iap").value = "12";
  await elements.get("c-pneumo-iap").onchange();
  assert.deepEqual(sent[1], ["pneumoperitoneum", { active: true, iap_mmhg: 12 }]);
});

test("ecmoEditor submits extracorporeal_settings via SettingsEditor and syncNeuraxial preserves draft rate", async () => {
  class MockEl extends EventTarget {
    constructor(tag = "input", value = "") {
      super();
      this.tag = tag;
      this.type = tag === "input" ? "number" : tag;
      this.value = value;
      this.disabled = false;
      this.hidden = false;
      this.open = false;
      this.checked = false;
      this.textContent = "";
      this.className = "";
      this.attrs = {};
      this.dataset = {};
      this.children = [];
      this.classList = { toggle() {} };
    }
    setAttribute(k, v) { this.attrs[k] = v; }
    getAttribute(k) { return this.attrs[k] ?? null; }
    replaceChildren(...kids) { this.children = kids; }
    append(...kids) { this.children.push(...kids); }
    closest() { return null; }
    querySelectorAll() { return []; }
    reportValidity() { return true; }
    edit(val) {
      this.value = val;
      this.dispatchEvent(new Event("input"));
    }
  }
  const makeEl = (tag = "input", value = "") => new MockEl(tag, value);
  const elements = new Map([
    ["ecmo-module", makeEl("details")],
    ["ecmo-summary", makeEl("output")],
    ["ecmo-start-panel", makeEl("div")],
    ["ecmo-active-panel", makeEl("div")],
    ["ecmo-readout", makeEl("p")],
    ["c-ecmo-settings", makeEl("div")],
    ["c-ecmo-flow", makeEl("input", "4.0")],
    ["c-ecmo-sweep", makeEl("input", "3.0")],
    ["c-ecmo-fio2", makeEl("input", "80")],
    ["c-ecmo-water", makeEl("input", "37.0")],
    ["c-ecmo-lv-vent", makeEl("input", "0.5")],
    ["c-ecmo-sevo", makeEl("input", "1.5")],
    ["c-ecmo-venous-clamp", makeEl("input", "100")],
    ["c-ecmo-bg-strategy", makeEl("select", "alpha_stat")],
    ["c-ecmo-hc", makeEl("button")],
    ["c-cpb-cross-clamp", makeEl("button")],
    ["c-cpb-cardioplegia", makeEl("button")],
    ["c-cpb-alarm-mode", makeEl("button")],
    ["c-ecmo-stop", makeEl("button")],
    ["ecmo-lv-vent-row", makeEl("div")],
    ["ecmo-sevo-row", makeEl("div")],
    ["ecmo-venous-row", makeEl("div")],
    ["ecmo-bg-row", makeEl("div")],
    ["ecmo-cpb-controls", makeEl("div")],
    ["c-epidural-drug", makeEl("select", "bupivacaine")],
    ["c-epidural-conc", makeEl("input", "0.25")],
    ["c-epidural-vol", makeEl("input", "10")],
    ["c-epidural-epi", makeEl("input")],
    ["c-epidural-bolus", makeEl("button")],
    ["c-epidural-rate", makeEl("input", "8")],
    ["c-epidural-rate-label", makeEl("label")],
    ["c-epidural-rate-apply", makeEl("button")],
    ["c-epidural-stop", makeEl("button")],
    ["c-spinal-drug", makeEl("select", "bupivacaine")],
    ["c-spinal-dose", makeEl("input", "12.5")],
    ["c-spinal-baricity", makeEl("select", "hyperbaric")],
    ["c-spinal-give", makeEl("button")],
    ["c-neuraxial-check", makeEl("button")],
    ["c-neuraxial-readout", makeEl("p")],
    ["neuraxial-summary", makeEl("output")],
    ["neuraxial-module", makeEl("details")],
  ]);
  globalThis.document = {
    activeElement: null,
    getElementById: id => elements.get(id) ?? null,
    createElement: () => ({ children: [{}, {}], remove() {} }),
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  const sent = [];
  const controls = Object.create(Controls.prototype);
  controls.destroyed = false;
  controls.ended = false;
  controls.feedbackTimers = new Map();
  controls.settingEditors = [];
  controls.send = async (name, args) => { sent.push([name, args]); return true; };
  controls.performAction = async (_btn, name, args) => { sent.push([name, args]); return {}; };
  controls.bindExtracorporeal();
  const cpbState = {
    active: true, mode: "cpb", flow: 4.0, target_flow: 4.0, sweep: 3.0, fio2: 80,
    water_target_c: 37.0, heater_cooler_on: true, lv_vent: 0.0, sevo: 0.0,
    venous_clamp: 100, blood_gas_strategy: "alpha_stat", bypass_alarm_mode: false,
  };
  controls.state = { extracorporeal: cpbState };
  controls.syncExtracorporeal(cpbState);
  elements.get("c-ecmo-flow").edit("4.5");
  elements.get("c-ecmo-sweep").edit("3.5");
  elements.get("c-ecmo-fio2").edit("90");
  elements.get("c-ecmo-water").edit("34.0");
  elements.get("c-ecmo-sevo").edit("1.5");
  elements.get("c-ecmo-venous-clamp").edit("85");
  elements.get("c-ecmo-bg-strategy").edit("ph_stat");
  await controls.ecmoEditor.submit();
  assert.equal(sent.length, 1);
  assert.equal(sent[0][0], "extracorporeal_settings");
  assert.equal(sent[0][1].blood_flow, 4.5);
  assert.equal(sent[0][1].sweep_gas, 3.5);
  assert.equal(sent[0][1].fio2_percent, 90);
  assert.equal(sent[0][1].water_target_c, 34.0);
  assert.equal(sent[0][1].sweep_sevo, 1.5);
  assert.equal(sent[0][1].venous_clamp, 85);
  assert.equal(sent[0][1].blood_gas_strategy, "ph_stat");

  // VA ECMO lv_vent also submits through SettingsEditor.submit().
  const vaState = { ...cpbState, mode: "va_ecmo", lv_vent: 0.0 };
  controls.state = { extracorporeal: vaState };
  controls.syncExtracorporeal(vaState);
  elements.get("c-ecmo-lv-vent").edit("0.8");
  await controls.ecmoEditor.submit();
  assert.equal(sent.length, 2);
  assert.equal(sent[1][1].lv_vent, 0.8);
  controls.ecmoEditor.destroy();

  // syncNeuraxial preserves typed draft rate before placement and clears it immediately when neuraxial stops.
  controls.bindNeuraxial();
  elements.get("c-epidural-rate").value = "12";
  elements.get("c-epidural-rate").oninput();
  controls.syncNeuraxial({
    active: false, epidural_catheter: false, epidural_rate: 0.0,
    epidural_drug: "bupivacaine", epidural_conc: 0.125, mode: "none",
  });
  assert.equal(elements.get("c-epidural-rate").value, "12");
  controls.syncNeuraxial({
    active: true, epidural_catheter: true, epidural_rate: 8.0,
    epidural_drug: "bupivacaine", epidural_conc: 0.125, mode: "epidural",
  });
  assert.equal(elements.get("c-epidural-rate").value, "12");
  controls.syncNeuraxial({
    active: false, epidural_catheter: false, epidural_rate: 0.0,
    epidural_drug: "bupivacaine", epidural_conc: 0.125, mode: "none",
  });
  assert.equal(elements.get("c-epidural-rate").value, "0");
});

test("gas supply, pacemaker, and coagulation panel controls sync and submit", async () => {
  const makeEl = (value = "") => ({
    value, hidden: false, disabled: false, open: false, textContent: "", className: "",
    dataset: {}, attributes: {}, children: [],
    classList: { toggle() {} },
    addEventListener() {}, removeEventListener() {}, remove() {},
    getAttribute(n) { return this.attributes[n] ?? null; },
    setAttribute(n, v) { this.attributes[n] = v; },
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    querySelectorAll() { return []; },
    querySelector(sel) { return sel === "table" ? coagTable : null; },
  });
  const coagBody = makeEl();
  const coagTable = { tHead: makeEl(), tBodies: [coagBody] };
  const ids = [
    "gas-supply-module", "gas-supply-summary", "c-gas-supply-readout", "c-vent-drive",
    "c-o2-cyl-valve", "c-o2-cyl-replace", "c-air-cyl-valve", "c-air-cyl-replace",
    "c-n2o-cyl-valve", "c-n2o-cyl-replace",
    "pacemaker-module", "pacemaker-summary", "c-pace-settings", "c-pace-mode",
    "c-pace-route", "c-pace-rate", "c-pace-output", "c-pace-readout",
    "c-abg", "c-abg-site", "c-abg-site-row", "abg-pending", "abg-results",
    "c-act", "act-pending", "act-results",
    "c-coag-panel", "coag-pending", "coag-results",
    "c-glucose", "glucose-pending", "glucose-results",
  ];
  const elements = new Map(ids.map((id) => [id, makeEl()]));
  elements.get("c-vent-drive").value = "electric";
  elements.get("c-pace-mode").value = "vvi";
  elements.get("c-pace-route").value = "epicardial";
  elements.get("c-pace-rate").value = "80";
  elements.get("c-pace-output").value = "10";
  globalThis.document = {
    activeElement: null,
    getElementById: (id) => elements.get(id) ?? null,
    createElement: (tag) => ({
      tag, scope: "", className: "", textContent: "",
      children: tag === "div" ? [{}, {}] : [],
      append(...n) { this.children.push(...n); },
      remove() {},
    }),
    querySelectorAll: () => [],
  };
  const sent = [];
  const controls = Object.create(Controls.prototype);
  controls.destroyed = false;
  controls.ended = false;
  controls.time = 200;
  controls.bloodGases = [];
  controls.acts = [];
  controls.glucoses = [];
  controls.coagPanels = [];
  controls.settingEditors = [];
  controls.state = { gas_supply: { o2_cylinder_open: false, air_cylinder_open: false, n2o_cylinder_open: false } };
  controls.send = async (name, args) => { sent.push([name, args]); return true; };
  controls.performAction = async (_btn, name, args) => {
    sent.push([name, args]);
    if (name === "coag_panel") {
      return { coag_panel: { drawn_at: 60, ready_at: 180, inr: 1.8, fibrinogen_g_l: 0.95, platelets_10e9_l: 75 } };
    }
    return {};
  };

  controls.bindGasSupply();
  await elements.get("c-vent-drive").onchange();
  await elements.get("c-o2-cyl-valve").onclick();
  await elements.get("c-o2-cyl-replace").onclick();
  controls.syncGasSupply({
    o2_pipeline: false, o2_pipeline_psig: 0, o2_cylinder_open: true, o2_cylinder_psig: 1800,
    o2_cylinder_l: 620, o2_source: "cylinder", air_pipeline: true, air_pipeline_psig: 50,
    air_cylinder_open: false, n2o_pipeline: true, n2o_pipeline_psig: 50, n2o_cylinder_open: false,
    vent_drive_mode: "electric", vent_drive_available: true, vent_drive_l_min: 0,
  });
  assert.equal(elements.get("gas-supply-summary").textContent, "O₂ cyl");
  assert.match(elements.get("c-gas-supply-readout").textContent, /Cyl 1800 psig/);

  controls.bindPacemaker();
  await elements.get("c-pace-mode").onchange();
  await elements.get("c-pace-route").onchange();
  controls.syncPacemaker({
    mode: "vvi", route: "epicardial", rate: 80, output_ma: 10, capture: true,
    threshold_ma: 4, inhibited: false, async_competition: false,
  });
  assert.equal(elements.get("pacemaker-summary").textContent, "VVI 80/min · Capture");
  assert.match(elements.get("c-pace-readout").textContent, /capture/i);

  controls.bindLabs();
  await elements.get("c-coag-panel").onclick();
  assert.equal(coagBody.children.length, 1);
  assert.equal(coagBody.children[0].children[1].className, "abg-high");
  assert.equal(coagBody.children[0].children[2].className, "abg-low");
  assert.equal(coagBody.children[0].children[3].className, "abg-low");
  assert.ok(sent.some(([n, a]) => n === "vent_drive" && a.mode === "electric"));
  assert.ok(sent.some(([n, a]) => n === "gas_cylinder" && a.gas === "o2" && a.valve_open === true));
  assert.ok(sent.some(([n, a]) => n === "pacing" && a.mode === "vvi"));
  assert.ok(sent.some(([n]) => n === "coag_panel"));
});

test("pacemaker route limits, gas supply partial drop, coag cutoffs, and stale selects sync", () => {
  const makeEl = (value = "") => ({
    value, max: "", step: "", hidden: false, disabled: false, open: false, textContent: "", className: "",
    dataset: {}, attributes: {}, children: [], options: null,
    classList: { toggle() {} },
    addEventListener() {}, removeEventListener() {}, remove() {},
    getAttribute(n) { return this.attributes[n] ?? null; },
    setAttribute(n, v) { this.attributes[n] = v; },
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    querySelectorAll() { return []; },
    querySelector(sel) { return sel === "table" ? coagTable : null; },
  });
  const coagBody = makeEl();
  const coagTable = { tHead: makeEl(), tBodies: [coagBody] };
  const ids = [
    "gas-supply-module", "gas-supply-summary", "c-gas-supply-readout", "c-vent-drive",
    "c-o2-cyl-valve", "c-air-cyl-valve", "c-n2o-cyl-valve",
    "pacemaker-module", "pacemaker-summary", "c-pace-mode", "c-pace-route", "c-pace-rate",
    "c-pace-output", "c-pace-readout",
    "coag-pending", "coag-results",
    "c-prbc-age", "c-cpg-protocol", "c-cpg-route", "c-cpg-phase", "c-last-drug", "c-methb-agent",
  ];
  const elements = new Map(ids.map((id) => [id, makeEl()]));
  const paceMode = elements.get("c-pace-mode");
  paceMode.options = ["off", "vvi", "voo", "aai", "ddd", "doo"].map((v) => ({ value: v, disabled: false }));
  globalThis.document = {
    activeElement: null,
    getElementById: (id) => elements.get(id) ?? null,
    createElement: (tag) => ({
      tag, scope: "", className: "", textContent: "",
      children: tag === "div" ? [{}, {}] : [],
      append(...n) { this.children.push(...n); },
      remove() {},
    }),
    querySelectorAll: () => [],
  };
  const controls = Object.create(Controls.prototype);
  controls.time = 300;
  controls.coagPanels = [];

  // 1. Transcutaneous pacing disables atrial/dual-chamber modes and scales output to 200 mA / step 5.
  controls.syncPacemaker({
    mode: "vvi", route: "transcutaneous", rate: 75, output_ma: 80, capture: true,
    threshold_ma: 55, inhibited: false, async_competition: false,
  });
  assert.equal(elements.get("c-pace-output").max, "200");
  assert.equal(elements.get("c-pace-output").step, "5");
  for (const opt of paceMode.options) {
    assert.equal(opt.disabled, ["aai", "ddd", "doo"].includes(opt.value));
  }
  controls.syncPacemaker({
    mode: "ddd", route: "epicardial", rate: 80, output_ma: 10, capture: true,
    threshold_ma: 4, inhibited: false, async_competition: false,
  });
  assert.equal(elements.get("c-pace-output").max, "25");
  assert.equal(elements.get("c-pace-output").step, "0.5");
  assert.ok(paceMode.options.every((opt) => !opt.disabled));

  // 2. Partial O2 pipeline drop (<25 psig) flags summary & Air/N2O cylinder pressures appear in readout.
  controls.syncGasSupply({
    o2_pipeline: true, o2_pipeline_psig: 18, o2_cylinder_open: false, o2_cylinder_psig: 1900,
    o2_cylinder_l: 620, o2_source: "none", o2_available: false,
    air_pipeline: false, air_pipeline_psig: 0, air_cylinder_open: true, air_cylinder_psig: 1500,
    air_source: "cylinder", air_available: true,
    n2o_pipeline: false, n2o_pipeline_psig: 0, n2o_cylinder_open: true, n2o_cylinder_psig: 745,
    n2o_source: "cylinder", n2o_available: true,
    vent_drive_mode: "o2_only", vent_drive_available: false, vent_drive_l_min: 0,
  });
  assert.match(elements.get("gas-supply-summary").textContent, /O₂ lost/);
  assert.match(elements.get("gas-supply-summary").textContent, /Air cyl/);
  assert.match(elements.get("gas-supply-summary").textContent, /N₂O cyl/);
  assert.match(elements.get("c-gas-supply-readout").textContent, /Air 0 \/ cyl 1500 psig/);
  assert.match(elements.get("c-gas-supply-readout").textContent, /N₂O 0 \/ cyl 745 psig/);

  // 3. Coagulation panel highlight cutoffs align with caption (INR 0.9-1.2, Fib 2.0-4.0, Plt 150-400).
  controls.coagPanels = [
    { drawn_at: 0, ready_at: 120, inr: 1.25, fibrinogen_g_l: 1.8, platelets_10e9_l: 140 },
    { drawn_at: 60, ready_at: 180, inr: 1.10, fibrinogen_g_l: 2.5, platelets_10e9_l: 220 },
  ];
  controls.showCoagPanels();
  assert.equal(coagBody.children.length, 2);
  // Most recent row (normal) has no high/low classes; abnormal row flags all three.
  const [normalRow, abnormalRow] = coagBody.children;
  assert.equal(normalRow.children[1].className, "");
  assert.equal(normalRow.children[2].className, "");
  assert.equal(normalRow.children[3].className, "");
  assert.equal(abnormalRow.children[1].className, "abg-high");
  assert.equal(abnormalRow.children[2].className, "abg-low");
  assert.equal(abnormalRow.children[3].className, "abg-low");
});
