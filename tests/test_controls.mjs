import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { CasePanel } from "../anasim/web_assets/case.js";
import { Controls, rotemAmplitudeAt, rotemChannelProgress } from "../anasim/web_assets/controls.js";
import { MockElement, collectElementsById, createIndexDocument, resolvePython } from "./dom_harness.mjs";

const { info: BASE_INFO, controls: BASE_CONTROLS, defibStates: DEFIB_STATES, rotemCases: ROTEM_CASES } = JSON.parse(
  execFileSync(resolvePython(), ["-B", "-c", `
import json
from anasim.physiology.coagulation import ROTEMChannelResult
from anasim.web import WebSession
s = WebSession(dict(age=40, weight=70, height=170, sex="male", mode="awake", tci_enabled=True))
info = json.loads(s.info())
base_controls = s.snapshot()["controls"]
defib_states = []
def save(): defib_states.append(s.snapshot()["controls"]["defibrillator"])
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
cases = [
    dict(name="normal", ct_s=58.0, cft_s=85.0, alpha_deg=72.0, a5_mm=48.0, a10_mm=56.0, mcf_mm=64.0, li30_pct=99.0, ml_pct=3.0, tau_s=210.0),
    dict(name="hyperfibrinolysis", ct_s=80.0, cft_s=150.0, alpha_deg=60.0, a5_mm=34.0, a10_mm=43.0, mcf_mm=50.0, li30_pct=45.0, ml_pct=75.0, tau_s=260.0),
    dict(name="prolonged_ct", ct_s=950.0, cft_s=240.0, alpha_deg=50.0, a5_mm=22.0, a10_mm=30.0, mcf_mm=42.0, li30_pct=60.0, ml_pct=55.0, tau_s=310.0),
    dict(name="slow_clot", ct_s=120.0, cft_s=480.0, alpha_deg=35.0, a5_mm=15.0, a10_mm=24.0, mcf_mm=38.0, li30_pct=92.0, ml_pct=18.0, tau_s=520.0),
]
times = [0, 300, 600, 1200, 1800, 1980, 2100, 2700]
rotem_cases = []
for c in cases:
    ch = ROTEMChannelResult(
        ct_s=c["ct_s"], cft_s=c["cft_s"], alpha_deg=c["alpha_deg"],
        a5_mm=c["a5_mm"], a10_mm=c["a10_mm"], mcf_mm=c["mcf_mm"],
        li30_pct=c["li30_pct"], ml_pct=c["ml_pct"], tau_s=c["tau_s"],
    )
    samples = []
    for t in times:
        amp = ch.amplitude_at(float(t))
        prog = ch.progress_at(float(t))
        samples.append(dict(t=t, amp=amp, mcf_mm=prog["mcf_mm"], ml_pct=prog["ml_pct"]))
    rotem_cases.append(dict(ch=c, samples=samples))
print(json.dumps({"info": info, "controls": base_controls, "defibStates": defib_states, "rotemCases": rotem_cases}))
`], { cwd: new URL("..", import.meta.url), encoding: "utf8" }),
);

function makeInfo(overrides = {}) {
  const base = structuredClone(BASE_INFO);
  return {
    ...base,
    ...overrides,
    patient: { ...base.patient, ...overrides.patient },
  };
}

function makeState(overrides = {}) {
  const base = structuredClone(BASE_CONTROLS);
  if (
    ("fgf" in overrides || "o2_connected" in overrides || "gas_supply" in overrides)
    && !("fgf_delivered" in overrides)
  ) {
    delete base.fgf_delivered;
  }
  for (const [k, v] of Object.entries(overrides)) {
    if (v && typeof v === "object" && !Array.isArray(v) && base[k] && typeof base[k] === "object") {
      base[k] = { ...base[k], ...v };
    } else {
      base[k] = v;
    }
  }
  return base;
}

function setupIndexDoc(t, { autoCleanup = true } = {}) {
  const { root, elements } = createIndexDocument();
  const doc = {
    activeElement: null,
    getElementById: (id) => elements.get(id) ?? collectElementsById(root).get(id) ?? null,
    querySelector: (sel) => root.querySelector(sel),
    querySelectorAll: (sel) => root.querySelectorAll(sel),
    createElement: (tag) => new MockElement(tag),
    createElementNS: (_ns, tag) => new MockElement(tag),
  };
  class MockOption extends MockElement {
    constructor(text = "", value = text) {
      super("option");
      this.textContent = String(text);
      this._value = String(value);
    }
  }
  const prevDoc = globalThis.document;
  const prevOption = globalThis.Option;
  globalThis.document = doc;
  globalThis.Option = MockOption;
  const cleanup = () => {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
    if (prevOption === undefined) delete globalThis.Option;
    else globalThis.Option = prevOption;
  };
  if (autoCleanup) t.after(cleanup);
  return { doc, $: (id) => doc.getElementById(id), cleanup };
}

function setupControls(t, { info = {}, send } = {}) {
  const { doc, $, cleanup } = setupIndexDoc(t, { autoCleanup: false });
  const sent = [];
  const sendFn = send
    ? async (name, args) => { sent.push([name, args]); return send(name, args); }
    : async (name, args) => { sent.push([name, args]); return {}; };
  const controls = new Controls(makeInfo(info), sendFn);
  let disposed = false;
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    controls.destroy();
    cleanup();
  };
  t.after(dispose);
  return { controls, $, sent, document: doc, dispose };
}

test("lipid and fluid controls submit doses and reset on re-bind", async (t) => {
  const { controls, $, sent, document } = setupControls(t, {
    info: { patient: { weight: 60 } },
    send: async (_name, args) => ({
      fluid: { text: `${args?.volume_ml ?? 0} mL started` },
    }),
  });
  assert.equal($("c-lipid-bolus").value, "90");
  assert.equal($("c-lipid-bolus").step, "any");

  await $("c-lipid-give").onclick();
  assert.deepEqual(sent[0], ["fluid", { kind: "lipid", volume_ml: 90 }]);
  assert.equal($("c-lipid-feedback").hidden, false);
  assert.match($("c-lipid-feedback").textContent, /90 mL/);

  await $("c-lipid-stop").onclick();
  assert.deepEqual(sent[1], ["lipid_rate", { ml_min: 0 }]);

  // Blood receipts render in #blood-feedback and crystalloid receipts render in #fluid-feedback.
  const bloodBtn = document.querySelector('[data-fluid="blood"]');
  await bloodBtn.onclick();
  assert.deepEqual(sent[2], ["fluid", { kind: "blood", volume_ml: 300 }]);
  assert.equal($("blood-feedback").hidden, false);
  assert.match($("blood-feedback").textContent, /300 mL/);
  const plBtn = document.querySelector('[data-fluid="plasmalyte"]');
  await plBtn.onclick();
  assert.deepEqual(sent[3], ["fluid", { kind: "plasmalyte", volume_ml: 500 }]);
  assert.equal($("fluid-feedback").hidden, false);
  assert.match($("fluid-feedback").textContent, /500 mL/);

  controls.bindFluids(55);
  assert.equal($("c-lipid-bolus").value, "82.5");
  controls.bindFluids(80);
  assert.equal($("c-lipid-bolus").value, "100");
  assert.equal($("c-lipid-feedback").hidden, true);
  assert.equal($("blood-feedback").hidden, true);

  await bloodBtn.onclick();
  assert.deepEqual(sent[4], ["fluid", { kind: "blood", volume_ml: 300 }]);
});

test("defibrillator lifecycle, sync-mode auto-reset, and session re-bind", async (t) => {
  const { controls, $, sent } = setupControls(t);
  const modes = [...$("c-sync").querySelectorAll("button")];
  const [unsyncBtn, syncBtn] = modes;

  controls.state = { defibrillator: DEFIB_STATES[0] };
  controls.syncDefibrillator(DEFIB_STATES[0]);
  assert.equal($("c-shock").disabled, true);
  assert.equal(unsyncBtn.getAttribute("aria-pressed"), "true");
  assert.equal(syncBtn.getAttribute("aria-pressed"), "false");
  assert.equal($("defib-sync-badge").hidden, true);

  await $("c-charge").onclick();
  assert.deepEqual(sent.at(-1), ["charge_defibrillator", undefined]);

  controls.state = { defibrillator: DEFIB_STATES[1] };
  controls.syncDefibrillator(DEFIB_STATES[1]);
  assert.match($("c-defibrillator-status").textContent, /Charging/);
  controls.syncDefibrillator({ ...DEFIB_STATES[1], charge_remaining: 5 + 1e-12 });
  assert.match($("c-defibrillator-status").textContent, /5 s/);
  assert.equal($("c-shock").disabled, true);
  await $("c-charge").onclick();
  assert.deepEqual(sent.at(-1), ["disarm_defibrillator", undefined]);

  controls.syncDefibrillator(DEFIB_STATES[2]);
  assert.equal($("c-shock").disabled, false);

  syncBtn.onclick();
  assert.equal(controls.synchronized, true);
  assert.equal($("defib-sync-badge").hidden, false);

  // Pending R wave locks sync toggles and keeps shock disabled even if client state differed.
  controls.synchronized = false;
  controls.syncDefibrillator(DEFIB_STATES[3]);
  assert.equal(controls.synchronized, true);
  assert.equal($("c-shock").disabled, true);
  assert.ok(modes.every((btn) => btn.disabled));
  assert.equal($("c-shock-feedback").hidden, true);

  // Delivery posts receipt, unlocks sync toggles, and auto-resets back to unsynchronized.
  controls.syncDefibrillator(DEFIB_STATES[4]);
  assert.equal($("c-shock-feedback").hidden, false);
  assert.match($("c-shock-feedback").textContent, /Synchronized shock 200 J/);
  assert.equal($("c-shock").disabled, true);
  assert.ok(modes.every((btn) => !btn.disabled));
  assert.equal(controls.synchronized, false);
  assert.equal(unsyncBtn.getAttribute("aria-pressed"), "true");
  assert.equal(syncBtn.getAttribute("aria-pressed"), "false");
  assert.equal($("defib-sync-badge").hidden, true);

  // Re-binding a new session resets synchronized mode and button states.
  syncBtn.onclick();
  assert.equal(controls.synchronized, true);
  controls.bindResuscitation();
  assert.equal(controls.synchronized, false);
  assert.equal(unsyncBtn.getAttribute("aria-pressed"), "true");
  assert.equal(syncBtn.getAttribute("aria-pressed"), "false");
  assert.equal($("defib-sync-badge").hidden, true);
});

test("performAction preserves disabled state after defibrillator disarm or session end", async (t) => {
  const { controls, $ } = setupControls(t);
  const shockBtn = $("c-shock");
  controls.state = { defibrillator: DEFIB_STATES[2] };
  controls.syncDefibrillator(DEFIB_STATES[2]);
  assert.equal(shockBtn.disabled, false);

  let sendCalls = 0;
  controls.send = async () => {
    sendCalls += 1;
    controls.state = { defibrillator: DEFIB_STATES[0] };
    controls.syncDefibrillator(DEFIB_STATES[0]);
  };
  await controls.performAction(shockBtn, "shock", { synchronized: false });
  assert.equal(sendCalls, 1);
  assert.equal(shockBtn.disabled, true);

  // Already-disabled button is ignored without invoking send.
  await controls.performAction(shockBtn, "shock", { synchronized: false });
  assert.equal(sendCalls, 1);

  const actBtn = $("c-act");
  controls.send = async () => {
    controls.ended = true;
    actBtn.disabled = true;
  };
  await controls.performAction(actBtn, "act");
  assert.equal(actBtn.disabled, true);
});

test("stopping a running infusion sends target null for TCI and rate 0 for manual mode", async (t) => {
  const { controls, sent } = setupControls(t);
  const propofol = controls.drugs.propofol;
  const stopBtn = propofol.runningRow.querySelector(".infusion-stop");

  controls.state = makeState({ drugs: { ...BASE_CONTROLS.drugs, propofol: { rate: 100, target: 3, is_tci: true } } });
  await stopBtn.onclick();
  assert.deepEqual(sent[0], ["drug_target", { key: "propofol", target: null }]);

  controls.state = makeState({ drugs: { ...BASE_CONTROLS.drugs, propofol: { rate: 100, target: 0, is_tci: false } } });
  await stopBtn.onclick();
  assert.deepEqual(sent[1], ["drug_rate", { key: "propofol", rate: 0 }]);

  // Idle TCI mode selection stays in TCI after stopping so the user can enter a new target.
  propofol.mode.value = "tci";
  controls.sync(makeState(), 0);
  assert.equal(propofol.mode.value, "tci");
  assert.equal(propofol.target.disabled, false);
  assert.equal(propofol.rate.disabled, true);
});

test("machine sync gates APL, reservoir bag, O2 flush, and FGF O2 fail-safe / 25% guard", (t) => {
  const { controls, $ } = setupControls(t);

  controls.sync(makeState({ airway: "None", bag_mask: false, vent: { on: false } }), 0);
  assert.equal($("c-apl-state").textContent, "Standby");
  assert.equal($("c-bag-breath").disabled, true);

  controls.sync(makeState({ airway: "Mask", bag_mask: false, apl: 0, vent: { on: false } }), 0);
  assert.equal($("c-apl-state").textContent, "Open");
  assert.equal($("c-bag-breath").disabled, true);
  assert.equal($("c-bag-state").textContent, "Normal");

  controls.sync(makeState({ airway: "Mask", bag_mask: false, apl: 20, vent: { on: false } }), 0);
  assert.equal($("c-bag-breath").disabled, false);

  // Manual breath stays disabled below deliverable APL, mask seal, or tidal volume floors.
  controls.sync(makeState({ airway: "Mask", mask_seal: 100, bag_mask: false, apl: 0.2, vent: { on: false } }), 0);
  assert.equal($("c-bag-breath").disabled, true);
  controls.sync(makeState({ airway: "Mask", mask_seal: 0, bag_mask: false, apl: 20, vent: { on: false } }), 0);
  assert.equal($("c-bag-breath").disabled, true);
  controls.sync(makeState({ airway: "Mask", mask_seal: 100, bag_mask: false, apl: 20, bag: { rr: 12, tv: 10 }, vent: { on: false } }), 0);
  assert.equal($("c-bag-breath").disabled, true);

  controls.sync(makeState({ airway: "Mask", bag_mask: false, vent: { on: true } }), 0);
  assert.equal($("c-apl-state").textContent, "Standby");
  assert.equal($("c-bag-breath").disabled, true);

  controls.sync(makeState({ airway: "Mask", bag_mask: true, apl: 0, vent: { on: false } }), 0);
  assert.equal($("c-apl-state").textContent, "Open");
  assert.equal($("c-apl-state").className, "warn");
  assert.equal($("c-bag-state").textContent, "No pressure");
  assert.equal($("c-bag-breath").disabled, true);

  controls.sync(makeState({
    airway: "ETT", bag_mask: true, apl: 70, o2_connected: false, o2_flush: false,
    reservoir: { fill: 1, pressure: 48, state: "high" }, vent: { on: false },
  }), 0);
  assert.match($("c-bag-state").textContent, /High.*48/);
  assert.equal($("c-bag-state").className, "bad");
  assert.equal($("c-o2-flush").disabled, true);

  controls.sync(makeState({
    airway: "Mask", bag_mask: false, o2_connected: true, o2_flush: true,
    reservoir: { fill: 0, pressure: 0, state: "empty" }, vent: { on: false },
  }), 0);
  assert.equal($("c-bag-state").textContent, "Empty");
  assert.equal($("c-o2-flush").disabled, false);
  assert.equal($("c-o2-flush").getAttribute("aria-pressed"), "true");

  // O2 fail-safe cuts N2O when O2 is disconnected; 25% O2 guard caps delivered N2O at 3x O2.
  controls.sync(makeState({ fgf: { o2: 6, air: 0, n2o: 4 }, o2_connected: false }), 0);
  assert.equal($("c-total-fgf").textContent, "0.0 L/min");
  assert.equal($("fgf-bar-n2o").style.getPropertyValue("--fill"), "0%");

  controls.sync(makeState({ fgf: { o2: 1, air: 0, n2o: 6 }, o2_connected: true }), 0);
  assert.equal($("c-total-fgf").textContent, "4.0 L/min");
  assert.equal($("fgf-bar-n2o").style.getPropertyValue("--fill"), "20%");
});

test("applyVentMode hides and disables unused ventilator inputs", (t) => {
  const { controls, $, document } = setupControls(t);
  const tvRow = document.querySelector('#c-vent-settings [data-vent="tv"]');
  const psRow = document.querySelector('#c-vent-settings [data-vent="p_support"]');

  controls.applyVentMode("CPAP");
  assert.equal(tvRow.hidden, true);
  assert.equal($("c-tv").disabled, true);
  assert.equal(psRow.hidden, true);
  assert.equal($("c-psupport").disabled, true);

  controls.applyVentMode("PSV");
  assert.equal(tvRow.hidden, true);
  assert.equal($("c-tv").disabled, true);
  assert.equal(psRow.hidden, false);
  assert.equal($("c-psupport").disabled, false);
  assert.match($("c-rr-label").textContent, /Backup/);
});

test("medications tab builds specialty bolus cards and filters/restores groups and neuraxial drawer", async (t) => {
  const { controls, $, sent } = setupControls(t);

  // Re-building drugs closes previously opened static cards.
  $("lipid-controls").open = true;
  $("magnesium-controls").open = true;
  controls.buildDrugs(BASE_INFO.drugs);
  assert.equal($("lipid-controls").open, false);
  assert.equal($("magnesium-controls").open, false);

  for (const [key, cmd, defaultArgs, fractional, fractionalArgs] of [
    ["d50w", "fluid", { kind: "d50w", volume_ml: 50 }, "12.5", { kind: "d50w", volume_ml: 12.5 }],
    ["d10w", "fluid", { kind: "d10w", volume_ml: 100 }, "25.5", { kind: "d10w", volume_ml: 25.5 }],
    ["sodium_bicarbonate", "sodium_bicarbonate", { meq: 50 }, "25.5", { meq: 25.5 }],
  ]) {
    const row = controls.medicationRows.get(key);
    assert.ok(row, `${key} card exists`);
    const input = row.card.querySelector(".bolus-amount");
    const btn = row.card.querySelector(".bolus .btn");
    assert.equal(input.step, "any");
    assert.ok(Number(input.min) > 0);
    await btn.onclick();
    assert.deepEqual(sent.at(-1), [cmd, defaultArgs]);
    input.value = fractional;
    await btn.onclick();
    assert.deepEqual(sent.at(-1), [cmd, fractionalArgs]);
  }

  assert.ok(controls.medicationRows.has("albuterol"));
  await controls.medicationRows.get("albuterol").card.querySelector("button").onclick();
  assert.deepEqual(sent.at(-1), ["albuterol", { puffs: 4 }]);

  const rescueGroup = controls.medicationGroups.find((g) => g.keys.includes("sodium_bicarbonate"));
  assert.equal(rescueGroup.section.open, false);

  $("drug-search").value = "hyperkalemia";
  controls.filterMedications();
  for (const k of ["calcium_chloride", "insulin", "d50w", "sodium_bicarbonate"]) {
    assert.equal(controls.medicationRows.get(k).card.hidden, false);
  }
  assert.equal(rescueGroup.section.open, true);

  $("drug-search").value = "bicarb";
  controls.filterMedications();
  assert.equal(controls.medicationRows.get("sodium_bicarbonate").card.hidden, false);
  assert.equal(controls.medicationRows.get("d50w").card.hidden, true);
  assert.equal($("neuraxial-module").hidden, true);

  $("drug-search").value = "spinal";
  controls.filterMedications();
  assert.equal($("neuraxial-module").hidden, false);
  assert.equal($("neuraxial-module").open, true);
  assert.equal($("drug-search-empty").hidden, true);

  $("drug-search").value = "";
  controls.filterMedications();
  assert.equal(controls.medicationRows.get("d50w").card.hidden, false);
  assert.equal($("neuraxial-module").hidden, false);
  assert.equal($("neuraxial-module").open, false);
  assert.equal(rescueGroup.section.open, false);
});

test("every control section is available from the start, and starting the ventilator folds manual ventilation", (t) => {
  const { controls, $ } = setupControls(t);
  for (const id of [
    "ecmo-module", "neuraxial-module", "gas-supply-module", "crisis-procedures-module", "pacemaker-module",
    "c-act", "c-coag-panel", "c-rotem", "c-exam-neuraxial",
  ]) {
    assert.equal(Boolean($(id).hidden), false, `${id} is shown`);
  }
  const epicardial = Array.from($("c-pace-route").options).find((option) => option.value === "epicardial");
  assert.equal(Boolean(epicardial.disabled), false);

  controls.sync(makeState({ vent: { ...BASE_CONTROLS.vent, on: false } }), 10);
  assert.equal($("manual-vent-module").open, true);
  assert.equal($("manual-vent-summary").hidden, true);
  controls.sync(makeState({ vent: { ...BASE_CONTROLS.vent, on: true } }), 20);
  assert.equal($("manual-vent-module").open, false);
  // Async <details> toggle after folding must not reveal a normal/standby summary.
  $("manual-vent-module").ontoggle?.();
  assert.equal($("manual-vent-summary").hidden, true);
  assert.equal($("manual-vent-summary").textContent, "");

  // Active non-zero APL, abnormal bag, and continuous bagging surface concise tags.
  controls.sync(makeState({ airway: "Mask", bag_mask: false, apl: 0, vent: { ...BASE_CONTROLS.vent, on: false } }), 25);
  assert.equal($("manual-vent-summary").hidden, true);
  controls.sync(makeState({ airway: "Mask", bag_mask: false, apl: 20, vent: { ...BASE_CONTROLS.vent, on: false } }), 30);
  assert.equal($("manual-vent-summary").hidden, false);
  assert.equal($("manual-vent-summary").textContent, "APL 20");
  controls.sync(makeState({ airway: "None", bag_mask: false, apl: 20, vent: { ...BASE_CONTROLS.vent, on: false } }), 35);
  assert.equal($("manual-vent-summary").hidden, true);
  controls.sync(makeState({
    airway: "ETT", bag_mask: false, apl: 70, vent: { ...BASE_CONTROLS.vent, on: true },
    reservoir: { fill: 1, pressure: 48, state: "high" },
  }), 40);
  assert.equal($("manual-vent-summary").hidden, false);
  assert.equal($("manual-vent-summary").textContent, "Bag high · 48 cmH₂O");
  controls.sync(makeState({
    airway: "Mask", bag_mask: true, apl: 20, bag: { rr: 12, tv: 500 },
    vent: { ...BASE_CONTROLS.vent, on: false },
  }), 45);
  assert.equal($("manual-vent-summary").hidden, false);
  assert.equal($("manual-vent-summary").textContent, "Bagging 12/min · 500 mL");
  controls.sync(makeState({
    airway: "Mask", bag_mask: true, apl: 0, bag: { rr: 12, tv: 500 },
    vent: { ...BASE_CONTROLS.vent, on: false },
  }), 50);
  assert.equal($("manual-vent-summary").hidden, false);
  assert.equal($("manual-vent-summary").textContent, "Bagging 12/min · 500 mL · Bag no pressure");
});

test("lines are placed and removed during the session, and air aspiration needs a central line", async (t) => {
  const { controls, $, sent } = setupControls(t);
  const sync = (lines, time) => {
    controls.state = makeState({ lines });
    controls.sync(controls.state, time);
  };
  sync({ arterial: true, central: false }, 1);
  assert.equal($("c-arterial-line").textContent, "Remove arterial line");
  assert.equal($("c-central-line").textContent, "Place central line");
  assert.equal($("c-vae-aspirate").disabled, true);
  await $("c-central-line").onclick();
  await $("c-arterial-line").onclick();
  assert.deepEqual(sent, [["central_line", { placed: true }], ["arterial_line", { placed: false }]]);
  sync({ arterial: false, central: true }, 2);
  assert.equal($("c-central-line").textContent, "Remove central line");
  assert.equal($("c-vae-aspirate").disabled, false);
});

test("extracorporeal controls gate mode fields, submit SettingsEditor diffs, and sync cardioplegia selects", async (t) => {
  const { controls, $, sent } = setupControls(t);

  // VA ECMO enables LV vent & bypass alarm mode, hides CPB-only controls, and reveals ABG site selector.
  const vaState = {
    ...BASE_CONTROLS.extracorporeal,
    active: true, mode: "va_ecmo", target_flow: 4.0, flow: 4.0, sweep: 4.0, fio2: 100,
    water_target_c: 37.0, heater_cooler_on: true, lv_vent: 0.5, pre_so2: 72.0,
    bypass_alarm_mode: true, reservoir_low: false,
  };
  controls.state = makeState({ extracorporeal: vaState });
  controls.syncExtracorporeal(vaState);
  assert.equal($("ecmo-module").open, true);
  assert.equal($("ecmo-start-panel").hidden, true);
  assert.equal($("ecmo-active-panel").hidden, false);
  assert.equal($("ecmo-lv-vent-row").hidden, false);
  assert.equal($("c-ecmo-lv-vent").disabled, false);
  assert.equal($("c-ecmo-fio2").step, "1");
  assert.equal($("c-ecmo-sevo").disabled, false);
  assert.equal($("c-ecmo-venous-clamp").disabled, true);
  assert.equal($("c-ecmo-bg-strategy").disabled, true);
  assert.equal($("ecmo-cpb-controls").hidden, true);
  assert.equal($("c-cpb-alarm-mode").hidden, false);
  assert.equal($("c-cpb-alarm-mode").getAttribute("aria-pressed"), "true");
  assert.equal($("c-abg-site-row").hidden, false);
  const readings = () => $("ecmo-readout").children.map((cell) => [...cell.children].map((part) => part.textContent).join(" "));
  assert.ok(readings().some((text) => /SvO₂ 72/.test(text)));

  // VA ECMO diff submission sends only changed lv_vent.
  $("c-ecmo-lv-vent").edit("0.8");
  await controls.ecmoEditor.submit();
  assert.deepEqual(sent.at(-1), ["extracorporeal_settings", { lv_vent: 0.8 }]);

  // CPB enables LV vent alongside CPB fields, and syncs active cardioplegia protocol/route.
  const cpbState = {
    ...BASE_CONTROLS.extracorporeal,
    active: true, mode: "cpb", target_flow: 4.0, flow: 4.0, sweep: 3.0, fio2: 80,
    water_target_c: 37.0, heater_cooler_on: true, sevo: 0.0, venous_clamp: 100,
    blood_gas_strategy: "alpha_stat", reservoir_ml: 900, reservoir_low: false,
    cardioplegia_active: true, cardioplegia_protocol: "del_nido", cardioplegia_route: "retrograde",
  };
  controls.state = makeState({ extracorporeal: cpbState });
  controls.syncExtracorporeal(cpbState);
  assert.equal($("c-ecmo-lv-vent").disabled, false);
  assert.equal($("c-ecmo-fio2").step, "1");
  assert.equal($("c-ecmo-sevo").disabled, false);
  assert.equal($("c-ecmo-venous-clamp").disabled, false);
  assert.equal($("c-ecmo-bg-strategy").disabled, false);
  assert.equal($("c-cpg-protocol").value, "del_nido");
  assert.equal($("c-cpg-route").value, "retrograde");

  $("c-ecmo-flow").edit("4.5");
  $("c-ecmo-sweep").edit("3.5");
  $("c-ecmo-fio2").edit("90");
  $("c-ecmo-water").edit("34.0");
  $("c-ecmo-sevo").edit("1.5");
  $("c-ecmo-venous-clamp").edit("85");
  $("c-ecmo-bg-strategy").edit("ph_stat");
  await controls.ecmoEditor.submit();
  assert.deepEqual(sent.at(-1), ["extracorporeal_settings", {
    blood_flow: 4.5, sweep_gas: 3.5, fio2_percent: 90, water_target_c: 34.0,
    sweep_sevo: 1.5, venous_clamp: 85, blood_gas_strategy: "ph_stat",
  }]);

  // Stopping support hides and resets ABG site selector; re-binding resets cardioplegia selects.
  $("c-abg-site").value = "right_radial";
  controls.syncExtracorporeal({ active: false, mode: "none" });
  assert.equal($("c-abg-site-row").hidden, true);
  assert.equal($("c-abg-site").value, "arterial");

  $("c-cpg-phase").value = "hot_shot";
  controls.bindExtracorporeal();
  assert.equal($("c-cpg-protocol").value, "buckberg");
  assert.equal($("c-cpg-route").value, "antegrade");
  assert.equal($("c-cpg-phase").value, "induction");
});

test("labs format site-tagged ABGs and apply rounded H/L flags for ABG, ACT, glucose, and coag panels", async (t) => {
  const { controls, $, sent } = setupControls(t, {
    send: async (name, args) => {
      if (name === "blood_gas") {
        return {
          blood_gas: {
            drawn_at: 60, ready_at: 120, site: args?.site ?? "arterial",
            ph: 7.348, pa_co2: 45.4, pao2: 100, hco3: 24.0, base_excess: 0.0,
            lactate: 1.98, sodium: 140, potassium: 4.0, chloride: 104,
            ionized_calcium: 1.20, glucose: 68.4, sao2: 99.0, hb: 13.5, fio2: 0.5,
          },
        };
      }
      if (name === "act") return { act: { drawn_at: 60, ready_at: 120, act_s: 512 } };
      if (name === "glucose") return { glucose: { drawn_at: 110, ready_at: 120, glucose: 215 } };
      if (name === "coag_panel") {
        return { coag_panel: { drawn_at: 60, ready_at: 120, inr: 1.10, fibrinogen_g_l: 2.5, platelets_10e9_l: 220 } };
      }
      return {};
    },
  });
  controls.time = 120;

  // ABG site tag, rounded values, and strict upper bound (<2.0 for lactate).
  $("c-abg-site-row").hidden = false;
  $("c-abg-site").value = "right_radial";
  await $("c-abg").onclick();
  assert.deepEqual(sent.at(-1), ["blood_gas", { site: "right_radial" }]);
  const abgTable = $("abg-results").querySelector("table");
  assert.equal(abgTable.tHead.children[0].children[2].textContent, "1:00 (R rad)");
  const abgRow = new Map(abgTable.tBodies[0].children.map((tr) => [tr.children[0].textContent, tr.children[2]]));
  assert.equal(abgRow.get("pH").textContent, "7.35");
  assert.equal(abgRow.get("pH").className, "");
  assert.equal(abgRow.get("PaCO₂").textContent, "45");
  assert.equal(abgRow.get("PaCO₂").className, "");
  assert.equal(abgRow.get("Lactate").textContent, "2.0");
  assert.equal(abgRow.get("Lactate").className, "abg-high");
  assert.equal(abgRow.get("Lactate").querySelector(".abg-flag").textContent, "H");
  assert.equal(abgRow.get("Glucose").textContent, "68");
  assert.equal(abgRow.get("Glucose").className, "abg-low");
  assert.equal(abgRow.get("Glucose").querySelector(".abg-flag").textContent, "L");

  // ACT rounds 150.4 -> 150 (normal) while 512 flags high.
  controls.acts = [{ drawn_at: 10, ready_at: 70, act_s: 150.4 }];
  await $("c-act").onclick();
  assert.equal(sent.at(-1)[0], "act");
  const labRow = (id, index = 0) => $(id).querySelector("table").tBodies[0].children[index].children;
  const act = labRow("act-results");
  assert.deepEqual([act[1].textContent, act[2].textContent, act[3].textContent], ["≤150", "512", "150"]);
  assert.deepEqual([act[2].className, act[3].className], ["abg-high", ""]);

  // Point-of-care glucose flags >180 high and <70 low, newest first.
  controls.glucoses = [{ drawn_at: 10, ready_at: 20, glucose: 54 }];
  await $("c-glucose").onclick();
  assert.equal(sent.at(-1)[0], "glucose");
  const gluc = labRow("glucose-results");
  assert.deepEqual([gluc[2].textContent, gluc[3].textContent], ["215", "54"]);
  assert.deepEqual([gluc[2].className, gluc[3].className], ["abg-high", "abg-low"]);
  assert.equal(gluc[2].querySelector(".abg-flag").textContent, "H");

  // Coagulation panel cutoffs: INR 0.9-1.2, Fib 2.0-4.0, Plt 150-400.
  controls.coagPanels = [{ drawn_at: 0, ready_at: 60, inr: 1.25, fibrinogen_g_l: 1.8, platelets_10e9_l: 140 }];
  await $("c-coag-panel").onclick();
  assert.equal(sent.at(-1)[0], "coag_panel");
  const coag = [0, 1, 2].map((index) => labRow("coag-results", index));
  assert.deepEqual(coag.map((row) => row[2].className), ["", "", ""]);
  assert.deepEqual(coag.map((row) => row[3].className), ["abg-high", "abg-low", "abg-low"]);

  // Collapsed drawers show the draw time and flagged values of the newest result.
  const headline = (name) => $(`${name}-latest`).children.map((node) => node.textContent);
  assert.deepEqual(headline("abg"), ["1:00 (R rad)", "7.35", "45", "100", "24.0"]);
  assert.deepEqual(headline("act"), ["1:00", "512 s"]);
  assert.equal($("act-latest").children[1].className, "abg-high");
  assert.deepEqual(headline("glucose"), ["1:50", "215 mg/dL"]);
  assert.deepEqual(headline("coag"), ["1:00", "1.10", "2.50", "220"]);
  assert.deepEqual(["abg", "rotem", "act", "coag", "glucose"].map((name) => $(`${name}-card`).open), [true, true, false, false, false]);
});

test("ROTEM streams progressively from preparing through CT, A5, A10, and APTEM completion", (t) => {
  const { controls, $ } = setupControls(t);
  const rotemSample = {
    drawn_at: 100, started_at: 160, ready_at: 160, complete_at: 2860,
    extem: { ct_s: 55, cft_s: 76, alpha_deg: 79, a5_mm: 48, a10_mm: 60, mcf_mm: 64, li30_pct: 36, ml_pct: 75, tau_s: 225 },
    intem: { ct_s: 165, cft_s: 73, alpha_deg: 80, a5_mm: 48, a10_mm: 59, mcf_mm: 63, li30_pct: 36, ml_pct: 75, tau_s: 210 },
    heptem: { ct_s: 165, cft_s: 73, alpha_deg: 80, a5_mm: 48, a10_mm: 59, mcf_mm: 63, li30_pct: 36, ml_pct: 75, tau_s: 210 },
    fibtem: { ct_s: 58, cft_s: null, alpha_deg: 62, a5_mm: 15, a10_mm: 18, mcf_mm: 19, li30_pct: 36, ml_pct: 75, tau_s: 185 },
    aptem: { ct_s: 55, cft_s: 76, alpha_deg: 79, a5_mm: 48, a10_mm: 60, mcf_mm: 64, li30_pct: 98, ml_pct: 3, tau_s: 225 },
    heptem_intem_ct_ratio: 1.0,
  };
  controls.rotems = [rotemSample];
  controls.time = 130;
  controls.showRotems();
  assert.equal($("rotem-card").hidden, false);
  assert.equal($("rotem-results").hidden, true);
  assert.match($("rotem-pending").textContent, /Preparing/);

  controls.time = 230; // 70 s into run: EXTEM CT ready, INTEM CT and EXTEM A5 still pending.
  controls.showRotems();
  assert.equal($("rotem-results").hidden, false);
  const earlyRows = $("rotem-results").querySelector("table").tBodies[0].children;
  assert.equal(earlyRows.length, 4);
  assert.equal(earlyRows[0].children[1].textContent, "55");
  assert.equal(earlyRows[0].children[4].textContent, "…");
  assert.equal(earlyRows[1].children[1].textContent, "…");

  controls.time = 560; // 400 s into run: EXTEM A5 ready, A10 still pending.
  controls.showRotems();
  const midRows = $("rotem-results").querySelector("table").tBodies[0].children;
  assert.equal(midRows[0].children[4].textContent, "48");
  assert.equal(midRows[0].children[5].textContent, "…");
  // A clot still growing shows a preliminary MCF below range without calling it low.
  assert.match(midRows[0].children[6].textContent, /^\*5\d$/);
  assert.equal($("rotem-summary").hidden, true);
  assert.match($("rotem-pending").textContent, /Drawn 1:40 · 6:40 \/ 45:00/);
  assert.equal(midRows[0].children[6].className, "");

  rotemSample.fibtem.mcf_mm = 6;
  controls.time = 1900; // Past the peak: MCF is final and flagged, ML is still preliminary.
  controls.showRotems();
  const peakRows = $("rotem-results").querySelector("table").tBodies[0].children;
  assert.equal(peakRows[0].children[6].textContent, "64");
  assert.equal(peakRows[3].children[6].className, "abg-low");
  assert.match(peakRows[0].children[7].textContent, /^\*/);

  controls.time = 2900; // Complete: all metrics and APTEM row populated.
  controls.showRotems();
  const doneRows = $("rotem-results").querySelector("table").tBodies[0].children;
  assert.equal(doneRows.length, 5);
  assert.equal(doneRows[0].children[5].textContent, "60");
  assert.equal(doneRows[0].children[7].textContent, "75");
  assert.equal(doneRows[0].children[7].className, "abg-high");
  assert.equal(doneRows[0].children[7].querySelector(".abg-flag").textContent, "H");
  assert.equal(doneRows[4].children[0].textContent, "APTEM");
  assert.equal(doneRows[4].children[7].textContent, "3");
});

test("airway tools and crisis procedures bind, reset on re-bind, and sync state", async (t) => {
  const { controls, $, sent } = setupControls(t, {
    send: async (name) => (
      name === "chest_decompress"
        ? { procedure: { time: 45, text: "Chest decompression performed" } }
        : name === "pericardiocentesis"
          ? { procedure: { time: 60, text: "Pericardiocentesis draining 150 mL effusion" } }
          : {}
    ),
  });
  controls.state = makeState();

  $("c-fona").disabled = true;
  $("c-fona").textContent = "eFONA airway active";
  $("crisis-proc-feedback").hidden = false;
  controls.bindAirwayTools();
  controls.bindCrisisProcedures();
  assert.equal($("c-fona").disabled, false);
  assert.equal($("c-fona").textContent, "Perform cricothyrotomy (eFONA)");
  assert.equal($("crisis-proc-feedback").hidden, true);

  $("c-airway-technique").value = "vl_bougie";
  await $("c-airway-technique").onchange();
  await $("c-opa").onclick();
  await $("c-two-hand").onclick();
  await $("c-fona").onclick();
  assert.deepEqual(sent.slice(0, 4), [
    ["airway_technique", { technique: "vl_bougie" }],
    ["oral_airway", { placed: true }],
    ["two_hand_mask", { active: true }],
    ["perform_fona", undefined],
  ]);

  controls.syncAirwayTools({
    attempts: 1, last_view: "Grade III", technique: "vl_bougie",
    oral_airway: true, two_hand_mask: true,
  }, "Mask");
  assert.equal($("airway-tools-module").open, true);
  assert.match($("c-airway-view").textContent, /1.*Grade III/);
  assert.match($("airway-tools-summary").textContent, /VL\+BOUGIE.*OPA.*2-hand/);
  assert.equal($("c-fona").disabled, false);

  controls.state.airway = "FONA";
  controls.syncAirwayTools({
    attempts: 1, last_view: "Grade III", technique: "vl_bougie",
    oral_airway: false, two_hand_mask: false,
  }, "FONA");
  assert.equal($("c-fona").disabled, true);
  assert.equal($("c-fona").textContent, "eFONA airway active");
  assert.match($("airway-tools-summary").textContent, /eFONA/);

  // performAction preserves disabled state when perform_fona transitions airway to FONA.
  $("c-fona").disabled = false;
  await controls.performAction($("c-fona"), "perform_fona");
  assert.equal($("c-fona").disabled, true);

  await $("c-chest-decompress").onclick();
  assert.equal($("crisis-proc-feedback").hidden, false);
  assert.match($("crisis-proc-feedback").textContent, /0:45.*Chest decompression/);
  await $("c-pericardiocentesis").onclick();
  assert.match($("crisis-proc-feedback").textContent, /1:00.*Pericardiocentesis/);
  await $("c-pericardial-window").onclick();
  assert.equal(sent.some(([name]) => name === "pericardial_window"), true);
  controls.syncCrisisProcedures({
    pneumothorax: { decompressed: true },
    embolism: { thrombolysis: true },
    tamponade: { drained: true },
  });
  assert.match($("crisis-proc-summary").textContent, /Chest vented.*Lysis running.*Pericardium drained/);

  // ETT depth, lung isolation, and non-dependent CPAP controls show and dispatch during ETT/OLV.
  controls.sync(makeState({
    airway: "ETT",
    one_lung: {
      ett_depth_cm: 24.5, tip_to_carina_cm: -1.2, endobronchial: true,
      mode: "none", isolated_lung: "none", dlt_size_fr: 39, nondep_cpap: 0,
    },
  }), 0);
  assert.equal($("c-ett-depth-row").hidden, false);
  assert.equal($("c-olv-row").hidden, false);
  assert.equal($("c-nondep-cpap-row").hidden, true);
  await $("c-reposition-ett").onclick();
  assert.equal(sent.some(([name]) => name === "reposition_ett"), true);
  $("c-lung-isolation").value = "dlt_left";
  await $("c-lung-isolation").onchange();
  assert.equal(
    sent.some(([name, args]) => name === "lung_isolation" && args.mode === "dlt_left" && args.isolated_lung === "right"),
    true,
  );
  controls.sync(makeState({
    airway: "ETT",
    one_lung: {
      ett_depth_cm: 28.0, tip_to_carina_cm: 2.0, endobronchial: false,
      mode: "dlt_left", isolated_lung: "right", dlt_size_fr: 39, nondep_cpap: 5,
    },
  }), 0);
  assert.equal($("c-nondep-cpap-row").hidden, false);
  assert.match($("airway-tools-summary").textContent, /OLV \(L\).*CPAP 5/);
  controls.sync(makeState({
    airway: "ETT",
    one_lung: {
      ett_depth_cm: 28.0, tip_to_carina_cm: 2.0, endobronchial: false,
      mode: "dlt_left", isolated_lung: "right", dlt_size_fr: 39, nondep_cpap: 5, nondep_cpap_delivered: 0,
    },
  }), 0);
  assert.match($("airway-tools-summary").textContent, /CPAP 5 \(no O₂\)/);
  controls.sync(makeState({
    airway: "ETT",
    one_lung: {
      ett_depth_cm: 28.0, tip_to_carina_cm: 2.0, endobronchial: false,
      mode: "blocker_right", isolated_lung: "right", dlt_size_fr: 39, nondep_cpap: 0, nondep_cpap_delivered: 0,
    },
  }), 0);
  const isoOpts = [...$("c-isolated-lung").options];
  assert.equal(isoOpts.find((o) => o.value === "left").disabled, true);
  assert.equal(isoOpts.find((o) => o.value === "right").disabled, false);
  controls.sync(makeState({
    airway: "ETT",
    one_lung: {
      ett_depth_cm: 28.0, tip_to_carina_cm: 2.0, endobronchial: false,
      mode: "dlt_left", isolated_lung: "right", dlt_size_fr: 39, nondep_cpap: 4, nondep_cpap_delivered: 4,
    },
  }), 0);
  assert.equal($("c-nondep-cpap").value, "4");
  $("c-nondep-cpap").value = "8";
  await $("c-nondep-cpap").onchange();
  assert.equal(sent.some(([name, args]) => name === "nondependent_cpap" && args.cmh2o === 8), true);
  await $("c-nondep-reinflate").onclick();
  assert.equal(sent.some(([name]) => name === "reinflate_nondependent"), true);

  // Airway adjunct buttons disable appropriately by airway mode.
  controls.sync(makeState({ airway: "Mask" }), 0);
  assert.equal($("c-opa").disabled, false);
  assert.equal($("c-two-hand").disabled, false);
  controls.sync(makeState({ airway: "ETT" }), 0);
  assert.equal($("c-opa").disabled, true);
  assert.equal($("c-two-hand").disabled, true);
  controls.sync(makeState({ airway: "None" }), 0);
  assert.equal($("c-opa").disabled, false);
  assert.equal($("c-two-hand").disabled, true);
});

test("neuraxial controls update drug defaults, preserve epidural draft rate, and sync block readouts", async (t) => {
  const { controls, $, sent } = setupControls(t, {
    send: async (name) => (
      name === "patient_exam"
        ? { exam: { time: 90, domain: "neuraxial", title: "Neuraxial", summary: "Sensory T6, motor T9 (Bromage 3)", status: "normal" } }
        : {}
    ),
  });

  // Prior-session values and feedback clear on re-bind.
  $("c-neuraxial-readout").hidden = false;
  $("c-epidural-epi").checked = true;
  $("c-epidural-rate").value = "12";
  controls.bindNeuraxial();
  assert.equal($("c-neuraxial-readout").hidden, true);
  assert.equal($("c-epidural-epi").checked, false);
  assert.equal($("c-epidural-rate").value, "0");

  // Drug switches update default doses, concentration ceilings, and infusion label.
  $("c-spinal-drug").value = "lidocaine";
  $("c-spinal-drug").onchange();
  assert.equal($("c-spinal-dose").value, "50");

  $("c-epidural-drug").value = "bupivacaine";
  $("c-epidural-drug").onchange();
  assert.equal(Math.max(...$("c-epidural-conc").options.map((o) => Number(o.value))), 0.5);

  $("c-epidural-drug").value = "lidocaine";
  $("c-epidural-drug").onchange();
  assert.equal(Math.max(...$("c-epidural-conc").options.map((o) => Number(o.value))), 2.0);
  assert.equal($("c-epidural-conc").value, "2");
  assert.match($("c-epidural-rate-label").textContent, /0\.5%/);

  // Draft epidural rate survives snapshot sync before and during active catheter, then clears when stopped.
  $("c-epidural-rate").value = "12";
  $("c-epidural-rate").oninput();
  controls.syncNeuraxial({ active: false, epidural_catheter: false, epidural_rate: 0 });
  assert.equal($("c-epidural-rate").value, "12");
  controls.syncNeuraxial({ active: true, last_check: null, epidural_catheter: true, epidural_rate: 8 });
  assert.match($("neuraxial-summary").textContent, /Level not checked/);
  assert.equal($("c-epidural-rate").value, "12");
  controls.syncNeuraxial({ active: false, epidural_catheter: false, epidural_rate: 0 });
  assert.equal($("c-epidural-rate").value, "0");

  // Applying commands submits selected drugs/concentrations and updates block-level readout.
  $("c-epidural-epi").checked = true;
  $("c-epidural-rate").value = "10";
  $("c-epidural-rate").oninput();
  await $("c-spinal-give").onclick();
  await $("c-epidural-bolus").onclick();
  await $("c-epidural-rate-apply").onclick();
  await $("c-neuraxial-check").onclick();
  assert.deepEqual(sent.slice(0, 4), [
    ["neuraxial_spinal", { drug: "lidocaine", dose_mg: 50, baricity: "hyperbaric" }],
    ["neuraxial_epidural_bolus", { drug: "lidocaine", volume_ml: 10, concentration_pct: 2, with_epinephrine: true }],
    ["neuraxial_epidural_rate", { ml_hr: 10, drug: "lidocaine", concentration_pct: 0.5 }],
    ["patient_exam", { domain: "neuraxial" }],
  ]);
  assert.equal($("c-neuraxial-readout").hidden, false);
  assert.match($("c-neuraxial-readout").textContent, /1:30 Sensory T6/);

  controls.syncNeuraxial({
    active: true, epidural_catheter: true, epidural_rate: 8, last_check: { time: 90, sensory_label: "T6" },
  });
  assert.equal($("c-epidural-rate").value, "8");
  assert.equal($("c-epidural-stop").hidden, false);
  assert.equal($("c-epidural-remove").hidden, false);
  assert.match($("neuraxial-summary").textContent, /Last level T6.*8 mL\/hr/);

  await $("c-epidural-remove").onclick();
  assert.deepEqual(sent.at(-1), ["neuraxial_epidural_catheter", { placed: false }]);
  controls.syncNeuraxial({ active: true, last_check: null, epidural_catheter: false, epidural_rate: 0 });
  assert.equal($("c-epidural-remove").hidden, true);

  // Mid-infusion reload syncs active epidural drug and concentration into the display.
  controls.sync(makeState({
    neuraxial: {
      epidural_catheter: true,
      epidural_rate: 8.0,
      epidural_drug: "ropivacaine",
      epidural_conc: 0.2,
    },
  }), 10);
  assert.equal($("c-epidural-drug").value, "ropivacaine");
  assert.match($("neuraxial-summary").textContent, /0\.2% ropivacaine/);
});

test("gas supply binds valve and drive commands and syncs cylinder and degraded supply states", async (t) => {
  const { controls, $, sent } = setupControls(t);
  controls.state = makeState();

  $("c-vent-drive").value = "electric";
  await $("c-vent-drive").onchange();
  await $("c-o2-cyl-valve").onclick();
  await $("c-o2-cyl-replace").onclick();
  assert.ok(sent.some(([n, a]) => n === "vent_drive" && a.mode === "electric"));
  assert.ok(sent.some(([n, a]) => n === "gas_cylinder" && a.gas === "o2" && a.valve_open === true));
  assert.ok(sent.some(([n, a]) => n === "gas_cylinder" && a.gas === "o2" && a.replace === true));

  controls.syncGasSupply({
    ...BASE_CONTROLS.gas_supply,
    o2_pipeline: false, o2_pipeline_psig: 0, o2_cylinder_open: true, o2_cylinder_psig: 1800,
    o2_source: "cylinder",
    vent_drive_mode: "electric", vent_drive_available: true, vent_drive_l_min: 0,
  });
  assert.match($("gas-supply-summary").textContent, /O₂ cyl/);
  assert.equal($("c-o2-pipe-psig").textContent, "0");
  assert.equal($("c-o2-pipe-psig").className, "bad");
  assert.equal($("c-o2-cyl-psig").textContent, "1800");
  assert.equal($("c-o2-cyl-psig").className, "in-use");
  assert.equal($("c-o2-cyl-valve").getAttribute("aria-label"), "Close O₂ cylinder");

  // Degraded O2 supply with zero flow (o2_available: false, no o2_scale) flags O2 lost and shows the Air/N2O cylinder pressures.
  controls.syncGasSupply({
    ...BASE_CONTROLS.gas_supply,
    o2_pipeline: true, o2_pipeline_psig: 30, o2_cylinder_open: false, o2_cylinder_psig: 1900,
    o2_source: "none", o2_available: false, o2_scale: undefined,
    air_pipeline: false, air_pipeline_psig: 0, air_cylinder_open: true, air_cylinder_psig: 1500,
    air_source: "cylinder", air_available: true,
    n2o_pipeline: false, n2o_pipeline_psig: 0, n2o_cylinder_open: true, n2o_cylinder_psig: 745,
    n2o_source: "cylinder", n2o_available: true,
    vent_drive_mode: "o2_only", vent_drive_available: false, vent_drive_l_min: 0,
  });
  assert.match($("gas-supply-summary").textContent, /O₂ lost/);
  assert.match($("gas-supply-summary").textContent, /Air cyl/);
  assert.match($("gas-supply-summary").textContent, /N₂O cyl/);
  assert.equal($("c-air-cyl-psig").textContent, "1500");
  assert.equal($("c-n2o-cyl-psig").textContent, "745");
});

test("temporary pacemaker binds commands and enforces transcutaneous vs epicardial route limits", async (t) => {
  const { nudgeNumber } = await import("../anasim/web_assets/stepping.js");
  const { controls, $, sent } = setupControls(t);
  controls.state = makeState();

  $("c-pace-mode").value = "vvi";
  $("c-pace-route").value = "epicardial";
  await $("c-pace-mode").onchange();
  await $("c-pace-route").onchange();
  assert.ok(sent.some(([n, a]) => n === "pacing" && a.mode === "vvi"));
  assert.ok(sent.some(([n, a]) => n === "pacing" && a.route === "epicardial"));

  const paceMode = $("c-pace-mode");
  controls.syncPacemaker({
    mode: "vvi", route: "transcutaneous", rate: 75, output_ma: 80, capture: true,
    threshold_ma: 55, inhibited: false, async_competition: false,
  });
  assert.equal($("c-pace-output").max, "200");
  assert.equal($("c-pace-output").step, "any");
  for (const opt of paceMode.options) {
    assert.equal(opt.disabled, ["aai", "ddd", "doo"].includes(opt.value));
  }
  assert.match($("pacemaker-summary").textContent, /VVI 75\/min.*Capture/);
  assert.match($("c-pace-readout").textContent, /capture/i);

  controls.syncPacemaker({
    mode: "ddd", route: "epicardial", rate: 80, output_ma: 3.5, capture: true,
    threshold_ma: 2.0, inhibited: false, async_competition: false,
  });
  assert.equal($("c-pace-output").max, "25");
  assert.equal($("c-pace-output").step, "any");
  assert.equal($("c-pace-output").dataset.step, "0.5");
  assert.ok(paceMode.options.every((opt) => !opt.disabled));
  nudgeNumber($("c-pace-output"), -1);
  assert.equal($("c-pace-output").value, "3");
});

test("position row stays visible with Trendelenburg option and uses maternal label in pregnancy", async (t) => {
  const { controls, $, sent, dispose } = setupControls(t);
  assert.equal($("c-position-row").hidden, false);
  assert.ok([...$("c-position").options].some((o) => o.value === "trendelenburg"));
  controls.sync(makeState({ position: "supine" }), 0);
  assert.equal($("c-position-row").hidden, false);
  assert.equal($("c-position-label").textContent, "Patient position");

  $("c-position").value = "trendelenburg";
  await $("c-position").onchange();
  assert.deepEqual(sent.at(-1), ["position", { position: "trendelenburg" }]);

  controls.sync(makeState({ position: "left_lateral", embolism: { vae_active: true } }), 0);
  assert.equal($("c-position").value, "left_lateral");
  $("c-position").value = "supine";
  await $("c-position").onchange();
  assert.deepEqual(sent.at(-1), ["position", { position: "supine" }]);
  dispose();

  // Pregnant patients label the position control as maternal position.
  const preg = setupControls(t, { info: { patient: { sex: "female", gestational_age_weeks: 36 } } });
  assert.equal(preg.$("c-position-row").hidden, false);
  preg.controls.sync(makeState({ position: "supine" }), 0);
  assert.equal(preg.$("c-position-row").hidden, false);
  assert.equal(preg.$("c-position-label").textContent, "Maternal position");
  preg.$("c-position").value = "left_lateral";
  await preg.$("c-position").onchange();
  assert.deepEqual(preg.sent.at(-1), ["position", { position: "left_lateral" }]);
});

test("pneumoperitoneum selector includes 15 mmHg, toggles IAP, and updates stimulation event badge", async (t) => {
  const { controls, $, sent, document } = setupControls(t, {
    info: { disturbances: [{ key: "incision", label: "Incision" }] },
  });
  assert.ok($("c-pneumo-iap").options.some((o) => o.value === "15"));

  $("c-pneumo-iap").value = "12";
  await $("c-pneumo-iap").onchange();
  assert.equal(sent.filter(([n]) => n === "pneumoperitoneum").length, 0, "IAP change while inactive does not send");

  $("c-pneumo-iap").value = "14";
  await $("c-pneumoperitoneum").onclick();
  assert.deepEqual(sent.at(-1), ["pneumoperitoneum", { active: true, iap_mmhg: 14 }]);

  const stimSection = document.querySelector('.event-section[data-event="stimulation"]');
  const stimOutput = stimSection.querySelector("summary").querySelector("output");
  controls.sync(makeState({ pneumoperitoneum: { active: true, target_iap: 14, iap: 14 } }), 0);
  assert.equal($("c-pneumoperitoneum").getAttribute("aria-pressed"), "true");
  assert.equal(stimSection.dataset.active, "true");
  assert.equal(stimSection.open, true);
  assert.equal(stimOutput.hidden, false);
  assert.match(stimOutput.textContent, /IAP 14 mmHg/);

  $("c-pneumo-iap").value = "12";
  await $("c-pneumo-iap").onchange();
  assert.deepEqual(sent.at(-1), ["pneumoperitoneum", { active: true, iap_mmhg: 12 }]);

  // Combined stimulation + pneumoperitoneum lists both in the badge; disturbance alone hides the badge text.
  controls.sync(makeState({
    disturbance: { profile: "incision", active: true },
    pneumoperitoneum: { active: true, target_iap: 12, iap: 12 },
  }), 0);
  assert.equal(stimOutput.hidden, false);
  assert.match(stimOutput.textContent, /Incision.*IAP 12 mmHg/);

  controls.sync(makeState({
    disturbance: { profile: "incision", active: true },
    pneumoperitoneum: { active: false, target_iap: 0, iap: 0 },
  }), 0);
  assert.equal(stimSection.dataset.active, "true");
  assert.equal(stimOutput.hidden, true);
  controls.sync(makeState(), 0);
  assert.equal(stimSection.dataset.active, "false");
  assert.equal(stimOutput.hidden, true);
});

test("observed option lifecycle adds and removes non-preset hemorrhage rates and rhythms", (t) => {
  const { controls, $ } = setupControls(t, {
    info: { rhythms: ["Sinus rhythm", "VTACH"] },
  });
  controls.syncHemorrhageRate(750);
  assert.equal($("c-hem-rate").value, "750");
  assert.ok($("c-hem-rate").options.some((o) => o.value === "750" && o.dataset.observed === "true"));
  controls.syncHemorrhageRate(500);
  assert.equal($("c-hem-rate").options.some((o) => o.dataset.observed === "true"), false);

  controls.syncRhythm("Agonal rhythm");
  assert.equal($("c-rhythm").value, "Agonal rhythm");
  assert.ok($("c-rhythm").options.some((o) => o.value === "Agonal rhythm" && o.dataset.observed === "true"));
  $("c-rhythm").value = "Sinus rhythm";
  controls.syncRhythm("Sinus rhythm");
  assert.equal($("c-rhythm").options.some((o) => o.dataset.observed === "true"), false);
});

test("LAST and MetHb agent selects lock while active and reset on re-bind", (t) => {
  const { controls, $ } = setupControls(t);
  controls.sync(makeState({
    last_crisis: { active: true, agent: "ropivacaine" },
    methemoglobinemia: { active: true, agent: "prilocaine", methb_pct: 25 },
  }), 0);
  assert.equal($("c-last-drug").value, "ropivacaine");
  assert.equal($("c-last-drug").disabled, true);
  assert.equal($("c-methb-agent").value, "prilocaine");
  assert.equal($("c-methb-agent").disabled, true);

  controls.sync(makeState(), 0);
  assert.equal($("c-last-drug").disabled, false);
  assert.equal($("c-methb-agent").disabled, false);

  controls.bindEvents(makeInfo());
  assert.equal($("c-last-drug").value, "bupivacaine");
  assert.equal($("c-methb-agent").value, "benzocaine");
});

test("ventilator Pmax stays visible across pressure modes with PEEP bounds and integer dial steps", (t) => {
  const { controls, $ } = setupControls(t);
  for (const mode of ["PCV", "SIMV-PC", "PSV"]) {
    controls.sync(makeState({ vent: { mode, peep: 12, p_max: 40 } }), 0);
    assert.equal($("c-pmax").parentElement.hidden, false, `#c-pmax should be visible in ${mode}`);
    assert.equal($("c-pmax").min, "13");
  }
  controls.sync(makeState({ vent: { mode: "CPAP", peep: 10, p_max: 35 } }), 0);
  assert.equal($("c-peep").max, "50");
  assert.equal($("c-tv").step, "1");
});

test("the resuscitation module opens for arrest rhythms, ignores non-arrest hypotension, and reopens on recurrence", (t) => {
  const { controls, $ } = setupControls(t);
  const resus = $("resus-module");
  resus.open = false;
  controls.sync(makeState({ ecg_rhythm: "Sinus rhythm" }), 0, false, { MAP: "low", MAPExtreme: "low" });
  controls.syncTick(1, false, { MAP: "low", MAPExtreme: "low" });
  assert.equal(resus.open, false);

  controls.syncTick(2, false, { VFIB: "high" });
  assert.equal(resus.open, true);

  // Clearing urgent alarms resets resusWasUrgent so a recurrent arrest reopens the panel.
  resus.open = false;
  controls.syncTick(3, false, {});
  assert.equal(resus.open, false);

  controls.syncTick(4, false, { Asystole: "high" });
  assert.equal(resus.open, true);
});

test("completed heparinized ROTEM with flatlined INTEM retains heparin-effect summary", (t) => {
  const { controls, $ } = setupControls(t);
  controls.rotems = [{
    drawn_at: 0,
    started_at: 60,
    complete_at: 2760,
    extem: { ct_s: 65, cft_s: 95, alpha_deg: 71, a5_mm: 46, a10_mm: 55, mcf_mm: 62, ml_pct: 2, tau_s: 160 },
    intem: { ct_s: 1200, cft_s: null, alpha_deg: 0, a5_mm: 0, a10_mm: 0, mcf_mm: 0, ml_pct: 0, tau_s: 300 },
    heptem: { ct_s: 165, cft_s: 90, alpha_deg: 72, a5_mm: 47, a10_mm: 56, mcf_mm: 63, ml_pct: 2, tau_s: 155 },
    fibtem: { ct_s: 68, cft_s: null, alpha_deg: 65, a5_mm: 13, a10_mm: 15, mcf_mm: 17, ml_pct: 1, tau_s: 170 },
    aptem: { ct_s: 65, cft_s: 95, alpha_deg: 71, a5_mm: 46, a10_mm: 55, mcf_mm: 62, ml_pct: 2, tau_s: 160 },
  }];
  controls.rotemRenderKey = null;
  controls.time = 3000;
  controls.showRotems();
  assert.match($("rotem-summary").textContent, /Heparin effect .*0\.14/);
});

test("infusion-only and zero-default bolus drug cards omit or leave bolus inputs non-required", (t) => {
  const { controls } = setupControls(t);
  const dobu = controls.drugs.dobu;
  assert.equal(dobu.bolus, null);
  assert.equal(dobu.give, null);
  const milri = controls.drugs.milri;
  assert.equal(milri.bolus.value, "");
  assert.equal(milri.bolus.required, false);
});

test("gas supply UI prioritizes delivered FGF and distinguishes low pressure from zero-flow loss", (t) => {
  const { controls, $ } = setupControls(t);
  controls.sync(makeState({
    fgf: { o2: 2, air: 0, n2o: 0 },
    fgf_delivered: { o2: 12.0, air: 0.0, n2o: 0.0 },
    o2_connected: true,
  }), 0);
  assert.equal($("c-total-fgf").textContent, "12.0 L/min");
  const baseGas = {
    ...BASE_CONTROLS.gas_supply,
    vent_drive_mode: "o2_only", vent_drive_available: false, vent_drive_l_min: 0,
  };

  // Connected low pipeline pressure (30 psig) with lost Air/N2O faults Air/N2O bars.
  controls.sync(makeState({
    o2_connected: true,
    gas_supply: {
      ...baseGas,
      o2_pipeline: true, o2_pipeline_psig: 30, o2_cylinder_open: false, o2_cylinder_psig: 1900,
      o2_source: "pipeline", o2_available: true, o2_scale: 1.0,
      air_pipeline: false, air_pipeline_psig: 0, air_source: "none", air_available: false, air_scale: 0.0,
      n2o_pipeline: false, n2o_pipeline_psig: 0, n2o_source: "none", n2o_available: false, n2o_scale: 0.0,
      vent_drive_available: true, vent_drive_l_min: 6,
    },
  }), 0);
  assert.match($("gas-supply-summary").textContent, /O₂ low/);
  assert.equal($("fgf-bar-air").dataset.fault, "true");
  assert.equal($("fgf-bar-n2o").dataset.fault, "true");

  // Pipeline brownout (20 psig, o2_scale > 0) keeps O2 flush live and labels "O₂ low".
  controls.sync(makeState({
    o2_connected: false,
    gas_supply: {
      ...baseGas,
      o2_pipeline: true, o2_pipeline_psig: 20, o2_cylinder_open: false, o2_cylinder_psig: 1900,
      o2_source: "pipeline", o2_available: false, o2_scale: 0.894,
    },
  }), 0);
  assert.equal($("c-o2-flush").disabled, false);
  assert.equal($("c-o2-supply").textContent, "Restore O₂ supply");
  assert.equal($("c-o2-supply-alert").textContent, "O₂ supply low");
  assert.match($("gas-supply-summary").textContent, /O₂ low/);

  // Low backup O2 cylinder (15 psig, pipeline off, o2_scale > 0) also keeps O2 flush live and shows "O₂ low".
  controls.sync(makeState({
    o2_connected: false,
    gas_supply: {
      ...baseGas,
      o2_pipeline: false, o2_pipeline_psig: 0, o2_cylinder_open: true, o2_cylinder_psig: 15,
      o2_source: "cylinder", o2_available: false, o2_scale: 0.774,
    },
  }), 0);
  assert.equal($("c-o2-flush").disabled, false);
  assert.equal($("c-o2-supply-alert").textContent, "O₂ supply low");
  assert.match($("gas-supply-summary").textContent, /O₂ low/);

  // Zero-pressure O2 loss (o2_scale === 0) disables O2 flush and reports "O₂ lost".
  controls.sync(makeState({
    o2_connected: false,
    gas_supply: {
      ...baseGas,
      o2_pipeline: false, o2_pipeline_psig: 0, o2_cylinder_open: false, o2_cylinder_psig: 0,
      o2_source: "none", o2_available: false, o2_scale: 0.0,
    },
  }), 0);
  assert.equal($("c-o2-flush").disabled, true);
  assert.equal($("c-o2-supply-alert").textContent, "O₂ supply lost");
  assert.match($("gas-supply-summary").textContent, /O₂ lost/);

  // N2O hypoxic guard tracks the 3:1 O2 ratio without false positives on N2O brownout.
  controls.sync(makeState({ fgf: { o2: 1.0, air: 0, n2o: 6.0 }, o2_connected: true }), 10);
  assert.equal($("c-n2o-guard").hidden, false);
  assert.match($("c-n2o-guard").textContent, /3\.0 L\/min/);

  controls.sync(makeState({ fgf: { o2: 2.0, air: 0, n2o: 4.0 }, o2_connected: true }), 20);
  assert.equal($("c-n2o-guard").hidden, true);

  controls.sync(makeState({
    fgf: { o2: 2.0, air: 0, n2o: 2.0 },
    fgf_delivered: { o2: 2.0, air: 0, n2o: 1.0 },
    o2_connected: true,
    gas_supply: { o2_available: true, o2_scale: 1.0, n2o_available: false, n2o_scale: 0.5 },
  }), 25);
  assert.equal($("c-n2o-guard").hidden, true);
});

test("ended cases keep controls disabled across state sync", (t) => {
  const { controls, $ } = setupControls(t, {
    info: { disturbances: [{ key: "incision", label: "Incision" }] },
  });
  const ids = [
    "c-o2-flush", "c-vent-power", "c-pace-mode", "c-ecmo-flow",
    "c-ecmo-sevo", "c-ecmo-venous-clamp",
    "c-cpb-cross-clamp", "c-cpb-cardioplegia", "c-ecmo-stop", "c-disturb", "c-shock",
  ];
  for (const id of ids) {
    const el = $(id);
    assert.ok(el, `expected DOM control #${id}`);
    el.disabled = true;
  }
  controls.sync(makeState({
    o2_connected: true,
    disturbance: { profile: "incision", active: false },
    defibrillator: { status: "ready" },
    pacemaker: { mode: "vvi", route: "epicardial", rate: 75, output_ma: 10 },
    extracorporeal: { active: true, mode: "cpb", target_flow: 4.5, flow: 4.5, sweep: 3.0, fio2: 80 },
  }), 120, true);
  for (const id of ids) {
    const el = $(id);
    assert.ok(el, `expected DOM control #${id}`);
    assert.equal(el.disabled, true, `${id} should stay disabled after case end`);
  }
});

test("JS ROTEM SVG trace rendering narrows EXTEM under hyperfibrinolysis and stays wide with minimal lysis", (t) => {
  const { controls, $ } = setupControls(t);
  controls.ended = false;
  controls.rotems = [{
    drawn_at: 0,
    started_at: 60,
    complete_at: 2760,
    extem: { ct_s: 55, cft_s: 76, alpha_deg: 79, a5_mm: 48, a10_mm: 60, mcf_mm: 64, li30_pct: 36, ml_pct: 75, tau_s: 225 },
    intem: { ct_s: 160, cft_s: 75, alpha_deg: 75, a5_mm: 48, a10_mm: 60, mcf_mm: 64, li30_pct: 36, ml_pct: 75, tau_s: 225 },
    fibtem: { ct_s: 55, cft_s: null, alpha_deg: 75, a5_mm: 15, a10_mm: 17, mcf_mm: 18, li30_pct: 36, ml_pct: 75, tau_s: 225 },
    heptem: { ct_s: 160, cft_s: 75, alpha_deg: 75, a5_mm: 48, a10_mm: 60, mcf_mm: 64, li30_pct: 36, ml_pct: 75, tau_s: 225 },
    aptem: { ct_s: 55, cft_s: 76, alpha_deg: 79, a5_mm: 48, a10_mm: 60, mcf_mm: 64, li30_pct: 99, ml_pct: 2, tau_s: 225 },
  }];
  controls.time = 2760;
  controls.showRotems();
  assert.match($("rotem-summary").textContent, /hyperfibrinolysis|ML 75%/i);

  const polys = $("rotem-traces").querySelectorAll("polygon");
  assert.equal(polys.length, 4);
  const polyHeights = (poly) => {
    const pts = poly.getAttribute("points").split(" ").map((p) => p.split(",").map(Number));
    const n = pts.length / 2;
    let peak = 0;
    for (let i = 0; i < n; i += 1) {
      peak = Math.max(peak, (pts[pts.length - 1 - i][1] - pts[i][1]) / 2);
    }
    const end = (pts[n][1] - pts[n - 1][1]) / 2;
    return { peak, end };
  };
  // EXTEM (index 0, MCF 64 mm, ML 75%) peaks near 16 px half-height and narrows to ~4 px at 45 min.
  const extem = polyHeights(polys[0]);
  assert.ok(extem.peak > 14.0, `expected EXTEM peak half-height > 14 px, got ${extem.peak}`);
  assert.ok(extem.end < 6.0 && extem.end > 2.0, `expected EXTEM end half-height near 4 px, got ${extem.end}`);

  // With negligible lysis (ML 2%), EXTEM stays wide at 45 min.
  controls.rotems[0].extem.li30_pct = 99;
  controls.rotems[0].extem.ml_pct = 2;
  controls.rotemRenderKey = null;
  controls.showRotems();
  const wideExtem = polyHeights($("rotem-traces").querySelectorAll("polygon")[0]);
  assert.ok(wideExtem.end > 14.0, `expected non-lytic EXTEM end half-height > 14 px, got ${wideExtem.end}`);
});

test("Controls keeps action button disabled while actionBusy and across ended or destroyed state", async (t) => {
  let resolveAction;
  let calls = 0;
  const { controls, $ } = setupControls(t, {
    send: () => {
      calls += 1;
      return new Promise((done) => { resolveAction = done; });
    },
  });

  const flushBtn = $("c-o2-flush");
  flushBtn.disabled = false;
  const pending = controls.performAction(flushBtn, "o2_flush", {});
  assert.equal(flushBtn.dataset.actionBusy, "true");
  assert.equal(flushBtn.disabled, true);
  // Concurrent action while actionBusy is ignored, and sync does not re-enable busy buttons.
  controls.sync(makeState({ o2_connected: true }), 11);
  assert.equal(flushBtn.disabled, true);
  await controls.performAction(flushBtn, "o2_flush", {});
  assert.equal(calls, 1);
  controls.ended = true;
  resolveAction({});
  await pending;
  assert.equal(flushBtn.disabled, true);
  controls.destroy();
  assert.equal(controls.destroyed, true);
});

test("drug cards apply ISO 26825:2020 syringe-label classes", (t) => {
  const { controls } = setupControls(t);
  assert.equal(controls.drugs.esmolol.card.dataset.iso, "antihypertensive");
  assert.equal(controls.drugs.labetalol.card.dataset.iso, "antihypertensive");
  assert.equal(controls.drugs.milri.card.dataset.iso, "antihypertensive");
  assert.equal(controls.drugs.amiodarone.card.dataset.iso, "misc");
  assert.equal(controls.drugs.heparin.card.dataset.iso, "anticoagulant");
  assert.equal(controls.drugs.naloxone.card.dataset.iso, "reversal-opioid");
  assert.equal(controls.drugs.flumazenil.card.dataset.iso, "reversal-benzo");
  assert.equal(controls.drugs.neostigmine.card.dataset.iso, "reversal-nmba");
  assert.equal(controls.drugs.protamine.card.dataset.iso, "reversal-anticoag");
  const txaSpec = BASE_INFO.drugs.find((d) => d.key === "txa");
  assert.equal(controls.drugs.txa.card.dataset.iso, "misc");
  assert.equal(controls.drugs.txa.bolus.value, String(txaSpec.default_bolus));
  assert.equal(controls.drugs.txa.rate.max, String(txaSpec.max_rate));
  assert.equal(controls.drugs.lidocaine.card.dataset.iso, "local");
  assert.equal(controls.medicationRows.get("sugammadex").card.dataset.iso, "reversal-nmba");

  const hemostasisGroup = controls.medicationGroups.find((g) => g.keys.includes("txa"));
  assert.ok(hemostasisGroup);
  assert.ok(hemostasisGroup.section.children.includes(controls.drugs.txa.card));
  controls.el("drug-search").value = "antifibrinolytic";
  controls.filterMedications();
  assert.equal(controls.drugs.txa.card.hidden, false);
  controls.el("drug-search").value = "";
  controls.filterMedications();
});

test("pending fluid and blood infusion counters and NIBP interval sync with controls", (t) => {
  const { controls, $ } = setupControls(t);
  controls.sync(makeState({
    nibp_interval: 120,
    pending_infusions: { fluid_ml: 380, blood_ml: 240 },
  }), 10);
  assert.equal($("fluid-pending").hidden, false);
  assert.match($("fluid-pending").textContent, /380 mL remaining/);
  assert.equal($("blood-pending").hidden, false);
  assert.match($("blood-pending").textContent, /240 mL remaining/);
  assert.equal($("c-nibp-interval").value, "120");

  controls.sync(makeState({
    pending_infusions: { fluid_ml: 0, blood_ml: 0 },
  }), 20);
  assert.equal($("fluid-pending").hidden, true);
  assert.equal($("blood-pending").hidden, true);
});

test("venous pre-oxygenator blood gas switches labels and suppresses arterial gas flags", (t) => {
  const { controls, $ } = setupControls(t);
  const baseAbg = {
    ph: 7.40, pa_co2: 40, pao2: 100, hco3: 24.0, base_excess: 0.0, lactate: 1.0,
    sodium: 140, potassium: 4.0, chloride: 103, ionized_calcium: 1.20, magnesium: 0.85,
    glucose: 100, sao2: 98.5, methb_pct: 0.5, hb: 13.5, fio2: 0.50,
  };
  controls.bloodGases = [
    { ...baseAbg, drawn_at: 10, ready_at: 20, site: "arterial" },
    { ...baseAbg, drawn_at: 20, ready_at: 35, site: "arterial", pa_co2: 42 },
  ];
  controls.sync(makeState(), 25, false, {});
  const tableBefore = $("abg-results").querySelector("table");
  const headRowBefore = tableBefore.tHead.children[0];
  assert.equal($("abg-title").textContent, "Arterial blood gas");
  assert.deepEqual(headRowBefore.children.slice(2).map((th) => th.textContent), ["0:10"]);

  // Second arterial ABG prepends incrementally in place (preserving header row identity).
  controls.syncTick(36, false, {});
  assert.equal($("abg-results").querySelector("table").tHead.children[0], headRowBefore);
  assert.deepEqual(headRowBefore.children.slice(2).map((th) => th.textContent), ["0:20", "0:10"]);

  // Adding a venous pre-oxygenator draw triggers a full layout rebuild switching labels and flags.
  controls.bloodGases.push({
    drawn_at: 30, ready_at: 40, site: "pre_oxy", ph: 7.31, pa_co2: 49, pao2: 42,
    hco3: 24.0, base_excess: -1.0, lactate: 2.5, sodium: 140, potassium: 4.1,
    chloride: 103, ionized_calcium: 1.20, magnesium: 0.85, glucose: 165,
    sao2: 71.0, methb_pct: 0.5, hb: 13.5, fio2: 0.50,
  });
  controls.syncTick(60, false, {});
  assert.equal($("abg-title").textContent, "Blood gas");
  const vTable = $("abg-results").querySelector("table");
  assert.notEqual(vTable.tHead.children[0], headRowBefore);
  assert.deepEqual(vTable.tHead.children[0].children.slice(2).map((th) => th.textContent), ["0:30 (Pre)", "0:20", "0:10"]);
  const vRows = new Map(vTable.tBodies[0].children.map((tr) => [tr.children[0].textContent, tr.children[2]]));
  assert.equal(vRows.get("PCO₂").className, "");
  assert.equal(vRows.get("PO₂").className, "");
  assert.equal(vRows.get("SO₂").className, "");
  assert.equal(vRows.get("pH").className, "");
  assert.equal(vRows.get("Glucose").className, ""); // 165 within 70-180 OR target
  assert.equal(vRows.get("Lactate").className, "abg-high");
});

test("pregnancy ABG reference ranges adapt by gestational age", (t) => {
  const term = setupControls(t, { info: { patient: { sex: "female", gestational_age_weeks: 38 } } });
  term.controls.bloodGases = [{
    drawn_at: 10, ready_at: 20, site: "arterial", ph: 7.43, pa_co2: 30, pao2: 105,
    hco3: 20.0, base_excess: -3.0, lactate: 1.1, sodium: 137, potassium: 3.9,
    chloride: 105, ionized_calcium: 1.18, magnesium: 0.80, glucose: 95,
    sao2: 98.5, methb_pct: 0.4, hb: 11.2, fio2: 0.21,
  }];
  term.controls.shownBloodGases = null;
  term.controls.time = 40;
  term.controls.showBloodGases();
  const termRows = new Map(
    term.$("abg-results").querySelector("table").tBodies[0].children.map((tr) => [tr.children[0].textContent, tr]),
  );
  assert.equal(termRows.get("PaCO₂").children[1].textContent, "25–33");
  assert.equal(termRows.get("PaCO₂").children[2].className, "");
  assert.equal(termRows.get("HCO₃⁻").children[1].textContent, "16–22");
  assert.equal(termRows.get("HCO₃⁻").children[2].className, "");
  assert.equal(termRows.get("Base excess").children[1].textContent, "−5 to 0");
  assert.equal(termRows.get("Base excess").children[2].className, "");
  assert.equal(termRows.get("Hb").children[1].textContent, "9.5–15.0");
  assert.equal(termRows.get("Hb").children[2].className, "");
  term.dispose();

  // Early first-trimester pregnancy uses 1st-trimester Hb without prematurely flagging PaCO2/HCO3.
  const early = setupControls(t, { info: { patient: { sex: "female", gestational_age_weeks: 8 } } });
  early.controls.bloodGases = [{
    drawn_at: 10, ready_at: 20, site: "arterial", ph: 7.42, pa_co2: 36, pao2: 102,
    hco3: 23.1, base_excess: -1.0, lactate: 1.0, sodium: 139, potassium: 4.0,
    chloride: 103, ionized_calcium: 1.20, magnesium: 0.85, glucose: 92,
    sao2: 98.5, methb_pct: 0.4, hb: 13.5, fio2: 0.21,
  }];
  early.controls.shownBloodGases = null;
  early.controls.time = 40;
  early.controls.showBloodGases();
  const earlyRows = new Map(
    early.$("abg-results").querySelector("table").tBodies[0].children.map((tr) => [tr.children[0].textContent, tr]),
  );
  assert.equal(earlyRows.get("PaCO₂").children[1].textContent, "35–45");
  assert.equal(earlyRows.get("PaCO₂").children[2].className, "");
  assert.equal(earlyRows.get("HCO₃⁻").children[1].textContent, "22–26");
  assert.equal(earlyRows.get("HCO₃⁻").children[2].className, "");
  assert.equal(earlyRows.get("Hb").children[1].textContent, "11.6–13.9");
  assert.equal(earlyRows.get("Hb").children[2].className, "");
});

test("CasePanel renderReview distinguishes outcome statuses and shows the 12-hour time-limit banner", (t) => {
  const { $ } = setupIndexDoc(t);
  const prevWin = globalThis.window;
  globalThis.window = { addEventListener: () => {}, print: () => {} };
  t.after(() => { globalThis.window = prevWin; });
  $("case-review-dialog").close = () => {};
  $("case-review-dialog").showModal = () => {};

  const panel = new CasePanel(async () => ({}), () => {}, BASE_INFO);
  try {
    panel.renderReview({
      name: "Cardiac arrest",
      mode: "independent",
      reason: "user",
      duration: 120,
      hints_used: 0,
      physiology: { lowest_map: 20, lowest_spo2: 90, hypotension_s: 70, hypoxemia_s: 0 },
      outcomes: [
        { id: "compressions", label: "Compressions within 1 minute of arrest", achieved: false, exempt: false, time: null },
        { id: "epinephrine", label: "Epinephrine 1 mg given for persistent VF", achieved: false, exempt: true, time: null },
        { id: "rosc", label: "Circulation restored", achieved: true, exempt: false, time: 103 },
      ],
      safety_events: [],
      learning_points: ["Start compressions as soon as arrest is recognized."],
      timeline: [],
    });
    const rows = $("case-review-content").querySelectorAll(".case-outcome-row");
    assert.equal(rows.length, 3);
    assert.equal(rows[0].children[1].textContent, "Not met");
    assert.match(rows[0].children[1].className, /\bis-missed\b/);
    assert.equal(rows[1].children[1].textContent, "Exempt");
    assert.match(rows[1].children[1].className, /\bis-exempt\b/);
    assert.equal(rows[2].children[1].textContent, "Met");
    assert.match(rows[2].children[1].className, /\bis-met\b/);

    panel.renderReview({
      name: "TIVA induction",
      mode: "guided",
      reason: "time_limit",
      duration: 43200,
      hints_used: 0,
      outcomes: [],
      safety_events: [],
      learning_points: [],
      physiology: { lowest_map: 80, lowest_spo2: 98, hypotension_s: 0, hypoxemia_s: 0 },
      timeline: [],
    });
    const banner = $("case-review-content").children.find((el) => el.className === "case-arrest-banner");
    assert.ok(banner);
    assert.equal(banner.textContent, "The case ended at the 12-hour simulation limit.");
  } finally {
    panel.destroy();
  }
});

test("CasePanel instructions collapse on request and reopen at the next step", (t) => {
  const { $ } = setupIndexDoc(t);
  const prevWin = globalThis.window;
  globalThis.window = { addEventListener: () => {}, print: () => {} };
  t.after(() => { globalThis.window = prevWin; });
  $("case-review-dialog").close = () => {};
  $("case-review-dialog").showModal = () => {};

  const panel = new CasePanel(async () => ({}), () => {}, BASE_INFO);
  try {
    const step = (index) => ({ index, mode: "guided", complete: false, briefing: "", observations: [], hint: null, actions: [] });
    panel.update(step(0));
    $("case-collapse").onclick();
    panel.update(step(0));
    assert.equal($("scenario").dataset.collapsed, "true");
    assert.equal($("case-collapse").getAttribute("aria-expanded"), "false");
    panel.update(step(1));
    assert.equal($("scenario").dataset.collapsed, undefined);
  } finally {
    panel.destroy();
  }
});

test("Controls destroyed or ended blocks send and stops mid-sequence airway updates", async (t) => {
  const { controls, $, sent } = setupControls(t, {
    send: async () => {
      if (sent.length === 1) controls.ended = true;
      return { ok: true };
    },
  });
  controls.sync(makeState({
    airway: "ETT",
    obstruction: 0,
    bronchospasm: 0,
    ards_shunt: 0,
  }), 10);
  // Direct send while ended is ignored except dismiss_feedback.
  controls.ended = true;
  assert.equal(await controls.send("airway", { mode: "Mask" }), undefined);
  assert.equal(sent.length, 0);
  assert.notEqual(await controls.send("dismiss_feedback", {}), undefined);
  assert.deepEqual(sent, [["dismiss_feedback", {}]]);
  sent.length = 0;
  // Mid-sequence airway editor submit aborts before sending the second command once ended flips true.
  controls.ended = false;
  $("c-obstruction").value = "40";
  $("c-obstruction").dispatchEvent(new Event("input"));
  $("c-bronchospasm").value = "35";
  $("c-bronchospasm").dispatchEvent(new Event("input"));
  const airwayApply = $("c-obstruction").closest(".vent-settings").querySelector(".setting-actions .primary");
  await airwayApply.onclick();
  assert.equal(sent.length, 1);
  controls.destroy();
  assert.equal(await controls.send("airway", { mode: "Mask" }), undefined);
  assert.equal(sent.length, 1);
});

test("drug cards expose dose-appropriate keyboard stepping increments", (t) => {
  const { controls, $ } = setupControls(t);
  assert.equal(controls.drugs.vaso.rate.dataset.step, "0.01");
  assert.equal(controls.drugs.remi.rate.dataset.step, "0.05");
  assert.equal(controls.drugs.naloxone.bolus.dataset.step, "0.01");
  assert.equal($("c-lipid-bolus").dataset.step, "10");
});

test("neuraxial forms reject blank inputs and clear epidural draft on null catheter removal", async (t) => {
  const { controls, $, sent } = setupControls(t, {
    send: async (cmd) => (cmd === "neuraxial_epidural_catheter" ? null : {}),
  });
  assert.equal($("c-spinal-dose").required, true);
  assert.equal($("c-epidural-vol").required, true);
  assert.equal($("c-epidural-rate").required, true);
  const countBefore = sent.length;
  $("c-spinal-dose").value = "";
  await $("c-spinal-give").onclick();
  $("c-epidural-vol").value = "";
  await $("c-epidural-bolus").onclick();
  $("c-epidural-rate").value = "";
  await $("c-epidural-rate-apply").onclick();
  assert.equal(sent.length, countBefore);

  controls.sync(makeState({ neuraxial: { epidural_catheter: true, epidural_rate: 8 } }), 5);
  controls.epiduralRateDraft = true;
  await $("c-epidural-remove").onclick();
  assert.equal(controls.epiduralRateDraft, false);
});

test("CasePanel freezeControls disables panel inputs, buttons, and ECG lead selector until destroy", (t) => {
  const { $ } = setupIndexDoc(t);
  const prevWin = globalThis.window;
  globalThis.window = { addEventListener: () => {}, print: () => {} };
  t.after(() => { globalThis.window = prevWin; });
  $("case-review-dialog").close = () => {};
  $("case-review-dialog").showModal = () => {};

  const panel = new CasePanel(async () => ({}), () => {}, BASE_INFO);
  const ids = ["run", "ecg-lead", "c-vent-power", "c-spinal-dose", "c-o2-flush"];
  for (const id of ids) assert.equal($(id).disabled, false);
  panel.freezeControls();
  for (const id of ids) assert.equal($(id).disabled, true);
  // Repeating freezeControls while already frozen still hides stale #clinical-feedback.
  $("clinical-feedback").hidden = false;
  panel.freezeControls();
  assert.equal($("clinical-feedback").hidden, true);
  panel.destroy();
  for (const id of ids) assert.equal($(id).disabled, false);
});

test("bedside exam in Exam & labs submits domains, and renders findings newest-first", async (t) => {
  const { $, sent } = setupControls(t, {
    send: async (name, args) => {
      if (name === "patient_exam") {
        return {
          exam: {
            time: args.domain === "neuro" ? 42.0 : 95.0,
            domain: args.domain,
            title: args.domain === "neuro" ? "Neuro" : "Chest",
            summary: args.domain === "neuro"
              ? "Awake, alert; follows commands; airway reflexes intact"
              : "Absent right breath sounds; asymmetric rise, right hyperresonance",
            status: args.domain === "chest" ? "critical" : "normal",
          },
        };
      }
      return {};
    },
  });
  assert.equal($("c-exam-neuro").textContent, "Neuro");
  assert.equal($("c-exam-chest").textContent, "Chest");
  assert.equal($("c-exam-circulation").textContent, "Pulse & skin");
  assert.equal($("c-exam-cardiac").textContent, "Heart & echo");
  assert.equal($("c-exam-neuraxial").textContent, "Neuraxial");
  assert.equal($("exam-card").hidden, true);

  await $("c-exam-neuro").onclick();
  assert.deepEqual(sent[0], ["patient_exam", { domain: "neuro" }]);
  assert.equal($("exam-card").hidden, false);
  assert.equal($("exam-results").children.length, 1);

  await $("c-exam-chest").onclick();
  assert.deepEqual(sent[1], ["patient_exam", { domain: "chest" }]);
  assert.equal($("exam-results").children.length, 2);
  // Newest finding renders first with critical status marker.
  const firstRow = $("exam-results").children[0];
  assert.equal(firstRow.dataset.status, "critical");
  assert.equal(firstRow.querySelector(".exam-log-domain").textContent, "Chest:");
  assert.match(firstRow.querySelector(".exam-log-text").textContent, /Absent right breath sounds/);
  assert.equal($("exam-earlier").hidden, true);

  // Repeating an exam replaces its row, moves the old finding to the earlier list, and reopens the drawer.
  $("exam-card").open = false;
  await $("c-exam-neuro").onclick();
  const domains = (id) => $(id).children.map((row) => row.querySelector(".exam-log-domain").textContent);
  assert.equal($("exam-card").open, true);
  assert.deepEqual(domains("exam-results"), ["Neuro:", "Chest:"]);
  assert.deepEqual(domains("exam-earlier-results"), ["Neuro:"]);
  assert.equal($("exam-earlier").hidden, false);
  assert.equal($("exam-earlier-label").textContent, "Earlier findings (1)");
});

test("JS ROTEM C1-Hermite amplitude and ML match Python coagulation.py across lysis and prolonged-CT curves", () => {
  for (const { ch, samples } of ROTEM_CASES) {
    for (const s of samples) {
      const jsAmp = rotemAmplitudeAt(ch, s.t);
      assert.ok(Math.abs(jsAmp - s.amp) < 1e-6, `${ch.name} t=${s.t}: js=${jsAmp} py=${s.amp}`);
      const jsProg = rotemChannelProgress(ch, s.t);
      if (s.mcf_mm === null) assert.equal(jsProg.mcf, null);
      else assert.ok(Math.abs(jsProg.mcf - s.mcf_mm) < 1e-6, `${ch.name} t=${s.t} mcf`);
      if (s.ml_pct === null) assert.equal(jsProg.ml, null);
      else assert.ok(Math.abs(jsProg.ml - s.ml_pct) < 1e-6, `${ch.name} t=${s.t} ml: js=${jsProg.ml} py=${s.ml_pct}`);
    }
  }
});

test("patient observation banner distinguishes opioid chest-wall rigidity from generalized rigidity", (t) => {
  const { controls, $ } = setupControls(t);
  controls.sync(makeState({ muscle_rigidity: false, chest_wall_rigidity: true }), 0);
  assert.match($("patient-observation").textContent, /Chest-wall rigidity/);
  assert.doesNotMatch($("patient-observation").textContent, /Generalized muscle rigidity/);
  controls.sync(makeState({ muscle_rigidity: true, chest_wall_rigidity: false }), 1);
  assert.match($("patient-observation").textContent, /Generalized muscle rigidity/);
  assert.doesNotMatch($("patient-observation").textContent, /Chest-wall rigidity/);
});

test("blocked lipid and defibrillator shock responses display clinical feedback without clearing UI", async (t) => {
  const blockedFeedback = { level: "blocked", code: "test_block", message: "Blocked for safety." };
  const { controls, $, sent } = setupControls(t, {
    send: async (cmd, args) => {
      if ((cmd === "fluid" && args?.kind === "lipid") || cmd === "shock") {
        return { feedback: blockedFeedback };
      }
      return {};
    },
  });
  controls.sync(makeState({ defibrillator: DEFIB_STATES[2] }), 5);

  await $("c-lipid-give").onclick();
  assert.equal($("clinical-feedback").hidden, false);
  assert.equal($("clinical-feedback").dataset.level, "blocked");
  assert.equal($("clinical-feedback-text").textContent, "Blocked for safety.");

  controls.showClinicalFeedback(null);
  assert.equal($("clinical-feedback").hidden, true);
  await $("c-shock").onclick();
  assert.equal($("clinical-feedback").hidden, false);
  assert.equal($("clinical-feedback-text").textContent, "Blocked for safety.");
  assert.deepEqual(sent.map(([cmd]) => cmd), ["fluid", "shock"]);
});

test("Controls.syncTick advances streaming ROTEM until complete_at and keeps resusWasUrgent aligned with CPR/PEA", (t) => {
  const { controls, $ } = setupControls(t);
  const ch = ROTEM_CASES[0].ch;
  controls.rotems = [{
    drawn_at: 0,
    started_at: 60,
    ready_at: 60,
    complete_at: 2760,
    extem: ch,
    intem: ch,
    heptem: ch,
    fibtem: ch,
    aptem: ch,
  }];
  controls.openTab("Labs");
  controls.sync(makeState(), 120, false, {});
  assert.match($("rotem-pending").textContent, /1:00 \/ 45:00/);
  assert.equal($("rotem-preliminary").hidden, false);

  // Past ready_at (60 s) but before complete_at (2760 s), syncTick keeps advancing the trace.
  controls.syncTick(660, false, {});
  assert.match($("rotem-pending").textContent, /10:00 \/ 45:00/);
  controls.syncTick(2760, false, {});
  assert.match($("rotem-pending").textContent, /Complete/);
  assert.equal($("rotem-preliminary").hidden, true);

  // Active CPR or PEA keeps resusWasUrgent true in syncTick so collapsing resus does not reopen on next sync.
  const resus = $("resus-module");
  controls.sync(makeState({ compressions: { active: true, since: 100 } }), 2765, false, {});
  assert.equal(resus.open, true);
  assert.equal(controls.resusWasUrgent, true);
  resus.open = false;
  controls.syncTick(2770, false, {});
  assert.equal(controls.resusWasUrgent, true);
  assert.equal(resus.open, false);

  controls.sync(makeState({ compressions: { active: false }, ecg_rhythm: "PEA" }), 2775, false, {});
  resus.open = false;
  controls.syncTick(2780, false, {});
  assert.equal(controls.resusWasUrgent, true);
  assert.equal(resus.open, false);

  // Ending the session disables drug inputs even when drug rates are unchanged since the prior sync.
  controls.sync(makeState(), 2782, false, {});
  assert.equal(controls.drugs.propofol.rate.disabled, false);
  controls.sync(makeState(), 2783, true, {});
  assert.equal(controls.drugs.propofol.rate.disabled, true);
  assert.equal(controls.drugs.nore.rate.disabled, true);

  // Time rewind via sync() resets rotemCompleteCursor so streaming ROTEM resumes on syncTick.
  controls.sync(makeState(), 120, false, {});
  assert.match($("rotem-pending").textContent, /1:00 \/ 45:00/);
  controls.syncTick(660, false, {});
  assert.match($("rotem-pending").textContent, /10:00 \/ 45:00/);
});

test("practice cases disable #c-vent-drive and session end hides feedback while allowing dismiss_feedback", async (t) => {
  const { controls, $, sent } = setupControls(t, {
    info: { scenario: { name: "Induction", mode: "guided", total: 3 } },
  });
  assert.equal($("c-vent-drive").disabled, true);
  controls.sync(makeState({ gas_supply: { vent_drive_mode: "o2_only" } }), 1, false, {});
  assert.equal($("c-vent-drive").disabled, true);

  // Ending the session hides #clinical-feedback, ignores late showClinicalFeedback and normal commands,
  // but still allows dismiss_feedback.
  controls.showClinicalFeedback({ level: "warning", message: "Check ventilation." });
  assert.equal($("clinical-feedback").hidden, false);
  controls.sync(makeState({ clinical_feedback: { level: "warning", message: "Check ventilation." } }), 5, true, {});
  assert.equal($("clinical-feedback").hidden, true);
  controls.showClinicalFeedback({ level: "blocked", message: "Late feedback." });
  assert.equal($("clinical-feedback").hidden, true);
  assert.equal(await controls.send("run", { running: true }), undefined);
  assert.equal(sent.length, 0);
  await $("clinical-feedback-dismiss").onclick();
  assert.deepEqual(sent, [["dismiss_feedback", undefined]]);
});

test("focused select reverts on rejection, pace-route defers output cap, ASRA clears epidural draft, and ropivacaine offers 0.75%", async (t) => {
  let paceResolver = null;
  const { controls, $, document } = setupControls(t, {
    send: (name) => {
      if (name === "bair_hugger") return Promise.resolve(undefined);
      if (name === "pacing") return new Promise((resolve) => { paceResolver = resolve; });
      if (name === "neuraxial_epidural_rate") {
        return Promise.resolve({
          feedback: { level: "blocked", code: "neuraxial_coagulopathy", message: "ASRA blocked" },
        });
      }
      return Promise.resolve({});
    },
  });
  controls.sync(makeState({
    bair_hugger: 0,
    pacemaker: { mode: "off", route: "transcutaneous", rate: 70, output_ma: 60 },
    neuraxial: { active: false, epidural_catheter: false, epidural_rate: 0 },
  }), 1, false, {});

  // 1. Focused direct-onchange <select> reverts even while focused when command is rejected.
  const bair = $("c-bair");
  document.activeElement = bair;
  bair.value = "43";
  await bair.onchange();
  assert.equal(bair.value, "0");
  document.activeElement = null;

  // 2. #c-pace-route defers #c-pace-output max/step change until command resolves.
  const route = $("c-pace-route");
  const paceOut = $("c-pace-output");
  assert.equal(paceOut.max, "200");
  route.value = "epicardial";
  const blockedPacing = route.onchange();
  assert.equal(paceOut.max, "200");
  paceResolver({ feedback: { level: "blocked", message: "Blocked" } });
  await blockedPacing;
  assert.equal(route.value, "transcutaneous");
  assert.equal(paceOut.max, "200");

  route.value = "epicardial";
  const okPacing = route.onchange();
  assert.equal(paceOut.max, "200");
  paceResolver({});
  await okPacing;
  assert.equal(paceOut.max, "25");
  assert.equal(paceOut.dataset.step, "0.5");

  // 3. #c-epidural-conc includes 0.75% for ropivacaine (not bupivacaine), and ASRA block clears draft.
  const epiDrug = $("c-epidural-drug");
  const epiConc = $("c-epidural-conc");
  epiDrug.value = "ropivacaine";
  epiDrug.onchange();
  const ropiVals = epiConc.children.map((opt) => opt.value);
  assert.ok(ropiVals.includes("0.75"));
  epiDrug.value = "bupivacaine";
  epiDrug.onchange();
  const bupiVals = epiConc.children.map((opt) => opt.value);
  assert.ok(!bupiVals.includes("0.75"));

  const epiRate = $("c-epidural-rate");
  epiRate.value = "10";
  epiRate.oninput();
  assert.equal(controls.epiduralRateDraft, true);
  await $("c-epidural-rate-apply").onclick();
  assert.equal(controls.epiduralRateDraft, false);
  assert.equal(epiRate.value, "0");
});

test("remimazolam, clevidipine, intraoperative position filtering, and arterial transducer zeroing bind and sync", async (t) => {
  const { controls, $, sent } = setupControls(t);
  assert.equal(controls.drugs.remimazolam.card.dataset.iso, "benzo");
  assert.ok(controls.drugs.remimazolam.target, "remimazolam exposes a TCI target input");
  assert.equal(controls.drugs.clevidipine.card.dataset.iso, "antihypertensive");
  assert.equal(controls.drugs.clevidipine.bolus, null, "clevidipine is infusion-only");

  // Position control sits in its own Machine fieldset outside Airway.
  const posRow = $("c-position-row");
  assert.equal(posRow.tag, "fieldset");
  assert.equal(posRow.parentElement?.id, "panel-machine");
  assert.notEqual(posRow.closest("fieldset"), $("c-airway").closest("fieldset"));

  // Full catalog positions stay in canonical order; restricted allowed_positions filters options and appends out-of-subset current position.
  const ALL_POSITIONS = BASE_CONTROLS.allowed_positions;
  assert.equal(ALL_POSITIONS.length, 7);
  controls.sync(makeState({ position: "supine", allowed_positions: ALL_POSITIONS }), 0);
  assert.deepEqual($("c-position").children.map((opt) => opt.value), ALL_POSITIONS);
  assert.equal($("c-position").value, "supine");

  controls.sync(makeState({ position: "prone", allowed_positions: ["supine", "prone"] }), 0.5);
  assert.deepEqual($("c-position").children.map((opt) => opt.value), ["supine", "prone"]);
  assert.equal($("c-position").value, "prone");

  controls.sync(makeState({ position: "sitting", allowed_positions: ["supine", "prone"] }), 0.75);
  assert.deepEqual($("c-position").children.map((opt) => opt.value), ["supine", "prone", "sitting"]);
  assert.equal($("c-position").value, "sitting");

  const zeroRow = $("c-art-zero-row");
  const zeroSelect = $("c-art-zero");
  assert.ok(zeroRow && zeroSelect, "arterial transducer zeroing select exists");
  assert.deepEqual(zeroSelect.children.map((opt) => opt.value), ["heart", "brain"]);
  controls.sync(makeState({ lines: { arterial: false, central: false, arterial_zero: "heart" } }), 1);
  assert.equal(zeroRow.hidden, true);
  controls.sync(makeState({ lines: { arterial: true, central: false, arterial_zero: "heart" } }), 2);
  assert.equal(zeroRow.hidden, false);
  assert.equal(zeroSelect.value, "heart");
  zeroSelect.value = "brain";
  await zeroSelect.onchange();
  assert.deepEqual(sent.at(-1), ["arterial_transducer_level", { level: "brain" }]);
  controls.sync(makeState({ lines: { arterial: true, central: false, arterial_zero: "brain" } }), 3);
  assert.equal(zeroSelect.value, "brain");

  // Controls.destroy() cleans all dynamically inserted observed select options.
  controls.syncHemorrhageRate(750);
  controls.syncRhythm("Agonal rhythm");
  assert.ok($("c-hem-rate").options.some((o) => o.dataset.observed === "true"));
  assert.ok($("c-rhythm").options.some((o) => o.dataset.observed === "true"));
  controls.destroy();
  assert.equal($("c-hem-rate").options.some((o) => o.dataset.observed === "true"), false);
  assert.equal($("c-rhythm").options.some((o) => o.dataset.observed === "true"), false);
});
