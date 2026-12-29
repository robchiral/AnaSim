// Page controller: loading, setup, and the running session.
import { $, clockTime, setHidden, setText } from "./display.js";
import { MonitorAudio } from "./audio.js";
import { enableNumberStepping } from "./stepping.js";
import { connect, exportRecordingBeforeNewSession } from "./transport.js";

// Session UI modules load in parallel with Pyodide worker startup rather than blocking it.
let sessionUiPromise = null;
function loadSessionUi() {
  if (!sessionUiPromise) {
    sessionUiPromise = Promise.all([
      import("./controls.js"),
      import("./monitor.js"),
      import("./trends.js"),
      import("./limits.js"),
      import("./case.js"),
    ]).then(([ctrlMod, monMod, trMod, limMod, caseMod]) => ({
      Controls: ctrlMod.Controls,
      Monitor: monMod.Monitor,
      Trends: trMod.Trends,
      AlarmLimits: limMod.AlarmLimits,
      CasePanel: caseMod.CasePanel,
    })).catch((error) => {
      sessionUiPromise = null;
      throw error;
    });
  }
  return sessionUiPromise;
}

// Narrower screens cannot show the monitor and its controls together.
const smallScreen = window.matchMedia("screen and (max-width: 999px)");

let transport;
const audio = new MonitorAudio();
enableNumberStepping(document);
const workspace = $("workspace");
const speedPresets = [...document.querySelectorAll(".speed-preset")];
const audioOptions = $("session-options");
const runBtn = $("run");
const statusEl = $("status");
const recordBtn = $("record");
const clockEl = $("clock");
const clockTimeEl = $("clock-time");
const machineViews = [...$("machine-view").querySelectorAll("button")];
// Loops or short trends sit beside the machine waveforms, or replace them on a small screen.
const singlePanel = window.matchMedia("screen and (max-width: 1230px)");
let machineView = "waveforms";
function setMachineView(view) {
  machineView = view;
  $("machine-loops").hidden = view !== "loops";
  $("machine-trends").hidden = view !== "trends";
  for (const button of machineViews) button.setAttribute("aria-pressed", String(button.dataset.view === view));
}
for (const button of machineViews) {
  button.onclick = () => setMachineView(machineView === button.dataset.view ? "waveforms" : button.dataset.view);
}
setMachineView(singlePanel.matches ? "waveforms" : "loops");
singlePanel.addEventListener("change", () => {
  if (!singlePanel.matches && machineView === "waveforms") setMachineView("loops");
});

let catalog = null;
let info = null;
let monitor = null;
let controls = null;
let casePanel = null;
let trends = null;
let limits = null;
let last = null;
let lastControls = null;
let sessionStartChain = Promise.resolve();
let sessionGen = 0;
let endShown = false;
let lastStepStatusKey = null;
let lastClockSecond = -1;
let lastClockStart = null;
const pending = new Map();
let nextId = 1;

function show(screen) {
  const wasHidden = $(screen).hidden;
  audioOptions.open = false;
  if (screen !== "app") {
    if (trends) trends.close();
    else $("trends-dialog").close();
    audio.stopPlayback();
  }
  for (const id of ["loading", "setup", "app"]) $(id).hidden = id !== screen;
  if (wasHidden) {
    window.scrollTo(0, 0);
    $(screen === "setup" ? "setup-title" : "run").focus({ preventScroll: true });
  }
}

function send(name, args = {}) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    transport.postMessage({ type: "cmd", id, name, args });
  });
}

// Show control command failures in a dialog.
function command(name, args) {
  return send(name, args).catch((message) => { alertDialog("Command failed", message); });
}

function onMessage({ data }) {
  switch (data.type) {
    case "load_progress": {
      const progress = $("loading-progress");
      progress.setAttribute("aria-valuenow", String(data.stage - 1));
      progress.setAttribute("aria-valuetext", `${data.label}, step ${data.stage} of 3`);
      for (const [index, segment] of [...progress.children].entries()) {
        segment.dataset.state = index < data.stage - 1 ? "complete" : index === data.stage - 1 ? "active" : "";
      }
      $("loading-status").textContent = data.label;
      break;
    }
    case "load_error":
      $("loading-status").textContent = `AnaSim could not load: ${data.message}`;
      $("loading-status").classList.add("error");
      $("loading-progress").hidden = true;
      break;
    case "ready":
      catalog = data.catalog;
      buildSetup();
      show("setup");
      break;
    case "created": {
      const gen = ++sessionGen;
      destroySessionUi();
      sessionStartChain = startSession(data.info, gen).catch((error) => {
        if (gen === sessionGen) {
          onMessage({ data: { type: "error", message: String(error?.message || error) } });
        }
      });
      break;
    }
    case "create_error":
      setupError(data.message);
      break;
    case "tick":
      if (monitor && controls) {
        onTick(data.snap);
      } else {
        const pendingSnap = data.snap;
        const gen = sessionGen;
        sessionStartChain.then(() => {
          if (gen === sessionGen && monitor && controls) onTick(pendingSnap);
        });
      }
      break;
    case "result": {
      const request = pending.get(data.id);
      pending.delete(data.id);
      if (!request) break;
      if ("error" in data) request.reject(data.error);
      else request.resolve(data.value);
      break;
    }
    case "error": {
      audio.resetSession(info?.sample_interval);
      for (const request of pending.values()) request.reject(data.message);
      pending.clear();
      const applyErrorFreeze = () => {
        audio.resetSession(info?.sample_interval);
        if (controls) controls.ended = true;
        if (last) {
          last = { ...last, running: false, ended: true, recording: false };
          updateBar(last);
        }
        casePanel?.freezeControls();
        limits?.setDisabled(true);
      };
      if (controls && casePanel && limits) {
        applyErrorFreeze();
      } else {
        const gen = sessionGen;
        sessionStartChain.then(() => {
          if (gen === sessionGen) applyErrorFreeze();
        });
      }
      if (!$("setup")?.hidden && $("setup-start")?.disabled) {
        setupError(data.message);
      } else {
        if ($("setup-start")?.disabled) setupError(data.message);
        alertDialog("Simulation stopped", data.message);
      }
      break;
    }
  }
}

// --- Setup ------------------------------------------------------------

const BASE_PRESET = {
  age: 40, sex: "male", weight: 70, height: 170, baseline_hb: 13.5,
  renal_function: "1.0", hepatic_function: "1.0",
  coronary_flow_reserve: "5", heart_failure: "none",
  aortic_stenosis: false, pulmonary_hypertension: false,
  chronic_acei_arb: false, chronic_beta_blocker: false,
  copd_severity: "0",
  type2_diabetes: false,
  surgical_site: "other", pregnant: false, gestational_age_weeks: 28, position: "supine",
};

const PATIENT_PRESETS = {
  healthy: { ...BASE_PRESET },
  elderly_cad: {
    ...BASE_PRESET,
    age: 76, weight: 74, height: 172, baseline_hb: 11.8,
    renal_function: "0.8", coronary_flow_reserve: "2", heart_failure: "hfpef",
    surgical_site: "upper_abdominal",
  },
  obese_copd: {
    ...BASE_PRESET,
    age: 64, weight: 128, height: 174, baseline_hb: 14.8,
    copd_severity: "0.65", surgical_site: "lower_abdominal",
  },
  obstetric: {
    ...BASE_PRESET,
    age: 31, sex: "female", weight: 64, height: 165, baseline_hb: 11.2,
    surgical_site: "lower_abdominal", pregnant: true, gestational_age_weeks: 38,
  },
};

function buildCaseBrowser(scenarios) {
  const browser = $("case-browser");
  browser.replaceChildren();
  const groups = [
    { key: "routine", title: "Routine" },
    { key: "crisis", title: "Crisis" },
  ];
  let first = true;
  for (const group of groups) {
    const matching = scenarios.filter((s) => (s.category ?? "routine") === group.key);
    if (!matching.length) continue;
    const section = document.createElement("div");
    section.className = "case-group";
    const heading = document.createElement("div");
    heading.className = "case-group-title";
    heading.textContent = group.title;
    section.append(heading);
    const list = document.createElement("div");
    list.className = "case-list";
    for (const scenario of matching) {
      const item = document.createElement("label");
      item.className = "case-item";
      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "scenario_id";
      radio.value = scenario.id;
      if (first) {
        radio.checked = true;
        first = false;
      }
      const title = document.createElement("span");
      title.className = "case-item-title";
      title.textContent = scenario.label;
      const meta = document.createElement("span");
      meta.className = "case-item-meta";
      const startTag = scenario.start_mode === "awake" ? "Awake" : "Maintenance";
      const maintTag = scenario.maint_type === "balanced" ? "Sevo" : "TIVA";
      meta.textContent = `${startTag} · ${maintTag}`;
      item.append(radio, title, meta);
      list.append(item);
    }
    section.append(list);
    browser.append(section);
  }
}

function setupStartLabel(form) {
  return form?.elements?.session?.value === "case" ? "Start case" : "Open session";
}

function buildSetup() {
  const form = $("setup-form");
  $("version").textContent = `v${catalog.version}`;
  for (const [name, [min, max]] of Object.entries(catalog.ranges)) {
    if (form.elements[name]) Object.assign(form.elements[name], { min, max });
  }
  buildCaseBrowser(catalog.scenarios);

  const syncMaintenance = () => {
    $("maintenance-row").hidden = form.elements.mode.value !== "steady_state";
  };
  for (const radio of form.elements.mode) radio.onchange = syncMaintenance;
  syncMaintenance();

  const arterialLine = form.elements.arterial_line_enabled;
  let arterialLineChoice = arterialLine.checked;
  arterialLine.addEventListener("change", () => { arterialLineChoice = arterialLine.checked; });

  const centralLine = form.elements.central_line_enabled;
  let centralLineChoice = centralLine.checked;
  centralLine.addEventListener("change", () => { centralLineChoice = centralLine.checked; });

  const positionField = form.elements.position;
  let positionChoice = positionField?.value ?? "supine";
  positionField?.addEventListener("change", () => {
    if (!positionField.disabled) positionChoice = positionField.value;
  });

  // Cases set their own starting state; open simulation asks for it.
  const syncSession = () => {
    const isCase = form.elements.session.value === "case";
    $("case-fields").hidden = !isCase;
    $("initial-state").hidden = isCase;
    setText($("setup-start"), setupStartLabel(form));
    const selectedId = form.elements.scenario_id.value;
    const scenario = catalog.scenarios.find((s) => s.id === selectedId) ?? catalog.scenarios[0];
    if (scenario) setText($("case-summary"), scenario.summary);
    const artInPlace = isCase && Boolean(scenario?.arterial_line);
    arterialLine.checked = artInPlace || arterialLineChoice;
    arterialLine.disabled = artInPlace;
    const lineInPlace = isCase && Boolean(scenario?.central_line);
    centralLine.checked = lineInPlace || centralLineChoice;
    centralLine.disabled = lineInPlace;
    if (positionField) {
      const fixedPos = isCase && scenario?.position ? scenario.position : null;
      positionField.value = fixedPos ?? positionChoice;
      positionField.disabled = Boolean(fixedPos);
    }
  };
  for (const radio of form.elements.session) radio.onchange = syncSession;
  $("case-browser").addEventListener("change", syncSession);

  syncSession();

  const syncPregnancy = () => {
    const female = form.elements.sex.value === "female";
    $("pregnancy-choice").hidden = !female;
    if (!female) form.elements.pregnant.checked = false;
    const pregnant = form.elements.pregnant.checked;
    setText($("weight-label"), pregnant ? "Pre-preg weight" : "Weight");
    const weightCell = $("weight-label")?.closest?.(".param-cell");
    if (weightCell) {
      weightCell.title = pregnant
        ? "Pre-pregnancy body weight (kg); gestational mass and blood-volume changes are modeled separately."
        : "";
    }
    $("gestation-row").hidden = !pregnant;
  };
  form.elements.sex.onchange = syncPregnancy;
  form.elements.pregnant.onchange = syncPregnancy;
  syncPregnancy();

  const presetButtons = [...form.querySelectorAll("[data-preset]")];
  const syncPresetHighlight = () => {
    const f = form.elements;
    for (const button of presetButtons) {
      const preset = PATIENT_PRESETS[button.dataset.preset];
      const matches = Object.entries(preset).every(([key, val]) => {
        if (!preset.pregnant && key === "gestational_age_weeks") return true;
        const field = f[key];
        if (!field || field.disabled) return true;
        return field.type === "checkbox" ? field.checked === Boolean(val) : String(field.value) === String(val);
      });
      button.setAttribute("aria-pressed", String(matches));
    }
  };
  for (const button of presetButtons) {
    button.onclick = () => {
      const preset = PATIENT_PRESETS[button.dataset.preset];
      const f = form.elements;
      for (const [key, val] of Object.entries(preset)) {
        const field = f[key];
        if (!field || field.disabled) continue;
        if (field.type === "checkbox") field.checked = Boolean(val);
        else field.value = String(val);
      }
      syncPregnancy();
      syncSummaries();
      $("setup-error").hidden = true;
    };
  }

  const syncSummaries = () => {
    const f = form.elements;
    const severity = (field) => field.selectedOptions[0].textContent.split(" (")[0].toLowerCase();
    const list = (items, empty) => {
      const text = items.join(", ");
      return text ? text.charAt(0).toUpperCase() + text.slice(1) : empty;
    };
    const w = f.weight.valueAsNumber;
    const h = f.height.valueAsNumber;
    const bmi = w > 0 && h > 0 ? w / ((h / 100) ** 2) : NaN;
    setText($("setup-bmi"), Number.isFinite(bmi) ? bmi.toFixed(1) : "--");

    const organs = [];
    if (Number(f.renal_function.value) !== 1) organs.push(`${severity(f.renal_function)} renal impairment`);
    if (Number(f.hepatic_function.value) !== 1) organs.push(`${severity(f.hepatic_function)} hepatic impairment`);
    setText($("organ-function-summary"), list(organs, "Normal"));
    const conditions = [];
    if (Number(f.coronary_flow_reserve.value) < 5) conditions.push(`${severity(f.coronary_flow_reserve)} coronary disease`);
    if (f.heart_failure.value !== "none") conditions.push(f.heart_failure.value === "hfref" ? "HFrEF" : "HFpEF");
    if (f.aortic_stenosis?.checked) conditions.push("severe AS");
    if (f.pulmonary_hypertension?.checked) conditions.push("chronic PH");
    if (f.chronic_acei_arb?.checked) conditions.push("ACEi/ARB");
    if (f.chronic_beta_blocker?.checked) conditions.push("beta-blocker");
    if (Number(f.copd_severity.value) > 0) conditions.push(`${severity(f.copd_severity)} COPD`);
    if (f.type2_diabetes.checked) conditions.push("Type 2 diabetes");
    if (f.surgical_site.value !== "other") conditions.push(`${severity(f.surgical_site)} surgery`);
    if (f.position.value !== "supine") conditions.push(f.position.selectedOptions[0].textContent.toLowerCase());
    if (f.pregnant.checked) conditions.push(`${f.gestational_age_weeks.value} weeks pregnant`);
    setText($("clinical-conditions-summary"), list(conditions, "None"));
    syncPresetHighlight();
  };
  const onSetupEdit = () => {
    syncSummaries();
    $("setup-error").hidden = true;
  };
  form.addEventListener("input", onSetupEdit);
  form.addEventListener("change", onSetupEdit);
  syncSummaries();

  form.onsubmit = (event) => {
    event.preventDefault();
    const params = readSetup(form);
    if (!params) return;
    $("setup-error").hidden = true;
    $("setup-start").disabled = true;
    $("setup-cancel").disabled = true;
    $("setup-start").textContent = "Preparing session…";
    transport.postMessage({ type: "create", params });
  };
  $("setup-cancel").onclick = () => show("app");
}

function readSetup(form) {
  const f = form.elements;
  const params = { gestational_age_weeks: 0, position: "supine" };
  const numeric = ["age", "weight", "height", "baseline_hb"];
  if (f.pregnant.checked) numeric.push("gestational_age_weeks");
  for (const name of numeric) {
    const input = f[name];
    const value = Number(input.value);
    if (input.value === "" || !Number.isFinite(value) || value < Number(input.min) || value > Number(input.max)) {
      const labelEl = input.closest("label");
      const label = (labelEl.querySelector(".param-head > span:first-child") ?? labelEl.firstChild).textContent.trim();
      setupError(`${label} must be between ${input.min} and ${input.max}.`);
      for (let details = input.closest("details"); details; details = details.parentElement.closest("details")) {
        details.open = true;
      }
      input.focus();
      return null;
    }
    params[name] = value;
  }
  params.sex = f.sex.value;
  params.renal_function = Number(f.renal_function.value);
  params.hepatic_function = Number(f.hepatic_function.value);
  params.coronary_flow_reserve = Number(f.coronary_flow_reserve.value);
  params.heart_failure = f.heart_failure.value;
  params.aortic_stenosis = Boolean(f.aortic_stenosis?.checked);
  params.pulmonary_hypertension = Boolean(f.pulmonary_hypertension?.checked);
  params.chronic_acei_arb = Boolean(f.chronic_acei_arb?.checked);
  params.chronic_beta_blocker = Boolean(f.chronic_beta_blocker?.checked);
  params.copd_severity = Number(f.copd_severity.value);
  params.type2_diabetes = f.type2_diabetes.checked;
  params.surgical_site = f.surgical_site.value;
  params.position = f.position.value;
  params.arterial_line_enabled = f.arterial_line_enabled.checked;
  params.central_line_enabled = f.central_line_enabled.checked;
  params.tci_enabled = f.tci_enabled.checked;
  params.patient_variability = f.patient_variability.checked;
  if (f.session.value === "case") {
    params.scenario_id = f.scenario_id.value;
    params.practice_mode = f.guidance.value;
  } else {
    params.mode = f.mode.value;
    params.maint_type = f.maint_type.value;
  }
  return params;
}

function setupError(message) {
  $("setup-error").textContent = message;
  $("setup-error").hidden = false;
  $("setup-start").disabled = false;
  $("setup-cancel").disabled = false;
  $("setup-start").textContent = setupStartLabel($("setup-form"));
}

// --- Session ------------------------------------------------------------

function destroySessionUi() {
  monitor?.destroy();
  controls?.destroy();
  casePanel?.destroy();
  trends?.destroy();
  limits?.destroy();
  monitor = null;
  controls = null;
  casePanel = null;
  trends = null;
  limits = null;
  last = null;
  lastControls = null;
}

async function startSession(sessionInfo, gen) {
  const { Controls, Monitor, Trends, AlarmLimits, CasePanel } = await loadSessionUi();
  if (gen !== sessionGen) return;
  info = sessionInfo;
  audio.resetSession(info.sample_interval);
  destroySessionUi();
  endShown = false;
  lastStepStatusKey = null;
  delete $("step-instruction").dataset.instruction;
  $("setup-start").disabled = false;
  $("setup-cancel").disabled = false;
  $("setup-start").textContent = setupStartLabel($("setup-form"));
  $("setup-cancel").hidden = false;
  show("app");
  workspace.scrollTop = 0;

  monitor = new Monitor(info);
  controls = new Controls(info, command);
  casePanel = new CasePanel(command, newSession, info);
  trends = new Trends(info);
  limits = new AlarmLimits(info, send, (thresholds) => {
    monitor.populateLimits(thresholds);
    trends.setThresholds(thresholds);
  });
  monitor.onLinesChanged = () => limits.syncTiles();
  controls.onViewChanged = () => {
    if (last?.scenario) updateScenario(last.scenario);
  };
  $("record").title = info.recordings_dir
    ? `Record time-series data to a CSV file in ${info.recordings_dir}.`
    : "Record time-series data and download it as CSV when you stop.";

  const scenario = info.scenario;
  $("scenario").hidden = !scenario;
  if (scenario) $("scenario-name").textContent = scenario.name;
}

function onTick(snap) {
  const controlsChanged = snap.controls !== null && snap.controls !== undefined;
  if (controlsChanged) lastControls = snap.controls;
  else if (lastControls) snap.controls = lastControls;
  last = snap;
  audio.update(snap);
  monitor.update(snap);
  const ended = snap.ended || Boolean(snap.scenario?.complete);
  if (controlsChanged || !controls.syncTick) {
    controls.sync(snap.controls, snap.time, ended, snap.alarms);
  } else {
    controls.syncTick(snap.time, ended, snap.alarms);
  }
  trends.update(snap);
  updateBar(snap);
  if (info.scenario) updateScenario(snap.scenario);
  if (snap.ended || snap.scenario?.complete) {
    casePanel.freezeControls();
    limits?.setDisabled(true);
  }
  if (snap.download) downloadRecording(snap.download);
  if (snap.notice) alertDialog("Recording failed", snap.notice);
  if (snap.ended && !endShown && !snap.scenario?.debrief) {
    if (snap.end_reason === "cardiac_arrest" && snap.arrest_reason) {
      endShown = true;
      confirmDialog(
        "Simulation endpoint reached",
        `Cardiac arrest: ${snap.arrest_reason}.\n\nProlonged ischemia has left the heart unable to recover.`,
        [["Review final state", "outlined"], ["Start a new session", "primary"]],
      ).then((choice) => choice === 1 && newSession());
    } else if (snap.end_reason === "time_limit") {
      endShown = true;
      confirmDialog(
        "Simulation time limit reached",
        "This session reached the 12-hour simulation limit.\n\nReview the final state or start a new session.",
        [["Review final state", "outlined"], ["Start a new session", "primary"]],
      ).then((choice) => choice === 1 && newSession());
    }
  }
}

function updateBar(snap) {
  let label, variant;
  if (snap.ended) {
    [label, variant] = ["Ended", "primary"];
  } else if (snap.running) {
    [label, variant] = ["Pause", "outlined"];
  } else if (snap.time > 0) {
    [label, variant] = ["Resume", "primary outlined"];
  } else {
    [label, variant] = ["Start", "primary"];
  }
  setText(runBtn, label);
  const runClass = `btn ${variant}`;
  if (runBtn.className !== runClass) runBtn.className = runClass;
  if (runBtn.disabled !== snap.ended) runBtn.disabled = snap.ended;
  for (const preset of speedPresets) {
    const pressed = String(Number(preset.dataset.speed) === snap.speed);
    if (preset.getAttribute("aria-pressed") !== pressed) preset.setAttribute("aria-pressed", pressed);
    if (preset.disabled !== snap.ended) preset.disabled = snap.ended;
  }
  const achieved = snap.achieved_speed >= 10 ? Math.round(snap.achieved_speed) : snap.achieved_speed;
  setText(statusEl, snap.running && snap.lagging ? `Actual ${achieved}×` : "");

  const recStr = String(snap.recording);
  if (recordBtn.getAttribute("aria-pressed") !== recStr) recordBtn.setAttribute("aria-pressed", recStr);
  const hasPendingDownload = Boolean(snap.pending_download);
  setText(recordBtn, snap.recording ? "Stop recording" : (hasPendingDownload ? "Retry download" : "Record"));
  const recDisabled = Boolean(snap.ended && !snap.recording && !hasPendingDownload);
  if (recordBtn.disabled !== recDisabled) recordBtn.disabled = recDisabled;

  const total = Math.floor(snap.time);
  const clockStart = info?.clock_start ?? null;
  if (total !== lastClockSecond || clockStart !== lastClockStart) {
    lastClockSecond = total;
    lastClockStart = clockStart;
    const pad = (n) => String(n).padStart(2, "0");
    setText(clockEl, `${pad(Math.floor(total / 3600))}:${pad(Math.floor((total % 3600) / 60))}:${pad(total % 60)}`);
    setText(clockTimeEl, clockTime(clockStart, snap.time));
  }
}

function normalizeStepText(text) {
  return text.replace(/\s+/g, " ").trim().toLowerCase().replace(/\.$/, "");
}

const scenarioEls = {
  status: $("step-status"),
  next: $("step-next"),
  target: $("step-target"),
  instruction: $("step-instruction"),
  title: $("step-title"),
  count: $("scenario-count"),
};

function updateScenario(step) {
  casePanel.update(step);
  if (step.mode === "independent" || step.complete) return;
  const total = info.scenario.total;
  const { status, next, target, instruction: instructionEl, title, count } = scenarioEls;
  setText(title, step.title);
  // Instructions are authored in anasim/scenarios with simple <b>, <i>, and <br> markup.
  if (instructionEl.dataset.instruction !== step.instruction) {
    instructionEl.innerHTML = step.instruction;
    instructionEl.dataset.instruction = step.instruction;
    instructionEl.dataset.normalizedInstruction = normalizeStepText(instructionEl.textContent);
  }
  setText(count, `Step ${step.index + 1} of ${total}`);
  setHidden(target, !step.target_tab || controls.currentTab === step.target_tab);
  if (step.target_tab) {
    const tab = controls.tabs.find((button) => button.dataset.tab === step.target_tab);
    setText(target, `Open ${tab.textContent.toLowerCase()}`);
  }
  const statusKey = `${step.met ? 1 : 0}\0${step.status}\0${step.instruction}`;
  if (statusKey !== lastStepStatusKey) {
    lastStepStatusKey = statusKey;
    const instruction = instructionEl.dataset.normalizedInstruction ?? normalizeStepText(instructionEl.textContent);
    const cue = normalizeStepText(step.status);
    const repeated = instruction === cue || instruction.startsWith(`${cue} `) || instruction.startsWith(`${cue}.`);
    setText(status, step.met || repeated ? "" : step.status);
  }
  const nextDisabled = !step.met;
  if (next.disabled !== nextDisabled) next.disabled = nextDisabled;
  setText(next, step.met && step.index === total - 1 ? "Finish and review" : "Continue");
}

$("step-next").onclick = () => command("scenario_next");
$("step-target").onclick = () => {
  const target = last?.scenario?.target_tab;
  if (!target) return;
  controls.openTab(target);
  controls.tabs.find((tab) => tab.dataset.tab === target).focus();
};

$("run").onclick = () => last && command("run", { running: !last.running });
$("measure-nibp").onclick = () => command("nibp");
function switchEcgLead() {
  if (!monitor || last?.ended) return;
  const targetMonitor = monitor;
  const lead = targetMonitor.lead === "II" ? "V5" : "II";
  command("ecg_lead", { lead }).then((result) => {
    if (result && monitor === targetMonitor) targetMonitor.setLead(result.ecg_lead);
  });
}
$("ecg-lead").onclick = switchEcgLead;
$("c-nibp-interval").onchange = () => command("nibp_interval", { seconds: Number($("c-nibp-interval").value) });
$("nmb-mode").onchange = () => command("nmb_mode", { mode: $("nmb-mode").value });
$("nmb-repeat").onchange = () => command("nmb_repeat", { seconds: Number($("nmb-repeat").value) });
$("nmb-measure").onclick = () => command("nmb_measure");
for (const preset of speedPresets) {
  preset.onclick = () => command("speed", { value: Number(preset.dataset.speed) });
}
$("record").onclick = async () => {
  audioOptions.open = false;
  if (!last) return;
  const active = !(last.recording || last.pending_download);
  const result = await command("record", { active });
  if (result && (result.chunks || result.bytes || result.csv)) downloadRecording(result);
};
$("new-session").onclick = () => {
  audioOptions.open = false;
  newSession();
};
document.addEventListener("pointerdown", (event) => {
  if (!audioOptions.contains(event.target)) audioOptions.open = false;
});
audioOptions.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !audioOptions.open) return;
  event.preventDefault();
  audioOptions.open = false;
  audioOptions.querySelector("summary").focus();
});

// --- Keyboard shortcuts -----------------------------------------------

const SHORTCUTS = [
  [["Space"], "Start or pause"],
  [["1", "2", "5", "0"], "Speed 1×, 2×, 5×, or 10×"],
  [["N"], "Measure NIBP"],
  [["S"], "Silence alarms for 2 minutes"],
  [["M"], "Sound on or off"],
  [["T"], "Switch between loops and trends"],
  [["L"], "Switch ECG lead (II or V5)"],
  [["B"], "Give one bag breath"],
  [["↑", "↓"], "Step a focused number (Shift: 10 steps)"],
  [["?"], "This list"],
];
const SPEED_KEYS = { 1: "1", 2: "2", 5: "5", 0: "10" };
const MODAL_DIALOGS = ["dialog", "limits-dialog", "shortcuts-dialog", "case-review-dialog"];

function buildShortcutList() {
  const list = $("shortcut-list");
  if (!list) return;
  list.replaceChildren(...SHORTCUTS.flatMap(([keys, text]) => {
    const dt = document.createElement("dt");
    dt.append(...keys.map((key) => Object.assign(document.createElement("kbd"), { textContent: key })));
    return [dt, Object.assign(document.createElement("dd"), { textContent: text })];
  }));
}
buildShortcutList();

function showShortcuts() {
  audioOptions.open = false;
  if (!$("shortcuts-dialog").open) $("shortcuts-dialog").showModal();
}
$("show-shortcuts").onclick = showShortcuts;

document.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.repeat || event.ctrlKey || event.metaKey || event.altKey || event.isComposing) return;
  if ($("app").hidden || !last) return;
  const target = event.target;
  if (target?.closest?.("input, select, textarea, [contenteditable='true']")) return;
  if (MODAL_DIALOGS.some((id) => $(id)?.open)) return;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  const click = (id) => {
    const button = $(id);
    if (button && !button.disabled && !button.hidden) button.click();
  };
  switch (key) {
    case " ":
      // Buttons and links keep their own Space behavior.
      if (target?.closest?.("button, summary, a, [role='button']")) return;
      click("run");
      break;
    case "1": case "2": case "5": case "0":
      speedPresets.find((preset) => preset.dataset.speed === SPEED_KEYS[key])?.click();
      break;
    case "n": click("measure-nibp"); break;
    case "s": audio.toggleSilence(); break;
    case "m": if (!$("sound-toggle").disabled) audio.setEnabled(!audio.enabled); break;
    case "t": setMachineView(machineView === "trends" ? "loops" : "trends"); break;
    case "l": switchEcgLead(); break;
    case "b": click("c-bag-breath"); break;
    case "?": showShortcuts(); break;
    default: return;
  }
  event.preventDefault();
});

let startingNewSession = false;

async function newSession() {
  if (startingNewSession) return false;
  startingNewSession = true;
  try {
    const proceed = await exportRecordingBeforeNewSession({
      snap: last,
      getCurrentSnap: () => last,
      send,
      downloadRecording,
      confirmDialog,
      retainRecordings: Boolean(info?.recordings_dir),
      onExportFailed: (snap) => updateBar(snap),
    });
    if (!proceed) return false;
    // The old session may already have stopped; the next one replaces it either way.
    await send("run", { running: false }).catch(() => {});
    show("setup");
    return true;
  } finally {
    startingNewSession = false;
  }
}

function download(filename, data, type = "text/csv;charset=utf-8") {
  const parts = Array.isArray(data) ? data : [data];
  const url = URL.createObjectURL(new Blob(parts, { type }));
  const link = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadRecording(payload) {
  download(payload.filename, payload.chunks ?? payload.bytes ?? payload.csv);
  if (payload.actions_filename && payload.actions_jsonl) {
    download(payload.actions_filename, payload.actions_jsonl, "application/x-ndjson;charset=utf-8");
  }
}

// --- Dialogs ------------------------------------------------------------

let dialogQueue = Promise.resolve();

function confirmDialog(title, text, buttons) {
  const run = () => new Promise((resolve) => {
    const dialog = $("dialog");
    $("dialog-title").textContent = title;
    $("dialog-text").textContent = text;
    const row = $("dialog-buttons");
    row.replaceChildren();
    let settled = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      dialog.oncancel = null;
      resolve(value);
    };
    buttons.forEach(([label, variant], index) => {
      const button = Object.assign(document.createElement("button"), {
        type: "button",
        className: `btn ${variant}`,
        textContent: label,
      });
      button.onclick = () => {
        if (dialog.open) dialog.close();
        finish(index);
      };
      row.append(button);
    });
    dialog.oncancel = (event) => {
      event?.preventDefault?.();
      if (dialog.open) dialog.close();
      finish(-1);
    };
    if (!dialog.open) dialog.showModal();
  });
  const next = dialogQueue.then(run, run);
  dialogQueue = next.then(() => undefined, () => undefined);
  return next;
}

function alertDialog(title, text) {
  return confirmDialog(title, text, [["OK", "primary"]]);
}

smallScreen.addEventListener("change", () => {
  if (smallScreen.matches && last?.running) command("run", { running: false });
});
// Nothing is downloaded until the screen is large enough.
while (smallScreen.matches) {
  await new Promise((resolve) => smallScreen.addEventListener("change", resolve, { once: true }));
}

try {
  transport = await connect(onMessage);
  loadSessionUi().catch(() => {});
} catch (error) {
  onMessage({ data: { type: "load_error", message: error.message } });
}
