// Machine, medication, circulation, and event controls.
// Numeric settings remain drafts until explicitly applied.
import { $, minutesSeconds, setHidden, setText } from "./display.js";
import { SettingsEditor } from "./settings.js";

const editors = new WeakMap();
const MIN_DELIVERABLE_PRESSURE_CMH2O = 0.5;
const MIN_DELIVERABLE_TV_ML = 20;
const ECMO_MODE_LABELS = { vv_ecmo: "VV ECMO", va_ecmo: "VA ECMO", cpb: "CPB" };

function bagBreathBlocked(c) {
  const maskUnsealed = c.airway === "Mask" && Number(c.mask_seal ?? 100) <= 0;
  const lowTv = c.bag?.tv !== undefined && Number(c.bag.tv) < MIN_DELIVERABLE_TV_ML;
  return (
    c.airway === "None"
    || c.vent.on
    || c.bag_mask
    || Number(c.apl) < MIN_DELIVERABLE_PRESSURE_CMH2O
    || maskUnsealed
    || lowTv
  );
}

function setValue(input, value) {
  if (editors.has(input)) {
    editors.get(input).sync(input, value);
    return;
  }
  if (document.activeElement === input) return;
  const text = String(value);
  if (input.value !== text) input.value = text;
}

function setPressed(button, pressed, text) {
  const value = String(pressed);
  if (button.getAttribute("aria-pressed") !== value) button.setAttribute("aria-pressed", value);
  if (text !== undefined) setText(button, text);
}

function setDisabled(el, disabled) {
  const val = Boolean(disabled);
  if (el && el.disabled !== val) el.disabled = val;
}

function setChecked(el, checked) {
  const val = Boolean(checked);
  if (el && el.checked !== val) el.checked = val;
}

function setData(el, key, value) {
  if (!el?.dataset) return;
  const val = String(value);
  if (el.dataset[key] !== val) el.dataset[key] = val;
}

function setFill(el, pct) {
  if (!el?.style) return;
  const val = `${pct}%`;
  if (el._lastFill !== val) {
    el._lastFill = val;
    el.style.setProperty("--fill", val);
  }
}

function setFault(el, fault) {
  setData(el, "fault", fault);
}

function setClass(el, cls) {
  if (el && el.className !== cls) el.className = cls;
}

function o2SupplyScale(c) {
  const gs = c.gas_supply;
  return c.o2_connected ? (gs?.o2_scale ?? 1) : (gs && gs.o2_available === false ? (gs.o2_scale ?? 0) : 0);
}

function readNumber(input) {
  return Number(input.value);
}

const round = (value, digits = 1) => Number(value.toFixed(digits));
const signed = (value) => {
  const text = value.toFixed(1);
  return Number(text) > 0 ? `+${text}` : Number(text) === 0 ? "0.0" : text;
};
// Blood gas report rows: label, unit, field, formatter, adult reference range, [low, high].
const bloodGasRows = [
  ["pH", "", "ph", (value) => value.toFixed(2), "7.35–7.45", 7.35, 7.45],
  ["PaCO₂", "mmHg", "pa_co2", (value) => value.toFixed(0), "35–45", 35, 45],
  ["PaO₂", "mmHg", "pao2", (value) => value.toFixed(0), "≥80", 80, null],
  ["HCO₃⁻", "mmol/L", "hco3", (value) => value.toFixed(1), "22–26", 22, 26],
  ["Base excess", "mmol/L", "base_excess", signed, "−2 to +2", -2, 2],
  ["Lactate", "mmol/L", "lactate", (value) => value.toFixed(1), "<2.0", null, 2.0],
  ["Na⁺", "mmol/L", "sodium", (value) => value.toFixed(0), "135–145", 135, 145],
  ["K⁺", "mmol/L", "potassium", (value) => value.toFixed(1), "3.5–5.0", 3.5, 5.0],
  ["Cl⁻", "mmol/L", "chloride", (value) => value.toFixed(0), "98–107", 98, 107],
  ["Ionized Ca²⁺", "mmol/L", "ionized_calcium", (value) => value.toFixed(2), "1.15–1.30", 1.15, 1.30],
  ["Mg²⁺", "mmol/L", "magnesium", (value) => value.toFixed(2), "0.70–1.05", 0.70, 1.05],
  ["Glucose", "mg/dL", "glucose", (value) => value.toFixed(0), "70–180", 70, 180],
  ["SaO₂", "%", "sao2", (value) => value.toFixed(1), "≥95", 95, null],
  ["MetHb", "%", "methb_pct", (value) => value.toFixed(1), "<1.5", null, 1.5],
  ["Hb", "g/dL", "hb", (value) => value.toFixed(1), "12.0–17.5", 12.0, 17.5],
  ["FiO₂", "%", "fio2", (value) => (value * 100).toFixed(0), "—", null, null],
];

// ISO 26825:2020 syringe-label drug color categories (with AnaSim rescue accent).
const ISO_DRUG_CLASS = {
  propofol: "induction",
  etomidate: "induction",
  ketamine: "induction",
  midazolam: "benzo",
  dexmedetomidine: "misc",
  fentanyl: "opioid",
  remi: "opioid",
  hydromorphone: "opioid",
  morphine: "opioid",
  roc: "nmba",
  succinylcholine: "nmba",
  neostigmine: "reversal-nmba",
  sugammadex: "reversal-nmba",
  phenyl: "vasopressor",
  ephedrine: "vasopressor",
  nore: "vasopressor",
  vaso: "vasopressor",
  dobu: "vasopressor",
  milri: "antihypertensive",
  esmolol: "antihypertensive",
  labetalol: "antihypertensive",
  epi: "vasopressor",
  atropine: "anticholinergic",
  glyco: "anticholinergic",
  lidocaine: "local",
  amiodarone: "misc",
  dantrolene: "rescue",
  lipid: "rescue",
  calcium_chloride: "rescue",
  sodium_bicarbonate: "rescue",
  magnesium_sulfate: "rescue",
  naloxone: "reversal-opioid",
  flumazenil: "reversal-benzo",
  methylene_blue: "rescue",
  heparin: "anticoagulant",
  protamine: "reversal-anticoag",
  txa: "misc",
  insulin: "rescue",
  d50w: "rescue",
  d10w: "rescue",
  albuterol: "rescue",
};
// Four significant figures keep small rates visible without long decimals.
const rateText = (value) => String(Number(value.toPrecision(4)));
// Displayed rates: whole numbers from 10 up, two significant figures below.
const shortRate = (value) => (value >= 10 ? Math.round(value) : Number(value.toPrecision(2)));

// Settings each ventilator mode uses (GE Carestation mode layout).
// PSV uses RR, Pinsp, and Tinsp for apnea backup breaths.
const ventFields = {
  "VCV": ["rr", "tv", "ie", "pause", "p_max"],
  "PCV": ["rr", "p_insp", "ie", "p_max"],
  "PCV-VG": ["rr", "tv", "ie", "p_max"],
  "SIMV-VC": ["rr", "tv", "t_insp", "pause", "p_max", "p_support", "trigger"],
  "SIMV-PC": ["rr", "p_insp", "t_insp", "p_max", "p_support", "trigger"],
  "SIMV-VG": ["rr", "tv", "t_insp", "p_max", "p_support", "trigger"],
  "PSV": ["p_support", "trigger", "rr", "p_insp", "t_insp", "p_max"],
  "CPAP": [],
};
const ventInputs = {
  rr: "c-rr", tv: "c-tv", p_insp: "c-pinsp", p_support: "c-psupport", peep: "c-peep",
  t_insp: "c-tinsp", pause: "c-pause", p_max: "c-pmax", trigger: "c-trigger",
};

// Presentation order stays fixed while medications are administered.
// Routine OR groups open by default; specialty, metabolic, and rescue groups start collapsed.
const medicationGroups = [
  { name: "Anesthesia and sedation", keys: ["propofol", "etomidate", "ketamine", "midazolam", "dexmedetomidine"], open: true },
  { name: "Opioids", keys: ["fentanyl", "remi", "hydromorphone", "morphine"], open: true },
  { name: "Neuromuscular block and reversal", keys: ["roc", "succinylcholine", "sugammadex", "neostigmine"], open: true },
  { name: "Vasopressors and anticholinergics", keys: ["phenyl", "ephedrine", "nore", "epi", "vaso", "atropine", "glyco"], open: true },
  { name: "Beta-blockers, inotropes, and antiarrhythmics", keys: ["esmolol", "labetalol", "dobu", "milri", "lidocaine", "amiodarone"], open: false },
  {
    name: "Electrolytes, acid-base, and glucose",
    keys: ["calcium_chloride", "sodium_bicarbonate", "magnesium_sulfate", "insulin", "d50w", "d10w"],
    open: false,
  },
  { name: "Anticoagulation and hemostasis", keys: ["heparin", "protamine", "txa"], open: false },
  {
    name: "Reversal and rescue antidotes",
    keys: ["albuterol", "naloxone", "flumazenil", "dantrolene", "lipid", "methylene_blue"],
    open: false,
  },
];
const neuraxialSearchText = "neuraxial anesthesia spinal epidural catheter bupivacaine ropivacaine lidocaine block level";
const medicationSearchTerms = {
  dexmedetomidine: "precedex dex alpha2 sedation shivering bradycardia",
  neostigmine: "reversal anticholinesterase prostigmin",
  dantrolene: "malignant hyperthermia MH",
  lipid: "local anesthetic systemic toxicity LAST bupivacaine ropivacaine",
  calcium_chloride: "hypocalcemia hyperkalemia hypermagnesemia MgSO4 CaCl2",
  sodium_bicarbonate: "NaHCO3 bicarb 8.4% acidosis hyperkalemia LAST toxicity alkalinization",
  magnesium_sulfate: "MgSO4 eclampsia preeclampsia torsades hypermagnesemia",
  naloxone: "narcan opioid reversal overdose rigidity respiratory depression",
  flumazenil: "romazicon benzodiazepine midazolam reversal",
  methylene_blue: "methemoglobinemia MetHb benzocaine prilocaine antidote",
  heparin: "UFH anticoagulation ACT CPB ECMO",
  protamine: "heparin reversal ACT CPB",
  txa: "tranexamic acid antifibrinolytic hyperfibrinolysis bleeding hemorrhage ROTEM APTEM",
  insulin: "regular hyperglycemia hyperkalemia glucose diabetes",
  d50w: "dextrose 50% D50 D50W glucose hypoglycemia hyperkalemia 25 g",
  d10w: "dextrose 10% D10 D10W glucose hypoglycemia 10 g",
  albuterol: "salbutamol MDI inhaler bronchodilator bronchospasm asthma wheeze anaphylaxis beta2 puffs",
};
const halfTimeDrugs = ["propofol", "remi", "fentanyl", "dexmedetomidine"];

const BLOOD_PRODUCT_KINDS = new Set(["blood", "ffp", "platelets", "cryoprecipitate"]);
const VENOUS_UNFLAGGED_KEYS = new Set(["ph", "pa_co2", "pao2", "sao2"]);
const ARREST_RHYTHMS = new Set([
  "Ventricular fibrillation", "Ventricular tachycardia", "Pulseless VT",
  "Asystole", "Pulseless electrical activity", "PEA", "Agonal rhythm",
]);
const ROTEM_RUN_DURATION_S = 2700;

function rateStepFor(maxRate) {
  return maxRate <= 1 ? "0.01"
    : maxRate <= 5 ? "0.05"
      : maxRate <= 25 ? "0.5"
        : maxRate <= 200 ? "1"
          : maxRate <= 2000 ? "5" : "50";
}

function bolusStepFor(ref) {
  return ref < 0.1 ? "0.01"
    : ref < 1 ? "0.1"
      : ref < 5 ? "0.5"
        : ref < 50 ? "1"
          : ref < 500 ? "5"
            : ref < 2000 ? "25" : "100";
}

function rotemPeakTimePost(ch, endPost) {
  const tPeakMax = Math.min(1320, 600 + 0.55 * Math.max(1, endPost - 600));
  const tau = ch.tau_s != null ? ch.tau_s : 225;
  const tGrow = 600 + Math.min(720, Math.max(120, 1.35 * tau));
  return Math.min(tGrow, tPeakMax);
}

function rotemLysisEnvAt(ch, tPost, tPeak, endPost) {
  if (tPost <= tPeak) return 1;
  const li30Frac = ch.li30_pct != null ? Math.min(1, Math.max(0, ch.li30_pct / 100)) : 0.98;
  const mlFrac = Math.min(
    li30Frac,
    ch.ml_pct != null ? Math.min(1, Math.max(0, 1 - ch.ml_pct / 100)) : 0.97,
  );
  if (endPost > 1800) {
    const knotW = Math.min(1, Math.max(0, (endPost - 1800) / 300));
    const knotFrac = mlFrac + knotW * (li30Frac - mlFrac);
    if (tPost <= 1800) {
      const u = Math.min(1, Math.max(0, (tPost - tPeak) / Math.max(1, 1800 - tPeak)));
      return 1 - (1 - knotFrac) * u * u * (3 - 2 * u);
    }
    const u = Math.min(1, Math.max(0, (tPost - 1800) / Math.max(1, endPost - 1800)));
    return knotFrac - (knotFrac - mlFrac) * u * u * (3 - 2 * u);
  }
  const u = Math.min(1, Math.max(0, (tPost - tPeak) / Math.max(1, endPost - tPeak)));
  return 1 - (1 - mlFrac) * u * u * (3 - 2 * u);
}

function rotemAmplitudeAtPost(ch, tPost, endPost) {
  const mcf = ch.mcf_mm ?? 0;
  if (mcf < 2 || ch.tau_s == null || tPost < 0) return 0;
  const tau = ch.tau_s;
  if (tPost <= 600) {
    return 2 + (mcf - 2) * (1 - Math.exp(-tPost / tau));
  }
  const tPeak = rotemPeakTimePost(ch, endPost);
  if (tPost <= tPeak) {
    const exp600 = Math.exp(-600 / tau);
    const a600 = 2 + (mcf - 2) * (1 - exp600);
    const dy = Math.max(0, mcf - a600);
    if (dy <= 1e-12) return mcf;
    const dtSeg = Math.max(1, tPeak - 600);
    const s600 = ((mcf - 2) / tau) * exp600;
    // Fritsch-Carlson tangent clamp keeps the cubic Hermite rise strictly monotone to MCF.
    const m0 = Math.min(s600 * dtSeg, 3 * dy);
    const u = Math.min(1, Math.max(0, (tPost - 600) / dtSeg));
    const u2 = u * u;
    const u3 = u2 * u;
    return Math.min(mcf, Math.max(a600, a600 + dy * (3 * u2 - 2 * u3) + m0 * (u - 2 * u2 + u3)));
  }
  if (ch.ml_pct == null) return mcf;
  return Math.max(0, mcf * rotemLysisEnvAt(ch, tPost, tPeak, endPost));
}

export function rotemAmplitudeAt(ch, elapsedRunS) {
  if (!ch) return 0;
  const mcf = ch.mcf_mm ?? 0;
  const ct = ch.ct_s ?? 1200;
  if (mcf < 2 || ch.tau_s == null || !Number.isFinite(elapsedRunS) || elapsedRunS < ct) return 0;
  const endPost = Math.max(780, ROTEM_RUN_DURATION_S - ct);
  const tPost = Math.min(endPost, elapsedRunS - ct);
  return rotemAmplitudeAtPost(ch, tPost, endPost);
}

export function rotemChannelProgress(ch, elapsedRunS) {
  if (!ch) return { ct: null, cft: null, alpha: null, a5: null, a10: null, mcf: null, ml: null, flatline: false };
  const ct = ch.ct_s ?? 1200;
  const mcf = ch.mcf_mm ?? 0;
  if (!Number.isFinite(elapsedRunS) || elapsedRunS < ct) {
    return { ct: null, cft: null, alpha: null, a5: null, a10: null, mcf: null, ml: null, flatline: false };
  }
  if (mcf < 2 || ch.tau_s == null) {
    return { ct, cft: null, alpha: null, a5: 0, a10: 0, mcf: 0, ml: null, flatline: true };
  }
  const endPost = Math.max(780, ROTEM_RUN_DURATION_S - ct);
  const tPost = Math.min(endPost, elapsedRunS - ct);
  const cftVal = ch.cft_s != null && tPost >= ch.cft_s ? ch.cft_s : null;
  const cftSettled = ch.cft_s != null ? tPost >= ch.cft_s : tPost >= 600;
  const alphaVal = (ch.cft_s != null ? tPost >= ch.cft_s : tPost >= 120) ? ch.alpha_deg : null;
  const a5Val = tPost >= 300 ? (ch.a5_mm ?? rotemAmplitudeAtPost(ch, 300, endPost)) : null;
  const a10Val = tPost >= 600 ? (ch.a10_mm ?? rotemAmplitudeAtPost(ch, 600, endPost)) : null;
  const tPeak = rotemPeakTimePost(ch, endPost);
  const mcfLive = tPost >= 60 ? rotemAmplitudeAtPost(ch, Math.min(tPost, tPeak), endPost) : null;
  let mlLive = null;
  if (tPost >= 780 && mcfLive > 0) {
    const ampNow = rotemAmplitudeAtPost(ch, tPost, endPost);
    const mlCap = ch.ml_pct != null && Number.isFinite(ch.ml_pct) ? Math.min(100, Math.max(0, ch.ml_pct)) : 100;
    mlLive = Math.min(mlCap, Math.max(0, 100 * (1 - ampNow / mcfLive)));
  }
  return {
    ct,
    cft: cftVal,
    cftSettled,
    alpha: alphaVal,
    a5: a5Val,
    a10: a10Val,
    mcf: mcfLive,
    ml: mlLive,
    flatline: false,
  };
}

export class Controls {
  constructor(info, send) {
    this._dom = new Map();
    this.settingEditors = [];
    this.destroyed = false;
    this.feedbackTimers = new Map();
    this.history = [...info.medication_history];
    this.bloodGases = [...info.blood_gases];
    this.shownBloodGases = null;
    this.acts = [...(info.acts ?? [])];
    this.shownActs = null;
    this.coagPanels = [...(info.coag_panels ?? [])];
    this.shownCoagPanels = null;
    this.rotems = [...(info.rotems ?? [])];
    this.rotemRenderKey = null;
    this.rotemTableKey = null;
    this.rotemTraceViews = null;
    this.glucoses = [...(info.glucoses ?? [])];
    this.shownGlucoses = null;
    this.examFindings = [...(info.exam_findings ?? [])];
    this._paceModeIsEpicardial = null;
    this._paceAllowEpicardial = null;
    this.time = 0;
    this.weight = info.patient.weight;
    this.send = async (name, args) => {
      if (this.destroyed || this.ended) return undefined;
      const result = await send(name, args);
      if (!this.destroyed && result && "feedback" in result) this.showClinicalFeedback(result.feedback);
      if (!this.destroyed && result?.medication) {
        this.history.push(result.medication);
        this.history = this.history.slice(-50);
        this.showMedicationHistory();
        this.showMedicationFeedback(result.medication);
        if (result.medication.key === "heparin" || result.medication.key === "protamine" || result.medication.key === "txa") {
          this.enableAutoModule("coag_labs");
        }
      }
      return result;
    };
    this.state = null;
    this.gestationalAgeWeeks = Number(info.patient.gestational_age_weeks ?? 0);
    this.pregnant = this.gestationalAgeWeeks > 0;
    this.modules = {
      extracorporeal: Boolean(info.modules?.extracorporeal),
      neuraxial: Boolean(info.modules?.neuraxial ?? this.pregnant),
      coag_labs: Boolean(info.modules?.coag_labs),
      gas_supply: Boolean(info.modules?.gas_supply),
      crisis_procedures: Boolean(info.modules?.crisis_procedures),
    };
    this.autoModules = {
      extracorporeal: false,
      neuraxial: false,
      coag_labs: false,
      gas_supply: false,
      crisis_procedures: false,
    };
    this.dismissedAutoModules = new Set();
    this.lastVentOn = null;
    $("clinical-feedback-dismiss").onclick = () => this.send("dismiss_feedback");
    this.bindTabs();
    this.bindMachine();
    this.bindGasSupply();
    this.buildDrugs(info.drugs);
    this.bindFluids(info.patient.weight);
    this.bindResuscitation();
    this.bindPacemaker();
    this.bindExtracorporeal();
    this.bindAirwayTools();
    this.bindNeuraxial();
    this.bindCrisisProcedures();
    this.bindExam();
    this.bindLabs();
    this.bindEvents(info);
    this.bindModules();
    // Cases start their own events.
    this.tabs.find((tab) => tab.dataset.tab === "Events").hidden = Boolean(info.scenario);
    this.showMedicationHistory();
    this.applyModules();
  }

  el(id) {
    let node = this._dom.get(id);
    if (node === undefined) {
      node = $(id);
      this._dom.set(id, node);
    }
    return node;
  }

  bindModules() {
    const menu = this.el("equipment-menu");
    if (!menu) return;
    menu.open = false;
    this.moduleInputs = [...menu.querySelectorAll("input[data-module]")];
    for (const input of this.moduleInputs) {
      const key = input.dataset.module;
      input.checked = Boolean(this.modules[key] || this.autoModules[key]);
      input.onchange = () => {
        this.modules[key] = input.checked;
        if (input.checked) {
          this.dismissedAutoModules.delete(key);
        } else {
          this.autoModules[key] = false;
          this.dismissedAutoModules.add(key);
        }
        this.applyModules();
      };
    }
  }

  moduleEnabled(key) {
    return Boolean(this.modules[key] || this.autoModules[key]);
  }

  enableAutoModule(key) {
    if (this.autoModules[key] || this.dismissedAutoModules.has(key)) return;
    this.autoModules[key] = true;
    this.applyModules();
  }

  syncAutoModule(key, triggered) {
    if (!triggered) {
      this.dismissedAutoModules.delete(key);
      return;
    }
    this.enableAutoModule(key);
  }

  applyModules() {
    const ecmoOn = this.moduleEnabled("extracorporeal");
    const neuraxialOn = this.moduleEnabled("neuraxial");
    const coagOn = this.moduleEnabled("coag_labs");
    const gasOn = this.moduleEnabled("gas_supply");
    const crisisOn = this.moduleEnabled("crisis_procedures");

    setHidden(this.el("ecmo-module"), !ecmoOn);
    const paceRoute = this.el("c-pace-route");
    if (paceRoute?.options) {
      const allowEpicardial = ecmoOn || this.state?.pacemaker?.route === "epicardial";
      if (allowEpicardial !== this._paceAllowEpicardial) {
        this._paceAllowEpicardial = allowEpicardial;
        for (const opt of Array.from(paceRoute.options)) {
          if (opt.value === "epicardial") setDisabled(opt, !allowEpicardial);
        }
      }
    }
    setHidden(this.el("gas-supply-module"), !gasOn);
    setHidden(this.el("crisis-procedures-module"), !crisisOn);
    setHidden(this.el("c-coag-panel"), !coagOn);
    setHidden(this.el("c-rotem"), !coagOn);
    setHidden(this.el("c-act"), !(coagOn || ecmoOn));
    setHidden(this.el("c-exam-neuraxial"), !neuraxialOn);
    if (this.el("neuraxial-module") && !this.el("drug-search")?.value?.trim()) {
      setHidden(this.el("neuraxial-module"), !neuraxialOn);
    }
    for (const input of this.moduleInputs ?? []) {
      setChecked(input, this.moduleEnabled(input.dataset.module));
    }
  }

  editSettings(fields, apply, container = fields[0].closest("fieldset"), onChange) {
    const editor = new SettingsEditor(container, fields, async () => (await apply()) !== undefined, onChange);
    for (const field of fields) editors.set(field, editor);
    this.settingEditors.push(editor);
    return editor;
  }

  destroy() {
    this.destroyed = true;
    for (const timer of this.feedbackTimers.values()) clearTimeout(timer);
    this.feedbackTimers.clear();
    for (const editor of this.settingEditors) {
      for (const field of editor.fields) editors.delete(field);
      editor.destroy();
    }
    for (const el of document.querySelectorAll?.('[data-action-busy="true"]') ?? []) {
      delete el.dataset.actionBusy;
      if (el.dataset?.caseFrozen !== "true") el.disabled = false;
    }
    this.observedHemorrhageRate?.remove?.();
    this.observedHemorrhageRate = null;
    this.observedRhythm?.remove?.();
    this.observedRhythm = null;
  }

  showTimedFeedback(key, element, text, ms = 6000) {
    if (!element) return;
    setText(element, text);
    element.hidden = false;
    clearTimeout(this.feedbackTimers.get(key));
    this.feedbackTimers.set(key, setTimeout(() => {
      element.hidden = true;
      this.feedbackTimers.delete(key);
    }, ms));
  }

  async performAction(button, name, args) {
    if (button.disabled || this.destroyed || this.ended) return;
    button.disabled = true;
    if (button.dataset) button.dataset.actionBusy = "true";
    try {
      return await this.send(name, args);
    } finally {
      if (this.destroyed) return;
      if (button.dataset) delete button.dataset.actionBusy;
      if (!this.ended && button.dataset?.caseFrozen !== "true") {
        button.disabled = false;
        if (this.state?.defibrillator && (button.id === "c-shock" || button.id === "c-charge")) {
          this.syncDefibrillator(this.state.defibrillator);
        } else if (this.state && button.id === "c-bag-breath") {
          button.disabled = bagBreathBlocked(this.state);
        } else if (this.state && button.id === "c-o2-flush") {
          button.disabled = o2SupplyScale(this.state) <= 0;
        } else if (this.state && button.id === "c-fona") {
          button.disabled = this.state.airway === "FONA";
        }
      }
    }
  }

  showMedicationHistory() {
    const list = $("medication-history-list");
    list.replaceChildren();
    $("medication-history").hidden = this.history.length === 0;
    for (const entry of this.history) {
      const row = document.createElement("li");
      const time = document.createElement("time");
      time.textContent = minutesSeconds(entry.time);
      row.append(time, entry.text);
      list.prepend(row);
    }
  }

  showMedicationFeedback(entry) {
    const feedback = this.medicationRows.get(entry.key)?.feedback ?? (entry.key === "neuraxial" ? $("c-neuraxial-readout") : null);
    this.showTimedFeedback(entry.key, feedback, entry.text, 6000);
  }

  // --- Tabs ---------------------------------------------------------

  bindTabs() {
    this.tabList = document.querySelector(".tabs");
    this.tabs = [...this.tabList.querySelectorAll("button")];
    for (const tab of this.tabs) tab.onclick = () => this.openTab(tab.dataset.tab);
    this.tabList.onkeydown = (event) => {
      const visible = this.tabs.filter((tab) => !tab.hidden);
      const index = visible.indexOf(event.target);
      if (index === -1) return;
      let next;
      switch (event.key) {
        case "ArrowLeft": next = visible.at(index - 1); break;
        case "ArrowRight": next = visible[(index + 1) % visible.length]; break;
        case "Home": next = visible[0]; break;
        case "End": next = visible.at(-1); break;
        default: return;
      }
      event.preventDefault();
      this.openTab(next.dataset.tab);
      next.focus();
    };
    this.openTab("Machine");
  }

  openTab(name) {
    const tabChanged = this.currentTab !== name;
    for (const tab of this.tabs) {
      const selected = tab.dataset.tab === name;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    for (const panel of document.querySelectorAll(".tab-panel")) panel.hidden = panel.dataset.panel !== name;
    this.currentTab = name;
    if (name === "Medications") this.onMedicationsShown?.();
    if (name === "Labs") this.showRotems();
    this.onViewChanged?.(tabChanged);
  }

  // --- Machine ------------------------------------------------------

  bindMachine() {
    const tempMod = $("temperature-module");
    if (tempMod) {
      tempMod.open = false;
      tempMod.ontoggle = () => this.onViewChanged?.();
    }
    const manualMod = $("manual-vent-module");
    if (manualMod) {
      manualMod.ontoggle = () => {
        if ($("manual-vent-summary")) $("manual-vent-summary").hidden = manualMod.open;
        this.onViewChanged?.();
      };
    }
    $("c-bair").onchange = () => this.send("bair_hugger", { target_c: Number($("c-bair").value) });
    $("c-fluid-warmer").onclick = () => this.send("fluid_warmer", { enabled: !this.state.fluid_warmer });
    $("c-cooling").onclick = () => this.send("surface_cooling", { on: !this.state.surface_cooling });
    this.airwayButtons = [...$("c-airway").querySelectorAll("button")];
    for (const button of this.airwayButtons) {
      button.onclick = () => {
        const mode = button.dataset.value;
        if (mode === "ETT" && $("c-airway-technique")) {
          return this.send("airway", { mode, technique: $("c-airway-technique").value });
        }
        return this.send("airway", { mode });
      };
    }
    this.maskSealEditor = this.editSettings(
      [$("c-mask-seal")],
      () => this.send("mask_seal", { percent: readNumber($("c-mask-seal")) }),
      $("c-mask-seal").closest(".airway-extras"),
    );
    const fgf = () => this.send("fgf", { o2: readNumber($("c-o2")), air: readNumber($("c-air")), n2o: readNumber($("c-n2o")) });
    this.editSettings([$("c-o2"), $("c-air"), $("c-n2o")], fgf, $("c-o2").closest(".fresh-gas-settings"));
    this.editSettings([$("c-vap")], () => this.send("vaporizer", { percent: readNumber($("c-vap")) }), $("c-vap-actions"));
    const vapRefill = $("c-vap-refill");
    if (vapRefill) vapRefill.onclick = () => this.performAction(vapRefill, "refill_vaporizer");
    $("c-bag").onclick = () => this.send("bag_mask", { active: !this.state.bag_mask });
    $("c-bag-breath").onclick = () => this.performAction($("c-bag-breath"), "bag_breath");
    $("c-o2-flush").onclick = () => this.performAction($("c-o2-flush"), "o2_flush");
    this.editSettings([$("c-apl")], () => this.send("apl", { cmh2o: readNumber($("c-apl")) }), $("c-apl").closest(".manual-ventilation"));
    this.editSettings(
      [$("c-bag-rr"), $("c-bag-tv")],
      () => this.send("bag_settings", {
        rr: readNumber($("c-bag-rr")), tv: readNumber($("c-bag-tv")),
      }),
      $("c-bag-settings"),
    );
    $("c-vent-power").onclick = () => this.send("vent_power", { on: !this.state.vent.on });
    this.ventInputEls = Object.entries(ventInputs).map(([name, id]) => [name, this.el(id)]);
    this.ventSettingEls = [...document.querySelectorAll("#c-vent-settings [data-vent]")].map((el) => [
      el,
      el.dataset.vent,
      [...(el.querySelectorAll?.("input, select") ?? [])],
    ]);
    this.ventEditor = this.editSettings(
      ["c-vent-mode", "c-ie", ...Object.values(ventInputs)].map((id) => this.el(id)),
      () => {
        const mode = this.el("c-vent-mode").value;
        const used = ventFields[mode];
        return this.send("vent", {
          mode,
          ...(used.includes("ie") ? { ie: this.el("c-ie").value } : {}),
          peep: readNumber(this.el("c-peep")),
          ...Object.fromEntries(used.filter((n) => n !== "ie").map((n) => [n, readNumber(this.el(ventInputs[n]))])),
        });
      },
      this.el("c-vent-settings"),
      () => this.applyVentMode(this.el("c-vent-mode").value),
    );
  }

  syncVentBounds() {
    const peepEl = this.el("c-peep");
    const pmaxEl = this.el("c-pmax");
    if (!peepEl || !pmaxEl) return;
    const peep = Number(peepEl.value);
    const minPmax = Number.isFinite(peep) ? Math.max(1, Math.floor(peep) + 1) : 1;
    const nextMin = String(Math.min(100, minPmax));
    if (pmaxEl.min !== nextMin) pmaxEl.min = nextMin;
    const nextPeepMax = "50";
    if (peepEl.max !== nextPeepMax) peepEl.max = nextPeepMax;
  }

  applyVentMode(mode, syncBounds = true) {
    if (syncBounds) this.syncVentBounds();
    const pending = Boolean(this.ventEditor?.pending);
    const ended = Boolean(this.ended);
    if (
      this.displayedVentMode === mode
      && this.displayedVentPending === pending
      && this.displayedVentEnded === ended
    ) return;
    const used = ventFields[mode];
    for (const [el, ventKey, inputs] of this.ventSettingEls) {
      const unused = !used.includes(ventKey);
      setHidden(el, unused);
      if (!pending) {
        const dis = ended || unused;
        for (const input of inputs) setDisabled(input, dis);
      }
    }
    this.displayedVentPending = pending;
    this.displayedVentEnded = ended;
    if (this.displayedVentMode === mode) return;
    this.displayedVentMode = mode;
    setText(this.el("c-rr-label"), mode === "PSV" ? "Backup RR" : "RR");
    setText(this.el("c-pinsp-label"), mode === "PSV" ? "Backup Pinsp" : "Pinsp");
  }

  bindGasSupply() {
    const module = this.el("gas-supply-module");
    if (!module) return;
    module.open = false;
    module.ontoggle = () => this.onViewChanged?.();
    const drive = this.el("c-vent-drive");
    if (drive) drive.onchange = () => this.send("vent_drive", { mode: drive.value });
    this.gasCylEntries = [];
    for (const [gas, label] of [["o2", "O₂"], ["air", "Air"], ["n2o", "N₂O"]]) {
      const valve = this.el(`c-${gas}-cyl-valve`);
      if (valve) {
        this.gasCylEntries.push([gas, label, valve]);
        valve.onclick = () => this.send("gas_cylinder", {
          gas,
          valve_open: !this.state?.gas_supply?.[`${gas}_cylinder_open`],
        });
      }
      const swap = this.el(`c-${gas}-cyl-replace`);
      if (swap) swap.onclick = () => this.performAction(swap, "gas_cylinder", { gas, replace: true });
    }
  }

  syncGasSupply(gs) {
    const module = this.el("gas-supply-module");
    if (!module || !gs) return;
    const o2Avail = gs.o2_available ?? (gs.o2_pipeline || gs.o2_source === "cylinder");
    const airAvail = gs.air_available ?? (gs.air_pipeline || gs.air_source === "cylinder");
    const n2oAvail = gs.n2o_available ?? (gs.n2o_pipeline || gs.n2o_source === "cylinder");
    const o2Flowing = gs.o2_scale !== undefined ? gs.o2_scale > 0 : o2Avail;
    const airFlowing = gs.air_scale !== undefined ? gs.air_scale > 0 : airAvail;
    const n2oFlowing = gs.n2o_scale !== undefined ? gs.n2o_scale > 0 : n2oAvail;
    const o2PipeOk = gs.o2_pipeline && (gs.o2_pipeline_psig ?? 50) >= 35;
    const airPipeOk = gs.air_pipeline && (gs.air_pipeline_psig ?? 50) >= 35;
    const n2oPipeOk = gs.n2o_pipeline && (gs.n2o_pipeline_psig ?? 50) >= 35;
    const summary = this.el("gas-supply-summary");
    if (summary) {
      const tags = [];
      if (!o2PipeOk) {
        tags.push(gs.o2_source === "cylinder" && o2Avail ? "O₂ cyl" : o2Flowing ? "O₂ low" : "O₂ lost");
      }
      if (!airPipeOk) {
        tags.push(gs.air_source === "cylinder" && airAvail ? "Air cyl" : airFlowing ? "Air low" : "Air lost");
      }
      if (!n2oPipeOk) {
        tags.push(gs.n2o_source === "cylinder" && n2oAvail ? "N₂O cyl" : n2oFlowing ? "N₂O low" : "N₂O lost");
      }
      if (!gs.vent_drive_available) tags.push("Drive lost");
      setHidden(summary, tags.length === 0);
      setText(summary, tags.join(" · "));
    }
    const readout = this.el("c-gas-supply-readout");
    if (readout) {
      const parts = [
        `O₂ Pipe ${Math.round(gs.o2_pipeline_psig ?? 0)} psig`,
        `Cyl ${Math.round(gs.o2_cylinder_psig ?? 0)} psig (${Math.round(gs.o2_cylinder_l ?? 0)} L)`,
        `Air ${Math.round(gs.air_pipeline_psig ?? 0)}`
          + (gs.air_cylinder_open ? ` / cyl ${Math.round(gs.air_cylinder_psig ?? 0)} psig` : ""),
        `N₂O ${Math.round(gs.n2o_pipeline_psig ?? 0)}`
          + (gs.n2o_cylinder_open ? ` / cyl ${Math.round(gs.n2o_cylinder_psig ?? 0)} psig` : ""),
      ];
      if ((gs.vent_drive_l_min ?? 0) > 0) parts.push(`Drive ${gs.vent_drive_l_min.toFixed(1)} L/min`);
      setText(readout, parts.join(" · "));
      const anyFault = !o2PipeOk || !o2Avail || !airPipeOk || !airAvail || !n2oPipeOk || !n2oAvail || !gs.vent_drive_available;
      setClass(readout, "ecmo-readout" + (anyFault ? " bad" : ""));
    }
    const drive = this.el("c-vent-drive");
    if (drive && gs.vent_drive_mode) setValue(drive, gs.vent_drive_mode);
    for (const [gas, label, valve] of this.gasCylEntries ?? []) {
      const open = Boolean(gs[`${gas}_cylinder_open`]);
      setPressed(valve, open, open ? `Close ${label} cylinder` : `Open ${label} cylinder`);
    }
  }

  // --- Medications --------------------------------------------------

  buildDrugs(drugs) {
    this._dom.delete("c-dantrolene-total");
    this._dom.delete("c-txa-total");
    this._dom.delete("c-mb-total");
    const container = this.el("drug-cards");
    const lipid = $("lipid-controls");
    lipid.open = false;
    const magnesium = $("magnesium-controls");
    if (magnesium) magnesium.open = false;
    container.replaceChildren();
    $("running-infusion-list").replaceChildren();
    $("running-infusions").hidden = true;
    $("drug-search").value = "";
    this.searchGroupState = null;
    this.medicationRows = new Map();
    this.medicationGroups = medicationGroups.map(({ name, keys, open }) => {
      const section = document.createElement("details");
      section.className = "medication-group";
      section.open = open;
      const heading = document.createElement("summary");
      const label = document.createElement("span");
      label.textContent = name;
      const count = document.createElement("span");
      count.className = "group-count";
      count.textContent = String(keys.length);
      heading.append(label, count);
      section.append(heading);
      container.append(section);
      return { section, name, keys };
    });
    this.drugs = {};
    for (const spec of drugs) {
      const infusion = spec.rate_unit !== null;
      const tci = spec.tci_unit !== null;
      const allowBolus = spec.allow_bolus !== false;
      const card = document.createElement("details");
      card.className = "drug-card";
      card.dataset.iso = ISO_DRUG_CLASS[spec.key] ?? "misc";
      const idPrefix = `drug-${spec.key}`;
      card.innerHTML = `
        <summary><span class="drug-name"></span><span class="drug-strength"></span></summary>
        <div class="drug-controls">
        ${tci ? `<div class="control-setting">
          <div class="control-setting-head"><label for="${idPrefix}-mode">Infusion mode</label></div>
          <select id="${idPrefix}-mode" class="infusion-mode"><option value="rate">Manual rate</option><option value="tci">TCI</option></select>
        </div>` : ""}
        ${infusion ? `<div class="inputs${tci ? "" : " manual-rate"}">
          <div class="control-setting">
            <div class="control-setting-head"><label for="${idPrefix}-rate">Infusion rate</label><span class="rate-unit"></span></div>
            <input id="${idPrefix}-rate" class="rate" type="number" min="0" max="2000" step="any">
          </div>
          ${tci ? `<div class="control-setting">
            <div class="control-setting-head"><label for="${idPrefix}-target" class="target-label"></label><span class="target-unit"></span></div>
            <input id="${idPrefix}-target" class="target" type="number" step="0.1">
          </div>` : ""}
        </div>` : ""}
        ${infusion ? '<div class="infusion-actions"></div>' : ""}
        ${allowBolus ? `<div class="bolus">
          <div class="bolus-field">
            <div class="control-setting-head"><label for="${idPrefix}-bolus">Bolus</label><span class="bolus-unit"></span></div>
            <input id="${idPrefix}-bolus" class="bolus-amount" type="number" min="0" max="1000" step="any">
          </div>
          <button type="button" class="btn">Give bolus</button>
        </div>` : ""}
        <p class="medication-feedback" role="status" hidden></p>
        <p class="csht" hidden></p>
        </div>`;
      card.querySelector(".drug-name").textContent = spec.generic_name;
      card.querySelector(".drug-strength").textContent = spec.name.startsWith(spec.generic_name)
        ? spec.name.slice(spec.generic_name.length).trim()
        : spec.name;
      if (allowBolus) card.querySelector(".bolus-unit").textContent = spec.bolus_unit;

      const w = {
        card,
        spec,
        form: card.querySelector(".drug-controls"),
        mode: card.querySelector(".infusion-mode"),
        rate: card.querySelector(".rate"),
        target: card.querySelector(".target"),
        bolus: allowBolus ? card.querySelector(".bolus-amount") : null,
        give: allowBolus ? card.querySelector(".bolus .btn") : null,
        csht: card.querySelector(".csht"),
      };
      if (spec.key === "dantrolene" || spec.key === "txa" || spec.key === "methylene_blue") {
        const totalId = spec.key === "dantrolene"
          ? "c-dantrolene-total"
          : spec.key === "txa"
            ? "c-txa-total"
            : "c-mb-total";
        const total = document.createElement("span");
        total.id = totalId;
        total.className = "drug-strength drug-total";
        card.querySelector("summary").append(total);
        this._dom.set(totalId, total);
      }

      const key = spec.key;
      if (infusion) {
        const maxRate = spec.max_rate ?? 2000;
        card.querySelector(".rate-unit").textContent = spec.rate_unit;
        w.rate.value = "0";
        w.rate.max = String(maxRate);
        if (w.rate.dataset) w.rate.dataset.step = rateStepFor(maxRate);
        w.rate.setAttribute("aria-label", `${spec.name} infusion rate (${spec.rate_unit})`);
      }
      if (tci) {
        card.querySelector(".target-label").textContent = spec.target_label;
        card.querySelector(".target-unit").textContent = spec.tci_unit;
        w.target.min = String(spec.tci_range[0]);
        w.target.max = String(spec.tci_range[1]);
        w.target.value = "0";
        w.target.setAttribute("aria-label", `${spec.name} ${spec.target_label} (${spec.tci_unit})`);
      }
      if (infusion) {
        const fields = tci ? [w.mode, w.rate, w.target] : [w.rate];
        w.editor = this.editSettings(fields, () => w.mode?.value === "tci"
          ? this.send("drug_target", { key, target: readNumber(w.target) })
          : this.send("drug_rate", { key, rate: readNumber(w.rate) }),
          card.querySelector(".infusion-actions"), () => this.syncDrugInputs(w));
        if (w.mode) w.mode.setAttribute("aria-label", `${spec.name} infusion mode`);
      }
      if (allowBolus) {
        const hasDefaultBolus = Number(spec.default_bolus) > 0;
        w.bolus.value = hasDefaultBolus ? String(spec.default_bolus) : "";
        if (!hasDefaultBolus) w.bolus.placeholder = "0";
        w.bolus.max = String(spec.max_bolus ?? 1000);
        if (w.bolus.dataset) {
          w.bolus.dataset.step = bolusStepFor(hasDefaultBolus ? Number(spec.default_bolus) : Number(spec.max_bolus ?? 1000) / 10);
        }
        w.bolus.setAttribute("aria-label", `${spec.name} bolus (${spec.bolus_unit})`);
        w.bolus.required = hasDefaultBolus;
        w.bolus.min = "0.001";
        w.give.onclick = () => {
          if (!String(w.bolus.value ?? "").trim()) {
            w.bolus.required = true;
            w.bolus.reportValidity();
            w.bolus.required = hasDefaultBolus;
            return;
          }
          if (!w.bolus.reportValidity()) return;
          return this.performAction(w.give, "drug_bolus", { key, amount: readNumber(w.bolus) });
        };
      }
      this.drugs[key] = w;
      this.medicationRows.set(key, {
        card, name: `${spec.name} ${medicationSearchTerms[key] ?? ""}`, feedback: card.querySelector(".medication-feedback"),
      });
      if (infusion) this.buildRunningInfusion(key, w);
      card.ontoggle = () => {
        if (!card.open) return;
        if (infusion) this.closeInfusionEditor(w);
        if (halfTimeDrugs.includes(key)) this.onMedicationsShown?.();
      };
    }
    const reversal = document.createElement("details");
    reversal.className = "drug-card";
    reversal.dataset.iso = ISO_DRUG_CLASS.sugammadex;
    reversal.innerHTML = `
      <summary><span class="drug-name">Sugammadex</span></summary>
      <div class="drug-controls">
        <button type="button" class="btn outlined full" data-sugammadex="2">Moderate block: 2 mg/kg</button>
        <button type="button" class="btn outlined full" data-sugammadex="4">Deep block: 4 mg/kg</button>
        <button type="button" class="btn outlined full" data-sugammadex="16">Immediate reversal: 16 mg/kg</button>
        <p class="medication-feedback" role="status" hidden></p>
      </div>`;
    this.medicationRows.set("sugammadex", {
      card: reversal, name: "Sugammadex", feedback: reversal.querySelector(".medication-feedback"),
    });
    const calcium = document.createElement("details");
    calcium.className = "drug-card";
    calcium.dataset.iso = ISO_DRUG_CLASS.calcium_chloride;
    calcium.innerHTML = `
      <summary><span class="drug-name">Calcium chloride</span><span class="drug-strength">10%, 100 mg/mL</span></summary>
      <div class="drug-controls">
        <button type="button" class="btn outlined full" data-calcium="1000">Give 1 g</button>
        <p class="medication-feedback" role="status" hidden></p>
      </div>`;
    this.medicationRows.set("calcium_chloride", {
      card: calcium, name: `Calcium chloride ${medicationSearchTerms.calcium_chloride}`, feedback: calcium.querySelector(".medication-feedback"),
    });
    const addBolusCard = ({ key, label, strength, unit, defaultValue, max, step = null, onGive }) => {
      const card = document.createElement("details");
      card.className = "drug-card";
      card.dataset.iso = ISO_DRUG_CLASS[key] ?? "rescue";
      const inputId = `drug-${key}-bolus`;
      card.innerHTML = `
        <summary><span class="drug-name"></span><span class="drug-strength"></span></summary>
        <div class="drug-controls">
          <div class="bolus">
            <div class="bolus-field">
              <div class="control-setting-head"><label for="${inputId}">Bolus</label><span class="bolus-unit"></span></div>
              <input id="${inputId}" class="bolus-amount" type="number" min="0.001" max="${max}" step="any" required>
            </div>
            <button type="button" class="btn">Give bolus</button>
          </div>
          <p class="medication-feedback" role="status" hidden></p>
        </div>`;
      card.querySelector(".drug-name").textContent = label;
      card.querySelector(".drug-strength").textContent = strength;
      card.querySelector(".bolus-unit").textContent = unit;
      const input = card.querySelector(".bolus-amount");
      const give = card.querySelector(".bolus .btn");
      input.value = String(defaultValue);
      if (input.dataset) input.dataset.step = step ?? (defaultValue >= 50 ? "10" : "5");
      input.setAttribute("aria-label", `${label} bolus (${unit})`);
      give.onclick = () => {
        if (input.reportValidity && !input.reportValidity()) return;
        return onGive(give, readNumber(input));
      };
      this.medicationRows.set(key, {
        card,
        name: `${label} ${strength} ${medicationSearchTerms[key] ?? ""}`,
        feedback: card.querySelector(".medication-feedback"),
      });
    };
    addBolusCard({
      key: "d50w",
      label: "Dextrose 50%",
      strength: "D50W · 0.5 g/mL",
      unit: "mL",
      defaultValue: 50,
      max: 500,
      onGive: (button, volume_ml) => this.performAction(button, "fluid", { kind: "d50w", volume_ml }),
    });
    addBolusCard({
      key: "d10w",
      label: "Dextrose 10%",
      strength: "D10W · 0.1 g/mL",
      unit: "mL",
      defaultValue: 100,
      max: 2000,
      onGive: (button, volume_ml) => this.performAction(button, "fluid", { kind: "d10w", volume_ml }),
    });
    addBolusCard({
      key: "sodium_bicarbonate",
      label: "Sodium bicarbonate",
      strength: "8.4%, 1 mEq/mL",
      unit: "mEq",
      defaultValue: 50,
      max: 200,
      onGive: (button, meq) => this.performAction(button, "sodium_bicarbonate", { meq }),
    });
    addBolusCard({
      key: "albuterol",
      label: "Albuterol",
      strength: "MDI · 90 mcg/puff",
      unit: "puffs",
      defaultValue: 4,
      max: 32,
      step: "1",
      onGive: (button, puffs) => this.performAction(button, "albuterol", { puffs }),
    });
    this.medicationRows.set("lipid", {
      card: lipid, name: `Lipid emulsion 20% ${medicationSearchTerms.lipid}`, feedback: $("c-lipid-feedback"),
    });
    if (magnesium) {
      this.medicationRows.set("magnesium_sulfate", {
        card: magnesium,
        name: `Magnesium sulfate 40 mg/mL 2 g/50 mL ${medicationSearchTerms.magnesium_sulfate}`,
        feedback: $("c-magnesium-feedback"),
      });
    }
    for (const group of this.medicationGroups) {
      const groupLower = group.name.toLowerCase();
      let present = 0;
      for (const key of group.keys) {
        const row = this.medicationRows.get(key);
        if (!row) continue;
        row.searchText = `${row.name.toLowerCase()} ${groupLower}`;
        group.section.append(row.card);
        present += 1;
      }
      const countEl = group.section.querySelector?.(".group-count");
      if (countEl) countEl.textContent = String(present);
    }
    for (const button of document.querySelectorAll("[data-sugammadex]")) {
      button.onclick = () => this.performAction(button, "sugammadex", { mg_per_kg: Number(button.dataset.sugammadex) });
    }
    for (const button of document.querySelectorAll("[data-calcium]")) {
      button.onclick = () => this.performAction(button, "calcium_chloride", { mg: Number(button.dataset.calcium) });
    }
    $("drug-search").oninput = () => this.filterMedications();
    $("drug-search-clear").onclick = () => {
      $("drug-search").value = "";
      this.filterMedications();
      $("drug-search").focus();
    };
    this.drugEntries = Object.entries(this.drugs);
    this.filterMedications();
  }

  filterMedications() {
    const query = $("drug-search").value.trim().toLowerCase();
    const neuraxial = $("neuraxial-module");
    if (query && this.searchGroupState === null) {
      this.searchGroupState = this.medicationGroups.map(({ section }) => section.open);
      this.searchNeuraxialOpen = neuraxial?.open ?? false;
    }
    let foundDrugs = false;
    this.medicationGroups.forEach((group, index) => {
      let groupMatches = false;
      for (const key of group.keys) {
        const row = this.medicationRows.get(key);
        if (!row) continue;
        const matches = !query || row.searchText.includes(query);
        row.card.hidden = !matches;
        groupMatches ||= matches;
      }
      group.section.hidden = !groupMatches;
      if (query && groupMatches) group.section.open = true;
      if (!query && this.searchGroupState !== null) group.section.open = this.searchGroupState[index];
      foundDrugs ||= groupMatches;
    });
    let found = foundDrugs;
    if (neuraxial) {
      const neuraxialMatches = query
        ? neuraxialSearchText.includes(query)
        : this.moduleEnabled("neuraxial");
      neuraxial.hidden = !neuraxialMatches;
      if (query && neuraxialMatches && !foundDrugs) neuraxial.open = true;
      if (!query && this.searchGroupState !== null) neuraxial.open = Boolean(this.searchNeuraxialOpen);
      found ||= neuraxialMatches;
    }
    if (!query) this.searchGroupState = null;
    $("drug-search-clear").hidden = !$("drug-search").value;
    $("drug-search-empty").hidden = found;
  }

  buildRunningInfusion(key, w) {
    const row = document.createElement("div");
    row.className = "running-infusion";
    if (row.dataset) row.dataset.iso = ISO_DRUG_CLASS[key] ?? "misc";
    row.hidden = true;
    row.innerHTML = `
      <div class="pump-info">
        <span class="infusion-name"></span>
        <output></output>
      </div>
      <button type="button" class="btn outlined infusion-adjust">Adjust</button>
      <button type="button" class="btn outlined infusion-stop">Stop</button>
      <div class="infusion-editor" hidden></div>`;
    row.querySelector(".infusion-name").textContent = w.spec.generic_name;
    row.querySelector(".infusion-name").title = w.spec.name;
    const adjust = row.querySelector(".infusion-adjust");
    adjust.setAttribute("aria-label", `Adjust ${w.spec.name}`);
    w.runningEditor = row.querySelector(".infusion-editor");
    w.runningEditor.id = `infusion-editor-${key}`;
    w.runningAdjust = adjust;
    adjust.setAttribute("aria-controls", w.runningEditor.id);
    adjust.setAttribute("aria-expanded", "false");
    adjust.onclick = () => {
      if (!w.runningEditor.hidden) {
        this.closeInfusionEditor(w);
        return;
      }
      w.card.open = false;
      w.runningEditor.append(w.form);
      w.runningEditor.hidden = false;
      adjust.setAttribute("aria-expanded", "true");
      const input = w.mode?.value === "tci" ? w.target : w.rate;
      input.focus({ preventScroll: true });
    };
    const stop = row.querySelector(".infusion-stop");
    stop.setAttribute("aria-label", `Stop ${w.spec.name}`);
    // Stop TCI via target reset so receipts and mode reflect TCI rather than manual rate.
    stop.onclick = async () => {
      const [action, payload] = this.state?.drugs?.[key]?.is_tci
        ? ["drug_target", { key, target: null }]
        : ["drug_rate", { key, rate: 0 }];
      if (await this.performAction(stop, action, payload) !== undefined && !this.destroyed) {
        w.editor.cancel();
      }
    };
    w.runningRow = row;
    w.runningValue = row.querySelector("output");
    $("running-infusion-list").append(row);
  }

  syncDrugInputs(w) {
    const tciMode = w.mode?.value === "tci";
    setDisabled(w.rate, Boolean(this.ended) || w.editor.pending || tciMode);
    if (w.target) setDisabled(w.target, Boolean(this.ended) || w.editor.pending || !tciMode);
  }

  closeInfusionEditor(w) {
    if (w.runningEditor.hidden) return;
    w.card.append(w.form);
    w.runningEditor.hidden = true;
    w.runningAdjust.setAttribute("aria-expanded", "false");
  }

  needsCsht() {
    return this.currentTab === "Medications" && halfTimeDrugs.some(
      (key) => this.drugs[key].card.open || !this.drugs[key].runningEditor?.hidden,
    );
  }

  showCsht(values) {
    for (const key of halfTimeDrugs) {
      const label = this.drugs[key].csht;
      const minutes = values[key];
      label.hidden = !(minutes > 0);
      if (minutes > 0) {
        setText(label, `Effect-site half-time ~${minutes.toFixed(0)} min`);
        label.title = "Estimated from the pump's population model, which omits hand boluses; not a guaranteed wake-up time.";
      }
    }
  }

  // --- Fluids -------------------------------------------------------

  bindFluids(weight) {
    this.lipidMaximum = 12 * weight;
    $("c-lipid-feedback").hidden = true;
    $("c-lipid-bolus").value = String(weight >= 70 ? 100 : round(1.5 * weight));
    const lipidGive = $("c-lipid-give");
    lipidGive.onclick = async () => {
      if ($("c-lipid-bolus").reportValidity && !$("c-lipid-bolus").reportValidity()) return;
      const result = await this.performAction(lipidGive, "fluid", {
        kind: "lipid", volume_ml: readNumber($("c-lipid-bolus")),
      });
      if (this.destroyed || result === undefined || result.medication || !result.fluid) return;
      setText($("c-lipid-feedback"), result.fluid.text);
      $("c-lipid-feedback").hidden = false;
    };
    const lipidRate = $("c-lipid-rate");
    const lipidEditor = this.editSettings(
      [lipidRate], () => this.send("lipid_rate", { ml_min: readNumber(lipidRate) }), $("c-lipid-actions"),
    );
    $("c-lipid-stop").onclick = async () => {
      const result = await this.performAction($("c-lipid-stop"), "lipid_rate", { ml_min: 0 });
      if (!this.destroyed && result !== undefined) lipidEditor.cancel();
    };
    const mgBolus = $("c-magnesium-bolus");
    const mgGive = $("c-magnesium-give");
    const mgRate = $("c-magnesium-rate");
    const mgStop = $("c-magnesium-stop");
    if ($("c-magnesium-feedback")) $("c-magnesium-feedback").hidden = true;
    if (mgBolus) mgBolus.value = "2";
    if (mgGive && mgBolus) {
      mgGive.onclick = () => {
        if (mgBolus.reportValidity && !mgBolus.reportValidity()) return;
        return this.performAction(mgGive, "magnesium_sulfate", { grams: readNumber(mgBolus) });
      };
    }
    if (mgRate) {
      const mgEditor = this.editSettings(
        [mgRate], () => this.send("magnesium_rate", { g_hr: readNumber(mgRate) }), $("c-magnesium-actions"),
      );
      if (mgStop) {
        mgStop.onclick = async () => {
          const result = await this.performAction(mgStop, "magnesium_rate", { g_hr: 0 });
          if (!this.destroyed && result !== undefined) mgEditor.cancel();
        };
      }
    }
    $("fluid-feedback").hidden = true;
    if ($("blood-feedback")) $("blood-feedback").hidden = true;
    const prbcAge = $("c-prbc-age");
    if (prbcAge) prbcAge.value = "21";
    for (const button of document.querySelectorAll("[data-fluid]")) {
      button.onclick = async () => {
        const kind = button.dataset.fluid;
        const payload = { kind, volume_ml: Number(button.dataset.volume) };
        if (kind === "blood") {
          const ageEl = $("c-prbc-age");
          const days = ageEl ? Number(ageEl.value) : 21;
          if (Number.isFinite(days) && days !== 21) payload.storage_days = days;
        }
        const result = await this.performAction(button, "fluid", payload);
        if (this.destroyed || result === undefined) return;
        const isBlood = BLOOD_PRODUCT_KINDS.has(kind);
        if (isBlood) this.enableAutoModule("coag_labs");
        const feedback = (isBlood && $("blood-feedback")) ? $("blood-feedback") : $("fluid-feedback");
        if (result.fluid?.text) {
          this.showTimedFeedback(isBlood ? "blood-feedback" : "fluid-feedback", feedback, result.fluid.text, 6000);
        }
      };
    }
    this.editSettings([$("c-maint")], () => this.send("maintenance_fluid", { ml_hr: readNumber($("c-maint")) }));
  }

  // --- Resuscitation ------------------------------------------------

  bindResuscitation() {
    const resusMod = $("resus-module");
    if (resusMod) {
      resusMod.open = false;
      resusMod.ontoggle = () => this.onViewChanged?.();
    }
    this.resusWasUrgent = false;
    $("c-compressions").onclick = () => this.send("compressions", { active: !this.state.compressions.active });
    const cprMod = $("cpr-quality-module");
    if (cprMod) {
      cprMod.open = false;
      cprMod.ontoggle = () => this.onViewChanged?.();
    }
    const cprBox = $("c-cpr-settings");
    const cprFields = ["c-cpr-rate", "c-cpr-depth", "c-cpr-recoil"].map($).filter(Boolean);
    if (cprBox && cprFields.length === 3) {
      this.editSettings(
        cprFields,
        () => this.send("cpr_quality", {
          rate: readNumber($("c-cpr-rate")),
          depth_cm: readNumber($("c-cpr-depth")),
          recoil_percent: readNumber($("c-cpr-recoil")),
        }),
        cprBox,
      );
    }
    const defibEnergy = $("c-defib-energy");
    if (defibEnergy) {
      defibEnergy.onchange = () => this.send("defib_energy", { energy_j: Number(defibEnergy.value) });
    }
    this.synchronized = false;
    this.lastShockTime = null;
    this.lastDefibStatus = "idle";
    this.syncButtons = [...$("c-sync").querySelectorAll("button")];
    for (const button of this.syncButtons) {
      setPressed(button, button.dataset.value === "false");
      button.onclick = () => {
        this.synchronized = button.dataset.value === "true";
        const syncBadge = $("defib-sync-badge");
        if (syncBadge) syncBadge.hidden = !this.synchronized;
        for (const other of this.syncButtons) setPressed(other, other === button);
      };
    }
    const syncBadge = $("defib-sync-badge");
    if (syncBadge) syncBadge.hidden = true;
    const shock = $("c-shock");
    const charge = $("c-charge");
    charge.onclick = () => this.performAction(charge,
      this.state.defibrillator.status === "idle" ? "charge_defibrillator" : "disarm_defibrillator");
    $("c-shock-feedback").hidden = true;
    shock.onclick = async () => {
      const result = await this.performAction(shock, "shock", { synchronized: this.synchronized });
      if (this.destroyed || result === undefined) return;
      if (result.shock) {
        shock.disabled = true;
        this.showShockReceipt(result.shock);
      }
    };
  }

  bindPacemaker() {
    const module = this.el("pacemaker-module");
    if (!module) return;
    module.open = false;
    module.ontoggle = () => this.onViewChanged?.();
    this._paceModeIsEpicardial = null;
    this._paceAllowEpicardial = null;
    const mode = this.el("c-pace-mode");
    const route = this.el("c-pace-route");
    const paceOut = this.el("c-pace-output");
    if (paceOut) {
      paceOut.max = "200";
      if (paceOut.dataset) paceOut.dataset.step = "5";
    }
    if (mode) mode.onchange = () => this.send("pacing", { mode: mode.value });
    if (route) {
      route.onchange = () => {
        const isEpi = route.value === "epicardial";
        if (paceOut) {
          paceOut.max = isEpi ? "25" : "200";
          if (paceOut.dataset) paceOut.dataset.step = isEpi ? "0.5" : "5";
        }
        return this.send("pacing", { route: route.value });
      };
    }
    const box = this.el("c-pace-settings");
    const paceFields = ["c-pace-rate", "c-pace-output"].map((id) => this.el(id)).filter(Boolean);
    if (box && paceFields.length === 2) {
      this.editSettings(
        paceFields,
        () => this.send("pacing", {
          rate_bpm: readNumber(this.el("c-pace-rate")),
          output_ma: readNumber(this.el("c-pace-output")),
        }),
        box,
      );
    }
  }

  syncPacemaker(pm) {
    const module = this.el("pacemaker-module");
    if (!module || !pm) return;
    const active = pm.mode !== "off";
    const summary = this.el("pacemaker-summary");
    if (summary) {
      setHidden(summary, !active);
      if (active) {
        const cap = pm.capture ? "Capture" : pm.inhibited ? "Inhibited" : "No capture";
        setText(summary, `${pm.mode.toUpperCase()} ${Math.round(pm.rate)}/min · ${cap}`);
      }
    }
    const modeSelect = this.el("c-pace-mode");
    const isEpicardial = pm.route === "epicardial";
    if (modeSelect) {
      if (modeSelect.options && isEpicardial !== this._paceModeIsEpicardial) {
        this._paceModeIsEpicardial = isEpicardial;
        for (const opt of Array.from(modeSelect.options)) {
          if (opt.value === "aai" || opt.value === "ddd" || opt.value === "doo") {
            setDisabled(opt, !isEpicardial);
          }
        }
      }
      setValue(modeSelect, pm.mode);
    }
    const paceRoute = this.el("c-pace-route");
    if (paceRoute) {
      const allowEpicardial = this.moduleEnabled("extracorporeal") || isEpicardial;
      if (paceRoute.options && allowEpicardial !== this._paceAllowEpicardial) {
        this._paceAllowEpicardial = allowEpicardial;
        for (const opt of Array.from(paceRoute.options)) {
          if (opt.value === "epicardial") setDisabled(opt, !allowEpicardial);
        }
      }
      setValue(paceRoute, pm.route);
    }
    const rateEl = this.el("c-pace-rate");
    if (rateEl) setValue(rateEl, Math.round(pm.rate));
    const outInput = this.el("c-pace-output");
    if (outInput) {
      const nextMax = isEpicardial ? "25" : "200";
      const nextStep = isEpicardial ? "0.5" : "5";
      if (outInput.max !== nextMax) outInput.max = nextMax;
      if (outInput.dataset && outInput.dataset.step !== nextStep) outInput.dataset.step = nextStep;
      setValue(outInput, round(pm.output_ma, 1));
    }
    const readout = this.el("c-pace-readout");
    if (readout) {
      setHidden(readout, !active);
      if (active) {
        const stateText = pm.capture
          ? "Electrical & mechanical capture"
          : pm.inhibited
            ? "Sensing intrinsic rhythm (inhibited)"
            : "Failure to capture";
        const extra = pm.async_competition ? " · Async R-on-T competition" : "";
        const threshText = isEpicardial ? pm.threshold_ma.toFixed(1) : pm.threshold_ma.toFixed(0);
        setText(readout, `${stateText} · Threshold ~${threshText} mA${extra}`);
      }
    }
  }

  syncDefibrillator(defibrillator) {
    const status = defibrillator.status;
    const energy = defibrillator.energy_j ?? 200;
    const chargeTime = Math.max(0.5, defibrillator.charge_time_s ?? 5);
    const lastShock = defibrillator.last_shock;
    const shockDelivered = Boolean(lastShock && lastShock.time !== this.lastShockTime);
    setData(this.el("defib-module"), "status", status);
    const energySelect = this.el("c-defib-energy");
    if (energySelect) {
      setValue(energySelect, String(energy));
      setDisabled(energySelect, Boolean(this.ended) || status !== "idle");
    }
    const syncButtons = (this.syncButtons ??= [...this.el("c-sync").querySelectorAll("button")]);
    if (defibrillator.synchronized || status === "waiting_for_r") {
      this.synchronized = true;
      for (const button of syncButtons) setPressed(button, button.dataset.value === "true");
    } else if (shockDelivered || (this.lastDefibStatus === "waiting_for_r" && status === "idle")) {
      // Auto-reset synchronized cardioversion after shock delivery or disarm so
      // a subsequent shock in ventricular fibrillation cannot wait for an R wave.
      this.synchronized = false;
      for (const button of syncButtons) setPressed(button, button.dataset.value === "false");
    }
    this.lastDefibStatus = status;
    setHidden(this.el("defib-sync-badge"), !this.synchronized);
    setHidden(this.el("defib-charge-track"), status === "idle");
    const chargeBar = this.el("defib-charge-bar");
    if (chargeBar?.style) {
      const fill = status === "idle" ? 0
        : status === "charging" ? Math.min(100, Math.max(8, (1 - defibrillator.charge_remaining / chargeTime) * 100))
        : 100;
      setFill(chargeBar, fill.toFixed(0));
    }
    const statusText = status === "charging"
      ? `Charging, ${Math.ceil(Math.max(0, defibrillator.charge_remaining - 1e-6))} s remaining`
      : status === "idle" ? "Not charged"
      : status === "ready" ? `Ready, ${energy} J`
      : "Waiting for an R wave";
    setText(this.el("c-defibrillator-status"), statusText);
    setText(this.el("c-charge"), status === "idle" ? "Charge" : "Disarm");
    const shockBtn = this.el("c-shock");
    if (shockBtn.dataset?.actionBusy !== "true") {
      setDisabled(shockBtn, Boolean(this.ended) || status !== "ready");
    }
    const syncDisabled = Boolean(this.ended) || status === "waiting_for_r";
    for (const button of syncButtons) {
      setDisabled(button, syncDisabled);
    }
    if (shockDelivered) {
      this.lastShockTime = lastShock.time;
      this.showShockReceipt(lastShock);
    }
  }

  showShockReceipt(receipt) {
    if (!receipt) return;
    this.showTimedFeedback("shock-feedback", $("c-shock-feedback"), `${minutesSeconds(receipt.time)} ${receipt.text}`, 6000);
  }

  // --- Extracorporeal support ---------------------------------------

  bindExtracorporeal() {
    const module = $("ecmo-module");
    if (!module) return;
    module.open = false;
    module.ontoggle = () => this.onViewChanged?.();
    this.ecmoWasActive = false;
    const ecmoFluidFeedback = $("ecmo-fluid-feedback");
    if (ecmoFluidFeedback) {
      ecmoFluidFeedback.hidden = true;
      setText(ecmoFluidFeedback, "");
    }
    for (const button of module.querySelectorAll("[data-ecmo-start]")) {
      button.onclick = () => this.performAction(button, "extracorporeal_start", {
        mode: button.dataset.ecmoStart,
        ...(button.dataset.cannulation ? { cannulation: button.dataset.cannulation } : {}),
      });
    }
    const settingsBox = $("c-ecmo-settings");
    const fields = [
      "c-ecmo-flow", "c-ecmo-sweep", "c-ecmo-fio2", "c-ecmo-water",
      "c-ecmo-lv-vent", "c-ecmo-sevo", "c-ecmo-venous-clamp", "c-ecmo-fco2", "c-ecmo-bg-strategy",
      "c-ecmo-art-fr", "c-ecmo-ven-fr",
    ].map($).filter(Boolean);
    if (settingsBox && fields.length) {
      this.ecmoEditor = this.editSettings(fields, () => {
        const ec = this.state?.extracorporeal;
        if (!ec?.active) return true;
        const payload = {};
        const addNum = (id, key, current, digits) => {
          const el = $(id);
          if (!el) return;
          const val = readNumber(el);
          if (val !== round(current, digits)) payload[key] = val;
        };
        addNum("c-ecmo-flow", "blood_flow", ec.target_flow, 2);
        addNum("c-ecmo-sweep", "sweep_gas", ec.sweep, 2);
        addNum("c-ecmo-fio2", "fio2_percent", ec.fio2, 0);
        addNum("c-ecmo-water", "water_target_c", ec.water_target_c, 1);
        addNum("c-ecmo-sevo", "sweep_sevo", ec.sevo, 1);
        if (ec.arterial_fr !== undefined) addNum("c-ecmo-art-fr", "arterial_fr", ec.arterial_fr, 0);
        if (ec.venous_fr !== undefined) addNum("c-ecmo-ven-fr", "venous_fr", ec.venous_fr, 0);
        if (ec.mode === "va_ecmo" || ec.mode === "cpb") addNum("c-ecmo-lv-vent", "lv_vent", ec.lv_vent, 2);
        if (ec.mode === "cpb") {
          addNum("c-ecmo-venous-clamp", "venous_clamp", ec.venous_clamp, 0);
          if (ec.fco2 !== undefined) addNum("c-ecmo-fco2", "fco2_percent", ec.fco2, 1);
          const bgEl = $("c-ecmo-bg-strategy");
          if (bgEl && bgEl.value !== ec.blood_gas_strategy) {
            payload.blood_gas_strategy = bgEl.value;
          }
        }
        return Object.keys(payload).length ? this.send("extracorporeal_settings", payload) : true;
      }, settingsBox);
    }
    const hc = $("c-ecmo-hc");
    if (hc) {
      hc.onclick = () => this.send("extracorporeal_settings", {
        heater_cooler_on: !this.state?.extracorporeal?.heater_cooler_on,
      });
    }
    const crossClamp = $("c-cpb-cross-clamp");
    if (crossClamp) {
      crossClamp.onclick = () => this.send("extracorporeal_settings", {
        cross_clamp: !this.state?.extracorporeal?.cross_clamp,
      });
    }
    const cardioplegia = $("c-cpb-cardioplegia");
    if (cardioplegia) {
      cardioplegia.onclick = () => this.send("extracorporeal_settings", {
        cardioplegia: !this.state?.extracorporeal?.cardioplegia,
      });
    }
    const cpgGive = $("c-cpg-give");
    this.cpgSynced = false;
    if ($("c-cpg-protocol")) $("c-cpg-protocol").value = "buckberg";
    if ($("c-cpg-route")) $("c-cpg-route").value = "antegrade";
    if ($("c-cpg-phase")) $("c-cpg-phase").value = "induction";
    if (cpgGive) {
      cpgGive.onclick = async () => {
        const result = await this.performAction(cpgGive, "cardioplegia_dose", {
          protocol: $("c-cpg-protocol")?.value ?? "buckberg",
          route: $("c-cpg-route")?.value ?? "antegrade",
          phase: $("c-cpg-phase")?.value ?? "induction",
        });
        if (this.destroyed || result === undefined) return;
        const feedback = $("ecmo-fluid-feedback") ?? $("fluid-feedback");
        if (result.fluid?.text) this.showTimedFeedback("ecmo-fluid-feedback", feedback, result.fluid.text, 6000);
      };
    }
    const cpgStop = $("c-cpg-stop");
    if (cpgStop) cpgStop.onclick = () => this.performAction(cpgStop, "cardioplegia_stop");
    const alarmMode = $("c-cpb-alarm-mode");
    if (alarmMode) {
      alarmMode.onclick = () => this.send("extracorporeal_settings", {
        bypass_alarm_mode: !this.state?.extracorporeal?.bypass_alarm_mode,
      });
    }
    for (const button of module.querySelectorAll("[data-reservoir-fluid]")) {
      button.onclick = async () => {
        const result = await this.performAction(button, "cpb_reservoir_fluid", {
          kind: button.dataset.reservoirFluid,
          volume_ml: Number(button.dataset.volume),
        });
        if (this.destroyed || result === undefined) return;
        const feedback = $("ecmo-fluid-feedback") ?? $("fluid-feedback");
        if (result.fluid?.text) this.showTimedFeedback("ecmo-fluid-feedback", feedback, result.fluid.text, 6000);
      };
    }
    const stop = $("c-ecmo-stop");
    if (stop) {
      stop.onclick = () => this.performAction(stop, "extracorporeal_stop", { reinfuse: false });
    }
  }

  // --- Difficult airway tools, neuraxial block, crisis procedures ---

  bindAirwayTools() {
    const module = $("airway-tools-module");
    if (!module) return;
    module.open = false;
    module.ontoggle = () => this.onViewChanged?.();
    this.lastAirwayAttempts = 0;
    for (const id of ["c-airway-technique", "c-opa", "c-two-hand", "c-fona"]) {
      const el = $(id);
      if (el) el.disabled = false;
    }
    const view = $("c-airway-view");
    if (view) {
      view.hidden = true;
      setText(view, "");
    }
    const summary = $("airway-tools-summary");
    if (summary) {
      summary.hidden = true;
      setText(summary, "");
    }
    const tech = $("c-airway-technique");
    if (tech) tech.onchange = () => this.send("airway_technique", { technique: tech.value });
    const opa = $("c-opa");
    if (opa) opa.onclick = () => this.send("oral_airway", { placed: !this.state?.airway_crisis?.oral_airway });
    const twoHand = $("c-two-hand");
    if (twoHand) twoHand.onclick = () => this.send("two_hand_mask", { active: !this.state?.airway_crisis?.two_hand_mask });
    const fona = $("c-fona");
    if (fona) {
      setText(fona, "Perform cricothyrotomy (eFONA)");
      fona.onclick = () => this.performAction(fona, "perform_fona");
    }
  }

  syncAirwayTools(ac, airwayMode) {
    const module = this.el("airway-tools-module");
    if (!module || !ac) return;
    if (ac.attempts > (this.lastAirwayAttempts ?? 0) && airwayMode !== "ETT" && airwayMode !== "FONA") {
      module.open = true;
    }
    this.lastAirwayAttempts = ac.attempts ?? 0;
    const tech = this.el("c-airway-technique");
    if (tech && ac.technique) setValue(tech, ac.technique);
    const opa = this.el("c-opa");
    if (opa) {
      setPressed(opa, Boolean(ac.oral_airway));
      setDisabled(opa, Boolean(this.ended || airwayMode === "ETT" || airwayMode === "SGA" || airwayMode === "FONA"));
    }
    const twoHand = this.el("c-two-hand");
    if (twoHand) {
      setPressed(twoHand, Boolean(ac.two_hand_mask));
      setDisabled(twoHand, Boolean(this.ended || airwayMode !== "Mask"));
    }
    const fonaBtn = this.el("c-fona");
    if (fonaBtn) {
      const fonaActive = airwayMode === "FONA";
      setText(fonaBtn, fonaActive ? "eFONA airway active" : "Perform cricothyrotomy (eFONA)");
      setDisabled(fonaBtn, Boolean(this.ended || fonaActive));
    }
    const view = this.el("c-airway-view");
    if (view) {
      const parts = [];
      if (ac.attempts > 0) parts.push(`Attempts: ${ac.attempts}`);
      if (ac.last_view) parts.push(`Last view: ${ac.last_view}`);
      setHidden(view, parts.length === 0);
      setText(view, parts.join(" · "));
    }
    const summary = this.el("airway-tools-summary");
    if (summary) {
      const tags = [];
      if (airwayMode === "FONA") tags.push("eFONA");
      if (ac.technique && ac.technique !== "dl") tags.push(ac.technique.toUpperCase().replace("_", "+"));
      if (ac.oral_airway) tags.push("OPA");
      if (ac.two_hand_mask) tags.push("2-hand");
      setHidden(summary, tags.length === 0);
      setText(summary, tags.join(" · "));
    }
  }

  bindNeuraxial() {
    const module = $("neuraxial-module");
    if (!module) return;
    module.open = false;
    module.ontoggle = () => this.onViewChanged?.();
    this.lastNeuraxialCheckTime = null;
    this.epiduralRateDraft = false;
    this.hadNeuraxial = false;
    clearTimeout(this.feedbackTimers?.get("neuraxial"));
    this.feedbackTimers?.delete("neuraxial");
    for (const id of [
      "c-spinal-drug", "c-spinal-dose", "c-spinal-baricity", "c-spinal-give",
      "c-epidural-drug", "c-epidural-vol", "c-epidural-conc", "c-epidural-epi",
      "c-epidural-bolus", "c-epidural-rate", "c-epidural-rate-apply",
      "c-epidural-stop", "c-epidural-remove", "c-neuraxial-check",
    ]) {
      const el = $(id);
      if (el) el.disabled = false;
    }
    const spinalDrug = $("c-spinal-drug");
    const spinalDose = $("c-spinal-dose");
    const spinalBaricity = $("c-spinal-baricity");
    const epiDrug = $("c-epidural-drug");
    const epiVol = $("c-epidural-vol");
    const epiConc = $("c-epidural-conc");
    const epiCheck = $("c-epidural-epi");
    const epiRate = $("c-epidural-rate");
    const readout = $("c-neuraxial-readout");
    const summary = $("neuraxial-summary");
    if (spinalDrug) spinalDrug.value = "bupivacaine";
    if (spinalDose) spinalDose.value = "12.5";
    if (spinalBaricity) spinalBaricity.value = "hyperbaric";
    if (epiDrug) epiDrug.value = "bupivacaine";
    if (epiVol) epiVol.value = "10";
    if (epiConc) epiConc.value = "0.5";
    if (epiCheck) epiCheck.checked = false;
    if (epiRate) {
      epiRate.value = "0";
      epiRate.oninput = () => { this.epiduralRateDraft = true; };
    }
    if (readout) {
      readout.hidden = true;
      setText(readout, "");
    }
    if (summary) {
      summary.hidden = true;
      setText(summary, "");
    }
    this.lastSyncedEpidural = null;
    if (spinalDrug && spinalDose) {
      const syncSpinalDrug = (updateValue = true) => {
        const drug = spinalDrug.value;
        spinalDose.max = drug === "lidocaine" ? "675" : drug === "ropivacaine" ? "200" : "150";
        if (updateValue) {
          spinalDose.value = drug === "lidocaine" ? "50" : drug === "ropivacaine" ? "15" : "12.5";
        }
      };
      spinalDrug.onchange = () => syncSpinalDrug(true);
      syncSpinalDrug(false);
    }
    if (epiDrug && epiConc) {
      const syncEpiDrugConc = () => {
        const isLido = epiDrug.value === "lidocaine";
        const isRopi = epiDrug.value === "ropivacaine";
        const opts = isLido
          ? [["2", "2%"], ["1.5", "1.5%"], ["1", "1%"], ["0.5", "0.5%"]]
          : [["0.5", "0.5%"], ["0.25", "0.25%"], ["0.2", "0.2%"], ["0.125", "0.125%"]];
        if (epiConc.replaceChildren) {
          epiConc.replaceChildren(...opts.map(([val, label]) => {
            const opt = document.createElement("option");
            opt.value = val;
            opt.textContent = label;
            return opt;
          }));
        }
        epiConc.value = isLido ? "2" : "0.5";
        const rateLabel = $("c-epidural-rate-label");
        if (rateLabel) setText(rateLabel, `Epidural infusion (${isLido ? "0.5" : isRopi ? "0.2" : "0.125"}%)`);
      };
      epiDrug.onchange = syncEpiDrugConc;
      syncEpiDrugConc();
    }
    const spinalGive = $("c-spinal-give");
    if (spinalGive) {
      spinalGive.onclick = () => {
        if (spinalDose && !String(spinalDose.value ?? "").trim()) {
          spinalDose.reportValidity?.();
          return;
        }
        if (spinalDose?.reportValidity && !spinalDose.reportValidity()) return;
        return this.performAction(spinalGive, "neuraxial_spinal", {
          drug: spinalDrug?.value ?? "bupivacaine",
          dose_mg: readNumber(spinalDose),
          baricity: spinalBaricity?.value ?? "hyperbaric",
        });
      };
    }
    const epiBolus = $("c-epidural-bolus");
    if (epiBolus) {
      epiBolus.onclick = () => {
        if (epiVol && !String(epiVol.value ?? "").trim()) {
          epiVol.reportValidity?.();
          return;
        }
        if (epiVol?.reportValidity && !epiVol.reportValidity()) return;
        return this.performAction(epiBolus, "neuraxial_epidural_bolus", {
          drug: epiDrug?.value ?? "bupivacaine",
          volume_ml: readNumber(epiVol),
          concentration_pct: Number(epiConc?.value ?? 0.5),
          with_epinephrine: Boolean(epiCheck?.checked),
        });
      };
    }
    const epiRateApply = $("c-epidural-rate-apply");
    if (epiRateApply) {
      epiRateApply.onclick = async () => {
        if (epiRate && !String(epiRate.value ?? "").trim()) {
          epiRate.reportValidity?.();
          return;
        }
        if (epiRate?.reportValidity && !epiRate.reportValidity()) return;
        const drug = epiDrug?.value ?? "bupivacaine";
        const result = await this.performAction(epiRateApply, "neuraxial_epidural_rate", {
          ml_hr: readNumber(epiRate),
          drug,
          concentration_pct: drug === "lidocaine" ? 0.5 : drug === "ropivacaine" ? 0.2 : 0.125,
        });
        if (!this.destroyed && result !== undefined && result?.feedback?.level !== "blocked") {
          this.epiduralRateDraft = false;
        }
      };
    }
    const epiStop = $("c-epidural-stop");
    if (epiStop) {
      epiStop.hidden = true;
      epiStop.onclick = async () => {
        const result = await this.performAction(epiStop, "neuraxial_epidural_rate", { ml_hr: 0 });
        if (!this.destroyed && result !== undefined && result?.feedback?.level !== "blocked") {
          this.epiduralRateDraft = false;
        }
      };
    }
    const epiRemove = $("c-epidural-remove");
    if (epiRemove) {
      epiRemove.hidden = true;
      epiRemove.onclick = async () => {
        const result = await this.performAction(epiRemove, "neuraxial_epidural_catheter", { placed: false });
        if (!this.destroyed && result !== undefined && result?.feedback?.level !== "blocked") {
          this.epiduralRateDraft = false;
        }
      };
    }
    const checkBtn = $("c-neuraxial-check");
    if (checkBtn) {
      checkBtn.onclick = async () => {
        const result = await this.performAction(checkBtn, "neuraxial_check_level");
        if (this.destroyed || !result?.neuraxial_check) return;
        this.lastNeuraxialCheckTime = result.neuraxial_check.time;
        clearTimeout(this.feedbackTimers?.get("neuraxial"));
        this.feedbackTimers?.delete("neuraxial");
        if (readout) {
          setText(readout, `${minutesSeconds(result.neuraxial_check.time)} ${result.neuraxial_check.note}`);
          readout.hidden = false;
        }
      };
    }
  }

  syncNeuraxial(nx) {
    const module = this.el("neuraxial-module");
    if (!module || !nx) return;
    const summary = this.el("neuraxial-summary");
    if (summary) {
      const parts = [];
      if (nx.active) parts.push(`Sensory ${nx.sensory_label}`);
      if (nx.epidural_rate > 0) {
        const drugStr = nx.epidural_drug
          ? ` (${nx.epidural_conc != null ? `${nx.epidural_conc}% ` : ""}${nx.epidural_drug})`
          : "";
        parts.push(`${nx.epidural_rate} mL/hr${drugStr}`);
      } else if (!nx.active && nx.epidural_catheter) parts.push("Catheter in place");
      setHidden(summary, parts.length === 0);
      setText(summary, parts.join(" · "));
    }
    const hasNeuraxial = Boolean(nx.active || nx.epidural_rate > 0 || nx.epidural_catheter);
    if (this.hadNeuraxial && !hasNeuraxial) {
      this.epiduralRateDraft = false;
    }
    this.hadNeuraxial = hasNeuraxial;
    const epiRate = this.el("c-epidural-rate");
    if (epiRate && !this.epiduralRateDraft) {
      setValue(epiRate, round(nx.epidural_rate ?? 0, 1));
      const epiKey = nx.epidural_rate > 0 ? `${nx.epidural_drug ?? ""}:${nx.epidural_conc ?? ""}` : "";
      if (epiKey !== this.lastSyncedEpidural) {
        this.lastSyncedEpidural = epiKey;
        const epiDrug = this.el("c-epidural-drug");
        const rateLabel = this.el("c-epidural-rate-label");
        if (epiKey && nx.epidural_drug) {
          if (epiDrug && document.activeElement !== epiDrug && epiDrug.value !== nx.epidural_drug) {
            epiDrug.value = nx.epidural_drug;
            epiDrug.onchange?.();
          }
          if (rateLabel && nx.epidural_conc != null) {
            setText(rateLabel, `Epidural infusion (${nx.epidural_conc}%)`);
          }
        } else if (rateLabel && epiDrug) {
          const isLido = epiDrug.value === "lidocaine";
          const isRopi = epiDrug.value === "ropivacaine";
          setText(rateLabel, `Epidural infusion (${isLido ? "0.5" : isRopi ? "0.2" : "0.125"}%)`);
        }
      }
    }
    setHidden(this.el("c-epidural-stop"), !(nx.epidural_rate > 0));
    setHidden(this.el("c-epidural-remove"), !nx.epidural_catheter);
    if (nx.last_check && nx.last_check.time !== this.lastNeuraxialCheckTime) {
      this.lastNeuraxialCheckTime = nx.last_check.time;
      const readout = this.el("c-neuraxial-readout");
      if (readout) {
        clearTimeout(this.feedbackTimers?.get("neuraxial"));
        this.feedbackTimers?.delete("neuraxial");
        setText(readout, `${minutesSeconds(nx.last_check.time)} ${nx.last_check.note}`);
        setHidden(readout, false);
      }
    } else if (!nx.last_check && this.lastNeuraxialCheckTime !== null) {
      this.lastNeuraxialCheckTime = null;
      const readout = this.el("c-neuraxial-readout");
      if (readout) {
        clearTimeout(this.feedbackTimers?.get("neuraxial"));
        this.feedbackTimers?.delete("neuraxial");
        setHidden(readout, true);
        setText(readout, "");
      }
    }
  }

  bindCrisisProcedures() {
    const module = $("crisis-procedures-module");
    if (!module) return;
    module.open = false;
    module.ontoggle = () => this.onViewChanged?.();
    clearTimeout(this.feedbackTimers?.get("crisis-proc-feedback"));
    this.feedbackTimers?.delete("crisis-proc-feedback");
    for (const id of ["c-chest-decompress", "c-vae-aspirate", "c-pe-thrombolysis"]) {
      const el = $(id);
      if (el) el.disabled = false;
    }
    const feedback = $("crisis-proc-feedback");
    if (feedback) {
      feedback.hidden = true;
      setText(feedback, "");
    }
    const summary = $("crisis-proc-summary");
    if (summary) {
      summary.hidden = true;
      setText(summary, "");
    }
    const showResult = (result) => {
      if (this.destroyed || !result?.procedure?.text) return;
      this.showTimedFeedback(
        "crisis-proc-feedback",
        $("crisis-proc-feedback"),
        `${minutesSeconds(result.procedure.time)} ${result.procedure.text}`,
        8000,
      );
    };
    const ptxBtn = $("c-chest-decompress");
    if (ptxBtn) ptxBtn.onclick = async () => showResult(await this.performAction(ptxBtn, "chest_decompress"));
    const vaeBtn = $("c-vae-aspirate");
    if (vaeBtn) vaeBtn.onclick = async () => showResult(await this.performAction(vaeBtn, "vae_aspirate"));
    const peBtn = $("c-pe-thrombolysis");
    if (peBtn) peBtn.onclick = async () => showResult(await this.performAction(peBtn, "pe_thrombolysis"));
  }

  syncCrisisProcedures(c) {
    const summary = this.el("crisis-proc-summary");
    if (!summary) return;
    const tags = [];
    if (c.pneumothorax?.decompressed) tags.push("Chest vented");
    if (c.embolism?.thrombolysis) tags.push("Lysis running");
    setHidden(summary, tags.length === 0);
    setText(summary, tags.join(" · "));
  }

  syncExtracorporeal(ec) {
    const module = this.el("ecmo-module");
    if (!module || !ec) return;
    const active = Boolean(ec.active);
    const summary = this.el("ecmo-summary");
    if (summary) {
      setHidden(summary, !active);
      if (active) setText(summary, `${ECMO_MODE_LABELS[ec.mode] ?? ec.mode} · ${ec.flow.toFixed(1)} L/min`);
    }
    if (active && !this.ecmoWasActive) module.open = true;
    this.ecmoWasActive = active;
    setHidden(this.el("ecmo-start-panel"), active);
    setHidden(this.el("ecmo-active-panel"), !active);
    setHidden(this.el("c-abg-site-row"), !active);
    if (!active) {
      const abgSite = this.el("c-abg-site");
      if (abgSite && abgSite.value !== "arterial") abgSite.value = "arterial";
      this.ecmoEditor?.cancel();
      return;
    }
    const isVV = ec.mode === "vv_ecmo";
    const isVA = ec.mode === "va_ecmo";
    const isCPB = ec.mode === "cpb";
    const setRow = (rowId, inputId, visible) => {
      setHidden(this.el(rowId), !visible);
      const input = this.el(inputId);
      if (input && !this.ecmoEditor?.pending) setDisabled(input, Boolean(this.ended) || !visible);
    };
    setRow("ecmo-lv-vent-row", "c-ecmo-lv-vent", isVA || isCPB);
    setRow("ecmo-sevo-row", "c-ecmo-sevo", active);
    setRow("ecmo-venous-row", "c-ecmo-venous-clamp", isCPB);
    setRow("ecmo-fco2-row", "c-ecmo-fco2", isCPB);
    setRow("ecmo-bg-row", "c-ecmo-bg-strategy", isCPB);
    setHidden(this.el("ecmo-cpb-controls"), !isCPB);
    const alarmModeBtn = this.el("c-cpb-alarm-mode");
    if (alarmModeBtn) {
      setHidden(alarmModeBtn, !(isCPB || isVA));
      if (isCPB || isVA) {
        setPressed(alarmModeBtn, ec.bypass_alarm_mode,
          ec.bypass_alarm_mode ? "Bypass alarm mode: On" : "Bypass alarm mode: Off");
      }
    }
    setValue(this.el("c-ecmo-flow"), round(ec.target_flow, 2));
    setValue(this.el("c-ecmo-sweep"), round(ec.sweep, 2));
    setValue(this.el("c-ecmo-fio2"), round(ec.fio2, 0));
    setValue(this.el("c-ecmo-water"), round(ec.water_target_c, 1));
    const artFr = this.el("c-ecmo-art-fr");
    if (artFr && ec.arterial_fr !== undefined) setValue(artFr, Math.round(ec.arterial_fr));
    const venFr = this.el("c-ecmo-ven-fr");
    if (venFr && ec.venous_fr !== undefined) setValue(venFr, Math.round(ec.venous_fr));
    const lvVent = this.el("c-ecmo-lv-vent");
    if (lvVent && ec.lv_vent !== undefined) setValue(lvVent, round(ec.lv_vent, 2));
    const ecSevo = this.el("c-ecmo-sevo");
    if (ecSevo && ec.sevo !== undefined) setValue(ecSevo, round(ec.sevo, 1));
    const venClamp = this.el("c-ecmo-venous-clamp");
    if (venClamp && ec.venous_clamp !== undefined) setValue(venClamp, round(ec.venous_clamp, 0));
    const ecFco2 = this.el("c-ecmo-fco2");
    if (ecFco2 && ec.fco2 !== undefined) setValue(ecFco2, round(ec.fco2, 1));
    const bgStrat = this.el("c-ecmo-bg-strategy");
    if (bgStrat && ec.blood_gas_strategy !== undefined) setValue(bgStrat, ec.blood_gas_strategy);
    const hcBtn = this.el("c-ecmo-hc");
    if (hcBtn) {
      setPressed(hcBtn, ec.heater_cooler_on,
        ec.heater_cooler_on ? `Heater-cooler: On (${ec.water_target_c.toFixed(1)} °C)` : "Heater-cooler: Off");
    }
    if (isCPB) {
      const ccBtn = this.el("c-cpb-cross-clamp");
      if (ccBtn) {
        setPressed(ccBtn, ec.cross_clamp,
          ec.cross_clamp ? "Release aortic cross-clamp" : "Apply aortic cross-clamp");
      }
      const cpgBtn = this.el("c-cpb-cardioplegia");
      if (cpgBtn) {
        setPressed(cpgBtn, ec.cardioplegia,
          ec.cardioplegia ? "Stop cardioplegia" : "Start cardioplegia");
      }
      setHidden(this.el("c-cpg-stop"), !ec.cardioplegia_active);
      if (ec.cardioplegia_active || !this.cpgSynced) {
        const cpgProto = this.el("c-cpg-protocol");
        const cpgRoute = this.el("c-cpg-route");
        if (cpgProto && ec.cardioplegia_protocol) setValue(cpgProto, ec.cardioplegia_protocol);
        if (cpgRoute && ec.cardioplegia_route) setValue(cpgRoute, ec.cardioplegia_route);
        this.cpgSynced = true;
      }
      const cpgReadout = this.el("c-cpg-readout");
      if (cpgReadout) {
        const showCpg = Boolean(ec.cross_clamp || ec.cardioplegia || ec.cardioplegia_active || (ec.cardioplegia_protection ?? 0) > 0);
        setHidden(cpgReadout, !showCpg);
        if (showCpg) {
          const cpgParts = [
            `Protection ${Math.round(ec.cardioplegia_protection ?? 0)}%`,
            `Myo ${(ec.myocardial_temp_c ?? 37).toFixed(1)} °C`,
          ];
          if ((ec.cardioplegia_redose_due_s ?? 0) > 0) cpgParts.push(`Redose ${minutesSeconds(ec.cardioplegia_redose_due_s)}`);
          if ((ec.cs_pressure ?? 0) > 0) cpgParts.push(`CS ${Math.round(ec.cs_pressure)} mmHg${ec.cs_high ? " (HIGH)" : ""}`);
          if (ec.cardioplegia_breakthrough) cpgParts.push("Electrical breakthrough");
          setText(cpgReadout, cpgParts.join(" · "));
        }
      }
    }
    const readout = this.el("ecmo-readout");
    if (readout) {
      const parts = [
        `${ECMO_MODE_LABELS[ec.mode] ?? ec.mode} ${ec.flow.toFixed(2)} L/min`,
        `Sweep ${ec.sweep.toFixed(1)} L/min`,
        `FiO₂ ${Math.round(ec.fio2)}%`,
      ];
      if ((ec.arterial_line_pressure ?? 0) > 0) {
        parts.push(`Line ${Math.round(ec.arterial_line_pressure)} mmHg${ec.arterial_line_high ? " (HIGH)" : ""}`);
      }
      if (ec.heater_cooler_on && ec.outlet_temp_c !== undefined && ec.outlet_temp_c !== null) {
        parts.push(`Outlet ${Number(ec.outlet_temp_c).toFixed(1)} °C${ec.rewarm_gradient ? " (HIGH)" : ""}`);
      }
      if (ec.venous_suction) parts.push("Venous suction");
      if ((isVV || isVA) && ec.pre_so2 !== undefined) parts.push(`Pre-O₂ SvO₂ ${Math.round(ec.pre_so2)}%`);
      if (isCPB) parts.push(`Reservoir ${Math.round(ec.reservoir_ml)} mL${ec.reservoir_low ? " (LOW)" : ""}`);
      setText(readout, parts.join(" · "));
      setClass(
        readout,
        "ecmo-readout" + (
          (ec.reservoir_low || ec.arterial_line_high || ec.cs_high || ec.venous_suction || ec.rewarm_gradient)
            ? " bad"
            : ""
        ),
      );
    }
  }

  // --- Labs ---------------------------------------------------------

  bindExam() {
    for (const button of document.querySelectorAll("#panel-labs [data-exam]")) {
      button.onclick = async () => {
        const domain = button.dataset.exam;
        const result = await this.performAction(button, "patient_exam", { domain });
        if (this.destroyed || !result?.exam) return;
        this.examFindings.push(result.exam);
        this.examFindings = this.examFindings.slice(-24);
        this.showExamFindings();
      };
    }
    this.showExamFindings();
  }

  showExamFindings() {
    const container = this.el("exam-results");
    if (!container) return;
    const items = this.examFindings ?? [];
    setHidden(container, items.length === 0);
    if (items.length === 0) {
      container.replaceChildren();
      return;
    }
    const newest = [...items].reverse();
    container.replaceChildren(...newest.map((finding) => {
      const li = document.createElement("li");
      if (finding.status && finding.status !== "normal") {
        li.dataset.status = finding.status;
      }
      const time = document.createElement("time");
      time.textContent = minutesSeconds(finding.time);
      const body = document.createElement("span");
      const domain = document.createElement("span");
      domain.className = "exam-log-domain";
      domain.textContent = `${finding.title}:`;
      const text = document.createElement("span");
      text.className = "exam-log-text";
      text.textContent = finding.summary;
      body.append(domain, " ", text);
      li.append(time, body);
      return li;
    }));
  }

  bindLabs() {
    this.rotemTraceViews = null;
    this.rotemTableKey = null;
    const abgSite = this.el("c-abg-site");
    if (abgSite) abgSite.value = "arterial";
    const abgSiteRow = $("c-abg-site-row");
    if (abgSiteRow) abgSiteRow.hidden = true;
    const button = $("c-abg");
    button.onclick = async () => {
      const site = (!abgSiteRow?.hidden && abgSite?.value) ? abgSite.value : "arterial";
      const args = site !== "arterial" ? { site } : undefined;
      const result = await this.performAction(button, "blood_gas", args);
      if (this.destroyed || result === undefined) return;
      this.bloodGases.push(result.blood_gas);
      this.showBloodGases();
    };
    const actBtn = $("c-act");
    if (actBtn) {
      actBtn.onclick = async () => {
        const result = await this.performAction(actBtn, "act");
        if (this.destroyed || result === undefined) return;
        (this.acts ??= []).push(result.act);
        this.showActs();
      };
    }
    const coagBtn = $("c-coag-panel");
    if (coagBtn) {
      coagBtn.onclick = async () => {
        const result = await this.performAction(coagBtn, "coag_panel");
        if (this.destroyed || result === undefined) return;
        (this.coagPanels ??= []).push(result.coag_panel);
        this.showCoagPanels();
      };
    }
    const rotemBtn = $("c-rotem");
    if (rotemBtn) {
      rotemBtn.onclick = async () => {
        const result = await this.performAction(rotemBtn, "rotem");
        if (this.destroyed || result === undefined) return;
        (this.rotems ??= []).push(result.rotem);
        this.showRotems();
      };
    }
    const glucoseBtn = $("c-glucose");
    if (glucoseBtn) {
      glucoseBtn.onclick = async () => {
        const result = await this.performAction(glucoseBtn, "glucose");
        if (this.destroyed || result === undefined) return;
        (this.glucoses ??= []).push(result.glucose);
        this.showGlucoses();
      };
    }
    this.showBloodGases();
    this.showActs();
    this.showCoagPanels();
    this.showRotems();
    this.showGlucoses();
    this.syncLabsVisibility();
  }

  syncLabsVisibility() {
    const hasAbg = (this.bloodGases?.length ?? 0) > 0;
    const hasAct = (this.acts?.length ?? 0) > 0;
    const hasCoag = (this.coagPanels?.length ?? 0) > 0;
    const hasRotem = (this.rotems?.length ?? 0) > 0;
    const hasGluc = (this.glucoses?.length ?? 0) > 0;
    const mask = (hasAbg ? 1 : 0) | (hasAct ? 2 : 0) | (hasCoag ? 4 : 0) | (hasRotem ? 8 : 0) | (hasGluc ? 16 : 0);
    if (mask === this.lastLabsMask) return;
    this.lastLabsMask = mask;
    setHidden(this.el("abg-card"), !hasAbg);
    setHidden(this.el("act-card"), !hasAct);
    setHidden(this.el("coag-card"), !hasCoag);
    setHidden(this.el("rotem-card"), !hasRotem);
    setHidden(this.el("glucose-card"), !hasGluc);
    setHidden(this.el("labs-empty"), mask !== 0);
  }

  syncPendingLabStatus(status, items, readyCount, runningLabel = "running") {
    const pending = items.length - readyCount;
    setHidden(status, pending === 0);
    if (pending > 0) {
      const next = minutesSeconds(Math.ceil(items[readyCount].ready_at - this.time));
      setText(status, pending === 1 ? `Result in ${next}` : `${pending} samples ${runningLabel}; next result in ${next}`);
    }
  }

  makeFlaggedCell(text, flag = "", pending = false) {
    const td = document.createElement("td");
    td.textContent = text;
    if (pending) td.className = "rotem-pending-val";
    if (flag) {
      td.className = flag === "H" ? "abg-high" : "abg-low";
      const badge = document.createElement("span");
      badge.className = "abg-flag";
      badge.textContent = flag;
      td.append(badge);
    }
    return td;
  }

  showCoagPanels(syncVisibility = true) {
    if (!this.coagPanels) return;
    if (syncVisibility) this.syncLabsVisibility();
    if (this.coagPanels.length === 0 && this.shownCoagPanels === 0) return;
    const status = this.el("coag-pending");
    const container = this.el("coag-results");
    if (!status || !container) return;
    let readyCount = 0;
    for (let i = 0; i < this.coagPanels.length; i++) {
      if (this.coagPanels[i].ready_at <= this.time) readyCount += 1;
    }
    this.syncPendingLabStatus(status, this.coagPanels, readyCount);
    if (readyCount === this.shownCoagPanels) return;
    this.shownCoagPanels = readyCount;
    setHidden(container, readyCount === 0);
    const table = container.querySelector?.("table");
    if (!table) return;
    const ready = this.coagPanels.filter((result) => result.ready_at <= this.time);
    const newest = ready.reverse();
    table.tBodies[0].replaceChildren(...newest.map((result) => {
      const row = document.createElement("tr");
      const timeCell = document.createElement("th");
      timeCell.scope = "row";
      timeCell.textContent = minutesSeconds(result.drawn_at);
      const inrText = result.inr == null ? "—" : result.inr.toFixed(2);
      const fibText = result.fibrinogen_g_l == null ? "—" : result.fibrinogen_g_l.toFixed(2);
      const pltText = result.platelets_10e9_l == null ? "—" : String(Math.round(result.platelets_10e9_l));
      const inrDisp = result.inr == null ? null : Number(inrText);
      const fibDisp = result.fibrinogen_g_l == null ? null : Number(fibText);
      const pltDisp = result.platelets_10e9_l == null ? null : Number(pltText);
      row.append(
        timeCell,
        this.makeFlaggedCell(inrText, inrDisp != null ? (inrDisp > 1.2 ? "H" : inrDisp < 0.9 ? "L" : "") : ""),
        this.makeFlaggedCell(fibText, fibDisp != null ? (fibDisp < 2.0 ? "L" : fibDisp > 4.0 ? "H" : "") : ""),
        this.makeFlaggedCell(pltText, pltDisp != null ? (pltDisp < 150 ? "L" : pltDisp > 400 ? "H" : "") : ""),
      );
      return row;
    }));
  }

  showRotems(syncVisibility = true) {
    if (!this.rotems) return;
    if (syncVisibility) this.syncLabsVisibility();
    const count = this.rotems.length;
    if (count === 0 && this.rotemRenderKey === "empty") return;
    const status = this.el("rotem-pending");
    const container = this.el("rotem-results");
    if (!status || !container) return;
    if (count === 0) {
      setHidden(status, true);
      setHidden(container, true);
      this.rotemRenderKey = "empty";
      return;
    }
    const startOf = (r) => r.started_at ?? r.ready_at ?? ((r.drawn_at ?? 0) + 60);
    const completeOf = (r) => r.complete_at ?? (startOf(r) + ROTEM_RUN_DURATION_S);
    const started = this.rotems.filter((r) => startOf(r) <= this.time);
    const preparing = count - started.length;
    const latest = started.length > 0 ? started[started.length - 1] : null;
    const elapsedRunS = latest ? Math.min(ROTEM_RUN_DURATION_S, Math.max(0, this.time - startOf(latest))) : 0;
    const isRunning = latest ? this.time < completeOf(latest) : false;

    if (preparing > 0) {
      const nextPrep = minutesSeconds(Math.ceil(startOf(this.rotems[started.length]) - this.time));
      setText(status, preparing === 1 ? `Preparing sample (${nextPrep})` : `${preparing} samples preparing (${nextPrep})`);
      setHidden(status, false);
    } else if (isRunning) {
      setText(status, `Streaming live · ${minutesSeconds(Math.floor(elapsedRunS))} / 45:00`);
      setHidden(status, false);
    } else {
      setHidden(status, true);
    }

    setHidden(container, latest === null);
    if (latest === null) {
      this.rotemRenderKey = `prep:${count}`;
      return;
    }
    const tickSec = isRunning ? Math.floor(elapsedRunS) : ROTEM_RUN_DURATION_S;
    const renderKey = `${started.length}:${latest.drawn_at}:${tickSec}`;
    if (renderKey === this.rotemRenderKey) return;
    this.rotemRenderKey = renderKey;

    const exProg = rotemChannelProgress(latest.extem, elapsedRunS);
    const inProg = rotemChannelProgress(latest.intem, elapsedRunS);
    const hepProg = rotemChannelProgress(latest.heptem, elapsedRunS);
    const fibProg = rotemChannelProgress(latest.fibtem, elapsedRunS);
    const apProg = rotemChannelProgress(latest.aptem, elapsedRunS);

    const summary = this.el("rotem-summary");
    const exLysis = exProg.ml != null && Math.round(exProg.ml) > 15;
    if (summary) {
      const hasRatio = hepProg.ct != null && !hepProg.flatline && inProg.ct != null && inProg.ct > 0;
      const ratio = hasRatio ? hepProg.ct / inProg.ct : null;
      const ratioText = ratio == null ? (isRunning && !hepProg.flatline && !inProg.flatline ? "…" : "—") : ratio.toFixed(2);
      const pendingHepEffect = (
        hepProg.ct != null && !hepProg.flatline && inProg.ct == null
        && elapsedRunS > Math.max(240, hepProg.ct / 0.8)
      );
      const ratioDisp = ratio == null ? null : Number(ratioText);
      const inCtDisp = inProg.ct == null ? null : Math.round(inProg.ct);
      const hepFlag = (
        (ratioDisp != null && ratioDisp < 0.8 && inCtDisp != null && inCtDisp > 240) || pendingHepEffect
          ? " (heparin effect)"
          : ""
      );
      const lysisFlag = exLysis ? " · hyperfibrinolysis" : "";
      const phase = isRunning ? `Running ${minutesSeconds(Math.floor(elapsedRunS))}` : "Complete";
      setText(summary, `Drawn ${minutesSeconds(latest.drawn_at)} · ${phase} · HEPTEM/INTEM CT ${ratioText}${hepFlag}${lysisFlag}`);
    }

    const traces = this.el("rotem-traces");
    if (traces && typeof document.createElementNS === "function") {
      const svgNS = "http://www.w3.org/2000/svg";
      const midY = 22;
      const traceSpecs = [
        ["EXTEM", latest.extem, "var(--spo2)"],
        ["INTEM", latest.intem, "var(--co2)"],
        ["HEPTEM", latest.heptem, "var(--ecg)"],
        ["FIBTEM", latest.fibtem, "var(--bis)"],
      ];
      if (!this.rotemTraceViews || traces.children.length !== traceSpecs.length) {
        this.rotemTraceViews = traceSpecs.map(([label, _ch, accent]) => {
          const card = document.createElement("div");
          card.className = "rotem-trace";
          const head = document.createElement("span");
          head.className = "rotem-trace-label";
          head.textContent = label;
          const svg = document.createElementNS(svgNS, "svg");
          svg.setAttribute("viewBox", "0 0 120 44");
          svg.setAttribute("aria-hidden", "true");
          const axis = document.createElementNS(svgNS, "line");
          axis.setAttribute("x1", "0");
          axis.setAttribute("y1", String(midY));
          axis.setAttribute("x2", "120");
          axis.setAttribute("y2", String(midY));
          axis.setAttribute("class", "rotem-axis");
          const baseLine = document.createElementNS(svgNS, "line");
          baseLine.setAttribute("x1", "0");
          baseLine.setAttribute("y1", String(midY));
          baseLine.setAttribute("y2", String(midY));
          baseLine.setAttribute("stroke", accent);
          baseLine.setAttribute("stroke-width", "1.4");
          const poly = document.createElementNS(svgNS, "polygon");
          poly.setAttribute("fill", accent);
          poly.setAttribute("fill-opacity", "0.35");
          poly.setAttribute("stroke", accent);
          poly.setAttribute("stroke-width", "1.2");
          const flatLine = document.createElementNS(svgNS, "line");
          flatLine.setAttribute("x1", "0");
          flatLine.setAttribute("y1", String(midY));
          flatLine.setAttribute("y2", String(midY));
          flatLine.setAttribute("stroke", accent);
          flatLine.setAttribute("stroke-width", "1.4");
          const cursor = document.createElementNS(svgNS, "line");
          cursor.setAttribute("y1", "2");
          cursor.setAttribute("y2", "42");
          cursor.setAttribute("class", "rotem-playhead");
          svg.append(axis);
          card.append(head, svg);
          return { card, svg, axis, baseLine, poly, flatLine, cursor, mode: "empty", hasBase: false, hasCursor: false };
        });
        traces.replaceChildren(...this.rotemTraceViews.map((v) => v.card));
      }
      const maxX = Math.min(120, (elapsedRunS / ROTEM_RUN_DURATION_S) * 120);
      const maxXStr = maxX.toFixed(1);
      const wantCursor = elapsedRunS > 0 && isRunning && maxX > 0 && maxX < 120;
      for (let idx = 0; idx < traceSpecs.length; idx += 1) {
        const ch = traceSpecs[idx][1];
        const view = this.rotemTraceViews[idx];
        const ct = ch?.ct_s ?? 1200;
        const mcf = ch?.mcf_mm ?? 0;
        let wantMode = "empty";
        let wantBase = false;
        if (elapsedRunS > 0) {
          if (mcf >= 2 && elapsedRunS >= ct) {
            wantMode = "clot";
            const xCt = Math.min(120, (ct / ROTEM_RUN_DURATION_S) * 120);
            wantBase = xCt > 0;
            if (wantBase) view.baseLine.setAttribute("x2", xCt.toFixed(1));
            const steps = Math.max(8, Math.min(32, Math.ceil((elapsedRunS - ct) / 90)));
            const ptsTop = [[xCt, midY]];
            for (let i = 1; i <= steps; i++) {
              const tS = ct + ((elapsedRunS - ct) * i) / steps;
              const x = Math.min(120, (tS / ROTEM_RUN_DURATION_S) * 120);
              const amp = rotemAmplitudeAt(ch, tS);
              ptsTop.push([x, midY - Math.min(20, (amp / 80) * 20)]);
            }
            const parts = new Array(ptsTop.length * 2);
            const len = ptsTop.length;
            for (let i = 0; i < len; i++) {
              const [x, y] = ptsTop[i];
              const xFixed = x.toFixed(1);
              parts[i] = `${xFixed},${y.toFixed(1)}`;
              parts[2 * len - 1 - i] = `${xFixed},${(2 * midY - y).toFixed(1)}`;
            }
            view.poly.setAttribute("points", parts.join(" "));
          } else {
            wantMode = "flat";
            view.flatLine.setAttribute("x2", maxXStr);
          }
          if (wantCursor) {
            view.cursor.setAttribute("x1", maxXStr);
            view.cursor.setAttribute("x2", maxXStr);
          }
        }
        if (wantMode !== view.mode || wantBase !== view.hasBase || wantCursor !== view.hasCursor) {
          const children = [view.axis];
          if (wantBase) children.push(view.baseLine);
          if (wantMode === "clot") children.push(view.poly);
          else if (wantMode === "flat") children.push(view.flatLine);
          if (wantCursor) children.push(view.cursor);
          view.svg.replaceChildren(...children);
          view.mode = wantMode;
          view.hasBase = wantBase;
          view.hasCursor = wantCursor;
        }
      }
    }

    const table = container.querySelector?.("table");
    if (!table) return;
    const channels = [
      { key: "EXTEM", p: exProg, ctLow: 35, ctHigh: 80, a5Low: 34, a5High: 55, a10Low: 43, a10High: 65, mcfLow: 53, mcfHigh: 72 },
      { key: "INTEM", p: inProg, ctLow: 100, ctHigh: 240, a5Low: 34, a5High: 55, a10Low: 43, a10High: 65, mcfLow: 53, mcfHigh: 72 },
      { key: "HEPTEM", p: hepProg, ctLow: 100, ctHigh: 240, a5Low: 34, a5High: 55, a10Low: 43, a10High: 65, mcfLow: 53, mcfHigh: 72 },
      { key: "FIBTEM", p: fibProg, ctLow: null, ctHigh: null, a5Low: 6, a5High: 21, a10Low: 7, a10High: 23, mcfLow: 9, mcfHigh: 25 },
    ];
    if (latest.aptem && exLysis) {
      channels.push({
        key: "APTEM", p: apProg, ctLow: 35, ctHigh: 80, a5Low: 34, a5High: 55, a10Low: 43, a10High: 65, mcfLow: 53, mcfHigh: 72,
      });
    }
    const pendingMark = isRunning ? "…" : "—";
    const rowSpecs = channels.map(({ key, p, ctLow, ctHigh, a5Low, a5High, a10Low, a10High, mcfLow, mcfHigh }) => {
      const ctDisp = p.ct != null ? Math.round(p.ct) : null;
      const a5Disp = p.a5 != null ? Math.round(p.a5) : null;
      const a10Disp = p.a10 != null ? Math.round(p.a10) : null;
      const mcfDisp = p.mcf != null ? Math.round(p.mcf) : null;
      const mlDisp = p.ml != null ? Math.round(p.ml) : null;
      const ctFlag = (ctDisp != null && ctHigh != null) ? (ctDisp > ctHigh ? "H" : ctDisp < ctLow ? "L" : "") : "";
      const a5Flag = a5Disp != null ? (a5Disp < a5Low ? "L" : a5Disp > a5High ? "H" : "") : "";
      const a10Flag = a10Disp != null ? (a10Disp < a10Low ? "L" : a10Disp > a10High ? "H" : "") : "";
      const mcfFlag = mcfDisp != null ? (mcfDisp < mcfLow ? "L" : mcfDisp > mcfHigh ? "H" : "") : "";
      const mlFlag = mlDisp != null && mlDisp > 15 ? "H" : "";
      const cftText = p.cft != null ? String(Math.round(p.cft)) : (p.flatline || p.cftSettled ? "—" : pendingMark);
      return [
        key,
        [ctDisp == null ? pendingMark : (p.ct >= 1200 ? ">1200" : String(ctDisp)), ctFlag, ctDisp == null && isRunning],
        [cftText, "", p.cft == null && !p.flatline && !p.cftSettled && isRunning],
        [p.alpha == null ? (p.flatline ? "—" : pendingMark) : String(Math.round(p.alpha)), "", p.alpha == null && !p.flatline && isRunning],
        [a5Disp == null ? pendingMark : String(a5Disp), a5Flag, a5Disp == null && isRunning],
        [a10Disp == null ? pendingMark : String(a10Disp), a10Flag, a10Disp == null && isRunning],
        [mcfDisp == null ? pendingMark : String(mcfDisp), mcfFlag, mcfDisp == null && isRunning],
        [mlDisp == null ? (p.flatline ? "—" : pendingMark) : String(mlDisp), mlFlag, mlDisp == null && !p.flatline && isRunning],
      ];
    });
    const tableKey = JSON.stringify(rowSpecs);
    if (tableKey === this.rotemTableKey) return;
    this.rotemTableKey = tableKey;
    table.tBodies[0].replaceChildren(...rowSpecs.map(([key, ...cells]) => {
      const row = document.createElement("tr");
      const nameCell = document.createElement("th");
      nameCell.scope = "row";
      nameCell.textContent = key;
      row.append(nameCell, ...cells.map(([text, flag, pend]) => this.makeFlaggedCell(text, flag, pend)));
      return row;
    }));
  }

  showGlucoses(syncVisibility = true) {
    if (!this.glucoses) return;
    if (syncVisibility) this.syncLabsVisibility();
    if (this.glucoses.length === 0 && this.shownGlucoses === 0) return;
    const status = this.el("glucose-pending");
    const container = this.el("glucose-results");
    if (!status || !container) return;
    let readyCount = 0;
    for (let i = 0; i < this.glucoses.length; i++) {
      if (this.glucoses[i].ready_at <= this.time) readyCount += 1;
    }
    this.syncPendingLabStatus(status, this.glucoses, readyCount);
    if (readyCount === this.shownGlucoses) return;
    this.shownGlucoses = readyCount;
    setHidden(container, readyCount === 0);
    const table = container.querySelector?.("table");
    if (!table) return;
    const ready = this.glucoses.filter((result) => result.ready_at <= this.time);
    const newest = ready.reverse();
    table.tBodies[0].replaceChildren(...newest.map((result) => {
      const row = document.createElement("tr");
      const timeCell = document.createElement("th");
      timeCell.scope = "row";
      timeCell.textContent = minutesSeconds(result.drawn_at);
      let valCell;
      if (result.glucose === null || result.glucose === undefined) {
        valCell = this.makeFlaggedCell("—");
      } else {
        const rounded = Math.round(result.glucose);
        valCell = this.makeFlaggedCell(String(rounded), rounded < 70 ? "L" : rounded > 180 ? "H" : "");
      }
      row.append(timeCell, valCell);
      return row;
    }));
  }

  showActs(syncVisibility = true) {
    if (!this.acts) return;
    if (syncVisibility) this.syncLabsVisibility();
    if (this.acts.length === 0 && this.shownActs === 0) return;
    const status = this.el("act-pending");
    const container = this.el("act-results");
    if (!status || !container) return;
    let readyCount = 0;
    for (let i = 0; i < this.acts.length; i++) {
      if (this.acts[i].ready_at <= this.time) readyCount += 1;
    }
    this.syncPendingLabStatus(status, this.acts, readyCount);
    if (readyCount === this.shownActs) return;
    this.shownActs = readyCount;
    setHidden(container, readyCount === 0);
    const table = container.querySelector?.("table");
    if (!table) return;
    const ready = this.acts.filter((result) => result.ready_at <= this.time);
    const newest = ready.reverse();
    table.tBodies[0].replaceChildren(...newest.map((result) => {
      const row = document.createElement("tr");
      const timeCell = document.createElement("th");
      timeCell.scope = "row";
      timeCell.textContent = minutesSeconds(result.drawn_at);
      const valCell = document.createElement("td");
      if (result.act_s === null) {
        valCell.textContent = "—";
      } else {
        const roundedAct = Math.round(result.act_s);
        valCell.textContent = String(roundedAct);
        if (roundedAct > 150) {
          valCell.className = "abg-high";
        }
      }
      row.append(timeCell, valCell);
      return row;
    }));
  }

  // Results post at their ready time on the simulation clock.
  showBloodGases(syncVisibility = true) {
    if (syncVisibility) this.syncLabsVisibility();
    if (this.bloodGases.length === 0 && this.shownBloodGases === 0) return;
    let readyCount = 0;
    for (let i = 0; i < this.bloodGases.length; i++) {
      if (this.bloodGases[i].ready_at <= this.time) readyCount += 1;
    }
    this.syncPendingLabStatus(this.el("abg-pending"), this.bloodGases, readyCount, "in analysis");
    if (readyCount === this.shownBloodGases) return;
    this.shownBloodGases = readyCount;
    const abgResults = this.el("abg-results");
    setHidden(abgResults, readyCount === 0);
    const ready = this.bloodGases.filter((result) => result.ready_at <= this.time);
    const newest = ready.reverse();
    const cell = (tag, text, scope) => {
      const element = document.createElement(tag);
      if (scope) element.scope = scope;
      element.textContent = text;
      return element;
    };
    const table = $("abg-results").querySelector("table");
    const hasNonArterial = newest.some((r) => r.site === "pre_oxy" || r.site === "post_oxy");
    const hasVenous = newest.some((r) => r.site === "pre_oxy");
    const abgTitle = $("abg-title");
    if (abgTitle) setText(abgTitle, hasNonArterial ? "Blood gas" : "Arterial blood gas");
    const caption = table.querySelector?.("caption");
    const pregGas = this.gestationalAgeWeeks >= 12;
    if (caption) {
      const pop = pregGas
        ? "pregnancy"
        : this.gestationalAgeWeeks > 0
          ? "adult (1st-trimester Hb)"
          : "adult";
      setText(
        caption,
        `37 °C (or temp-corrected pH-stat) · H/L outside ${pop} arterial reference range${hasVenous ? " (venous gas values unflagged)" : ""}.`,
      );
    }
    const pregOverrides = this.gestationalAgeWeeks > 0 ? {
      ...(pregGas ? {
        ph: ["7.39–7.45", 7.39, 7.45],
        pa_co2: ["25–33", 25, 33],
        hco3: ["16–22", 16, 22],
        base_excess: ["−5 to 0", -5, 0],
      } : null),
      hb: this.gestationalAgeWeeks < 14
        ? ["11.6–13.9", 11.6, 13.9]
        : this.gestationalAgeWeeks < 28
          ? ["9.7–14.8", 9.7, 14.8]
          : ["9.5–15.0", 9.5, 15.0],
    } : null;
    const venousLabels = hasVenous ? { pa_co2: "PCO₂", pao2: "PO₂", sao2: "SO₂" } : null;
    const siteTags = {
      right_radial: "R rad",
      femoral: "Fem",
      pre_oxy: "Pre",
      post_oxy: "Post",
    };
    const header = document.createElement("tr");
    header.append(
      cell("th", "Analyte", "col"),
      cell("th", "Ref", "col"),
      ...newest.map((result) => {
        const tag = result.site && siteTags[result.site] ? ` (${siteTags[result.site]})` : "";
        const tempTag = (result.report_temp_c != null && Math.abs(result.report_temp_c - 37) >= 0.2)
          ? ` ${result.report_temp_c.toFixed(1)}°C`
          : "";
        return cell("th", `${minutesSeconds(result.drawn_at)}${tag}${tempTag}`, "col");
      }),
    );
    table.tHead.replaceChildren(header);
    table.tBodies[0].replaceChildren(...bloodGasRows.map(([baseLabel, unit, key, format, baseRef, baseLow, baseHigh]) => {
      const label = venousLabels?.[key] ?? baseLabel;
      const [refLabel, low, high] = pregOverrides?.[key] ?? [baseRef, baseLow, baseHigh];
      const row = document.createElement("tr");
      const name = cell("th", label, "row");
      if (unit) {
        const span = cell("span", unit);
        span.className = "unit";
        name.append(span);
      }
      const refCell = cell("td", refLabel);
      refCell.className = "abg-ref";
      const strictHigh = refLabel.startsWith("<");
      row.append(name, refCell, ...newest.map((result) => {
        const raw = result[key];
        if (raw === null || raw === undefined) return cell("td", "—");
        const shown = format(raw);
        const value = Number(shown);
        const td = cell("td", shown);
        const suppressFlag = result.site === "pre_oxy" && VENOUS_UNFLAGGED_KEYS.has(key);
        const flag = suppressFlag ? ""
          : low !== null && value < low ? "L"
          : high !== null && (strictHigh ? value >= high : value > high) ? "H" : "";
        if (flag) {
          td.className = flag === "H" ? "abg-high" : "abg-low";
          const badge = cell("span", flag);
          badge.className = "abg-flag";
          td.append(badge);
        }
        return td;
      }));
      return row;
    }));
  }

  // --- Events -------------------------------------------------------

  bindEvents(info) {
    this.eventSections = new Map([...document.querySelectorAll(".event-section[data-event]")].map((section) => {
      section.open = false;
      section.dataset.active = "false";
      section.ontoggle = () => this.onViewChanged?.();
      const summary = section.querySelector("summary");
      summary.setAttribute("aria-disabled", "false");
      summary.tabIndex = 0;
      summary.onclick = (event) => {
        if (section.dataset.active === "true") event.preventDefault();
      };
      return [section.dataset.event, { section, summary, output: summary.querySelector("output") }];
    }));
    this.el("c-o2-supply").onclick = () => this.send("oxygen_supply", { connected: !this.state.o2_connected });
    this.gasPipeEntries = [];
    for (const [gas, label] of [["o2", "O₂"], ["air", "Air"], ["n2o", "N₂O"]]) {
      const pipeBtn = this.el(`c-${gas}-pipeline`);
      this.gasPipeEntries.push([gas, label, pipeBtn]);
      if (pipeBtn) {
        pipeBtn.onclick = () => {
          const gs = this.state?.gas_supply;
          const psig = gs?.[`${gas}_pipeline_psig`];
          const pipeOk = Boolean(gs?.[`${gas}_pipeline`]) && (psig === undefined || psig >= 35);
          return this.send("gas_pipeline", { gas, connected: !pipeOk });
        };
      }
    }

    const profiles = $("c-disturbance");
    profiles.replaceChildren(new Option("Off", ""));
    for (const { key, label } of info.disturbances) profiles.append(new Option(label, key));
    profiles.onchange = () => this.send("disturbance_profile", { profile: profiles.value || null });
    $("c-disturb").onclick = () => this.send("disturbance", { active: !this.state.disturbance.active });

    const obstruction = $("c-obstruction"), bronchospasm = $("c-bronchospasm"), ardsShunt = $("c-ards-shunt");
    const airwayFields = ardsShunt ? [obstruction, bronchospasm, ardsShunt] : [obstruction, bronchospasm];
    this.editSettings(airwayFields, async () => {
      const updates = [];
      if (readNumber(obstruction) !== round(this.state.obstruction, 0)) {
        updates.push(["obstruction", readNumber(obstruction)]);
      }
      if (readNumber(bronchospasm) !== round(this.state.bronchospasm, 0)) {
        updates.push(["bronchospasm", readNumber(bronchospasm)]);
      }
      if (ardsShunt && readNumber(ardsShunt) !== round(this.state.ards_shunt ?? 0, 0)) {
        updates.push(["ards_shunt", readNumber(ardsShunt)]);
      }
      for (const [command, percent] of updates) {
        if (this.destroyed || this.ended) return undefined;
        if (await this.send(command, { percent }) === undefined) return undefined;
      }
      return true;
    }, obstruction.closest(".vent-settings"));
    $("c-auto-laryngo").onchange = () => this.send("auto_laryngospasm", { enabled: $("c-auto-laryngo").checked });

    const hemRate = $("c-hem-rate");
    for (const opt of Array.from(hemRate.querySelectorAll?.("option[data-observed]") ?? [])) opt.remove();
    this.observedHemorrhageRate = null;
    hemRate.value = "500";
    $("c-hemorrhage").onclick = () => this.send("hemorrhage", {
      active: !this.state.hemorrhage.active,
      rate_ml_min: Number($("c-hem-rate").value) || 500,
    });
    const rhythms = $("c-rhythm");
    rhythms.replaceChildren(...info.rhythms.map((name) => new Option(name, name)));
    this.observedRhythm = null;
    rhythms.onchange = () => this.send("rhythm", { name: rhythms.value });
    $("c-position-row").hidden = info.patient.gestational_age_weeks === 0;
    $("c-position").onchange = () => this.send("position", { position: $("c-position").value });
    $("c-anaphylaxis").onclick = () => this.send("anaphylaxis", { active: !this.state.anaphylaxis });
    $("c-sepsis").onclick = () => this.send("sepsis", { active: !this.state.sepsis });
    const protReaction = $("c-protamine-reaction");
    if (protReaction) {
      protReaction.onclick = () => this.send("protamine_reaction", { active: !this.state.protamine_reaction });
    }
    const diffAirway = $("c-difficult-airway");
    if (diffAirway) {
      diffAirway.onchange = () => this.send("difficult_airway", { profile: diffAirway.value });
    }
    const armEsoph = $("c-arm-esophageal");
    if (armEsoph) {
      armEsoph.onclick = () => this.send("esophageal_intubation", {
        armed: !this.state?.airway_crisis?.esophageal_armed,
      });
    }
    const esophNow = $("c-esophageal-now");
    if (esophNow) {
      esophNow.onclick = () => this.send("esophageal_intubation", {
        active: !this.state?.airway_crisis?.esophageal_active,
      });
    }
    const ptx = $("c-pneumothorax");
    if (ptx) {
      ptx.onclick = () => this.send("pneumothorax", { active: !this.state?.pneumothorax?.active });
    }
    const pneumo = $("c-pneumoperitoneum");
    const pneumoIap = $("c-pneumo-iap");
    if (pneumoIap) pneumoIap.value = "14";
    if (pneumo) {
      pneumo.onclick = () => this.send("pneumoperitoneum", {
        active: !this.state?.pneumoperitoneum?.active,
        iap_mmhg: Number(pneumoIap?.value || 14),
      });
    }
    if (pneumoIap) {
      pneumoIap.onchange = () => {
        if (this.state?.pneumoperitoneum?.active) {
          this.send("pneumoperitoneum", { active: true, iap_mmhg: Number(pneumoIap.value) });
        }
      };
    }
    const pe = $("c-pe");
    if (pe) {
      pe.onclick = () => this.send("pulmonary_embolism", { active: !this.state?.embolism?.pe_active });
    }
    const vae = $("c-vae");
    if (vae) {
      vae.onclick = () => this.send("venous_air_embolism", { active: !this.state?.embolism?.vae_active });
    }
    const highSpinal = $("c-high-spinal");
    if (highSpinal) {
      highSpinal.onclick = () => this.send("high_spinal", {
        active: !(this.state?.neuraxial?.active && this.state?.neuraxial?.mode === "high_spinal"),
      });
    }
    if ($("c-last-drug")) $("c-last-drug").value = "bupivacaine";
    const lastCrisis = $("c-last-crisis");
    if (lastCrisis) {
      lastCrisis.onclick = () => this.send("last_crisis", {
        active: !this.state?.last_crisis?.active,
        drug: $("c-last-drug")?.value || "bupivacaine",
      });
    }
    if ($("c-methb-agent")) $("c-methb-agent").value = "benzocaine";
    const methb = $("c-methb");
    if (methb) {
      methb.onclick = () => this.send("methemoglobinemia", {
        active: !this.state?.methemoglobinemia?.active,
        agent: $("c-methb-agent")?.value || "benzocaine",
      });
    }
    $("c-mh").onclick = () => this.send("malignant_hyperthermia", { active: !this.state.malignant_hyperthermia });
  }

  syncHemorrhageRate(rate) {
    const select = this.el("c-hem-rate");
    const text = String(rate);
    if (this.observedHemorrhageRate && this.observedHemorrhageRate.value !== text) {
      this.observedHemorrhageRate.remove?.();
      this.observedHemorrhageRate = null;
    }
    if (select.value === text) return;
    if (select.options) {
      const observed = select.querySelector?.("option[data-observed]");
      if (observed && observed.value !== text) observed.remove();
      if (!Array.from(select.options).some(option => option.value === text)) {
        const option = new Option(`${rate} mL/min`, text);
        option.disabled = true;
        option.dataset.observed = "true";
        select.add(option);
        this.observedHemorrhageRate = option;
      }
    }
    setValue(select, text);
  }

  syncRhythm(rhythm) {
    const select = this.el("c-rhythm");
    if (this.observedRhythm && this.observedRhythm.value !== rhythm) {
      this.observedRhythm.remove();
      this.observedRhythm = null;
    }
    if (select.value === rhythm) return;
    if (!Array.from(select.options).some(option => option.value === rhythm)) {
      const option = new Option(rhythm, rhythm);
      option.disabled = true;
      option.dataset.observed = "true";
      select.add(option);
      this.observedRhythm = option;
    }
    // Rhythm is a live observation, including while this control has focus.
    select.value = rhythm;
  }

  syncEventSection(name, states, listStates = true) {
    const { section, summary, output } = this.eventSections.get(name);
    const active = states.length > 0;
    const value = String(active);
    if (section.dataset.active !== value) {
      section.dataset.active = value;
      summary.setAttribute("aria-disabled", value);
      summary.tabIndex = active ? -1 : 0;
    }
    if (active && !section.open) section.open = true;
    setHidden(output, !active || !listStates);
    setText(output, states.join(", "));
  }

  // --- Sync from snapshots ------------------------------------------

  showClinicalFeedback(feedback) {
    const panel = this.el("clinical-feedback");
    setHidden(panel, !feedback);
    setData(panel, "level", feedback?.level ?? "");
    setText(this.el("clinical-feedback-text"), feedback?.message ?? "");
  }

  syncTick(time, ended = false, alarms = null, arrestReason = null) {
    const c = this.state;
    if (!c) return;
    const isEnded = Boolean(ended);
    const urgentAlarm = Boolean(
      alarms?.Arrest || alarms?.Asystole || alarms?.VFIB || alarms?.VTACH || arrestReason,
    );
    if (isEnded !== this.ended || (urgentAlarm && !this.resusWasUrgent)) {
      this.sync(c, time, isEnded, alarms, arrestReason);
      return;
    }
    if (!urgentAlarm) this.resusWasUrgent = false;
    const prevTime = this.time;
    this.time = time;
    if (c.compressions?.active) {
      const compStatus = this.el("c-compressions-status");
      if (compStatus) setText(compStatus, `Compressing for ${minutesSeconds(time - c.compressions.since)}`);
      const resusSummary = this.el("resus-summary");
      if (resusSummary) {
        const defibStatus = c.defibrillator?.status ?? "idle";
        const rParts = [`CPR ${minutesSeconds(time - c.compressions.since)}`];
        if (defibStatus === "charging") rParts.push("Charging");
        else if (defibStatus === "ready") rParts.push(`Ready ${c.defibrillator?.energy_j ?? 200} J`);
        else if (defibStatus === "waiting_for_r") rParts.push("Sync wait");
        setHidden(resusSummary, false);
        setText(resusSummary, rParts.join(" · "));
      }
    }
    const hasPending = (list) => list?.some?.((item) => item.ready_at > prevTime - 1e-6) ?? false;
    if (hasPending(this.bloodGases)) this.showBloodGases(false);
    if (hasPending(this.acts)) this.showActs(false);
    if (hasPending(this.coagPanels)) this.showCoagPanels(false);
    if (this.currentTab === "Labs" && hasPending(this.rotems)) this.showRotems(false);
    if (hasPending(this.glucoses)) this.showGlucoses(false);
  }

  sync(c, time, ended = false, alarms = null, arrestReason = null) {
    this.state = c;
    this.ended = Boolean(ended);
    const observations = [];
    if (c.convulsions) observations.push("Generalized convulsions");
    if (c.muscle_rigidity) observations.push("Generalized muscle rigidity");
    if (c.chest_wall_rigidity) observations.push("Chest-wall rigidity");
    const obsEl = this.el("patient-observation");
    setHidden(obsEl, observations.length === 0);
    setText(obsEl, observations.join("; "));
    setText(this.el("c-dantrolene-total"), c.dantrolene_total_mg > 0
      ? `${round(c.dantrolene_total_mg, 0)} mg given (${round(c.dantrolene_total_mg / this.weight, 1)} mg/kg)` : "");
    setText(this.el("c-txa-total"), (c.txa_total_mg ?? 0) > 0
      ? `${round(c.txa_total_mg, 0)} mg given` : "");
    setText(this.el("c-mb-total"), (c.methylene_blue_total_mg ?? 0) > 0
      ? `${round(c.methylene_blue_total_mg, 0)} mg given (${round(c.methylene_blue_total_mg / this.weight, 1)} mg/kg)` : "");
    setPressed(this.el("c-cooling"), c.surface_cooling, c.surface_cooling ? "Stop surface cooling" : "Start surface cooling");
    setValue(this.el("c-lipid-rate"), round(c.lipid.rate));
    setHidden(this.el("c-lipid-stop"), c.lipid.rate <= 0);
    const lipidMax = c.lipid.max_ml ?? this.lipidMaximum;
    setText(this.el("c-lipid-total"), c.lipid.rate <= 0 && c.lipid.total_ml <= 0 ? ""
      : (c.lipid.rate > 0 ? `${round(c.lipid.rate)} mL/min, ` : "") + `${round(c.lipid.total_ml)} mL given`
        + (c.lipid.total_ml > lipidMax ? "; exceeds 12 mL/kg" : ""));
    const mgRateEl = this.el("c-magnesium-rate");
    if (c.magnesium && mgRateEl) {
      setValue(mgRateEl, round(c.magnesium.rate));
      setHidden(this.el("c-magnesium-stop"), c.magnesium.rate <= 0);
      const mgTotalEl = this.el("c-magnesium-total");
      if (mgTotalEl) {
        const mgParts = [];
        if (c.magnesium.rate > 0) mgParts.push(`${round(c.magnesium.rate)} g/hr`);
        if (c.magnesium.total_g > 0) mgParts.push(`${round(c.magnesium.total_g)} g given`);
        setText(mgTotalEl, mgParts.join(", "));
      }
    }
    this.time = time;
    this.syncLabsVisibility();
    this.showBloodGases(false);
    this.showActs(false);
    this.showCoagPanels(false);
    if (this.currentTab === "Labs") this.showRotems(false);
    this.showGlucoses(false);
    this.showClinicalFeedback(c.clinical_feedback);
    this.syncAutoModule("extracorporeal", Boolean(
      c.extracorporeal?.active || (c.pacemaker && c.pacemaker.route === "epicardial" && c.pacemaker.mode !== "off"),
    ));
    this.syncAutoModule("neuraxial", Boolean(c.neuraxial?.active || c.neuraxial?.epidural_catheter));
    this.syncAutoModule("coag_labs", Boolean(
      c.hemorrhage?.active || c.protamine_reaction || c.extracorporeal?.active
      || c.embolism?.thrombolysis || (c.drugs?.heparin?.rate ?? 0) > 0 || (c.drugs?.txa?.rate ?? 0) > 0
      || (this.acts?.length ?? 0) > 0 || (this.coagPanels?.length ?? 0) > 0 || (this.rotems?.length ?? 0) > 0,
    ));
    this.syncAutoModule("gas_supply", Boolean(
      c.gas_supply && (
        !c.o2_connected
        || !c.gas_supply.o2_pipeline || (c.gas_supply.o2_pipeline_psig ?? 50) < 35
        || !c.gas_supply.air_pipeline || (c.gas_supply.air_pipeline_psig ?? 50) < 35
        || !c.gas_supply.n2o_pipeline || (c.gas_supply.n2o_pipeline_psig ?? 50) < 35
        || c.gas_supply.o2_cylinder_open || c.gas_supply.air_cylinder_open || c.gas_supply.n2o_cylinder_open
        || c.gas_supply.vent_drive_available === false
      ),
    ));
    this.syncAutoModule("crisis_procedures", Boolean(c.pneumothorax?.active || c.embolism?.pe_active || c.embolism?.vae_active));
    if (c.gas_supply) this.syncGasSupply(c.gas_supply);

    for (const button of (this.airwayButtons ??= [...this.el("c-airway").querySelectorAll("button")])) {
      setPressed(button, button.dataset.value === c.airway);
    }
    if (c.airway !== "Mask") this.maskSealEditor.cancel();
    setHidden(this.el("c-mask-seal-row"), c.airway !== "Mask");
    setValue(this.el("c-mask-seal"), round(c.mask_seal, 0));
    setValue(this.el("c-o2"), round(c.fgf.o2));
    setValue(this.el("c-air"), round(c.fgf.air));
    setValue(this.el("c-n2o"), round(c.fgf.n2o));
    const gs = c.gas_supply;
    const o2Scale = o2SupplyScale(c);
    const airScale = gs?.air_scale ?? (gs?.air_available === false ? 0 : 1);
    const n2oScale = gs?.n2o_scale ?? (gs?.n2o_available === false ? 0 : 1);
    const deliv = c.fgf_delivered;
    const deliveredO2 = deliv?.o2 ?? (c.fgf.o2 * o2Scale);
    const deliveredAir = deliv?.air ?? (c.fgf.air * airScale);
    const deliveredN2o = deliv?.n2o ?? (c.o2_connected ? Math.min(c.fgf.n2o * n2oScale, 3 * deliveredO2) : 0);
    const totalFgf = deliveredO2 + deliveredAir + deliveredN2o;
    const barO2 = this.el("fgf-bar-o2");
    setFill(barO2, Math.min(100, (deliveredO2 / 15) * 100).toFixed(0));
    setFault(barO2, !c.o2_connected);
    const barAir = this.el("fgf-bar-air");
    setFill(barAir, Math.min(100, (deliveredAir / 15) * 100).toFixed(0));
    if (c.gas_supply && c.gas_supply.air_available !== undefined) {
      setFault(barAir, !c.gas_supply.air_available);
    }
    const barN2o = this.el("fgf-bar-n2o");
    const n2oCapped = Boolean(
      c.o2_connected && n2oScale > 0 && c.fgf.n2o > 3 * deliveredO2 + 0.05 && c.fgf.n2o > deliveredN2o + 0.05,
    );
    setFill(barN2o, Math.min(100, (deliveredN2o / 15) * 100).toFixed(0));
    if (c.gas_supply && c.gas_supply.n2o_available !== undefined) {
      setFault(barN2o, !c.o2_connected || !c.gas_supply.n2o_available || n2oCapped);
    } else {
      setFault(barN2o, !c.o2_connected || n2oCapped);
    }
    const totalFgfEl = this.el("c-total-fgf");
    if (totalFgfEl) setText(totalFgfEl, `${totalFgf.toFixed(1)} L/min`);
    const o2Available = o2Scale > 0;
    const o2LowPressure = !c.o2_connected && o2Available;
    const o2Alert = this.el("c-o2-supply-alert");
    if (o2Alert) {
      setHidden(o2Alert, c.o2_connected);
      setText(o2Alert, o2LowPressure ? "O₂ supply low" : "O₂ supply lost");
    }
    const n2oGuard = this.el("c-n2o-guard");
    if (n2oGuard) {
      setHidden(n2oGuard, !n2oCapped);
      if (n2oCapped) setText(n2oGuard, `N₂O guard · ${deliveredN2o.toFixed(1)} L/min`);
    }
    const fio2 = this.el("c-fio2");
    setText(fio2, `${Math.round(c.circuit_fio2 * 100)}%`);
    setClass(fio2, "fio2" + (!c.o2_connected || c.circuit_fio2 < 0.21 ? " bad" : c.circuit_fio2 < 0.3 ? " warn" : ""));
    setPressed(
      this.el("c-o2-supply"),
      !c.o2_connected,
      c.o2_connected ? "Disconnect O₂ supply" : o2LowPressure ? "Restore O₂ supply" : "Connect backup O₂",
    );
    setValue(this.el("c-vap"), round(c.vaporizer));
    setFill(this.el("vap-bar"), Math.min(100, Math.max(0, (c.vaporizer / 8) * 100)).toFixed(0));
    const vapLevel = this.el("c-vap-level");
    if (vapLevel && c.vaporizer_level !== undefined) {
      setText(vapLevel, c.vaporizer_level <= 0 ? "Empty" : `${Math.round(c.vaporizer_level)} mL`);
      setClass(vapLevel, c.vaporizer_level <= 0 ? "bad" : c.vaporizer_level < 50 ? "warn" : "");
    }
    const vapRefill = this.el("c-vap-refill");
    if (vapRefill && c.vaporizer_level !== undefined) {
      setHidden(vapRefill, c.vaporizer_level >= 200);
      if (vapRefill.dataset?.actionBusy !== "true") setDisabled(vapRefill, this.ended);
    }

    const compressions = c.compressions;
    setPressed(this.el("c-compressions"), compressions.active, compressions.active ? "Stop compressions" : "Start compressions");
    const compStatus = this.el("c-compressions-status");
    setHidden(compStatus, !compressions.active);
    if (compressions.active) setText(compStatus, `Compressing for ${minutesSeconds(time - compressions.since)}`);
    if (c.cpr_quality) {
      const cprSummary = this.el("c-cpr-summary");
      if (cprSummary) {
        setText(cprSummary, `${Math.round(c.cpr_quality.rate)}/min · ${Number(c.cpr_quality.depth_cm).toFixed(1)} cm`);
      }
      const cprRate = this.el("c-cpr-rate");
      const cprDepth = this.el("c-cpr-depth");
      const cprRecoil = this.el("c-cpr-recoil");
      if (cprRate) setValue(cprRate, Math.round(c.cpr_quality.rate));
      if (cprDepth) setValue(cprDepth, round(c.cpr_quality.depth_cm, 1));
      if (cprRecoil) setValue(cprRecoil, Math.round(c.cpr_quality.recoil));
    }
    this.syncDefibrillator(c.defibrillator);
    const resusMod = this.el("resus-module");
    if (resusMod) {
      const defibStatus = c.defibrillator?.status ?? "idle";
      const urgent = Boolean(
        compressions.active
        || defibStatus !== "idle"
        || ARREST_RHYTHMS.has(c.ecg_rhythm)
        || alarms?.Arrest
        || alarms?.Asystole
        || alarms?.VFIB
        || alarms?.VTACH
        || arrestReason,
      );
      if (urgent && !this.resusWasUrgent) resusMod.open = true;
      this.resusWasUrgent = urgent;
      const resusSummary = this.el("resus-summary");
      if (resusSummary) {
        const rParts = [];
        if (compressions.active) rParts.push(`CPR ${minutesSeconds(time - compressions.since)}`);
        if (defibStatus === "charging") rParts.push("Charging");
        else if (defibStatus === "ready") rParts.push(`Ready ${c.defibrillator?.energy_j ?? 200} J`);
        else if (defibStatus === "waiting_for_r") rParts.push("Sync wait");
        setHidden(resusSummary, rParts.length === 0);
        if (rParts.length > 0) setText(resusSummary, rParts.join(" · "));
      }
    }
    if (c.pacemaker) this.syncPacemaker(c.pacemaker);
    if (c.extracorporeal) this.syncExtracorporeal(c.extracorporeal);
    if (c.airway_crisis) this.syncAirwayTools(c.airway_crisis, c.airway);
    if (c.neuraxial) this.syncNeuraxial(c.neuraxial);
    this.syncCrisisProcedures(c);
    const posRow = this.el("c-position-row");
    if (posRow) {
      const showPosition = Boolean(
        this.pregnant
        || c.position === "left_lateral"
        || c.neuraxial?.active
        || c.neuraxial?.epidural_catheter
        || c.embolism?.vae_active
        || (c.embolism?.vae_air_ml ?? 0) > 1
      );
      setHidden(posRow, !showPosition);
      const posLabel = this.el("c-position-label");
      if (posLabel) setText(posLabel, this.pregnant ? "Maternal position" : "Patient position");
    }

    setPressed(this.el("c-bag"), c.bag_mask, c.bag_mask ? "Stop bag ventilation" : "Start bag ventilation");
    const aplStandby = c.airway === "None" || c.vent.on;
    const aplOpenNoPressure = !aplStandby && c.bag_mask && c.apl < MIN_DELIVERABLE_PRESSURE_CMH2O;
    const aplState = this.el("c-apl-state");
    setText(aplState, aplStandby ? "Standby" : c.apl === 0 ? "Open" : aplOpenNoPressure ? "Low" : "");
    setClass(aplState, aplOpenNoPressure ? "warn" : "");
    setValue(this.el("c-apl"), c.apl);
    const reservoir = c.reservoir ?? { fill: 1, pressure: 0, state: "normal" };
    const bagFill = this.el("c-bag-fill");
    setFill(bagFill, Math.round(reservoir.fill * 100));
    setData(bagFill, "state", reservoir.state);
    const bagState = this.el("c-bag-state");
    let bagLabel = "Normal";
    let bagClass = "";
    if (reservoir.state === "empty") {
      bagLabel = "Empty";
      bagClass = "bad";
    } else if (reservoir.state === "low") {
      bagLabel = "Low";
      bagClass = "warn";
    } else if (reservoir.state === "high") {
      bagLabel = `High · ${Math.round(reservoir.pressure)} cmH₂O`;
      bagClass = "bad";
    } else if (reservoir.state === "tense") {
      bagLabel = `Tense · ${Math.round(reservoir.pressure)} cmH₂O`;
      bagClass = "warn";
    } else if (aplOpenNoPressure) {
      bagLabel = "No pressure";
      bagClass = "warn";
    }
    setText(bagState, bagLabel);
    setClass(bagState, bagClass);
    const bagBreath = this.el("c-bag-breath");
    if (bagBreath) {
      if (bagBreath.dataset?.actionBusy !== "true") {
        setDisabled(bagBreath, this.ended || bagBreathBlocked(c));
      }
      setText(bagBreath, `Give breath (${c.bag.tv} mL)`);
    }
    const o2Flush = this.el("c-o2-flush");
    if (o2Flush) {
      setPressed(o2Flush, Boolean(c.o2_flush), c.o2_flush ? "O₂ flushing…" : "O₂ flush");
      if (o2Flush.dataset?.actionBusy !== "true") setDisabled(o2Flush, this.ended || !o2Available);
    }
    setHidden(this.el("c-bag-settings"), !c.bag_mask);
    setValue(this.el("c-bag-rr"), c.bag.rr);
    setValue(this.el("c-bag-tv"), c.bag.tv);
    const vent = c.vent;
    const manualMod = this.el("manual-vent-module");
    if (manualMod) {
      if (this.lastVentOn === null) {
        manualMod.open = !vent.on || c.bag_mask;
      } else if (vent.on !== this.lastVentOn) {
        manualMod.open = !vent.on;
      } else if (c.bag_mask) {
        manualMod.open = true;
      }
      const manualSummary = this.el("manual-vent-summary");
      if (manualSummary) {
        const mText = c.bag_mask
          ? `Bagging ${c.bag.rr}/min · ${c.bag.tv} mL`
          : `Bag ${bagLabel.toLowerCase()} · APL ${aplStandby ? "standby" : c.apl === 0 ? "open" : `${c.apl}`}`;
        setHidden(manualSummary, manualMod.open);
        setText(manualSummary, mText);
      }
    }
    this.lastVentOn = vent.on;
    setPressed(this.el("c-vent-power"), vent.on, vent.on ? "Stop ventilator" : "Start ventilator");
    const ventModeEl = this.el("c-vent-mode");
    setValue(ventModeEl, vent.mode);
    this.applyVentMode(ventModeEl.value, false);
    for (const [name, input] of this.ventInputEls) setValue(input, vent[name]);
    this.syncVentBounds();
    setValue(this.el("c-ie"), vent.ie);

    let running = false;
    const activeEl = document.activeElement;
    for (const [key, w] of this.drugEntries) {
      const d = c.drugs[key];
      if (w.mode) {
        const idleMode = w.editor.values?.get(w.mode) ?? w.mode.value;
        setValue(w.mode, d.is_tci ? "tci" : d.rate > 0 ? "rate" : idleMode);
        setValue(w.target, round(d.target, 2));
      }
      if (w.rate) {
        this.syncDrugInputs(w);
        setValue(w.rate, d.is_tci ? shortRate(d.rate) : rateText(d.rate));
        const active = d.rate > 0 || (d.is_tci && d.target > 0);
        if (!active) {
          if (!w.runningRow.hidden) {
            if (activeEl && w.runningRow.contains(activeEl)) this.el("drug-search").focus();
            w.runningRow.hidden = true;
          }
          if (!w.runningEditor.hidden) this.closeInfusionEditor(w);
        } else {
          setHidden(w.runningRow, false);
          setText(w.runningValue, d.is_tci && w.spec.tci_unit
            ? `${w.spec.target_label}: ${round(d.target, 2)} ${w.spec.tci_unit}, rate ${shortRate(d.rate)} ${w.spec.rate_unit}`
            : `${shortRate(d.rate)} ${w.spec.rate_unit}`);
          running = true;
        }
      }
    }
    setHidden(this.el("running-infusions"), !running);

    setValue(this.el("c-bair"), String(c.bair_hugger));
    setPressed(this.el("c-fluid-warmer"), c.fluid_warmer, c.fluid_warmer ? "Fluid warmer: On (37 °C)" : "Fluid warmer: Off");
    const tempSummary = this.el("temperature-summary");
    if (tempSummary) {
      const tParts = [];
      if (c.bair_hugger > 0) tParts.push(`Bair ${c.bair_hugger} °C`);
      if (c.fluid_warmer) tParts.push("Warmer on");
      if (c.surface_cooling) tParts.push("Cooling");
      setHidden(tempSummary, tParts.length === 0);
      if (tParts.length > 0) setText(tempSummary, tParts.join(" · "));
    }
    const tempMod = this.el("temperature-module");
    if (c.surface_cooling && tempMod && !tempMod.open) tempMod.open = true;
    const nibpIntEl = this.el("c-nibp-interval");
    if (nibpIntEl && c.nibp_interval !== undefined) {
      setValue(nibpIntEl, String(c.nibp_interval));
    }
    setValue(this.el("c-maint"), round(c.maintenance_ml_hr, 0));
    const pendingFluid = Math.round(c.pending_infusions?.fluid_ml ?? 0);
    const pendingBlood = Math.round(c.pending_infusions?.blood_ml ?? 0);
    const fluidPendingEl = this.el("fluid-pending");
    if (fluidPendingEl) {
      setHidden(fluidPendingEl, pendingFluid <= 0);
      if (pendingFluid > 0) setText(fluidPendingEl, `Infusing: ${pendingFluid} mL remaining`);
    }
    const bloodPendingEl = this.el("blood-pending");
    if (bloodPendingEl) {
      setHidden(bloodPendingEl, pendingBlood <= 0);
      if (pendingBlood > 0) setText(bloodPendingEl, `Infusing: ${pendingBlood} mL remaining`);
    }
    const profile = c.disturbance.profile ?? "";
    const disturbSelect = this.el("c-disturbance");
    const disturbBtn = this.el("c-disturb");
    setValue(disturbSelect, profile);
    setDisabled(disturbSelect, Boolean(this.ended) || c.disturbance.active);
    setDisabled(disturbBtn, Boolean(this.ended) || !profile);
    setPressed(disturbBtn, c.disturbance.active, c.disturbance.active ? "Stop stimulation" : "Start stimulation");
    setValue(this.el("c-obstruction"), round(c.obstruction, 0));
    setValue(this.el("c-bronchospasm"), round(c.bronchospasm, 0));
    const ardsEl = this.el("c-ards-shunt");
    if (ardsEl && c.ards_shunt !== undefined) setValue(ardsEl, round(c.ards_shunt, 0));
    setText(this.el("c-laryngo"), `Laryngospasm: ${c.laryngospasm}`);
    setChecked(this.el("c-auto-laryngo"), c.auto_laryngospasm);

    setPressed(this.el("c-hemorrhage"), c.hemorrhage.active, c.hemorrhage.active ? "Stop bleeding" : "Start bleeding");
    setDisabled(this.el("c-hem-rate"), Boolean(this.ended) || c.hemorrhage.active);
    if (c.hemorrhage.active) this.syncHemorrhageRate(c.hemorrhage.rate);
    this.syncRhythm(c.ecg_rhythm);
    setValue(this.el("c-position"), c.position);
    setPressed(this.el("c-anaphylaxis"), c.anaphylaxis, c.anaphylaxis ? "Stop anaphylaxis" : "Anaphylaxis");
    setPressed(this.el("c-sepsis"), c.sepsis, c.sepsis ? "Stop sepsis" : "Sepsis");
    const protReactionBtn = this.el("c-protamine-reaction");
    if (protReactionBtn && c.protamine_reaction !== undefined) {
      setPressed(protReactionBtn, c.protamine_reaction,
        c.protamine_reaction ? "Stop protamine reaction" : "Protamine reaction");
    }
    const diffAirwayEl = this.el("c-difficult-airway");
    if (diffAirwayEl && c.airway_crisis) {
      setValue(diffAirwayEl, c.airway_crisis.difficult_profile);
    }
    const armEsophBtn = this.el("c-arm-esophageal");
    if (armEsophBtn && c.airway_crisis) {
      setPressed(armEsophBtn, Boolean(c.airway_crisis.esophageal_armed),
        c.airway_crisis.esophageal_armed ? "Disarm esophageal tube" : "Arm esophageal tube");
    }
    const esophNowBtn = this.el("c-esophageal-now");
    if (esophNowBtn && c.airway_crisis) {
      setPressed(esophNowBtn, Boolean(c.airway_crisis.esophageal_active),
        c.airway_crisis.esophageal_active ? "Clear esophageal tube" : "Tube into esophagus");
    }
    const ptxBtn = this.el("c-pneumothorax");
    if (ptxBtn && c.pneumothorax) {
      setPressed(ptxBtn, Boolean(c.pneumothorax.active),
        c.pneumothorax.active ? "Stop pleural leak" : "Tension pneumothorax");
    }
    const pneumoBtn = this.el("c-pneumoperitoneum");
    if (pneumoBtn && c.pneumoperitoneum) {
      const pActive = Boolean(c.pneumoperitoneum.active);
      setPressed(pneumoBtn, pActive, pActive ? "Desufflate" : "Insufflate CO₂");
      const pneumoIap = this.el("c-pneumo-iap");
      if (pActive && pneumoIap && c.pneumoperitoneum.target_iap !== undefined) {
        setValue(pneumoIap, String(round(c.pneumoperitoneum.target_iap, 0)));
      }
    }
    const peBtn = this.el("c-pe");
    if (peBtn && c.embolism) {
      setPressed(peBtn, Boolean(c.embolism.pe_active),
        c.embolism.pe_active ? "Stop massive PE" : "Massive PE");
    }
    const vaeBtn = this.el("c-vae");
    if (vaeBtn && c.embolism) {
      setPressed(vaeBtn, Boolean(c.embolism.vae_active),
        c.embolism.vae_active ? "Stop air entry" : "Venous air embolism");
    }
    const highSpinalBtn = this.el("c-high-spinal");
    if (highSpinalBtn && c.neuraxial) {
      const hsActive = Boolean(c.neuraxial.active && c.neuraxial.mode === "high_spinal");
      setPressed(highSpinalBtn, hsActive, hsActive ? "Stop high spinal" : "High spinal");
    }
    const lastCrisisBtn = this.el("c-last-crisis");
    if (lastCrisisBtn && c.last_crisis) {
      const lastActive = Boolean(c.last_crisis.active);
      setPressed(lastCrisisBtn, lastActive, lastActive ? "Stop LAST" : "Start LAST");
      const lastDrugEl = this.el("c-last-drug");
      if (lastDrugEl) {
        if (lastActive && c.last_crisis.agent && c.last_crisis.agent !== "none") {
          setValue(lastDrugEl, c.last_crisis.agent);
        }
        setDisabled(lastDrugEl, Boolean(this.ended) || lastActive);
      }
    }
    const methbBtn = this.el("c-methb");
    if (methbBtn && c.methemoglobinemia) {
      const mhActive = Boolean(c.methemoglobinemia.active);
      setPressed(methbBtn, mhActive, mhActive ? "Stop MetHb" : "Start MetHb");
      const methbAgentEl = this.el("c-methb-agent");
      if (methbAgentEl) {
        if (mhActive && c.methemoglobinemia.agent && c.methemoglobinemia.agent !== "none") {
          setValue(methbAgentEl, c.methemoglobinemia.agent);
        }
        setDisabled(methbAgentEl, Boolean(this.ended) || mhActive);
      }
    }
    setPressed(this.el("c-mh"), c.malignant_hyperthermia,
      c.malignant_hyperthermia ? "Stop malignant hyperthermia" : "Malignant hyperthermia");

    const circulation = [];
    if (c.hemorrhage.active) circulation.push(`Bleeding ${c.hemorrhage.rate} mL/min`);
    if (c.anaphylaxis) circulation.push("Anaphylaxis");
    if (c.sepsis) circulation.push("Sepsis");
    if (c.protamine_reaction) circulation.push("Protamine reaction");
    if (c.embolism?.pe_active) circulation.push("Massive PE");
    if (c.embolism?.vae_active) circulation.push("Venous air embolism");
    if (c.neuraxial?.active && c.neuraxial?.mode === "high_spinal") circulation.push("High spinal");
    if (c.last_crisis?.active) circulation.push("LAST");
    if (c.ecg_rhythm !== "Sinus rhythm") circulation.push(c.ecg_rhythm);
    this.syncEventSection("circulation", circulation);
    const metabolism = [];
    if (c.malignant_hyperthermia) metabolism.push("Malignant hyperthermia");
    if (c.methemoglobinemia?.active) metabolism.push(`MetHb ${round(c.methemoglobinemia.methb_pct ?? 0, 0)}%`);
    this.syncEventSection("metabolism", metabolism);
    const airway = [];
    if (c.obstruction > 0) airway.push(`Obstruction ${round(c.obstruction, 0)}%`);
    if (c.bronchospasm > 0) airway.push(`Bronchospasm ${round(c.bronchospasm, 0)}%`);
    if ((c.ards_shunt ?? 0) > 0) airway.push(`ARDS shunt ${round(c.ards_shunt, 0)}%`);
    if (c.laryngospasm !== "none") airway.push(`Laryngospasm ${c.laryngospasm}`);
    if (c.airway_crisis?.difficult_profile && c.airway_crisis.difficult_profile !== "none") {
      airway.push(c.airway_crisis.difficult_profile === "severe_cico" ? "CICO airway" : "Difficult DL");
    }
    if (c.airway_crisis?.esophageal_active) airway.push("Esophageal ETT");
    if (c.pneumothorax?.active) airway.push("Tension PTX");
    this.syncEventSection("airway", airway);
    // The disabled profile select already names active stimulation; list IAP when pneumoperitoneum is active.
    const stim = [];
    if (c.disturbance.active) stim.push(disturbSelect.selectedOptions[0].text);
    if (c.pneumoperitoneum?.active) stim.push(`IAP ${round(c.pneumoperitoneum.iap, 0)} mmHg`);
    this.syncEventSection("stimulation", stim, Boolean(c.pneumoperitoneum?.active));
    const equip = [];
    if (!o2Available) equip.push("O₂ supply disconnected");
    else if (!c.o2_connected) equip.push("O₂ supply low");
    if (c.gas_supply) {
      for (const [gas, label, pipeBtn] of this.gasPipeEntries ?? []) {
        const pipeConnected = Boolean(c.gas_supply[`${gas}_pipeline`]);
        const psig = c.gas_supply[`${gas}_pipeline_psig`];
        const pipeOk = pipeConnected && (psig === undefined || psig >= 35);
        if (pipeBtn) setPressed(pipeBtn, !pipeOk, pipeOk ? `Cut ${label} pipeline` : `Restore ${label} pipeline`);
        if (!pipeConnected) {
          if (!(gas === "o2" && !o2Available)) equip.push(`${label} pipeline cut`);
        } else if (psig !== undefined && psig < 35) {
          if (!(gas === "o2" && !c.o2_connected)) equip.push(`${label} pipeline low (${Math.round(psig)} psig)`);
        }
      }
    }
    this.syncEventSection("equipment", equip);
  }
}
