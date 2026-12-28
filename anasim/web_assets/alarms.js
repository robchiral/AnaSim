// Alarm messages and priorities shared by the monitor display and audio.
import { minutesSeconds } from "./display.js";

// Color and flash rate show priority on screen; screen readers hear it spoken.
export const PRIORITY_NAMES = { high: "high priority", medium: "medium priority", low: "advisory" };
const RANK = { low: 1, medium: 2, high: 3 };

const LABELS = {
  HR: "HR",
  ST: "ST",
  MAP: "MAP",
  SpO2: "SpO₂",
  EtCO2: "EtCO₂",
  RR: "RR",
  Ppeak: "Ppeak",
  MV: "MV",
  VTe: "VTe",
  FiO2: "FiO₂",
  BIS: "BIS",
  Temp: "Temp",
  O2Pipeline: "O₂ pipeline",
  O2Cylinder: "O₂ cylinder",
  AirPipeline: "Air pipeline",
  AirCylinder: "Air cylinder",
  N2OPipeline: "N₂O pipeline",
  N2OCylinder: "N₂O cylinder",
  VentDrive: "Vent drive gas",
  ReservoirLow: "CPB reservoir",
  CSPressure: "CS pressure",
  VenousSuction: "Venous suction",
  RewarmGradient: "Rewarm gradient",
};

const RHYTHM_ALARMS = [
  ["Asystole", "ASYSTOLE"],
  ["VFIB", "VFIB"],
  ["VTACH", "VTACH"],
];
// High-priority forms of a low alarm, which replace it in the banner.
const EXTREME_ALARMS = { HR: ["HRExtreme", "EXTREME BRADY"], MAP: ["MAPExtreme", "MAP EXTREME LOW"], SpO2: ["SpO2Desat", "SpO₂ DESAT"] };
const EXTREME_TEXT = new Map(Object.values(EXTREME_ALARMS));
const RHYTHM_KEYS = new Set(RHYTHM_ALARMS.map(([key]) => key));

// Equipment and sensor (technical) alarms are listed apart from patient alarms.
const TECHNICAL = new Set([
  "O2Supply", "O2Pipeline", "O2Cylinder", "AirPipeline", "AirCylinder", "N2OPipeline", "N2OCylinder",
  "VentDrive", "ReservoirLow", "CSPressure", "VenousSuction", "RewarmGradient",
]);

export const HIGH_PRIORITY_ALARMS = new Set([
  "Asystole", "VFIB", "VTACH", "HRExtreme", "MAPExtreme", "SpO2Desat", "Apnea", "ApneaBackup", "O2Supply", "O2Pipeline", "VentDrive",
  "FiO2", "ReservoirLow", "CSPressure", "VenousSuction", "RewarmGradient",
]);

function alarmSide(raw) {
  return typeof raw === "string" ? raw : raw?.low ? "low" : raw?.high ? "high" : "";
}

function o2SupplyState(controls) {
  const disconnected = controls ? controls.o2_connected === false : false;
  const gs = controls?.gas_supply;
  const flowing = !disconnected
    ? (gs?.o2_scale ?? 1) > 0
    : Boolean(gs && (gs.o2_available === false ? (gs.o2_scale ?? 0) > 0 : gs.o2_scale === undefined && gs.o2_pipeline));
  return { disconnected, flowing };
}

function isAlarmSuppressed(
  key,
  side,
  active,
  { rhythm = false, apnea = false, apneaBackup = false, o2Disconnected = false, o2Flowing = true } = {},
) {
  if (!side) return true;
  if (key === "O2Pipeline" && o2Disconnected && !o2Flowing) return true;
  if ((key === "HR" || key === "HRExtreme") && rhythm) return true;
  if (apnea && side === "low" && (key === "RR" || key === "EtCO2")) return true;
  if (apneaBackup && side === "low" && key === "RR") return true;
  if (side === "low" && active[EXTREME_ALARMS[key]?.[0]]) return true;
  return false;
}

const EMPTY_TILES = new Map();

// Active alarm signatures after applying banner suppression rules so hidden child
// alarms never cancel an active 2-minute audio silence. Pass includeSuppressed to
// also capture active suppressed child signatures for clinical de-escalation tracking.
export function activeAlarmSignatures(alarms, { controls = null, vitals = null, includeSuppressed = false } = {}) {
  const active = alarms ?? {};
  const keys = Object.keys(active);
  const o2Disconnected = controls ? controls.o2_connected === false : false;
  if (keys.length === 0 && !o2Disconnected) return new Map();
  const map = new Map();
  const rhythm = Boolean(RHYTHM_ALARMS.find(([key]) => active[key]));
  const apnea = Boolean(alarmSide(active.Apnea));
  const apneaBackup = Boolean(alarmSide(active.ApneaBackup));
  const o2 = o2SupplyState(controls);
  const ctx = { rhythm, apnea, apneaBackup, o2Disconnected: o2.disconnected, o2Flowing: o2.flowing };
  for (const key of keys) {
    const side = alarmSide(active[key]);
    if (!side) continue;
    if (!includeSuppressed && isAlarmSuppressed(key, side, active, ctx)) continue;
    if (key === "SpO2" && side === "low") {
      map.set(key, vitals?.spo2 === null ? "low:no_signal" : "low:hypoxia");
    } else if (key === "O2Supply") {
      map.set(key, o2.disconnected && !o2.flowing ? `${side}:disconnected` : `${side}:low`);
    } else {
      map.set(key, side);
    }
  }
  if (o2.disconnected && !map.has("O2Supply")) {
    map.set("O2Supply", o2.flowing ? "low:low" : "low:disconnected");
  }
  return map;
}

// Returns banner messages in priority order and the alarm state of each numeric tile.
export function describeAlarms(alarms, { controls = null, vitals = null, arterialLine = true } = {}) {
  const active = alarms ?? {};
  const keys = Object.keys(active);
  const o2Disconnected = controls ? controls.o2_connected === false : false;
  const nibpFailed = !arterialLine && Boolean(vitals?.nibp_failed);
  if (keys.length === 0 && !o2Disconnected && !nibpFailed) {
    return { messages: [], tiles: EMPTY_TILES, severity: "normal" };
  }
  const messages = [];
  const add = (key, text, priority, technical = false, timer = "") => messages.push({ key, text, priority, technical, timer });
  const rhythm = RHYTHM_ALARMS.find(([key]) => active[key]);
  const apnea = Boolean(alarmSide(active.Apnea));
  const apneaBackup = Boolean(alarmSide(active.ApneaBackup));
  const desat = Boolean(active.SpO2Desat);
  const signalLost = vitals?.spo2 === null;
  const o2 = o2SupplyState(controls);
  const o2Supply = Boolean(alarmSide(active.O2Supply));
  const ctx = { rhythm: Boolean(rhythm), apnea, apneaBackup, o2Disconnected: o2.disconnected, o2Flowing: o2.flowing };

  if (rhythm) add(rhythm[0], rhythm[1], "high");
  if (apnea) add("Apnea", "APNEA", "high", false, minutesSeconds(vitals?.apnea_s ?? NaN));
  if (o2.disconnected) {
    add("O2Supply", o2.flowing ? "O₂ SUPPLY LOW" : "O₂ SUPPLY DISCONNECTED", "high", true);
  } else if (o2Supply) {
    add("O2Supply", "O₂ SUPPLY LOW", "high", true);
  }
  for (const key of keys) {
    const side = alarmSide(active[key]);
    if (!side || RHYTHM_KEYS.has(key) || key === "O2Supply" || key === "Apnea") continue;
    if (isAlarmSuppressed(key, side, active, ctx)) continue;
    if (EXTREME_TEXT.has(key)) {
      add(key, EXTREME_TEXT.get(key), "high");
    } else if (key === "ApneaBackup") {
      add(key, "APNEA BACKUP", "high");
    } else if (key === "SpO2" && side === "low") {
      if (signalLost) add(key, "SpO₂ NO SIGNAL", "medium", true);
      else add(key, "SpO₂ LOW", "medium");
    } else if (key === "ST") {
      add(key, "ST DEPRESSION", "medium");
    } else if (key === "VenousSuction") {
      add(key, "VENOUS SUCTION", "high", true);
    } else {
      add(key, `${LABELS[key] ?? key} ${side.toUpperCase()}`, HIGH_PRIORITY_ALARMS.has(key) ? "high" : "medium", TECHNICAL.has(key));
    }
  }
  if (nibpFailed) add("NIBP", "NIBP FAILED", "low", true);
  messages.sort((a, b) => RANK[b.priority] - RANK[a.priority]);

  const tiles = new Map();
  for (const name of Object.keys(LABELS)) {
    if (TECHNICAL.has(name)) continue;
    const side = alarmSide(active[name]);
    const critical = (name === "HR" && Boolean(rhythm))
      || Boolean(active[EXTREME_ALARMS[name]?.[0]])
      || (name === "FiO2" && side === "low")
      || (name === "RR" && (apnea || Boolean(active.ApneaBackup)));
    if (!critical && side && isAlarmSuppressed(name, side, active, ctx)) continue;
    const inop = name === "SpO2" && side === "low" && signalLost && !desat;
    if (side || critical) tiles.set(name, { side: critical ? "high" : side, critical, inop });
  }
  const top = messages[0]?.priority ?? "";
  const severity = { high: "critical", medium: "warning", low: "advisory" }[top] ?? "normal";
  return { messages, tiles, severity };
}

export function messageLabel(message) {
  return `${message.text}${message.timer ? ` ${message.timer}` : ""}`;
}
