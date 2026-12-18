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
  ArtLinePressure: "Art line pressure",
  CSPressure: "CS pressure",
  VenousSuction: "Venous suction",
  RewarmGradient: "Rewarm gradient",
};

const RHYTHM_ALARMS = [
  ["Asystole", "ASYSTOLE"],
  ["VFIB", "VFIB"],
  ["VTACH", "VTACH"],
  ["Arrest", "CARDIAC ARREST"],
];
const RHYTHM_KEYS = new Set(RHYTHM_ALARMS.map(([key]) => key));

// Equipment and sensor (technical) alarms are listed apart from patient alarms.
const TECHNICAL = new Set([
  "O2Supply", "O2Pipeline", "O2Cylinder", "AirPipeline", "AirCylinder", "N2OPipeline", "N2OCylinder",
  "VentDrive", "ReservoirLow", "ArtLinePressure", "CSPressure", "VenousSuction", "RewarmGradient",
]);

export const HIGH_PRIORITY_ALARMS = new Set([
  "Asystole", "VFIB", "VTACH", "Arrest", "SpO2Desat", "Apnea", "ApneaBackup", "O2Supply", "O2Pipeline", "VentDrive",
  "FiO2", "ReservoirLow", "ArtLinePressure", "CSPressure", "VenousSuction", "RewarmGradient",
]);

function alarmSide(raw) {
  return typeof raw === "string" ? raw : raw?.low ? "low" : raw?.high ? "high" : "";
}

export function o2SupplyState(controls) {
  const disconnected = controls ? controls.o2_connected === false : false;
  const gs = controls?.gas_supply;
  const flowing = !disconnected
    ? (gs?.o2_scale ?? 1) > 0
    : Boolean(gs && (gs.o2_available === false ? (gs.o2_scale ?? 0) > 0 : gs.o2_scale === undefined && gs.o2_pipeline));
  return { disconnected, flowing };
}

// Returns banner messages in priority order and the alarm state of each numeric tile.
export function describeAlarms(alarms, { controls = null, vitals = null, arterialLine = true } = {}) {
  const active = alarms ?? {};
  const messages = [];
  const add = (key, text, priority, technical = false, timer = "") => messages.push({ key, text, priority, technical, timer });
  const rhythm = RHYTHM_ALARMS.find(([key]) => active[key]);
  const apnea = Boolean(alarmSide(active.Apnea));
  const desat = Boolean(active.SpO2Desat);
  const signalLost = vitals?.spo2 === null;
  const o2 = o2SupplyState(controls);

  if (rhythm) add(rhythm[0], rhythm[1], "high");
  if (apnea) add("Apnea", "APNEA", "high", false, minutesSeconds(vitals?.apnea_s ?? NaN));
  if (o2.disconnected) {
    add("O2Supply", o2.flowing ? "O₂ SUPPLY LOW" : "O₂ SUPPLY DISCONNECTED", "high", true);
  } else if (alarmSide(active.O2Supply)) {
    add("O2Supply", "O₂ SUPPLY LOW", "high", true);
  }
  for (const [key, raw] of Object.entries(active)) {
    const side = alarmSide(raw);
    if (!side || RHYTHM_KEYS.has(key) || key === "O2Supply" || key === "Apnea") continue;
    if (key === "O2Pipeline" && o2.disconnected && !o2.flowing) continue;
    if (key === "HR" && rhythm) continue;
    // Apnea supersedes the rate and end-tidal alarms it causes.
    if (apnea && side === "low" && (key === "RR" || key === "EtCO2")) continue;
    if (key === "SpO2Desat") {
      add(key, "SpO₂ DESAT", "high");
    } else if (key === "ApneaBackup") {
      add(key, "APNEA BACKUP", "high");
    } else if (key === "SpO2" && side === "low") {
      if (desat) continue;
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
  if (!arterialLine && vitals?.nibp_failed) add("NIBP", "NIBP FAILED", "low", true);
  messages.sort((a, b) => RANK[b.priority] - RANK[a.priority]);

  const tiles = new Map();
  for (const name of Object.keys(LABELS)) {
    const side = alarmSide(active[name]);
    const critical = (name === "HR" && Boolean(rhythm))
      || (name === "SpO2" && desat)
      || (name === "FiO2" && side === "low")
      || (name === "RR" && apnea);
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
