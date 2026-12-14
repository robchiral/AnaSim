// Alarm limits, opened by clicking a monitor value as on a bedside monitor.
import { $ } from "./display.js";

// scale converts the stored threshold to the displayed unit (ST in mV -> mm).
const LIMITS = {
  HR: { title: "HR", unit: "/min", low: "HR_min", high: "HR_max", step: 5 },
  ST: { title: "ST depression", unit: "mm", high: "ST_max", step: 0.5, digits: 1, scale: 10 },
  MAP: { title: "MAP", unit: "mmHg", low: "MAP_min", high: "MAP_max", step: 5 },
  SpO2: { title: "SpO₂", unit: "%", low: "SpO2_min", high: "SpO2_max", step: 1 },
  EtCO2: { title: "EtCO₂", unit: "mmHg", low: "EtCO2_min", high: "EtCO2_max", step: 1 },
  RR: { title: "Respiration", unit: "/min", low: "RR_min", step: 1, extra: { key: "Apnea_max", label: "Apnea delay", unit: "s", step: 5 } },
  Ppeak: { title: "Ppeak", unit: "cmH₂O", high: "Ppeak_max", step: 1 },
  MV: { title: "MV", unit: "L/min", low: "MV_min", step: 0.5, digits: 1 },
  VTe: { title: "VTe", unit: "% of set", low: "VTe_min", step: 5 },
  FiO2: { title: "FiO₂", unit: "%", low: "FiO2_min", step: 1 },
  BIS: { title: "BIS", unit: "", low: "BIS_min", high: "BIS_max", step: 5 },
  Temp: { title: "Core temperature", unit: "°C", low: "Temp_min", high: "Temp_max", step: 0.1, digits: 1 },
};

const DEFAULT_RANGES = {
  BIS_min: [0, 100], BIS_max: [0, 100],
  MAP_min: [20, 200], MAP_max: [30, 250],
  HR_min: [15, 250], HR_max: [20, 300],
  ST_max: [0.05, 0.5],
  SpO2_min: [50, 99], SpO2_max: [51, 100],
  EtCO2_min: [5, 95], EtCO2_max: [10, 150],
  RR_min: [0, 60],
  Temp_min: [30, 41], Temp_max: [31, 43],
  Ppeak_max: [10, 80],
  MV_min: [0, 20],
  VTe_min: [10, 100],
  FiO2_min: [18, 100],
  Apnea_max: [10, 60],
};

function formatBound(value, digits) {
  return digits ? Number(value).toFixed(digits) : String(Number(value.toFixed(6)));
}

export class AlarmLimits {
  constructor(info, send, onChange) {
    this.thresholds = { ...(info.alarm_thresholds ?? {}) };
    this.ranges = { ...DEFAULT_RANGES, ...(info.alarm_limit_ranges ?? {}) };
    this.send = send;
    this.onChange = onChange;
    this.disabled = false;
    this.dialog = $("limits-dialog");
    this.form = $("limits-form");
    this.fieldsBox = $("limits-fields");
    this.error = $("limits-error");
    this.monitor = document.querySelector(".monitor");
    this.listeners = new AbortController();
    const signal = this.listeners.signal;
    this.syncTiles();
    this.monitor.addEventListener("click", (event) => {
      if (event.target.closest("button, select, input, a, summary")) return;
      const tile = event.target.closest("[data-alarm]");
      if (tile && LIMITS[tile.dataset.alarm]) this.open(tile.dataset.alarm);
    }, { signal });
    this.monitor.addEventListener("keydown", (event) => {
      if ((event.key !== "Enter" && event.key !== " ") || event.target.getAttribute("role") !== "button") return;
      const name = event.target.dataset.alarm;
      if (!LIMITS[name]) return;
      event.preventDefault();
      this.open(name);
    }, { signal });
    this.form.addEventListener("submit", (event) => {
      event.preventDefault();
      this.apply();
    }, { signal });
    $("limits-cancel").addEventListener("click", () => this.dialog.close(), { signal });
  }

  isFrozen() {
    return this.disabled || this.listeners.signal.aborted || this.monitor?.dataset?.caseFrozen === "true";
  }

  setDisabled(disabled) {
    const next = Boolean(disabled);
    if (this.disabled === next) return;
    this.disabled = next;
    if (this.disabled && this.dialog.open) this.dialog.close();
    this.syncTiles();
  }

  // Values with limits act as buttons; the MAP source follows the configured monitor.
  syncTiles() {
    for (const tile of this.monitor.querySelectorAll("[data-alarm]")) {
      const spec = LIMITS[tile.dataset.alarm];
      if (spec && !this.disabled) {
        tile.tabIndex = 0;
        tile.setAttribute("role", "button");
        tile.setAttribute("aria-label", `${spec.title} alarm limits`);
      } else {
        tile.removeAttribute("tabindex");
        tile.removeAttribute("role");
        tile.removeAttribute("aria-label");
      }
    }
  }

  destroy() {
    this.listeners.abort();
    if (this.dialog.open) this.dialog.close();
  }

  field(key, label, spec, step, digits) {
    const scale = spec.scale ?? 1;
    const value = this.thresholds[key];
    const bounds = this.ranges[key];
    const wrapper = document.createElement("div");
    wrapper.className = "control-setting";
    const head = document.createElement("div");
    head.className = "control-setting-head";
    const labelEl = document.createElement("label");
    labelEl.htmlFor = `limit-${key}`;
    labelEl.textContent = label;
    const unit = document.createElement("span");
    unit.textContent = spec.unit;
    head.append(labelEl, unit);
    const input = document.createElement("input");
    Object.assign(input, { id: `limit-${key}`, type: "number", step: String(step), required: true });
    if (bounds) {
      input.min = formatBound(bounds[0] * scale, digits);
      input.max = formatBound(bounds[1] * scale, digits);
    }
    input.dataset.key = key;
    input.dataset.scale = String(scale);
    input.dataset.digits = String(digits);
    input.dataset.unit = spec.unit ?? "";
    input.dataset.label = spec.title ? `${spec.title} ${label.toLowerCase()} limit` : label;
    input.value = value === undefined ? "" : (value * scale).toFixed(digits);
    wrapper.append(head, input);
    return wrapper;
  }

  open(name) {
    if (this.isFrozen()) return;
    const spec = LIMITS[name];
    this.name = name;
    $("limits-title").textContent = `${spec.title} alarm limits`;
    const digits = spec.digits ?? 0;
    const fields = [];
    if (spec.high) fields.push(this.field(spec.high, "High", spec, spec.step, digits));
    if (spec.low) fields.push(this.field(spec.low, "Low", spec, spec.step, digits));
    if (fields.length === 1) fields[0].classList.add("span-full");
    if (spec.extra) {
      const extra = this.field(
        spec.extra.key,
        spec.extra.label,
        { unit: spec.extra.unit },
        spec.extra.step,
        0,
      );
      extra.classList.add("span-full");
      fields.push(extra);
    }
    this.fieldsBox.replaceChildren(...fields);
    this.error.hidden = true;
    this.dialog.showModal();
    this.fieldsBox.querySelector("input").select();
  }

  formatError(message) {
    const text = String(message);
    if (this.name === "ST" && text.includes("ST_max")) {
      const [lo, hi] = this.ranges.ST_max ?? [0.05, 0.5];
      return `ST depression limit must be between ${(lo * 10).toFixed(1)} and ${(hi * 10).toFixed(1)} mm.`;
    }
    return text;
  }

  async apply() {
    if (this.isFrozen()) return;
    const limits = {};
    for (const input of this.fieldsBox.querySelectorAll("input")) {
      const value = Number(input.value);
      if (input.value.trim() === "" || !Number.isFinite(value)) {
        this.error.textContent = "Enter a number for each limit.";
        this.error.hidden = false;
        input.focus();
        return;
      }
      const min = input.min === "" ? -Infinity : Number(input.min);
      const max = input.max === "" ? Infinity : Number(input.max);
      if (value < min || value > max) {
        const digits = Number(input.dataset.digits ?? 0);
        const unit = input.dataset.unit ? ` ${input.dataset.unit}` : "";
        this.error.textContent = `${input.dataset.label} must be between ${formatBound(min, digits)} and ${formatBound(max, digits)}${unit}.`;
        this.error.hidden = false;
        input.focus();
        return;
      }
      limits[input.dataset.key] = value / Number(input.dataset.scale);
    }
    try {
      const result = await this.send("alarm_limits", { limits });
      if (this.listeners.signal.aborted) return;
      this.thresholds = result.alarm_thresholds;
      this.onChange(this.thresholds);
      this.dialog.close();
    } catch (message) {
      if (this.listeners.signal.aborted) return;
      this.error.textContent = this.formatError(message);
      this.error.hidden = false;
    }
  }
}
