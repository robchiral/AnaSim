// Recorded vital signs and logged learner actions from the patient monitor.
import { clockTime, minutesSeconds } from "./display.js";

function elapsedLabel(seconds) {
  if (!Number.isFinite(seconds)) return "--";
  if (Math.abs(seconds) < 0.5) return "0:00";
  if (seconds < 0) return `-${minutesSeconds(Math.abs(Math.round(seconds)))}`;
  return minutesSeconds(seconds);
}

const WINDOW_S = 1800;
const SERIES = {
  hr: { color: "--ecg", range: [30, 150], step: 10, minKey: "HR_min", maxKey: "HR_max" },
  map: { color: "--abp", range: [40, 120], step: 10, minKey: "MAP_min", maxKey: "MAP_max" },
  spo2: { color: "--spo2", range: [80, 100], step: 10, minKey: "SpO2_min", maxKey: "SpO2_max" },
  etco2: { color: "--co2", range: [0, 60], step: 10, minKey: "EtCO2_min", maxKey: "EtCO2_max" },
  bis: { color: "--bis", range: [0, 100], step: 10, minKey: "BIS_min", maxKey: "BIS_max" },
  temp: { color: "--temp", range: [35, 38], step: 0.5, digits: 1, minKey: "Temp_min", maxKey: "Temp_max" },
  mac: { color: "--gas-sevo", range: [0, 2], step: 1, digits: 1 },
};
// Neuromuscular readings follow the stimulation mode in use; TOF marks 90% recovery.
const NMB_SERIES = {
  tof: { label: "TOF ratio", unit: "%", color: "--tof", range: [0, 100], step: 25, guide: 90 },
  single: { label: "T1", unit: "% baseline", color: "--tof", range: [0, 100], step: 25 },
  ptc: { label: "PTC", unit: "count", color: "--tof", range: [0, 15], step: 5 },
};
const TABLE_COLUMNS = ["hr", "map", "spo2", "etco2", "bis", "temp", "mac", "net"];
// Charted only in the table, as on an anesthesia record.
const TABLE_ONLY = { net: { digits: 0, signed: true } };
const MARKER_HIT_PX = 5;
const MIN_WIDTH_FOR_MIDDLE_LABEL_PX = 120;
const MIN_HEIGHT_FOR_MIDDLE_LABEL_PX = 30;

const formatValue = (key, value) => {
  if (!Number.isFinite(value)) return "--";
  const spec = SERIES[key] ?? TABLE_ONLY[key];
  const digits = spec.digits ?? 0;
  const text = digits ? value.toFixed(digits) : String(Math.round(value));
  return spec.signed && Math.round(value) > 0 ? `+${text}` : text;
};
// Neuromuscular history rows are [time, mode, result, lowSignal].
const usableNmb = (row, mode) => row[1] === mode && row[2] !== null && !row[3];

export class Trends {
  constructor(info) {
    this.dialog = document.getElementById("trends-dialog");
    this.window = document.getElementById("trend-window");
    this.window.value = "900";
    this.thresholds = info.alarm_thresholds ?? {};
    this.clockStart = info.clock_start ?? null;
    this.setArterialLine(info.arterial_line);
    this.samples = [...(info.trends ?? [])];
    this.events = [...(info.timeline ?? [])];
    this.nmbRows = [...(info.nmb_history ?? [])];
    this.nmbMode = "tof";
    this.time = this.samples.at(-1)?.time ?? 0;
    this.frame = null;
    this._drawTimer = null;
    this._lastDrawAt = -Infinity;
    this.palette = null;
    this.view = "graph";
    this.canvases = [...this.dialog.querySelectorAll("canvas")];
    // Short trends on the machine display stay visible beside the controls.
    this.quickPanel = document.getElementById("machine-trends");
    this.quickCanvases = [...this.quickPanel.querySelectorAll("canvas")];
    this.contexts = new Map();
    this.markers = new Map();
    this.sizes = new Map();
    this._lastTableKey = null;
    this.graphs = document.getElementById("trend-graphs");
    this.legend = document.getElementById("trend-legend");
    this.table = document.getElementById("trend-table");
    this.nmbLabel = document.getElementById("trend-nmb-label");
    this.nmbUnit = document.getElementById("trend-nmb-unit");
    this.trigger = document.getElementById("show-trends");
    this.listeners = new AbortController();
    const signal = this.listeners.signal;
    this.trigger.addEventListener("click", () => this.toggle(), { signal });
    document.getElementById("trends-close").addEventListener("click", () => this.close(), { signal });
    this.dialog.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      this.close();
    }, { signal });
    this.viewButtons = [...this.dialog.querySelectorAll(".trend-view button")];
    for (const button of this.viewButtons) {
      button.addEventListener("click", () => this.setView(button.dataset.view), { signal });
    }
    this.table.querySelector?.("tbody")?.replaceChildren?.();
    this._lastTableKey = null;
    this.setView("graph");
    this.window.addEventListener("change", () => this.requestDraw(true), { signal });
    const allCanvases = [...this.canvases, ...this.quickCanvases];
    for (const canvas of allCanvases) {
      canvas.addEventListener("mousemove", (event) => this.showMarker(canvas, event), { signal });
    }
    this.observer = new ResizeObserver((entries) => {
      for (const entry of entries ?? []) {
        const { width, height } = entry.contentRect ?? {};
        if (entry.target && width && height) this.sizes.set(entry.target, [width, height]);
      }
      this.requestDraw(true);
    });
    for (const canvas of allCanvases) this.observer.observe(canvas);
  }

  setArterialLine(arterial) {
    if (arterial === this.arterial) return;
    this.arterial = arterial;
    for (const id of ["trend-map-label", "quick-map-label"]) {
      document.getElementById(id).textContent = arterial ? "ART MAP" : "NIBP MAP";
    }
  }

  get isOpen() {
    return Boolean(this.dialog.open);
  }

  get isShowing() {
    return this.isOpen || !this.quickPanel.hidden;
  }

  toggle() {
    if (this.isOpen) this.close();
    else this.open();
  }

  open() {
    // A non-modal panel keeps the monitor visible and live.
    this.dialog.show();
    this.trigger.setAttribute("aria-expanded", "true");
    this.requestDraw(true);
  }

  close() {
    if (!this.isOpen) return;
    this.dialog.close();
    this.trigger.setAttribute("aria-expanded", "false");
    this.trigger.focus({ preventScroll: true });
    if (this.frame !== null) {
      cancelAnimationFrame(this.frame);
      this.frame = null;
    }
    if (this._drawTimer !== null) {
      clearTimeout(this._drawTimer);
      this._drawTimer = null;
    }
  }

  setView(view) {
    this.view = view;
    for (const button of this.viewButtons) button.setAttribute("aria-pressed", String(button.dataset.view === view));
    this.graphs.hidden = view !== "graph";
    this.legend.hidden = view !== "graph";
    this.table.hidden = view !== "table";
    this.requestDraw(true);
  }

  setThresholds(thresholds) {
    this.thresholds = thresholds;
    this.requestDraw(true);
  }

  destroy() {
    this.listeners.abort();
    this.observer.disconnect();
    this.dialog.close();
    this.table.querySelector?.("tbody")?.replaceChildren?.();
    this._lastTableKey = null;
    this.graphs.hidden = false;
    this.legend.hidden = false;
    this.table.hidden = true;
    this.trigger.setAttribute("aria-expanded", "false");
    if (this.frame !== null) {
      cancelAnimationFrame(this.frame);
      this.frame = null;
    }
    if (this._drawTimer !== null) {
      clearTimeout(this._drawTimer);
      this._drawTimer = null;
    }
  }

  update(snap) {
    this.time = snap.time;
    if (snap.controls?.lines) this.setArterialLine(snap.controls.lines.arterial);
    for (const sample of snap.trends) {
      if (!this.samples.length || sample.time > this.samples.at(-1).time) this.samples.push(sample);
    }
    for (const event of snap.timeline ?? []) this.events.push(event);
    let nmbChanged = false;
    for (const row of snap.nmb_trend ?? []) {
      if (row[0] > (this.nmbRows.at(-1)?.[0] ?? -Infinity)) {
        this.nmbRows.push(row);
        nmbChanged = true;
      }
    }
    const mode = snap.nmb?.mode ?? this.nmbMode;
    if (mode !== this.nmbMode) {
      this.nmbMode = mode;
      nmbChanged = true;
    }
    const cutoff = this.time - WINDOW_S;
    let drop = 0;
    while (this.samples.length - drop > 1 && this.samples[drop].time < cutoff) drop++;
    if (drop) this.samples.splice(0, drop);
    drop = 0;
    while (drop < this.nmbRows.length && this.nmbRows[drop][0] < cutoff) drop++;
    if (drop) this.nmbRows.splice(0, drop);
    drop = 0;
    while (drop < this.events.length && this.events[drop].time < cutoff) drop++;
    if (drop) this.events.splice(0, drop);
    if (snap.trends.length || snap.timeline?.length || nmbChanged) this.requestDraw();
  }

  // Readings in the current stimulation mode, as {time, nmb} points.
  nmbPoints() {
    return this.nmbRows.filter((row) => usableNmb(row, this.nmbMode)).map(([time, , nmb]) => ({ time, nmb }));
  }

  requestDraw(immediate = false) {
    if (!this.isShowing) return;
    if (immediate && this._drawTimer !== null) {
      clearTimeout(this._drawTimer);
      this._drawTimer = null;
    }
    if (this.frame !== null) return;
    const minIntervalMs = 200;
    const elapsed = performance.now() - this._lastDrawAt;
    if (!immediate && elapsed < minIntervalMs) {
      if (this._drawTimer === null) {
        this._drawTimer = setTimeout(() => {
          this._drawTimer = null;
          this.requestDraw(true);
        }, Math.max(0, minIntervalMs - elapsed));
        if (typeof this._drawTimer?.unref === "function") this._drawTimer.unref();
      }
      return;
    }
    this.frame = requestAnimationFrame(() => {
      this.frame = null;
      if (this.isShowing) {
        this._lastDrawAt = performance.now();
        this.draw();
      }
    });
  }

  timeLabel(seconds) {
    return this.clockStart === null ? elapsedLabel(seconds) : clockTime(this.clockStart, seconds);
  }

  bounds() {
    const earliest = this.samples.length ? this.samples[0].time : 0;
    const end = earliest < 0 ? Math.max(0, this.time) : Math.max(1, this.time);
    const start = Math.max(Math.min(0, earliest), end - Number(this.window.value));
    return [start, end];
  }

  showMarker(canvas, event) {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    let best = null;
    for (const [mx, entry] of this.markers.get(canvas) ?? []) {
      const distance = Math.abs(mx - x);
      if (distance <= MARKER_HIT_PX && (!best || distance < best[0])) best = [distance, entry];
    }
    const title = best ? `${this.timeLabel(best[1].time)} ${best[1].text}` : "";
    if (canvas.title !== title) canvas.title = title;
  }

  draw() {
    if (!this.quickPanel.hidden) this.drawGraphs(this.quickCanvases);
    if (!this.isOpen) return;
    if (this.view === "table") this.drawTable();
    else this.drawGraphs(this.canvases);
  }

  drawGraphs(canvases) {
    if (!this.palette) {
      const style = getComputedStyle(document.documentElement);
      const read = (name) => style.getPropertyValue(name).trim();
      const colors = { "--monitor-rule": read("--monitor-rule"), "--text-dim": read("--text-dim"), "--ok": read("--ok") };
      for (const series of [...Object.values(SERIES), ...Object.values(NMB_SERIES)]) colors[series.color] = read(series.color);
      this.palette = { font: `10px ${getComputedStyle(document.body).fontFamily}`, colors };
    }
    const { font, colors } = this.palette;
    const color = (name) => colors[name];
    const [start, end] = this.bounds();
    let startIdx = 0;
    while (startIdx < this.samples.length && this.samples[startIdx].time < start) startIdx++;
    const samples = startIdx ? this.samples.slice(startIdx) : this.samples;
    const events = this.events.filter((entry) => entry.time >= start && entry.time <= end);
    const nmbSeries = NMB_SERIES[this.nmbMode] ?? NMB_SERIES.tof;
    let nmbPoints = null;
    for (const canvas of canvases) {
      const key = canvas.dataset.trend;
      const nmb = key === "nmb";
      const series = nmb ? nmbSeries : SERIES[key];
      if (!series) continue;
      if (nmb) {
        this.nmbLabel.textContent = nmbSeries.label;
        this.nmbUnit.textContent = nmbSeries.unit;
        nmbPoints ??= this.nmbPoints();
      }
      const cached = this.sizes.get(canvas);
      const width = cached?.[0] || canvas.clientWidth;
      const height = cached?.[1] || canvas.clientHeight;
      if (!width || !height) continue;
      const dpr = window.devicePixelRatio || 1;
      const pixelWidth = Math.round(width * dpr), pixelHeight = Math.round(height * dpr);
      if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
      if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
      let ctx = this.contexts.get(canvas);
      if (!ctx) {
        ctx = canvas.getContext("2d");
        this.contexts.set(canvas, ctx);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      // Neuromuscular and cuff readings are points. A cuff reading keeps its own time, earlier
      // than the sample's, so MAP can change source when an arterial line is placed or removed.
      const rows = nmb ? nmbPoints : samples;
      const valueKey = nmb ? "nmb" : key;
      const timeKey = key === "map" ? "map_time" : "time";
      const step = series.step;
      let [min, max] = series.range;
      let count = 0, lastSample;
      for (const sample of rows) {
        if (!Number.isFinite(sample[valueKey])) continue;
        if (!(Number.isFinite(sample[timeKey]) && sample[timeKey] >= start && sample[timeKey] <= end)) continue;
        min = Math.min(min, sample[valueKey]);
        max = Math.max(max, sample[valueKey]);
        count++;
        lastSample = sample;
      }
      const low = Math.floor(min / step) * step;
      const high = Math.max(low + step, Math.ceil(max / step) * step);
      const left = 34;
      const right = width - 8;
      const top = 8;
      const bottom = height - 18;
      const xScale = (right - left) / (end - start);
      const yScale = (bottom - top) / (high - low);
      const x = (time) => left + (time - start) * xScale;
      const y = (value) => bottom - (value - low) * yScale;
      const digits = series.digits ?? 0;

      ctx.font = font;
      ctx.lineWidth = 1;
      ctx.strokeStyle = color("--monitor-rule");
      ctx.fillStyle = color("--text-dim");
      ctx.textAlign = "right";
      const gridValues = bottom - top >= MIN_HEIGHT_FOR_MIDDLE_LABEL_PX ? [low, (low + high) / 2, high] : [low, high];
      for (const value of gridValues) {
        const py = Math.round(y(value)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(left, py);
        ctx.lineTo(right, py);
        ctx.stroke();
        // A midpoint between grid steps gets one more decimal rather than a rounded label.
        const offGrid = Math.abs(value / step - Math.round(value / step)) > 1e-9;
        const shown = digits + (offGrid ? 1 : 0);
        ctx.fillText(shown ? value.toFixed(shown) : String(Math.round(value)), left - 5, py + 3);
      }

      // Dashed alarm-limit guides when within the displayed range.
      const limitLo = this.thresholds[series.minKey];
      const limitHi = this.thresholds[series.maxKey];
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(242, 183, 5, 0.30)";
      for (const lim of [limitLo, limitHi]) {
        if (lim !== undefined && lim > low && lim < high) {
          const ly = Math.round(y(lim)) + 0.5;
          ctx.beginPath();
          ctx.moveTo(left, ly);
          ctx.lineTo(right, ly);
          ctx.stroke();
        }
      }
      if (series.guide !== undefined) {
        const gy = Math.round(y(series.guide)) + 0.5;
        ctx.strokeStyle = color("--ok");
        ctx.globalAlpha = 0.45;
        ctx.beginPath();
        ctx.moveTo(left, gy);
        ctx.lineTo(right, gy);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
      // Logged actions, with details on hover.
      const positions = [];
      ctx.strokeStyle = "rgba(200, 206, 214, 0.42)";
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      for (const entry of events) {
        const px = Math.round(x(entry.time)) + 0.5;
        positions.push([px, entry]);
        ctx.moveTo(px, top);
        ctx.lineTo(px, bottom);
      }
      ctx.stroke();
      ctx.restore();
      this.markers.set(canvas, positions);

      const middle = Math.round((start + end) / 120) * 60;
      const labels = [[start, "left"], [end, "right"]];
      const clearance = (end - start) / 4;
      const roomForMiddle = right - left >= MIN_WIDTH_FOR_MIDDLE_LABEL_PX;
      if (roomForMiddle && middle - start >= clearance && end - middle >= clearance) labels.push([middle, "center"]);
      for (const [time, alignment] of labels) {
        ctx.textAlign = alignment;
        ctx.fillText(this.timeLabel(time), x(time), height - 5);
      }
      let runLen = 0;
      let prevPt = null;
      const points = [];
      ctx.strokeStyle = color(series.color);
      ctx.fillStyle = color(series.color);
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      for (const sample of rows) {
        const value = sample[valueKey];
        const time = sample[timeKey];
        if (!Number.isFinite(value) || time === null || time === undefined || time < start || time > end) {
          if (runLen === 1 && prevPt && prevPt[0] !== points.at(-1)?.[0]) points.push(prevPt);
          runLen = 0;
          prevPt = null;
          continue;
        }
        const px = left + (time - start) * xScale;
        const py = bottom - (value - low) * yScale;
        if (nmb || time !== sample.time) {
          if (runLen === 1 && prevPt && prevPt[0] !== time && prevPt[0] !== points.at(-1)?.[0]) points.push(prevPt);
          if (time !== points.at(-1)?.[0]) points.push([time, px, py]);
          runLen = 0;
          prevPt = null;
        } else {
          if (runLen > 0) ctx.lineTo(px, py);
          else ctx.moveTo(px, py);
          runLen++;
          prevPt = [time, px, py];
        }
      }
      if (runLen === 1 && prevPt && prevPt[0] !== points.at(-1)?.[0]) points.push(prevPt);
      ctx.stroke();
      if (count === 1 && !points.length) points.push([lastSample[timeKey], x(lastSample[timeKey]), y(lastSample[valueKey])]);
      if (points.length) {
        ctx.beginPath();
        for (const [, px, py] of points) {
          ctx.moveTo(px + 2.5, py);
          ctx.arc(px, py, 2.5, 0, Math.PI * 2);
        }
        ctx.fill();
      }
      if (!count) {
        ctx.fillStyle = color("--text-dim");
        ctx.textAlign = "center";
        ctx.fillText("No readings", (left + right) / 2, (top + bottom) / 2);
      }
    }
  }

  // Anesthesia-record style table: newest first, with logged actions between rows.
  drawTable() {
    const body = this.table.querySelector("tbody");
    const [start, end] = this.bounds();
    const interval = Number(this.window.value) <= 900 ? 60 : 300;
    const latestBucket = Math.floor(end / interval) * interval;
    const earliestBucket = Math.ceil(start / interval) * interval;
    let latestIdx = this.samples.length - 1;
    while (latestIdx >= 0 && this.samples[latestIdx].time > latestBucket + 0.5) latestIdx--;
    const latestSampleTime = latestIdx >= 0 ? this.samples[latestIdx].time : "";
    let eventCount = 0;
    let firstEventTime = "";
    let lastEventTime = "";
    for (const entry of this.events) {
      if (entry.time >= start && entry.time <= end) {
        if (eventCount === 0) firstEventTime = entry.time;
        lastEventTime = entry.time;
        eventCount++;
      }
    }
    const lastNmb = this.nmbRows.at(-1);
    const tableKey = `${earliestBucket}|${latestBucket}|${interval}|${latestSampleTime}|${eventCount}|${firstEventTime}|${lastEventTime}|${this.nmbRows.length}|${lastNmb?.[0] ?? ""}`;
    if (tableKey === this._lastTableKey) return;
    this._lastTableKey = tableKey;
    const rows = [];
    const tof = this.nmbRows.filter((row) => row[1] === "tof");
    let index = latestIdx;
    let tofIndex = tof.length - 1;
    for (let t = latestBucket; t >= start; t -= interval) {
      while (index >= 0 && this.samples[index].time > t + 0.5) index--;
      if (index < 0) break;
      // Select the latest TOF train in the interval and show a ratio only when valid.
      while (tofIndex >= 0 && tof[tofIndex][0] > t + 0.5) tofIndex--;
      const latestTof = tofIndex >= 0 && tof[tofIndex][0] > t - interval ? tof[tofIndex] : null;
      const ratio = latestTof && usableNmb(latestTof, "tof") ? latestTof[2] : null;
      rows.push({ time: t, sample: this.samples[index], tof: ratio });
    }
    for (const entry of this.events) {
      if (entry.time >= start && entry.time <= end) rows.push({ time: entry.time, text: entry.text });
    }
    rows.sort((a, b) => b.time - a.time || (a.text ? -1 : 1));
    const cell = (text) => Object.assign(document.createElement("td"), { textContent: text });
    body.replaceChildren(...rows.map((row) => {
      const tr = document.createElement("tr");
      tr.append(cell(this.timeLabel(row.time)));
      if (row.text) {
        tr.className = "trend-event";
        const text = cell(row.text);
        text.colSpan = TABLE_COLUMNS.length + 1;
        tr.append(text);
      } else {
        for (const key of TABLE_COLUMNS) tr.append(cell(formatValue(key, row.sample[key])));
        tr.append(cell(Number.isFinite(row.tof) ? `${Math.floor(row.tof)}%` : "--"));
      }
      return tr;
    }));
  }
}
