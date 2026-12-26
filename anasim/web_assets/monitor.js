// Waveform sweeps, alarm banner, and bedside monitor numerics.
import { PRIORITY_NAMES, describeAlarms, messageLabel } from "./alarms.js";
import { clockTime, formatPatientConditions, minutesSeconds, setText } from "./display.js";
import { NeuromuscularDisplay } from "./neuromuscular.js";

// Slower respiratory sweeps show several breaths.
const CARDIAC_SWEEP_S = 10;
const RESPIRATORY_SWEEP_S = 20;
const PAW_TOPS = [10, 20, 30, 40, 60, 80, 100];
const PAW_BOTTOMS = [0, 5, 10, 20, 40, 60];
const FLOW_EXTENTS = [20, 40, 60, 80, 100, 120, 150, 200];
// Each trace steps through fixed scales: tops above zero and bottoms below it.
// ART starts at the Philips IntelliVue adult default of 150 mmHg. CVP and CO2 start at
// 15 and 60 mmHg rather than its 30 and 40, so normal venous waves are readable and
// an EtCO2 in the 40s does not change the scale.
const CHANNELS = {
  ecg: { color: "--ecg", range: [-0.5, 1.5], tops: [1.5, 2, 2.5, 3, 4, 5], bottoms: [0.5, 1, 1.5, 2, 3, 4, 5], seconds: CARDIAC_SWEEP_S, ecg: true },
  // Amplitude follows perfusion, so the gain does not rise to hide a weak pulse.
  pleth: { color: "--spo2", range: [0, 1.1], tops: [1.1, 1.5, 2], bottoms: [0], seconds: CARDIAC_SWEEP_S },
  art: { color: "--abp", range: [0, 150], tops: [150, 200, 250, 300], bottoms: [0, 50], seconds: CARDIAC_SWEEP_S, axis: true },
  cvp: { color: "--cvp", range: [0, 15], tops: [15, 30, 45, 60, 90, 120], bottoms: [0, 5, 10, 20, 40], seconds: CARDIAC_SWEEP_S, axis: true },
  co2: { color: "--co2", range: [0, 60], tops: [60, 80, 100, 120, 150], bottoms: [0], seconds: RESPIRATORY_SWEEP_S, axis: true },
  // Dips under 1 cmH2O below zero stay within the lane margin.
  paw: { color: "--paw", range: [0, 20], tops: PAW_TOPS, bottoms: PAW_BOTTOMS, slack: 1, seconds: RESPIRATORY_SWEEP_S, axis: true },
  // Symmetric flow bounds keep zero centered and incomplete exhalation visible.
  flow: { color: "--flow", range: [-40, 40], tops: FLOW_EXTENTS, symmetric: true, seconds: RESPIRATORY_SWEEP_S, axis: true },
};
const AXIS_WIDTH = 36;
const GAP_FRACTION = 0.016;
const SCALE_BLOCKS = 40;
const ECG_DEFAULT_SPAN_MV = CHANNELS.ecg.range[1] - CHANNELS.ecg.range[0];
// A pacer spike is a single-sample impulse far steeper than any QRS slope.
const PACER_SPIKE_MV = 0.9;

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const whole = (value) => (value === null || value === undefined ? "--" : String(Math.round(value)));
const fixed = (value, digits) => (value === null || value === undefined ? "--" : value.toFixed(digits));

class Sweep {
  constructor(container, channel, sampleInterval, style = null) {
    this.canvas = container.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.channel = channel;
    this.range = [...channel.range];
    this.heldSamples = 0;
    const read = style ? (name) => style.getPropertyValue(name).trim() : css;
    this.color = read(channel.color);
    this.labelColor = read("--text-dim");
    this.markerColor = read("--text-secondary");
    this.dpr = 1;
    this.gridCanvas = null;
    this.gridKey = "";
    const size = Math.max(2, Math.round(channel.seconds / sampleInterval));
    this.data = new Float32Array(size).fill(NaN);
    // Pacer pulse markers, flagged when pacing is on.
    this.markers = channel.ecg ? new Uint8Array(size) : null;
    this.pacerDetect = false;
    this._lastPacerDetect = false;
    this.onScale = null;
    this.gap = Math.min(size - 1, Math.max(1, Math.round(GAP_FRACTION * size)));
    this.writeIndex = 0;
    this.fullRedraw = true;
    this.dirtyStart = 0;
    this.dirtyCount = 0;
    this.prevHeadIndex = -1;
    this.blockSize = Math.max(1, Math.ceil(size / SCALE_BLOCKS));
    const blockCount = Math.ceil(size / this.blockSize);
    this.blockMin = new Float32Array(blockCount).fill(Infinity);
    this.blockMax = new Float32Array(blockCount).fill(-Infinity);
    this.blockDirty = new Uint8Array(blockCount);
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(container);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    this.dpr = dpr;
    const { clientWidth: w, clientHeight: h } = this.canvas;
    this.canvas.width = Math.max(1, Math.round(w * dpr));
    this.canvas.height = Math.max(1, Math.round(h * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.width = w;
    this.height = h;
    this.fullRedraw = true;
    this.draw();
  }

  destroy() {
    this.observer.disconnect();
    this.ctx.clearRect(0, 0, this.width, this.height);
  }

  write(values) {
    if (!values.length) return;
    const size = this.data.length;
    const start = this.writeIndex;
    const { data, markers } = this;
    for (let i = 0; i < values.length; i++) {
      const sample = values[i];
      const index = (start + i) % size;
      data[index] = sample === null ? NaN : sample;
      if (markers) {
        markers[index] = 0;
        const prev = (index - 1 + size) % size;
        const before = data[(index - 2 + size) % size];
        // NaN comparisons are false, so sweep gaps never mark.
        if (this.pacerDetect && data[prev] - before > PACER_SPIKE_MV && data[prev] - data[index] > PACER_SPIKE_MV) {
          markers[prev] = 1;
        }
      }
    }
    const end = start + values.length;
    for (let i = 0; i < this.gap; i++) {
      data[(end + i) % size] = NaN;
      if (markers) markers[(end + i) % size] = 0;
    }
    this.writeIndex = end % size;
    if (values.length + this.gap >= size) {
      this.fullRedraw = true;
    } else if (!this.fullRedraw) {
      if (this.dirtyCount === 0) {
        this.dirtyStart = start;
        this.dirtyCount = values.length;
      } else {
        this.dirtyCount += values.length;
        if (this.dirtyCount + this.gap >= size) this.fullRedraw = true;
      }
    }
    const span = Math.min(size, values.length + this.gap);
    if (span >= size) {
      this.blockDirty.fill(1);
    } else {
      const { blockSize, blockDirty: dirty } = this;
      const first = Math.floor(start / blockSize);
      const last = Math.floor(((start + span - 1) % size) / blockSize);
      if (start + span <= size) {
        dirty.fill(1, first, last + 1);
      } else {
        dirty.fill(1, first);
        dirty.fill(1, 0, last + 1);
      }
    }
    this.updateScale(values);
  }

  updateScale(values) {
    const { channel, data, range } = this;
    let lo = Infinity, hi = -Infinity;
    for (const value of values) {
      if (value === null || !Number.isFinite(value)) continue;
      if (value < lo) lo = value;
      if (value > hi) hi = value;
    }
    this.heldSamples += values.length;
    // Skip scanning the sweep when the smallest scale already fits the new samples.
    const minBottom = channel.symmetric ? channel.tops[0] : channel.bottoms[0];
    const atMinimum = range[1] === channel.tops[0] && range[0] === -minBottom;
    if (atMinimum && lo >= range[0] && hi <= range[1]) return;
    const { blockSize, blockMin, blockMax, blockDirty } = this;
    lo = Infinity;
    hi = -Infinity;
    for (let b = 0; b < blockMin.length; b++) {
      if (blockDirty[b]) {
        const bEnd = Math.min(data.length, (b + 1) * blockSize);
        let bLo = Infinity;
        let bHi = -Infinity;
        for (let i = b * blockSize; i < bEnd; i++) {
          const value = data[i];
          if (value < bLo) bLo = value;
          if (value > bHi) bHi = value;
        }
        blockMin[b] = bLo;
        blockMax[b] = bHi;
        blockDirty[b] = 0;
      }
      if (blockMin[b] < lo) lo = blockMin[b];
      if (blockMax[b] > hi) hi = blockMax[b];
    }
    if (lo === Infinity) return;

    // New excursions must fit at once; the scale narrows only after it has held for a sweep.
    const mayShrink = this.heldSamples >= data.length;
    let next;
    if (channel.symmetric) {
      const extent = fitScale(Math.max(-lo, hi), range[1], channel.tops, mayShrink);
      next = [-extent, extent];
    } else {
      const below = Math.max(0, -lo - (channel.slack ?? 0));
      next = [-fitScale(below, -range[0], channel.bottoms, mayShrink), fitScale(hi, range[1], channel.tops, mayShrink)];
    }
    if (next[0] === range[0] && next[1] === range[1]) return;
    // -0 would print as a label.
    this.range = [next[0] || 0, next[1]];
    this.heldSamples = 0;
    this.fullRedraw = true;
    this.onScale?.(this.range);
  }

  // A 1 mV calibration pulse in the left margin shows the current ECG gain.
  drawCalibration(targetCtx, yOffset, yScale) {
    const y0 = Math.round(yOffset) + 0.5;
    const y1 = Math.round(yOffset + yScale) + 0.5;
    targetCtx.strokeStyle = this.color;
    targetCtx.globalAlpha = 0.55;
    targetCtx.lineWidth = 1.25;
    targetCtx.beginPath();
    targetCtx.moveTo(8, y0);
    targetCtx.lineTo(13, y0);
    targetCtx.lineTo(13, y1);
    targetCtx.lineTo(23, y1);
    targetCtx.lineTo(23, y0);
    targetCtx.lineTo(28, y0);
    targetCtx.stroke();
    targetCtx.globalAlpha = 1;
  }

  drawBackdrop(targetCtx, width, height, lo, hi, yOffset, yScale) {
    const { channel } = this;
    if (channel.axis) {
      const ticks = lo < 0 ? [lo, 0, hi] : hi % 2 ? [lo, hi] : [lo, hi / 2, hi];
      targetCtx.font = "10px system-ui, -apple-system, sans-serif";
      targetCtx.textAlign = "right";
      targetCtx.textBaseline = "middle";
      let lastLabelY = -Infinity;
      for (const t of ticks) {
        const ty = Math.round(yOffset + t * yScale) + 0.5;
        const isZeroLine = channel === CHANNELS.flow && t === 0;
        targetCtx.strokeStyle = isZeroLine ? "rgba(215, 220, 226, 0.24)" : "rgba(200, 206, 214, 0.09)";
        targetCtx.lineWidth = 1;
        targetCtx.beginPath();
        targetCtx.moveTo(AXIS_WIDTH - 3, ty);
        targetCtx.lineTo(width - 4, ty);
        targetCtx.stroke();
        const labelY = Math.min(Math.max(ty, 7), height - 7);
        // Skip crowding an intermediate zero label onto a nearby lower bound (e.g. Paw -5 and 0).
        if (t === 0 && lo < 0 && Math.abs(labelY - lastLabelY) < 11) continue;
        targetCtx.fillStyle = this.labelColor;
        targetCtx.fillText(String(t), AXIS_WIDTH - 6, labelY);
        lastLabelY = labelY;
      }
    }
    if (channel.ecg) this.drawCalibration(targetCtx, yOffset, yScale);
  }

  draw() {
    const { ctx, width, height, channel, data } = this;
    if (!width || !height) return;
    if (this.pacerDetect !== this._lastPacerDetect) {
      this._lastPacerDetect = this.pacerDetect;
      this.fullRedraw = true;
    }
    const [lo, hi] = this.range;
    const pad = (hi - lo) * 0.03;
    const top = 22;
    const bottom = height - 2;
    const plotH = height - top - 6;
    const yScale = -plotH / (hi - lo + 2 * pad);
    const yOffset = top + plotH - (lo - pad) * yScale;

    const hasBackdrop = channel.axis || channel.ecg;
    if (hasBackdrop) {
      if (typeof ctx.drawImage === "function" && typeof document !== "undefined" && typeof document.createElement === "function") {
        const dpr = this.dpr || 1;
        const key = `${width}|${height}|${dpr}|${lo}|${hi}|${this.labelColor}|${this.color}`;
        if (this.gridKey !== key || !this.gridCanvas) {
          const off = this.gridCanvas || document.createElement("canvas");
          const offCtx = typeof off.getContext === "function" ? off.getContext("2d") : null;
          if (offCtx && typeof offCtx.setTransform === "function") {
            off.width = Math.max(1, Math.round(width * dpr));
            off.height = Math.max(1, Math.round(height * dpr));
            offCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
            offCtx.clearRect(0, 0, width, height);
            this.drawBackdrop(offCtx, width, height, lo, hi, yOffset, yScale);
            this.gridCanvas = off;
            this.gridKey = key;
            this.fullRedraw = true;
          } else {
            this.gridCanvas = null;
            this.gridKey = "";
            this.fullRedraw = true;
          }
        }
      }
    }
    const size = data.length;
    const plotW = width - AXIS_WIDTH;
    const step = plotW / (size - 1);
    const headIndex = (this.writeIndex - 1 + size) % size;

    const strokeRange = (iStart, iEnd) => {
      if (this.markers && this.pacerDetect) {
        ctx.strokeStyle = this.markerColor;
        ctx.lineWidth = 1;
        ctx.beginPath();
        const markTop = top;
        const markBottom = top + 0.45 * plotH;
        for (let i = iStart; i <= iEnd; i++) {
          if (!this.markers[i]) continue;
          const px = Math.round(AXIS_WIDTH + i * step) + 0.5;
          ctx.moveTo(px, markTop);
          ctx.lineTo(px, markBottom);
        }
        ctx.stroke();
      }
      ctx.strokeStyle = this.color;
      ctx.lineWidth = 1.75;
      ctx.lineJoin = "round";
      ctx.beginPath();
      let pen = false;
      const traceStart = Math.max(0, iStart - 1);
      const traceEnd = Math.min(size - 1, iEnd + 1);
      for (let i = traceStart; i <= traceEnd; i++) {
        const val = data[i];
        if (Number.isNaN(val)) {
          pen = false;
          continue;
        }
        const px = AXIS_WIDTH + i * step;
        let py = yOffset + val * yScale;
        if (py < top) py = top;
        else if (py > bottom) py = bottom;
        if (pen) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
        pen = true;
      }
      ctx.stroke();
    };

    const drawHead = () => {
      const headVal = data[headIndex];
      if (ctx.arc && ctx.fill && !Number.isNaN(headVal)) {
        const hx = AXIS_WIDTH + headIndex * step;
        let hy = yOffset + headVal * yScale;
        if (hy < top) hy = top;
        else if (hy > bottom) hy = bottom;
        ctx.fillStyle = this.color;
        ctx.beginPath();
        ctx.arc(hx, hy, 1.9, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const canIncremental = (
      !this.fullRedraw
      && plotW > 0
      && step > 0
      && typeof ctx.save === "function"
      && typeof ctx.restore === "function"
      && typeof ctx.rect === "function"
      && typeof ctx.clip === "function"
      && (!hasBackdrop || this.gridCanvas)
    );
    if (canIncremental) {
      if (this.dirtyCount === 0) return;
      const drawMargin = Math.max(2, Math.ceil(3 / step));
      const drawSlice = (i0, i1) => {
        const x0 = Math.max(AXIS_WIDTH - 3, Math.floor(AXIS_WIDTH + i0 * step) - 3);
        const x1 = Math.min(width, Math.ceil(AXIS_WIDTH + i1 * step) + 3);
        if (x1 <= x0) return;
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0, 0, x1 - x0, height);
        ctx.clip();
        ctx.clearRect(x0, 0, x1 - x0, height);
        if (hasBackdrop && this.gridCanvas) {
          const grid = this.gridCanvas;
          const scaleX = grid.width / width;
          ctx.drawImage(grid, x0 * scaleX, 0, (x1 - x0) * scaleX, grid.height, x0, 0, x1 - x0, height);
        }
        const drawStart = Math.max(0, Math.floor((x0 - AXIS_WIDTH) / step) - drawMargin);
        const drawEnd = Math.min(size - 1, Math.ceil((x1 - AXIS_WIDTH) / step) + drawMargin);
        strokeRange(drawStart, drawEnd);
        ctx.restore();
      };
      const s0 = (this.dirtyStart - 2 + size) % size;
      const span = this.dirtyCount + this.gap + 3;
      const ranges = [];
      if (s0 + span <= size) {
        ranges.push([s0, s0 + span - 1]);
      } else {
        ranges.push([s0, size - 1]);
        ranges.push([0, (s0 + span - 1) % size]);
      }
      if (
        this.prevHeadIndex >= 0
        && !ranges.some(([a, b]) => this.prevHeadIndex >= a && this.prevHeadIndex <= b)
      ) {
        drawSlice(this.prevHeadIndex, this.prevHeadIndex);
      }
      for (const [a, b] of ranges) drawSlice(a, b);
      drawHead();
      this.prevHeadIndex = headIndex;
      this.dirtyCount = 0;
      return;
    }

    ctx.clearRect(0, 0, width, height);
    if (hasBackdrop) {
      if (this.gridCanvas) {
        ctx.drawImage(this.gridCanvas, 0, 0, width, height);
      } else {
        this.drawBackdrop(ctx, width, height, lo, hi, yOffset, yScale);
      }
    }
    strokeRange(0, size - 1);
    drawHead();
    this.fullRedraw = false;
    this.dirtyCount = 0;
    this.prevHeadIndex = headIndex;
  }
}

// Pressure-volume and flow-volume loops overlay the current and previous breaths.
const LOOP_KEYS = ["paw", "flow", "volume"];
const LOOP_MAX_POINTS = 700; // One sweep of an open breath during apnea
// Points arrive every 0.03 s; a breath still open after 15 s is apnea, not a loop.
const LOOP_APNEA_POINTS = 500;
// The scale fits several breaths, so a small patient effort between ventilator breaths
// does not shrink it.
const LOOP_SCALE_BREATHS = 4;

class Loops {
  constructor(onResize) {
    this.canvases = ["loop-pv", "loop-fv"].map((id) => document.getElementById(id));
    this.panel = document.getElementById("machine-loops");
    this.surfaces = this.canvases.map((canvas) => ({
      canvas,
      ctx: canvas?.getContext?.("2d") ?? null,
      width: 0,
      height: 0,
      dpr: 1,
    }));
    this.previous = null;
    this.current = null;
    this.recent = [];
    this.ranges = null;
    this.newBreath = true;
    this.dirty = true;
    // Showing the panel also resizes its canvases, which redraws the loops.
    this.observer = new ResizeObserver(() => {
      this.resize();
      this.dirty = true;
      onResize();
    });
    for (const canvas of this.canvases) this.observer.observe(canvas);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    for (const surface of this.surfaces) {
      const { canvas } = surface;
      if (!canvas) continue;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      surface.width = w;
      surface.height = h;
      surface.dpr = dpr;
      if (w && h) {
        const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
        if (canvas.width !== pw || canvas.height !== ph) [canvas.width, canvas.height] = [pw, ph];
      }
    }
  }

  destroy() {
    this.observer.disconnect();
  }

  update(runs) {
    for (const run of runs ?? []) {
      if (run.reset) {
        this.previous = null;
        this.current = null;
        this.recent = [];
        this.ranges = null;
        this.newBreath = true;
        this.dirty = true;
        continue;
      }
      if (run.breath !== this.current?.breath) {
        const points = this.current?.paw.length ?? 0;
        if (points > 1 && points <= LOOP_APNEA_POINTS) {
          this.previous = this.current;
          const { minVolume, maxVolume, minPressure, maxPressure, flowExtent } = this.current;
          this.recent.push({ minVolume, maxVolume, minPressure, maxPressure, flowExtent });
          if (this.recent.length >= LOOP_SCALE_BREATHS) this.recent.shift();
        }
        this.current = {
          breath: run.breath,
          paw: [],
          flow: [],
          volume: [],
          minVolume: 0,
          maxVolume: 250,
          minPressure: 0,
          maxPressure: 0,
          flowExtent: 0,
        };
        this.newBreath = true;
      }
      const cur = this.current;
      let trimmed = false;
      for (const key of LOOP_KEYS) {
        const values = cur[key];
        values.push(...run[key]);
        if (values.length > LOOP_MAX_POINTS) {
          values.splice(0, values.length - LOOP_MAX_POINTS);
          trimmed = true;
        }
      }
      if (trimmed) {
        let minV = 0, maxV = 250, minP = 0, maxP = 0, maxF = 0;
        const { volume, paw, flow } = cur;
        for (let i = 0; i < volume.length; i++) {
          const v = volume[i];
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
          const p = paw[i];
          if (p < minP) minP = p;
          if (p > maxP) maxP = p;
          const absF = Math.abs(flow[i]);
          if (absF > maxF) maxF = absF;
        }
        cur.minVolume = minV;
        cur.maxVolume = maxV;
        cur.minPressure = minP;
        cur.maxPressure = maxP;
        cur.flowExtent = maxF;
      } else {
        const { volume, paw, flow } = run;
        for (let i = 0; i < volume.length; i++) {
          const v = volume[i];
          if (v < cur.minVolume) cur.minVolume = v;
          if (v > cur.maxVolume) cur.maxVolume = v;
          const p = paw[i];
          if (p < cur.minPressure) cur.minPressure = p;
          if (p > cur.maxPressure) cur.maxPressure = p;
          const absF = Math.abs(flow[i]);
          if (absF > cur.flowExtent) cur.flowExtent = absF;
        }
      }
      this.dirty = true;
    }
  }

  draw() {
    if (this.panel.hidden) return;
    const [pv, fv] = this.surfaces;
    // Volume drifts without breath boundaries, so an apneic open breath is not drawn.
    const apneic = (this.current?.paw.length ?? 0) > LOOP_APNEA_POINTS;
    if (apneic !== Boolean(this.apneic)) {
      this.apneic = apneic;
      this.newBreath = true;
    }
    const current = apneic ? null : this.current;
    let minVolume = 0, maxVolume = 250, minPressure = 0, maxPressure = 0, flowExtent = 0;
    for (const loop of [...this.recent, current]) {
      if (!loop) continue;
      if (loop.minVolume < minVolume) minVolume = loop.minVolume;
      if (loop.maxVolume > maxVolume) maxVolume = loop.maxVolume;
      if (loop.minPressure < minPressure) minPressure = loop.minPressure;
      if (loop.maxPressure > maxPressure) maxPressure = loop.maxPressure;
      if (loop.flowExtent > flowExtent) flowExtent = loop.flowExtent;
    }
    // A breath just over a step, such as 505 mL, stays within the plot padding.
    maxVolume = niceCeil(maxVolume * 0.97, 250);
    // Plot padding covers small excursions below the breath's starting volume.
    // Larger changes, such as an effort during mandatory expiration, need a negative scale.
    const volumeFloor = minVolume >= -LOOP_PADDING * maxVolume ? 0 : -niceCeil(-minVolume, minVolume < -100 ? 250 : 50);
    // Expand immediately; shrink on a new breath using the recent breaths.
    const held = this.ranges;
    const mayShrink = this.newBreath;
    const minPaw = -fitScale(Math.max(0, -minPressure - CHANNELS.paw.slack), -(held?.pressure[0] ?? 0), PAW_BOTTOMS, mayShrink) || 0;
    const maxPaw = fitScale(maxPressure, held?.pressure[1] ?? 0, PAW_TOPS, mayShrink);
    const maxFlow = fitScale(flowExtent, held?.flow[1] ?? 0, FLOW_EXTENTS, mayShrink);
    const volume = held && !mayShrink
      ? [Math.min(held.volume[0], volumeFloor), Math.max(held.volume[1], maxVolume)]
      : [volumeFloor, maxVolume];
    const desired = { pressure: [minPaw, maxPaw], volume, flow: [-maxFlow, maxFlow] };
    this.ranges = desired;
    this.newBreath = false;
    const prevPv = this.previous && { xs: this.previous.paw, ys: this.previous.volume, alpha: 0.30 };
    const curPv = current && { xs: current.paw, ys: current.volume, alpha: 1, head: true };
    const prevFv = this.previous && { xs: this.previous.volume, ys: this.previous.flow, alpha: 0.30 };
    const curFv = current && { xs: current.volume, ys: current.flow, alpha: 1, head: true };
    plotLoop(pv, prevPv, curPv, this.previous, desired.pressure, desired.volume, "cmH₂O", "mL", "--paw");
    plotLoop(fv, prevFv, curFv, this.previous, desired.volume, desired.flow, "mL", "L/min", "--flow");
  }
}

function niceCeil(value, step) {
  return Math.ceil(value / step) * step;
}

// Smallest listed scale that fits. Narrowing needs 10% of headroom, so a value near a
// boundary does not flip the scale back and forth.
function fitScale(value, current, scales, mayShrink) {
  const pick = (target) => scales.find((scale) => scale >= target) ?? niceCeil(target, scales.at(-1));
  const needed = pick(value);
  if (needed >= current) return needed;
  return mayShrink ? Math.min(current, pick(1.1 * value)) : current;
}

const LOOP_PADDING = 0.04;
const loopColors = {};

function strokeLoopTrace(ctx, trace, xOffset, xScale, yOffset, yScale) {
  const { xs, ys, alpha, head } = trace;
  if (xs.length < 2) return;
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  let inSegment = false;
  let lastValid = -1;
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i];
    const y = ys[i];
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      inSegment = false;
      continue;
    }
    const px = xOffset + x * xScale;
    const py = yOffset + y * yScale;
    if (!inSegment) {
      ctx.moveTo(px, py);
      inSegment = true;
    } else {
      ctx.lineTo(px, py);
    }
    lastValid = i;
  }
  ctx.stroke();
  if (head && lastValid >= 0) {
    ctx.beginPath();
    ctx.arc(xOffset + xs[lastValid] * xScale, yOffset + ys[lastValid] * yScale, 2.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function drawLoopBackdrop(
  targetCtx, w, h, left, right, top, bottom, x0, x1, y0, y1,
  xOffset, xScale, yOffset, yScale, xUnit, yUnit, traceColor, prevTrace,
) {
  // Subtle calibrated reference frame.
  targetCtx.globalAlpha = 1;
  targetCtx.strokeStyle = "rgba(200, 206, 214, 0.09)";
  targetCtx.lineWidth = 1;
  targetCtx.beginPath();
  targetCtx.rect(left + 0.5, top + 0.5, right - left - 1, bottom - top - 1);
  targetCtx.moveTo(left, Math.round((top + bottom) / 2) + 0.5);
  targetCtx.lineTo(right, Math.round((top + bottom) / 2) + 0.5);
  targetCtx.moveTo(Math.round((left + right) / 2) + 0.5, top);
  targetCtx.lineTo(Math.round((left + right) / 2) + 0.5, bottom);
  targetCtx.stroke();

  // Prominent zero axes.
  targetCtx.strokeStyle = "rgba(215, 220, 226, 0.24)";
  targetCtx.beginPath();
  targetCtx.moveTo(Math.round(xOffset) + 0.5, top);
  targetCtx.lineTo(Math.round(xOffset) + 0.5, bottom);
  targetCtx.moveTo(left, Math.round(yOffset) + 0.5);
  targetCtx.lineTo(right, Math.round(yOffset) + 0.5);
  targetCtx.stroke();

  if (right - left >= 32 && bottom - top >= 24 && top >= 12 && h - bottom >= 13) {
    targetCtx.fillStyle = loopColors.label;
    targetCtx.font = "10px system-ui, -apple-system, sans-serif";
    targetCtx.textAlign = "right";
    targetCtx.textBaseline = "top";
    targetCtx.fillText(`${x1} ${xUnit}`, right, bottom + 2);
    if (right - left >= 92) {
      targetCtx.textAlign = "left";
      targetCtx.fillText(String(x0), left, bottom + 2);
    }
    targetCtx.textAlign = "left";
    targetCtx.textBaseline = "bottom";
    targetCtx.fillText(`${y1} ${yUnit}`, left, top - 2);
    if (y0 < 0 && bottom - top >= 36) {
      const y0X = xOffset >= left + 4 && xOffset <= left + 30 ? Math.round(xOffset) + 4 : left + 3;
      targetCtx.fillText(String(y0), y0X, bottom - 2);
    }
  }

  if (prevTrace) {
    targetCtx.save();
    targetCtx.beginPath();
    targetCtx.rect(left, top, right - left, bottom - top);
    targetCtx.clip();
    targetCtx.strokeStyle = targetCtx.fillStyle = traceColor;
    targetCtx.lineWidth = 1.7;
    targetCtx.lineJoin = "round";
    strokeLoopTrace(targetCtx, prevTrace, xOffset, xScale, yOffset, yScale);
    targetCtx.restore();
  }
}

function plotLoop(surface, prevTrace, curTrace, prevRef, [x0, x1], [y0, y1], xUnit, yUnit, traceVar) {
  const { canvas } = surface;
  if (!canvas) return;
  const curDpr = window.devicePixelRatio || 1;
  let w = surface.width, h = surface.height, dpr = surface.dpr;
  if (!w || !h || dpr !== curDpr) {
    dpr = curDpr;
    w = w || canvas.clientWidth;
    h = h || canvas.clientHeight;
    if (!w || !h) return;
    surface.width = w;
    surface.height = h;
    surface.dpr = dpr;
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) [canvas.width, canvas.height] = [pw, ph];
  }
  loopColors.label ||= css("--text-dim") || "#9BA3AE";
  const traceColor = (loopColors[traceVar] ||= css(traceVar) || "#DCE4EC");
  const ctx = (surface.ctx ??= canvas.getContext("2d"));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const padX = Math.min(4, Math.floor(w / 6));
  const left = padX, right = Math.max(left + 1, w - padX);
  const compact = h < 54 || right - left < 32;
  const labelTop = compact ? padX : 14;
  const labelBottom = compact ? padX : 16;
  const availH = Math.max(1, h - labelTop - labelBottom);
  // Keep spirometry loops near a clinical 1:1 frame so compliance slopes and
  // expiratory scalloping do not pinch vertically on taller monitors.
  const plotH = Math.min(availH, Math.max(1, Math.round((right - left) * 1.05)));
  const top = labelTop + Math.floor((availH - plotH) / 2);
  const bottom = top + plotH;
  const xPad = LOOP_PADDING * (x1 - x0), yPad = LOOP_PADDING * (y1 - y0);
  const xScale = (right - left) / (x1 - x0 + 2 * xPad);
  const xOffset = left + (xPad - x0) * xScale;
  const yScale = -(bottom - top) / (y1 - y0 + 2 * yPad);
  const yOffset = bottom + (yPad - y0) * yScale;

  if (typeof ctx.drawImage === "function" && typeof document !== "undefined" && typeof document.createElement === "function") {
    const key = `${w}|${h}|${dpr}|${x0}|${x1}|${y0}|${y1}|${traceColor}`;
    if (surface.bgKey !== key || surface.bgPrev !== prevRef || !surface.bgCanvas) {
      const off = surface.bgCanvas || document.createElement("canvas");
      const offCtx = typeof off.getContext === "function" ? off.getContext("2d") : null;
      if (offCtx && typeof offCtx.setTransform === "function") {
        off.width = Math.max(1, Math.round(w * dpr));
        off.height = Math.max(1, Math.round(h * dpr));
        offCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        offCtx.clearRect(0, 0, w, h);
        drawLoopBackdrop(
          offCtx, w, h, left, right, top, bottom, x0, x1, y0, y1,
          xOffset, xScale, yOffset, yScale, xUnit, yUnit, traceColor, prevTrace,
        );
        surface.bgCanvas = off;
        surface.bgKey = key;
        surface.bgPrev = prevRef;
      } else {
        surface.bgCanvas = null;
        surface.bgKey = "";
        surface.bgPrev = null;
      }
    }
    if (surface.bgCanvas) {
      ctx.drawImage(surface.bgCanvas, 0, 0, w, h);
    } else {
      drawLoopBackdrop(
        ctx, w, h, left, right, top, bottom, x0, x1, y0, y1,
        xOffset, xScale, yOffset, yScale, xUnit, yUnit, traceColor, prevTrace,
      );
    }
  } else {
    drawLoopBackdrop(
      ctx, w, h, left, right, top, bottom, x0, x1, y0, y1,
      xOffset, xScale, yOffset, yScale, xUnit, yUnit, traceColor, prevTrace,
    );
  }

  if (curTrace) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    ctx.strokeStyle = ctx.fillStyle = traceColor;
    ctx.lineWidth = 1.7;
    ctx.lineJoin = "round";
    strokeLoopTrace(ctx, curTrace, xOffset, xScale, yOffset, yScale);
    ctx.restore();
  }
}

function formatLimitPair(minVal, maxVal, digits = 0) {
  const fmt = (num) => (digits ? Number(num).toFixed(digits) : String(Math.round(num)));
  if (minVal !== undefined && maxVal !== undefined) return `${fmt(minVal)}–${fmt(maxVal)}`;
  if (maxVal !== undefined) return `≤${fmt(maxVal)}`;
  if (minVal !== undefined) return `≥${fmt(minVal)}`;
  return "";
}

function ecgGain(range) {
  const gain = ECG_DEFAULT_SPAN_MV / (range[1] - range[0]);
  return gain >= 0.95 ? `×${Math.round(gain)}` : `×${Number(gain.toFixed(2))}`;
}

function makeChip(className, text, title = "") {
  const chip = document.createElement("span");
  chip.className = className;
  chip.textContent = text;
  if (title) chip.title = title;
  return chip;
}

export class Monitor {
  constructor(info) {
    this.clockStart = info.clock_start ?? null;
    this.time = 0;
    this.dirty = false;
    this.frame = null;
    this.sweeps = {};
    this.sampleInterval = info.sample_interval;
    this.setLines(info.arterial_line, Boolean(info.central_line));

    const p = info.patient;
    const sexTag = p.sex === "female" ? "F" : "M";
    const parts = [];
    if (p.height) parts.push(`BMI ${(p.weight / ((p.height / 100) ** 2)).toFixed(1)}`);
    parts.push(...formatPatientConditions(p, { compact: true }));
    document.getElementById("session-patient-summary").textContent = `${Math.round(p.age)}y ${sexTag} · ${Number(p.weight.toFixed(1))} kg`;
    document.getElementById("session-patient-details").textContent = parts.join(" · ");

    this.populateLimits(info.alarm_thresholds ?? {});

    this.fields = {};
    for (const el of document.querySelectorAll(".monitor output")) this.fields[el.id] = el;
    // Fluid balance is shown in the Circulation tab, outside the monitor.
    for (const id of ["v-spo2-unit", "v-rr-title", "v-io", "v-net", "v-st-title", "v-art-zero"]) this.fields[id] = document.getElementById(id);
    this.set("v-art-zero", "");
    this.bisBars = { sqi: document.getElementById("v-bis-sqi"), emg: document.getElementById("v-bis-emg") };
    this._bisFill = { sqi: "", emg: "" };
    this._lastNibpStatusKey = null;
    this._lastNibpStatus = "";
    this.alarmBoxes = [...document.querySelectorAll(".monitor [data-alarm]")];
    this.alarmBanner = document.getElementById("alarm-banner");
    this.alarmBannerText = document.getElementById("alarm-banner-text");
    this.alarmBannerInop = document.getElementById("alarm-banner-inop");
    this._alarmTimers = new Map();
    this._alarmMessages = [];
    this.bannerObserver = new ResizeObserver(() => this.renderAlarmChips());
    if (this.alarmBanner) this.bannerObserver.observe(this.alarmBanner);
    this.measureNibpBtn = document.getElementById("measure-nibp");
    this.leadButton = document.getElementById("ecg-lead");
    this.ecgScale = document.getElementById("ecg-scale");
    this.setLead(info.ecg_lead ?? "II");
    if (this.sweeps.ecg) {
      this.sweeps.ecg.onScale = (range) => this.showEcgScale(range);
      this.showEcgScale(this.sweeps.ecg.range);
    }
    this.loops = new Loops(() => this.requestDraw());
    this.nmb = new NeuromuscularDisplay();
    this.requestDraw();
  }

  // Lines can be placed or removed during a session.
  setLines(arterial, central) {
    if (arterial === this.arterialLine && central === this.centralLine) return;
    this.arterialLine = arterial;
    this.centralLine = central;
    document.getElementById("art-lane").hidden = !arterial;
    document.getElementById("cvp-lane").hidden = !central;
    for (const selector of [".monitor-body", ".machine-body"]) {
      const body = document.querySelector(selector);
      const lanes = [...body.querySelectorAll(".monitor-lane")].filter((lane) => !lane.hidden);
      lanes.forEach((lane, index) => lane.style.setProperty("--lane", index + 1));
      body.style.setProperty("--lane-count", lanes.length);
      if (selector === ".monitor-body") body.parentElement.style.setProperty("--patient-rows", `${lanes.length}fr`);
    }
    const rootStyle = getComputedStyle(document.documentElement);
    for (const container of document.querySelectorAll(".wave")) {
      const name = container.dataset.wave;
      container.hidden = (name === "art" && !arterial) || (name === "cvp" && !central);
      if (container.hidden) {
        this.sweeps[name]?.destroy();
        delete this.sweeps[name];
      } else if (!this.sweeps[name]) {
        this.sweeps[name] = new Sweep(container, CHANNELS[name], this.sampleInterval, rootStyle);
        // A new trace joins the cardiac sweep where the others are.
        if (name !== "ecg" && CHANNELS[name].seconds === CHANNELS.ecg.seconds) {
          this.sweeps[name].writeIndex = this.sweeps.ecg?.writeIndex ?? 0;
        }
      }
    }
    this.sweepNames = Object.keys(this.sweeps);
    // The MAP alarm follows the arterial line when there is one, otherwise the cuff.
    document.getElementById("n-nibp").dataset.alarm = arterial ? "" : "MAP";
    document.querySelector("#n-art").dataset.alarm = arterial ? "MAP" : "";
    this._lastAlarmKey = null;
    this.onLinesChanged?.();
  }

  setLead(lead) {
    this.lead = lead;
    setText(this.leadButton, `ECG ${lead}`);
    this.leadButton.setAttribute("aria-label", `ECG lead ${lead}, switch lead`);
    this.set("v-st-title", `ST-${lead}`);
  }

  // Gain is shown only when auto-scaling has changed it; the calibration pulse shows 1 mV.
  showEcgScale(range) {
    const gain = ecgGain(range);
    setText(this.ecgScale, gain === "×1" ? "25 mm/s" : `25 mm/s · ${gain}`);
  }

  populateLimits(t) {
    const entries = [
      ["lim-hr", formatLimitPair(t.HR_min, t.HR_max)],
      ["lim-st", t.ST_max !== undefined ? `≤${(t.ST_max * 10).toFixed(1)}` : ""],
      ["lim-map", formatLimitPair(t.MAP_min, t.MAP_max)],
      ["lim-nibp-map", formatLimitPair(t.MAP_min, t.MAP_max)],
      ["lim-spo2", formatLimitPair(t.SpO2_min, t.SpO2_max)],
      ["lim-etco2", formatLimitPair(t.EtCO2_min, t.EtCO2_max)],
      ["lim-rr", formatLimitPair(t.RR_min, undefined)],
      ["lim-ppeak", formatLimitPair(undefined, t.Ppeak_max)],
      ["lim-vte", t.VTe_min !== undefined ? `≥${Math.round(t.VTe_min)}%` : ""],
      ["lim-mv", formatLimitPair(t.MV_min, undefined, 1)],
      ["lim-fio2", t.FiO2_min !== undefined ? `≥${Math.round(t.FiO2_min)}` : ""],
      ["lim-bis", formatLimitPair(t.BIS_min, t.BIS_max)],
      ["lim-temp", formatLimitPair(t.Temp_min, t.Temp_max, 1)],
    ];
    for (const [id, text] of entries) {
      const el = document.getElementById(id);
      if (el) setText(el, text);
    }
  }

  destroy() {
    if (this.frame !== null) cancelAnimationFrame(this.frame);
    this.frame = null;
    this.loops.destroy();
    this.bannerObserver.disconnect();
    for (const name of this.sweepNames) this.sweeps[name].destroy();
  }

  update(snap) {
    const waves = snap.waves;
    this.time = snap.time;
    const lines = snap.controls?.lines;
    if (lines) {
      this.setLines(lines.arterial, lines.central);
      this.set("v-art-zero", lines.arterial && lines.arterial_zero === "brain" ? "Brain" : "");
    }
    if (this.sweeps.ecg) this.sweeps.ecg.pacerDetect = (snap.controls?.pacemaker?.mode ?? "off") !== "off";
    if (waves.ecg.length) {
      for (const name of this.sweepNames) this.sweeps[name].write(waves[name] ?? []);
      this.dirty = true;
    }
    this.loops.update(snap.loop);
    this.updateNumerics(snap.vitals);
    this.nmb.update(snap.nmb, snap.time, snap.ended);
    const nibpDisabled = snap.ended || snap.vitals.nibp_cuff !== null;
    if (this.measureNibpBtn && this.measureNibpBtn.disabled !== nibpDisabled) {
      this.measureNibpBtn.disabled = nibpDisabled;
    }
    this.updateAlarms(snap.alarms, snap.controls, snap.ended, snap.vitals);
    if (this.dirty || this.loops.dirty) this.requestDraw();
  }

  requestDraw() {
    if (this.frame !== null) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = null;
      this.render();
    });
  }

  render() {
    if (this.dirty) {
      for (const name of this.sweepNames) this.sweeps[name].draw();
      this.dirty = false;
    }
    if (this.loops.dirty) {
      this.loops.draw();
      this.loops.dirty = false;
    }
  }

  set(id, text) {
    if (this.fields[id]) setText(this.fields[id], text);
  }

  // Pressures fill their tile, so readings like 200/110 need a smaller size.
  setPressure(id, [systolic, diastolic]) {
    const text = `${whole(systolic)}/${whole(diastolic)}`;
    this.set(id, text);
    this.fields[id]?.classList.toggle("long", text.length > 6);
  }

  nibpStatus(v) {
    if (v.nibp_cuff !== null && v.nibp_cuff !== undefined) return `Cuff ${whole(v.nibp_cuff)}`;
    const parts = [];
    if (v.nibp_age === null || v.nibp_age === undefined) {
      parts.push("No reading");
    } else {
      const taken = this.clockStart === null ? `${minutesSeconds(v.nibp_age)} ago` : clockTime(this.clockStart, this.time - v.nibp_age);
      parts.push(v.nibp_failed ? `Failed ${taken}` : taken);
    }
    if (v.nibp_next !== null && v.nibp_next !== undefined) parts.push(`next ${minutesSeconds(v.nibp_next)}`);
    // Reading time over countdown, two short lines in the top-right header of the NIBP tile.
    return parts.join("\n");
  }

  updateNumerics(v) {
    this.set("v-hr", whole(v.hr));
    this.set("v-rhythm", v.rhythm ?? "");
    if (v.st_depression_mv === null || v.st_depression_mv === undefined) {
      this.set("v-st", "--");
    } else {
      const stMm = v.st_depression_mv * 10;
      this.set("v-st", stMm >= 0.05 ? `−${stMm.toFixed(1)}` : "0.0");
    }
    this.set("v-spo2", whole(v.spo2));
    this.set("v-spo2-unit", v.spo2 === null ? "No signal" : "%");
    this.set("v-pr", whole(v.pr));
    this.set("v-pi", v.pi === null || v.pi === undefined ? "--" : v.pi.toFixed(v.pi < 10 ? 1 : 0));
    if (this.arterialLine) {
      this.setPressure("v-art", v.art);
      this.set("v-art-map", whole(v.art[2]));
    }
    if (this.centralLine) this.set("v-cvp", whole(v.cvp));
    if (v.nibp === null) {
      this.set("v-nibp", "--/--");
      this.set("v-nibp-map", "(--)");
    } else {
      this.setPressure("v-nibp", v.nibp);
      this.set("v-nibp-map", `(${whole(v.nibp[2])})`);
    }
    const nibpKey = v.nibp_cuff !== null && v.nibp_cuff !== undefined
      ? `c:${Math.round(v.nibp_cuff)}`
      : `${v.nibp_age ?? ""}|${v.nibp_failed ? 1 : 0}|${v.nibp_next ?? ""}|${this.clockStart === null ? "" : Math.floor(this.time - (v.nibp_age ?? 0))}`;
    if (nibpKey !== this._lastNibpStatusKey) {
      this._lastNibpStatusKey = nibpKey;
      this._lastNibpStatus = this.nibpStatus(v);
    }
    this.set("v-nibp-status", this._lastNibpStatus);
    this.set("v-etco2", whole(v.etco2));
    this.set("v-fico2", whole(v.fi_co2));
    this.set("v-rr", whole(v.rr));
    this.set("v-rr-title", v.rr_source === "impedance" ? "RR imp" : "RR");
    this.set("v-bis", whole(v.bis));
    this.set("v-bis-sr", v.bis === null ? "--" : whole(v.bis_sr));
    const bisValid = v.bis !== null && v.bis !== undefined;
    const sqiFill = `${Math.round(Math.min(1, Math.max(0, !bisValid || v.bis_sqi === null || v.bis_sqi === undefined ? 0 : v.bis_sqi / 100)) * 100)}%`;
    if (this._bisFill.sqi !== sqiFill) {
      this._bisFill.sqi = sqiFill;
      this.bisBars.sqi.style.setProperty("--fill", sqiFill);
    }
    const emgFill = `${Math.round(Math.min(1, Math.max(0, !bisValid || v.bis_emg === null || v.bis_emg === undefined ? 0 : (v.bis_emg - 30) / 25)) * 100)}%`;
    if (this._bisFill.emg !== emgFill) {
      this._bisFill.emg = emgFill;
      this.bisBars.emg.style.setProperty("--fill", emgFill);
    }
    this.set("v-temp", fixed(v.temp, 1));

    if (Number.isFinite(v.net_fluid)) {
      const roundedNet = Math.round(v.net_fluid);
      this.set("v-net", `${roundedNet >= 0 ? "+" : "−"}${Math.abs(roundedNet)} mL`);
    } else {
      this.set("v-net", "-- mL");
    }
    this.set("v-io",
      `IV\u00a0${fixed(v.fluid_in, 0)} · Blood\u00a0${fixed(v.blood_in, 0)} · Urine\u00a0${fixed(v.urine_out, 0)} · Loss\u00a0${fixed(v.blood_out, 0)}\u00a0mL`);

    this.set("v-ppeak", whole(v.ppeak));
    this.set("v-pplat", whole(v.pplat));
    this.set("v-peep", whole(v.peep));
    this.set("v-pmean", whole(v.pmean));
    this.set("v-vte", whole(v.vte));
    this.set("v-mv", fixed(v.mv, 1));
    this.set("v-cdyn", whole(v.cdyn));
    this.set("v-fio2", whole(v.fio2));
    this.set("v-eto2", whole(v.eto2));
    this.set("v-fi-n2o", whole(v.fi_n2o));
    this.set("v-et-n2o", whole(v.et_n2o));
    this.set("v-fi-sevo", fixed(v.fi_sevo, 1));
    this.set("v-et-sevo", fixed(v.et_sevo, 1));
    this.set("v-mac", fixed(v.et_mac, 1));
  }

  updateAlarms(alarms, controls = null, ended = false, vitals = null) {
    const { messages, tiles, severity } = describeAlarms(alarms, { controls, vitals, arterialLine: this.arterialLine });
    let alarmKey = `${ended ? 1 : 0}|${severity}`;
    for (const message of messages) alarmKey += `|${message.key}:${message.text}`;
    for (const [name, tile] of tiles) alarmKey += `|${name}:${tile.side}:${tile.critical ? 1 : 0}:${tile.inop ? 1 : 0}`;
    if (alarmKey === this._lastAlarmKey) {
      // A ticking timer updates in place so the live region does not re-announce the alarm.
      if (this._alarmTimers.size > 0) {
        for (const message of messages) {
          const timer = this._alarmTimers.get(message.key);
          if (timer) setText(timer, ` ${message.timer}`);
        }
        if (this.alarmBanner) {
          const nextTitle = messages.map(messageLabel).join(" · ");
          if (this.alarmBanner.title !== nextTitle) this.alarmBanner.title = nextTitle;
        }
      }
      return;
    }
    this._lastAlarmKey = alarmKey;

    for (const box of this.alarmBoxes) {
      const tile = box.dataset.alarm ? tiles.get(box.dataset.alarm) : undefined;
      const flagged = Boolean(tile && !tile.inop);
      box.classList?.toggle("alarm-low", flagged && !tile.critical && tile.side === "low");
      box.classList?.toggle("alarm-high", flagged && tile.side === "high");
      box.classList?.toggle("alarm-critical", Boolean(tile?.critical));
      box.classList?.toggle("alarm-inop", Boolean(tile?.inop));
    }

    if (!this.alarmBanner || !this.alarmBannerText) return;
    const nextTitle = messages.map(messageLabel).join(" · ");
    if (this.alarmBanner.title !== nextTitle) this.alarmBanner.title = nextTitle;
    const nextSeverity = messages.length ? severity : ended ? "ended" : "normal";
    if (this.alarmBanner.dataset.severity !== nextSeverity) this.alarmBanner.dataset.severity = nextSeverity;
    this._alarmMessages = messages;
    this._alarmEnded = ended;
    this.renderAlarmChips();
  }

  // Show as many alarms as the banner has room for, then count the rest.
  renderAlarmChips() {
    const patient = this._alarmMessages.filter((message) => !message.technical);
    const technical = this._alarmMessages.filter((message) => message.technical);
    if (!this._alarmMessages.length) {
      this.alarmBannerText.replaceChildren(...(this._alarmEnded ? [makeChip("alarm-ended", "Session ended")] : []));
      this.alarmBannerInop.replaceChildren();
      return;
    }
    let patientCount = patient.length;
    let technicalCount = technical.length;
    const render = () => {
      this._alarmTimers.clear();
      this.renderChips(this.alarmBannerText, patient, patientCount);
      this.renderChips(this.alarmBannerInop, technical, technicalCount);
    };
    delete this.alarmBanner.dataset.tight;
    render();
    while (this.alarmBanner.scrollWidth > this.alarmBanner.clientWidth && (patientCount > 1 || technicalCount > 1)) {
      if (patientCount > 2 || technicalCount <= 1) patientCount--;
      else technicalCount--;
      render();
    }
    // One alarm of each kind may still be too wide on a narrow monitor, so their text shortens.
    if (this.alarmBanner.scrollWidth > this.alarmBanner.clientWidth) this.alarmBanner.dataset.tight = "true";
  }

  renderChips(container, list, limit) {
    const chips = list.slice(0, limit).map((message) => {
      const chip = makeChip("alarm-msg", message.text);
      chip.dataset.priority = message.priority;
      chip.append(makeChip("sr-only", `, ${PRIORITY_NAMES[message.priority]}`));
      if (message.timer) {
        // The timer stays out of the live region so it is not announced every second.
        const timer = makeChip("alarm-timer", ` ${message.timer}`);
        timer.setAttribute("aria-hidden", "true");
        chip.append(timer);
        this._alarmTimers.set(message.key, timer);
      }
      return chip;
    });
    const hidden = list.slice(limit);
    if (hidden.length) {
      const more = makeChip("alarm-more", `+${hidden.length}`, hidden.map(messageLabel).join(" · "));
      more.setAttribute("aria-label", `${hidden.length} more ${hidden.length === 1 ? "alarm" : "alarms"}`);
      chips.push(more);
    }
    container.replaceChildren(...chips);
  }
}
