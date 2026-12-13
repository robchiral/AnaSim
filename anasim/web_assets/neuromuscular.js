import { $, setText } from "./display.js";

export class NeuromuscularDisplay {
  constructor() {
    this.lastBarKey = null;
    this.lastPtcMode = null;
  }

  update(nmb, time, ended) {
    const reading = nmb.reading;
    const single = nmb.mode === "single";
    const ptc = nmb.mode === "ptc";
    let title = single ? "T1 / baseline" : ptc ? "PTC" : "TOF";
    let value = "--", detail = "", quality = "";
    if (reading) {
      if (single) {
        value = reading.t1 === null ? "--" : `${Math.round(reading.t1)}%`;
        if (reading.t1 === null) detail = "Baseline unavailable";
      } else if (ptc) {
        title = "PTC";
        value = `${reading.count}/15`;
        detail = reading.count === 0 ? "Intense block" : reading.count < 15 ? "Deep block" : "TOF detectable";
      } else if (reading.ratio === null || reading.low_signal) {
        title = "TOF count";
        value = `${reading.count}/4`;
        if (reading.low_signal) {
          detail = "Low signal";
          quality = "low";
        }
      } else {
        title = "TOF ratio";
        value = `${Math.floor(reading.ratio)}%`;
        const t1Floor = reading.t1 !== null ? Math.floor(reading.t1) : null;
        const t1Depressed = t1Floor !== null && t1Floor < 90;
        if (t1Depressed) detail = `T1 ${t1Floor}%`;
        quality = reading.ratio >= 90 && !t1Depressed ? "recovered" : "";
      }
    }
    setText($("nmb-title"), title);
    setText($("nmb-value"), value);
    setText($("nmb-detail"), detail);
    // Automatic readings are at most one interval old, so show the countdown instead.
    const stimulation = single ? "Stimulating" : ptc ? "PTC stimulating" : `Pulse ${nmb.pulses}/4`;
    setText($("nmb-status"), nmb.measuring ? stimulation :
      nmb.next !== null ? `Next ${Math.ceil(nmb.next)} s` :
      reading ? `${Math.floor(Math.max(0, time - reading.time))} s ago` : "");
    const resultEl = $("nmb-result");
    if (resultEl.dataset.quality !== quality) resultEl.dataset.quality = quality;
    const modeEl = $("nmb-mode");
    if (modeEl.value !== nmb.mode) modeEl.value = nmb.mode;
    const modeDisabled = ended || nmb.measuring;
    if (modeEl.disabled !== modeDisabled) modeEl.disabled = modeDisabled;
    const repeatEl = $("nmb-repeat");
    const repeatStr = String(nmb.repeat);
    if (repeatEl.value !== repeatStr) repeatEl.value = repeatStr;
    if (repeatEl.disabled !== ended) repeatEl.disabled = ended;
    if (this.lastPtcMode !== ptc) {
      this.lastPtcMode = ptc;
      for (const opt of repeatEl.options ?? []) {
        const interval = Number(opt.value);
        const optDisabled = ptc && interval > 0 && interval < 60;
        if (opt.disabled !== optDisabled) opt.disabled = optDisabled;
      }
    }
    const measureEl = $("nmb-measure");
    const measureDisabled = ended || nmb.measuring || nmb.wait > 0;
    if (measureEl.disabled !== measureDisabled) measureEl.disabled = measureDisabled;

    const reference = nmb.baseline ?? 1;
    const barKey = !reading || ptc
      ? "hidden"
      : `${nmb.mode}|${reference}|${nmb.baseline === null}|${reading.responses.join(",")}`;
    if (barKey !== this.lastBarKey) {
      this.lastBarKey = barKey;
      const bars = $("nmb-bars");
      bars.hidden = !reading || ptc;
      for (let i = 0; i < 4; i++) {
        const bar = $(`nmb-t${i + 1}`);
        bar.hidden = single && i > 0;
        const amplitude = reading?.responses[i] ?? 0;
        bar.style.setProperty("--height", `${Math.min(100, 100 * amplitude / reference)}%`);
      }
      if (reading) {
        const scale = nmb.baseline === null ? "% of model maximum" : "% of baseline";
        bars.setAttribute("aria-label", reading.responses.map(
          (response, index) => `T${index + 1} ${Math.round(100 * response / reference)}${scale}`,
        ).join(", "));
      }
    }
  }
}
