// Case briefing, actions, hints, and debrief.
import { $, formatPatientConditions, minutesSeconds, setHidden, setText } from "./display.js";

function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function pairs(rows, className) {
  const list = node("dl", undefined, className);
  for (const [term, detail] of rows) list.append(node("dt", term), node("dd", detail));
  return list;
}

function patientReportLine(info) {
  if (!info?.patient) return "";
  const p = info.patient;
  const sex = p.sex === "female" ? "Female" : "Male";
  const parts = [`${Math.round(p.age)}y ${sex}`, `${Number(p.weight.toFixed(1))} kg`];
  if (p.height) {
    const bmi = p.weight / ((p.height / 100) ** 2);
    parts.push(`${Math.round(p.height)} cm (BMI ${bmi.toFixed(1)})`);
  }
  parts.push(...formatPatientConditions(p, { compact: false }));
  if (info.version) parts.push(`AnaSim ${info.version}`);
  return parts.join(" · ");
}

function actionsEqual(prev, next) {
  if (!prev || prev.length !== next.length) return false;
  for (let i = 0; i < next.length; i++) {
    const a = prev[i];
    const b = next[i];
    if (a.id !== b.id || a.label !== b.label || a.enabled !== b.enabled) return false;
  }
  return true;
}

export class CasePanel {
  constructor(send, newSession, info = null) {
    this.send = send;
    this.info = info;
    this.renderedActions = null;
    this.reviewRendered = false;
    this.frozen = false;
    this.disabledControls = new Map();
    this.listeners = new AbortController();
    this.elGuide = $("case-guide");
    this.elNavigation = $("case-navigation");
    this.elBriefing = $("case-briefing");
    this.elObservation = $("case-observation");
    this.elHint = $("case-hint");
    this.elHintText = $("case-hint-text");
    this.elEnd = $("case-end");
    this.elReview = $("case-review");
    this.elCount = $("scenario-count");
    this.elActions = $("case-actions");
    this.elPanel = $("scenario");
    this.elCollapse = $("case-collapse");
    this.stepIndex = null;
    this.setCollapsed(false);
    this.elCollapse.onclick = () => this.setCollapsed(!this.collapsed);
    this.elReviewDialog = $("case-review-dialog");
    this.elReviewContent = $("case-review-content");
    let restoreTimeline = null;
    window.addEventListener("beforeprint", () => {
      if (!this.elReviewDialog.open) return;
      const timeline = this.elReviewContent.querySelector(".case-timeline");
      if (timeline && !timeline.open) {
        timeline.open = true;
        restoreTimeline = timeline;
      }
    }, { signal: this.listeners.signal });
    window.addEventListener("afterprint", () => {
      if (restoreTimeline) {
        restoreTimeline.open = false;
        restoreTimeline = null;
      }
    }, { signal: this.listeners.signal });
    this.elReviewDialog.close();
    this.elHint.onclick = () => send("case_hint");
    this.elEnd.onclick = () => send("case_finish");
    this.elReview.onclick = () => this.elReviewDialog.showModal();
    $("case-review-close").onclick = () => this.elReviewDialog.close();
    $("case-review-print").onclick = () => window.print();
    $("case-new-session").onclick = () => { this.elReviewDialog.close(); newSession(); };
  }

  destroy() {
    this.listeners.abort();
    this.elReviewDialog.close();
    const monitorEl = document.querySelector?.(".monitor");
    if (monitorEl?.dataset) delete monitorEl.dataset.caseFrozen;
    for (const [control, disabled] of this.disabledControls) {
      if (control.dataset) delete control.dataset.caseFrozen;
      control.disabled = disabled;
    }
    this.disabledControls.clear();
    this.frozen = false;
  }

  setCollapsed(collapsed) {
    this.collapsed = collapsed;
    if (collapsed) this.elPanel.dataset.collapsed = "true";
    else delete this.elPanel.dataset.collapsed;
    this.elCollapse.setAttribute("aria-expanded", String(!collapsed));
  }

  freezeControls() {
    setHidden($("clinical-feedback"), true);
    if (this.frozen) return;
    this.frozen = true;
    const limitsDialog = $("limits-dialog");
    if (limitsDialog?.open) limitsDialog.close();
    const monitorEl = document.querySelector?.(".monitor");
    if (monitorEl?.dataset) monitorEl.dataset.caseFrozen = "true";
    for (const control of document.querySelectorAll('[data-panel] :is(input, select, button), #case-actions button, #case-hint, #case-end, #step-next, #nmb-measure, #nmb-mode, #nmb-repeat, #measure-nibp, #c-nibp-interval, #ecg-lead, .speed-preset, #run, #record')) {
      if (!this.disabledControls.has(control)) {
        this.disabledControls.set(control, control.dataset?.actionBusy === "true" ? false : control.disabled);
      }
      if (control.dataset) control.dataset.caseFrozen = "true";
      control.disabled = true;
    }
  }

  update(state) {
    const independent = state.mode === "independent";
    // A new step always opens with its instructions showing.
    if (state.index !== this.stepIndex) {
      this.stepIndex = state.index;
      this.setCollapsed(false);
    }
    setHidden(this.elCollapse, state.complete);
    setHidden(this.elGuide, independent || state.complete);
    setHidden(this.elNavigation, independent || state.complete);
    setHidden(this.elBriefing, !independent || state.complete);
    setText(this.elBriefing, state.briefing);
    const observation = state.observations.at(-1);
    const cue = observation?.text ?? "";
    setHidden(this.elObservation, !cue || state.complete);
    setText(this.elObservation, cue);
    setHidden(this.elHint, !independent || state.complete);
    setHidden(this.elHintText, !state.hint || state.complete);
    setText(this.elHintText, state.hint ?? "");
    setHidden(this.elEnd, state.complete);
    setHidden(this.elReview, !state.complete);
    if (independent || state.complete) setText(this.elCount, state.complete ? "Case complete" : "Independent");
    if (!actionsEqual(this.renderedActions, state.actions)) {
      this.renderedActions = state.actions.map((a) => ({ id: a.id, label: a.label, enabled: a.enabled }));
      this.elActions.replaceChildren(...state.actions.map((action) => {
        const button = node("button", action.label, "btn outlined small");
        button.type = "button";
        button.disabled = this.frozen || !action.enabled;
        button.onclick = async () => {
          if (this.frozen || button.disabled) return;
          button.disabled = true;
          if (await this.send("case_action", { action: action.id }) === undefined && !this.frozen) {
            button.disabled = false;
          }
        };
        return button;
      }));
    }
    setHidden(this.elActions, state.complete);
    if (state.complete) {
      this.freezeControls();
      if (!this.reviewRendered) {
        this.reviewRendered = true;
        this.renderReview(state.debrief);
        this.elReviewDialog.showModal();
      }
    }
  }

  renderReview(report) {
    const independent = report.mode === "independent";
    const hints = `${report.hints_used} ${report.hints_used === 1 ? "hint" : "hints"} used`;
    setText($("case-review-title"), report.name);
    setText($("case-review-summary"), [
      independent ? "Independent" : "Guided",
      minutesSeconds(report.duration),
      ...(independent ? [hints] : []),
    ].join(" · "));
    setText($("case-review-patient"), patientReportLine(this.info));

    const content = [];
    if (report.reason === "cardiac_arrest") {
      content.push(node("p", "The case ended at irreversible cardiac arrest.", "case-arrest-banner"));
    } else if (report.reason === "time_limit") {
      content.push(node("p", "The case ended at the 12-hour simulation limit.", "case-arrest-banner"));
    }

    const { physiology } = report;
    const summaryStrip = node("dl", undefined, "case-summary-strip");
    const metrics = [
      ["Lowest MAP", `${physiology.lowest_map} mmHg`, physiology.lowest_map < 65],
      ["Lowest SaO₂", `${physiology.lowest_spo2}%`, physiology.lowest_spo2 < 90],
      ["MAP < 65 / pulseless", minutesSeconds(physiology.hypotension_s), physiology.hypotension_s > 0],
      ["SaO₂ < 90%", minutesSeconds(physiology.hypoxemia_s), physiology.hypoxemia_s > 0],
    ];
    for (const [label, value, flagged] of metrics) {
      const cell = node("div", undefined, flagged ? "is-flagged" : undefined);
      cell.append(node("dt", label), node("dd", value));
      summaryStrip.append(cell);
    }
    content.push(summaryStrip);

    const outcomes = node("section");
    const outcomeList = node("ul", undefined, "case-outcomes");
    for (const outcome of report.outcomes) {
      const item = node("li", undefined, "case-outcome-row");
      const statusText = outcome.achieved ? "Met" : (outcome.exempt ? "Exempt" : "Not met");
      const statusClass = outcome.achieved ? "is-met" : (outcome.exempt ? "is-exempt" : "is-missed");
      const result = node("span", statusText, `outcome-status ${statusClass}`);
      item.append(node("span", outcome.label), result);
      outcomeList.append(item);
    }
    outcomes.append(node("h3", "Outcomes"), outcomeList);
    content.push(outcomes);

    const safety = node("section");
    safety.append(node("h3", "Safety events"));
    if (report.safety_events.length) {
      const box = node("div", undefined, "case-safety-box");
      box.append(pairs(report.safety_events.map((event) => [minutesSeconds(event.time), event.text]), "case-log case-safety"));
      safety.append(box);
    } else {
      safety.append(node("p", "No critical unsafe actions recorded.", "case-ok-note"));
    }
    content.push(safety);

    if (report.learning_points.length) {
      const review = node("section");
      const points = node("ul", undefined, "case-review-points");
      for (const point of report.learning_points) points.append(node("li", point));
      review.append(node("h3", "Clinical review"), points);
      content.push(review);
    }

    const timeline = node("details", undefined, "case-timeline");
    timeline.append(node("summary", `Action timeline (${report.timeline.length} events)`));
    timeline.append(pairs(report.timeline.map((entry) => [minutesSeconds(entry.time), entry.text]), "case-log"));
    content.push(timeline);

    $("case-review-content").replaceChildren(...content);
  }
}
