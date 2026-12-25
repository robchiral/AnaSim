export const $ = (id) => document.getElementById(id);

// Replacing a button's text node mid-press makes Safari drop the click.
export function setText(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

export function setHidden(element, hidden) {
  const val = Boolean(hidden);
  if (element && element.hidden !== val) element.hidden = val;
}

export function minutesSeconds(seconds) {
  if (!Number.isFinite(seconds)) return "--:--";
  const total = Math.max(0, Math.floor(seconds));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

// Simulated time of day (HH:MM): the session's wall-clock start plus elapsed simulation time.
export function clockTime(startEpochS, simSeconds) {
  if (!Number.isFinite(startEpochS) || !Number.isFinite(simSeconds)) return "--:--";
  const date = new Date((startEpochS + simSeconds) * 1000);
  return `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
}

export function formatPatientConditions(p, { compact = false } = {}) {
  const parts = [];
  if (p.renal_status !== "Normal") {
    parts.push(compact ? `${p.renal_status.toLowerCase()} renal` : `${p.renal_status} renal impairment`);
  }
  if (compact && p.creatinine_clearance_ml_min != null) {
    parts.push(`CrCl ${Math.round(p.creatinine_clearance_ml_min)}`);
  }
  if (p.hepatic_status !== "Normal") {
    parts.push(compact ? `${p.hepatic_status.toLowerCase()} hepatic` : `${p.hepatic_status} hepatic impairment`);
  }
  if (p.coronary_flow_reserve < 5) parts.push(compact ? "CAD" : "Coronary disease");
  if (p.heart_failure !== "none") parts.push(p.heart_failure === "hfref" ? "HFrEF" : "HFpEF");
  if (p.aortic_stenosis) parts.push(compact ? "AS" : "Severe AS");
  if (p.pulmonary_hypertension) parts.push(compact ? "PH" : "Chronic PH");
  if (p.chronic_acei_arb) parts.push(compact ? "ACEi/ARB" : "Chronic ACEi/ARB");
  if (p.chronic_beta_blocker) parts.push(compact ? "BB" : "Chronic beta-blocker");
  if (p.copd_severity > 0) parts.push("COPD");
  if (p.type2_diabetes) parts.push(compact ? "T2D" : "Type 2 diabetes");
  const defaultBg = p.type2_diabetes ? 150 : 90;
  if (p.baseline_glucose != null) {
    if (compact) {
      if (Math.round(p.baseline_glucose) !== defaultBg) parts.push(`BG ${Math.round(p.baseline_glucose)}`);
    } else if (Math.abs(p.baseline_glucose - defaultBg) > 0.5) {
      parts.push(`BG ${Math.round(p.baseline_glucose)} mg/dL`);
    }
  }
  if (compact && p.surgical_site !== "other") {
    parts.push(`${p.surgical_site === "upper_abdominal" ? "upper" : "lower"} abd`);
  }
  if (p.gestational_age_weeks > 0) {
    parts.push(compact ? `G ${p.gestational_age_weeks} wk` : `${p.gestational_age_weeks} wk pregnant`);
  }
  return parts;
}
