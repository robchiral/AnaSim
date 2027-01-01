"""Heparin-protamine anticoagulation, ACT, heparin rebound, protamine reactions, and dilutional hemostasis."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from anasim.core.utils import (
    advance_arterial_lag,
    clamp,
    clamp01,
    clamp_finite,
    commit_arterial_step,
    hill_function,
)
from anasim.patient.pk_models import HeparinPK, ProtaminePK

from .embolism import THROMBOLYSIS_BLEED_MULTIPLIER

# Stoichiometry: 1 mg protamine neutralizes ~100 U unfractionated heparin in plasma.
HEPARIN_UNITS_PER_MG_PROTAMINE = 100.0
BASELINE_ACT_S = 120.0
MAX_ACT_S = 999.0
ACT_ANALYSIS_TIME_S = 60.0
COAG_PANEL_ANALYSIS_TIME_S = 120.0
ROTEM_PREP_TIME_S = 60.0  # Bedside sample pipetting/cartridge start before trace runs
ROTEM_RUN_DURATION_S = 2700.0  # 45-min viscoelastic run window (CT -> A5 -> A10 -> MCF -> LI30 -> ML)
MAX_ROTEM_CT_S = 1200.0

# Baseline dilutional hemostasis values (Hiippala 1995 major-surgery cohort).
BASELINE_FIBRINOGEN_G_L = 3.2
BASELINE_PLATELETS_10E9_L = 250.0
BASELINE_FACTOR_ACTIVITY_PCT = 100.0
# Hemorrhage-mobilized exchangeable reserve ratios relative to baseline intravascular volume:
# - Splenic platelet pool (~30% of exchangeable body platelets; Aster 1966, Hiippala 1995 slope -0.30).
# - Extravascular/lymphatic fibrinogen (~19%) and proenzyme clotting-factor (~33%) pools
#   calibrated to Hiippala 1995 (fibrinogen <1.0 g/L at 142% CBV; factors <20% at 201-236% CBV;
#   platelets <50 x 10^9/L at 230% CBV).
_FIB_EXTRAVASC_POOL_RATIO = 0.24
_FACTOR_EXTRAVASC_POOL_RATIO = 0.50
_SPLEEN_PLATELET_POOL_RATIO = 0.42


@dataclass(frozen=True, slots=True)
class ACTResult:
    """Point-of-care activated clotting time result."""

    drawn_at: float
    act_s: float

    @property
    def ready_at(self) -> float:
        return self.drawn_at + ACT_ANALYSIS_TIME_S


@dataclass(frozen=True, slots=True)
class CoagPanelResult:
    """Laboratory coagulation panel (INR, Clauss fibrinogen, platelet count)."""

    drawn_at: float
    fibrinogen_g_l: float
    platelets_10e9_l: float
    inr: float
    factor_activity_pct: float

    @property
    def ready_at(self) -> float:
        return self.drawn_at + COAG_PANEL_ANALYSIS_TIME_S


@dataclass(frozen=True, slots=True)
class ROTEMChannelResult:
    """Single rotational thromboelastometry (ROTEM) assay kinetic profile."""

    ct_s: float  # Clotting time to 2 mm (s); MAX_ROTEM_CT_S on flatline
    cft_s: float | None  # Clot formation time 2 -> 20 mm (s); None if MCF <= 20 mm
    alpha_deg: float | None  # Alpha tangent angle (degrees); None on flatline
    a5_mm: float  # Clot amplitude 5 min after CT (mm)
    a10_mm: float  # Clot amplitude 10 min after CT (mm)
    mcf_mm: float  # Maximum clot firmness (mm)
    li30_pct: float | None  # Lysis index 30 min after CT (% of MCF); None on flatline
    ml_pct: float | None  # Maximum lysis by 45 min (% drop from MCF); None on flatline
    tau_s: float | None  # Exponential polymerization time constant (s); None on flatline

    @staticmethod
    def _peak_time_post_for(tau_s: float | None, end_post: float) -> float:
        """Post-CT time (s) when the temogram reaches MCF before lysis descent."""
        t_peak_max = min(1320.0, 600.0 + 0.55 * max(1.0, end_post - 600.0))
        tau = tau_s if tau_s is not None else 225.0
        t_grow = 600.0 + clamp(1.35 * tau, 120.0, 720.0)
        return min(t_grow, t_peak_max)

    @staticmethod
    def _growth_amplitude_at_post(t_post: float, mcf_mm: float, tau_s: float, t_peak: float) -> float:
        """Monotone C1-smooth pre-peak amplitude (mm) for 0 <= t_post <= t_peak."""
        if t_post <= 600.0:
            return 2.0 + (mcf_mm - 2.0) * (1.0 - math.exp(-t_post / tau_s))
        exp600 = math.exp(-600.0 / tau_s)
        a600 = 2.0 + (mcf_mm - 2.0) * (1.0 - exp600)
        dy = max(0.0, mcf_mm - a600)
        if dy <= 1e-12:
            return mcf_mm
        dt_seg = max(1.0, t_peak - 600.0)
        s600 = ((mcf_mm - 2.0) / tau_s) * exp600
        # Fritsch-Carlson tangent clamp keeps the cubic Hermite rise strictly monotone to MCF.
        m0 = min(s600 * dt_seg, 3.0 * dy)
        u = clamp01((t_post - 600.0) / dt_seg)
        u2 = u * u
        u3 = u2 * u
        return clamp(a600 + dy * (3.0 * u2 - 2.0 * u3) + m0 * (u - 2.0 * u2 + u3), a600, mcf_mm)

    def _peak_time_post(self, end_post: float) -> float:
        return self._peak_time_post_for(self.tau_s, end_post)

    def _lysis_env_at(self, t_post: float, t_peak: float, end_post: float) -> float:
        """Monotonic fibrinolysis envelope (1.0 -> ml_frac) for post-peak time t_post."""
        if t_post <= t_peak:
            return 1.0
        li30_frac = clamp01(self.li30_pct / 100.0) if self.li30_pct is not None else 0.98
        ml_frac = min(li30_frac, clamp01(1.0 - self.ml_pct / 100.0) if self.ml_pct is not None else 0.97)
        if end_post > 1800.0:
            # Blend the t_post=1800 knot smoothly from ml_frac toward li30_frac over [1800, 2100]
            # to keep amplitude continuous across ct_s = 900 s (end_post = 1800 s).
            knot_w = clamp01((end_post - 1800.0) / 300.0)
            knot_frac = ml_frac + knot_w * (li30_frac - ml_frac)
            if t_post <= 1800.0:
                u = clamp01((t_post - t_peak) / max(1.0, 1800.0 - t_peak))
                return 1.0 - (1.0 - knot_frac) * (u * u * (3.0 - 2.0 * u))
            u = clamp01((t_post - 1800.0) / max(1.0, end_post - 1800.0))
            return knot_frac - (knot_frac - ml_frac) * (u * u * (3.0 - 2.0 * u))
        u = clamp01((t_post - t_peak) / max(1.0, end_post - t_peak))
        return 1.0 - (1.0 - ml_frac) * (u * u * (3.0 - 2.0 * u))

    def _amplitude_at_post(self, t_post: float, end_post: float) -> float:
        """C1-smooth unimodal temogram amplitude (mm) at post-CT time t_post."""
        if self.mcf_mm < 2.0 or self.tau_s is None or t_post < 0.0:
            return 0.0
        t_peak = self._peak_time_post(end_post)
        if t_post <= t_peak:
            return self._growth_amplitude_at_post(t_post, self.mcf_mm, self.tau_s, t_peak)
        if self.ml_pct is None:
            return self.mcf_mm
        return max(0.0, self.mcf_mm * self._lysis_env_at(t_post, t_peak, end_post))

    def amplitude_at(self, elapsed_run_s: float) -> float:
        """Continuous temogram amplitude (mm) at elapsed_run_s seconds after assay start."""
        if (
            self.mcf_mm < 2.0
            or self.tau_s is None
            or not math.isfinite(elapsed_run_s)
            or elapsed_run_s + 1e-7 < self.ct_s
        ):
            return 0.0
        end_post = max(780.0, ROTEM_RUN_DURATION_S - self.ct_s)
        t_post = max(0.0, min(end_post, elapsed_run_s - self.ct_s))
        return self._amplitude_at_post(t_post, end_post)

    def progress_at(self, elapsed_run_s: float) -> dict[str, float | bool | None]:
        """Time-gated channel metrics available at elapsed_run_s seconds after assay start."""
        if not math.isfinite(elapsed_run_s) or elapsed_run_s + 1e-7 < self.ct_s:
            return {
                "ct_s": None, "cft_s": None, "alpha_deg": None, "a5_mm": None,
                "a10_mm": None, "mcf_mm": None, "ml_pct": None, "complete": False,
            }
        if self.mcf_mm < 2.0 or self.tau_s is None:
            return {
                "ct_s": self.ct_s, "cft_s": None, "alpha_deg": None, "a5_mm": 0.0,
                "a10_mm": 0.0, "mcf_mm": 0.0, "ml_pct": None, "complete": True,
            }
        end_post = max(780.0, ROTEM_RUN_DURATION_S - self.ct_s)
        t_post = max(0.0, min(end_post, elapsed_run_s - self.ct_s))
        cft_val = self.cft_s if (self.cft_s is not None and t_post + 1e-7 >= self.cft_s) else None
        alpha_ready = (
            (self.cft_s is not None and t_post + 1e-7 >= self.cft_s)
            or (self.cft_s is None and t_post + 1e-7 >= 120.0)
        )
        a5_val = self.a5_mm if t_post + 1e-7 >= 300.0 else None
        a10_val = self.a10_mm if t_post + 1e-7 >= 600.0 else None
        t_peak = self._peak_time_post(end_post)
        # Live running peak amplitude updates smoothly once clot starts forming (>=60 s post-CT).
        if t_post + 1e-7 < 60.0:
            mcf_live: float | None = None
        else:
            mcf_live = self._amplitude_at_post(min(t_post, t_peak), end_post)
        if t_post + 1e-7 >= 780.0 and mcf_live and mcf_live > 0.0:
            amp_now = self._amplitude_at_post(t_post, end_post)
            ml_cap = clamp_finite(self.ml_pct, 0.0, 100.0, 0.0) if self.ml_pct is not None else 100.0
            ml_live: float | None = clamp(100.0 * (1.0 - amp_now / mcf_live), 0.0, ml_cap)
        else:
            ml_live = None
        return {
            "ct_s": self.ct_s,
            "cft_s": cft_val,
            "alpha_deg": self.alpha_deg if alpha_ready else None,
            "a5_mm": a5_val,
            "a10_mm": a10_val,
            "mcf_mm": mcf_live,
            "ml_pct": ml_live,
            "complete": elapsed_run_s + 1e-7 >= ROTEM_RUN_DURATION_S,
        }


@dataclass(frozen=True, slots=True)
class ROTEMResult:
    """Point-of-care ROTEM panel (EXTEM, INTEM, HEPTEM, FIBTEM, and APTEM)."""

    drawn_at: float
    extem: ROTEMChannelResult
    intem: ROTEMChannelResult
    heptem: ROTEMChannelResult
    fibtem: ROTEMChannelResult
    aptem: ROTEMChannelResult
    heptem_intem_ct_ratio: float | None

    @property
    def started_at(self) -> float:
        """Time (s) when pipetting finishes and real-time oscillation begins."""
        return self.drawn_at + ROTEM_PREP_TIME_S

    @property
    def ready_at(self) -> float:
        """Time (s) when live streaming trace first appears on the ROTEM screen."""
        return self.started_at

    @property
    def complete_at(self) -> float:
        """Time (s) when the full 45-min viscoelastic run completes."""
        return self.started_at + ROTEM_RUN_DURATION_S

    def progress_at(self, now: float) -> dict[str, object]:
        """Return progressive time-gated ROTEM readings at simulation timestamp now (s)."""
        if not math.isfinite(now) or not math.isfinite(self.started_at):
            return {"status": "preparing", "elapsed_run_s": 0.0}
        elapsed = now - self.started_at
        if elapsed + 1e-7 < 0.0:
            return {"status": "preparing", "elapsed_run_s": 0.0}
        elapsed = max(0.0, elapsed)
        ex = self.extem.progress_at(elapsed)
        inn = self.intem.progress_at(elapsed)
        hep = self.heptem.progress_at(elapsed)
        fib = self.fibtem.progress_at(elapsed)
        ap = self.aptem.progress_at(elapsed)
        hep_ct = hep["ct_s"]
        in_ct = inn["ct_s"]
        if isinstance(hep_ct, float) and isinstance(in_ct, float) and in_ct > 0.0 and self.heptem.mcf_mm >= 2.0:
            ratio: float | None = hep_ct / in_ct
        else:
            ratio = None
        is_complete = elapsed + 1e-7 >= ROTEM_RUN_DURATION_S
        return {
            "status": "complete" if is_complete else "running",
            "elapsed_run_s": ROTEM_RUN_DURATION_S if is_complete else min(ROTEM_RUN_DURATION_S, elapsed),
            "extem": ex,
            "intem": inn,
            "heptem": hep,
            "fibtem": fib,
            "aptem": ap,
            "heptem_intem_ct_ratio": ratio,
        }


@dataclass(slots=True)
class CoagulationState:
    """Live anticoagulation, dilutional hemostasis, and protamine reaction state."""

    heparin_u_ml: float = 0.0  # Free circulating plasma heparin (U/mL)
    protamine_ug_ml: float = 0.0  # Free circulating plasma protamine (mcg/mL = mg/L)
    act_s: float = BASELINE_ACT_S  # Activated clotting time (s)
    protamine_svr_factor: float = 1.0  # Type I systemic vasodilation multiplier (<= 1.0)
    protamine_venous_pool_frac: float = 0.0  # Type I unstressed venous capacitance shift (0-0.18)
    protamine_pvr_factor: float = 1.0  # Pulmonary vascular resistance multiplier (>= 1.0)
    protamine_reaction_active: bool = False  # Catastrophic Type III pulmonary vasoconstriction event
    fibrinogen_g_l: float = BASELINE_FIBRINOGEN_G_L  # Plasma fibrinogen (g/L)
    platelets_10e9_l: float = BASELINE_PLATELETS_10E9_L  # Platelet count (x10^9/L = K/uL)
    factor_activity_pct: float = BASELINE_FACTOR_ACTIVITY_PCT  # Composite clotting factor activity (%)
    txa_plasma_mg_l: float = 0.0  # Circulating tranexamic acid plasma concentration (mg/L; Picetti 2019)
    inr: float = 1.0  # International normalized ratio
    cpb_platelet_dysfunction: float = 0.0  # Reversible CPB platelet dysfunction (0-1; Harker 1980)
    bleeding_multiplier: float = 1.0  # Surgical hemorrhage amplification (>= 1.0)


def _thermal_acid_coag_factors(temp_c: float, ph: float) -> tuple[float, float, float, float]:
    """Dirkmann 2008 (in vitro whole-blood ROTEM, n=10, 30-39 °C, alpha-stat pH 7.01-7.36):
    normothermic acidemia alone causes minimal ROTEM change, while hypothermia and acidemia
    synergistically prolong CT/CFT and impair platelet-dependent MCF (leaving FIBTEM intact).
    Returns (ct_ex_mult, ct_in_mult, tau_mult, plt_elasticity_scale).
    """
    cold = clamp((36.0 - temp_c) / 6.0, 0.0, 2.0) if temp_c < 36.0 else 0.0
    acid = clamp01((7.36 - ph) / 0.36) if ph < 7.36 else 0.0
    if cold <= 0.0 and acid <= 0.0:
        return (1.0, 1.0, 1.0, 1.0)
    synergy = cold * acid
    ct_ex = 1.0 + 0.08 * acid + 0.31 * cold + 0.12 * synergy
    ct_in = 1.0 + 0.03 * acid + 0.25 * cold + 0.05 * synergy
    tau_m = 1.0 + 0.16 * acid + 0.56 * cold + 0.52 * synergy
    plt_s = clamp(1.0 - 0.10 * acid - 0.16 * cold - 0.18 * synergy, 0.25, 1.0)
    return (ct_ex, ct_in, tau_m, plt_s)


def _effective_fibrinolysis(
    raw_lysis: float,
    ph: float,
    temp_c: float,
    txa_mg_l: float,
    *,
    include_basal_acid_lysis: bool,
) -> float:
    """Dirkmann 2013 (in vitro EXTEM, 33 vs 37 °C, pH 6.91-7.38) and Picetti 2019 (TXA):
    severe acidemia (<7.12 -> 6.91) amplifies fibrinolysis, hypothermia (<36.5 -> 33 °C)
    suppresses tPA-evoked lysis (~70-80%), and TXA (EC50 6.8 mg/L) blocks both.
    """
    lysis = clamp01(raw_lysis)
    severe_acid = clamp01((7.12 - ph) / 0.22) if ph < 7.12 else 0.0
    severe_acid_s = severe_acid * severe_acid * (3.0 - 2.0 * severe_acid)
    if lysis <= 0.0 and (not include_basal_acid_lysis or severe_acid_s <= 0.0):
        return 0.0
    cold_lysis_scale = 1.0 - 0.80 * clamp01((36.5 - temp_c) / 4.0) if temp_c < 36.5 else 1.0
    basal_acid = 0.18 * severe_acid_s if include_basal_acid_lysis else 0.0
    raw_enh = clamp01(lysis * (1.0 + 0.75 * severe_acid_s) + basal_acid) * cold_lysis_scale
    txa_block = hill_function(txa_mg_l, 6.8, 4.0) if txa_mg_l > 0.0 else 0.0
    return raw_enh * (1.0 - 0.95 * txa_block)


def _excess_protamine_effects(excess_prot: float) -> tuple[float, float, float, float, float, float, float]:
    """Excess free protamine anticoagulation (Mochizuki 1998; Mittermayr 2005; Boer 2018; Hanke 2021).

    Returns (act_add_s, intem_ct_add_s, extem_ct_add_s, intem_tau_mult, extem_tau_mult,
    plt_dysfunction, bleed_add). Strictly zero at <=0.5 mcg/mL free excess.
    """
    if excess_prot <= 0.5:
        return (0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    x = excess_prot - 0.5
    # Mochizuki 1998 Fig. 1 (kaolin ACT across P:H 1.3:1 to 7.8:1): minimal change at 1.3:1,
    # ~+19 s at 2.6:1 (67 mcg/mL), ~+57 s at 5.2:1 (167 mcg/mL), >+200 s at 7.8:1 (267 mcg/mL).
    act_add = (
        (0.24 * (excess_prot - 10.0) if excess_prot > 10.0 else 0.0)
        + (220.0 * hill_function(excess_prot - 110.0, 130.0, 2.2) if excess_prot > 110.0 else 0.0)
    )
    # Hanke 2021 (4:1 overdose, 150 mcg/mL excess: INTEM/HEPTEM CT +156-161 s, CFT +53-69%,
    # MCF -3.6 to -5.5 mm, reversed by re-heparinization) and Boer 2018 (INTEM CT prolongs at
    # lower protamine:heparin ratios than ACT and bleeding rises ~20-30%).
    prot_rotem = hill_function(x, 45.0, 1.5)
    intem_ct_add = 185.0 * prot_rotem
    extem_ct_add = 35.0 * prot_rotem
    intem_tau_mult = 1.0 + 0.55 * prot_rotem
    extem_tau_mult = 1.0 + 0.25 * prot_rotem
    plt_dys = 0.35 * hill_function(x, 45.0, 1.3)
    bleed_add = 0.35 * hill_function(x, 25.0, 1.4)
    return (act_add, intem_ct_add, extem_ct_add, intem_tau_mult, extem_tau_mult, plt_dys, bleed_add)


class CoagulationModel:
    """Coupled heparin-protamine plasma neutralization, ACT, and protamine hemodynamic effects.

    References:
    - Bull 1975: celite ACT dose-response framework (~480 s CPB target, early hemodilution shift).
    - Bjornsson 1982: saturable dose-dependent UFH clearance across 25-75 U/kg in healthy adults.
    - Butterworth 2002: rapid protamine elimination (median t1/2 4.5 min post-CPB).
    - Teoh 2004: post-reversal heparin rebound from peripheral redistribution.
    - Mochizuki 1998: in-vitro excess free protamine (>1.3:1) paradoxically prolongs ACT.
    - Horrow 1985: Type I-III protamine reaction taxonomy and rate-dependent Type I vasodilation.
    - Lowenstein 1983: clinical catastrophic pulmonary vasoconstriction and acute RV failure.
    """

    # Second-order plasma binding rate: L / (mg * min). At typical concentrations
    # (~20-40 mg/L), neutralization completes within ~1-2 min while leaving a brief
    # acute exposure window when protamine is pushed as a rapid IV bolus.
    BINDING_RATE_L_MG_MIN = 0.45

    def __init__(self, *, act_sensitivity_scale: float = 1.0) -> None:
        if isinstance(act_sensitivity_scale, bool) or not math.isfinite(float(act_sensitivity_scale)) or float(act_sensitivity_scale) <= 0.0:
            raise ValueError("act_sensitivity_scale must be finite and positive")
        self.baseline_act_s = BASELINE_ACT_S
        self.act_sensitivity_scale = max(0.35, float(act_sensitivity_scale))
        self._baseline_fibrinogen_g_l: float = BASELINE_FIBRINOGEN_G_L
        self._baseline_platelets_10e9_l: float = BASELINE_PLATELETS_10E9_L
        self._baseline_factor_activity_pct: float = BASELINE_FACTOR_ACTIVITY_PCT
        self._cirrhosis_severity: float = 0.0
        self._pending_transfusions: dict[str, tuple[float, float]] = {}
        self.reset()

    def reset(self) -> None:
        self.state = CoagulationState(
            act_s=self.baseline_act_s,
            fibrinogen_g_l=self._baseline_fibrinogen_g_l,
            platelets_10e9_l=self._baseline_platelets_10e9_l,
            factor_activity_pct=self._baseline_factor_activity_pct,
        )
        # Transient exposure tracker for Type I rate-dependent vasodilation: captures
        # acute bolus peaks of protamine entering plasma even before heparin binds it.
        self._vaso_exposure_ug_ml: float = 0.0
        self._pending_bolus_vaso_ug_ml: float = 0.0
        self._complex_rate_mg_min: float = 0.0
        self.cumulative_protamine_mg: float = 0.0
        # Type III catastrophic reaction can be triggered directly or armed for next protamine dose.
        self.reaction_armed: bool = False
        self.reaction_active: bool = False
        self.reaction_severity: float = 0.0
        self._reaction_quiet_s: float = 0.0
        self._last_lysis: float = 0.0
        # Zero-flow arrest queues plasma-product transfusions until flow resumes.
        self._pending_transfusions.clear()
        # Mass-conserving intravascular volume tracking for reversible hemodilution and
        # post-hemorrhage/post-discard resuscitation (Mittermayr 2007; Ruttmann 2002).
        self._pv_mix_ml: float | None = None
        self._bv_mix_ml: float | None = None
        self._baseline_pv_ml: float | None = None
        self._baseline_bv_ml: float | None = None
        self._last_target_pv_ml: float | None = None
        self._last_target_bv_ml: float | None = None
        self._bled_blood_ml: float = 0.0
        self._bled_plasma_ml: float = 0.0
        self._unreplaced_bleed_blood_ml: float = 0.0
        self._unreplaced_bleed_plasma_ml: float = 0.0
        self._ext_fib_conc: float = self._baseline_fibrinogen_g_l
        self._ext_fac_conc: float = self._baseline_factor_activity_pct
        self._spleen_plt_conc: float = self._baseline_platelets_10e9_l
        self._last_capillary_leak_ml: float = 0.0
        self._last_target_leak_ml: float = 0.0
        self._leaked_fib_mass_g: float = 0.0
        self._leaked_fac_mass: float = 0.0
        # Arterial-sample heparin/protamine/TXA concentrations lag central venous plasma during low flow.
        self._arterial_hep_u_ml: float = 0.0
        self._arterial_prot_ug_ml: float = 0.0
        self._arterial_txa_mg_l: float = 0.0
        self._last_central_hep_u_ml: float = 0.0
        self._last_central_prot_ug_ml: float = 0.0
        self._last_central_txa_mg_l: float = 0.0
        self._last_hct: float = 0.42
        self._last_baseline_hct: float = 0.42
        self._circulation: float = 1.0
        self._last_temp_c: float = 37.0
        self._last_ph: float = 7.4
        self._last_ica: float = 1.2
        if self._cirrhosis_severity > 0.0:
            self.sync_hemostasis(
                temp_c=self._last_temp_c, ph=self._last_ph, ionized_calcium_mmol_l=self._last_ica,
            )

    def configure_baseline(
        self,
        *,
        fibrinogen_g_l: float | None = None,
        platelets_10e9_l: float | None = None,
        factor_activity_pct: float | None = None,
        cirrhosis_severity: float | None = None,
    ) -> None:
        """Set patient baseline hemostasis (e.g. term pregnancy fibrinogen 4.9 g/L, Abbassi-Ghanavati 2009;
        or rebalanced cirrhosis hemostasis, O'Leary 2019; Adam 2020; Bedreli 2017)."""
        st = self.state
        if fibrinogen_g_l is not None and math.isfinite(fibrinogen_g_l):
            self._baseline_fibrinogen_g_l = clamp(float(fibrinogen_g_l), 0.2, 8.0)
            st.fibrinogen_g_l = self._baseline_fibrinogen_g_l
            self._ext_fib_conc = self._baseline_fibrinogen_g_l
        if platelets_10e9_l is not None and math.isfinite(platelets_10e9_l):
            self._baseline_platelets_10e9_l = clamp(float(platelets_10e9_l), 10.0, 600.0)
            st.platelets_10e9_l = self._baseline_platelets_10e9_l
            self._spleen_plt_conc = self._baseline_platelets_10e9_l
        if factor_activity_pct is not None and math.isfinite(factor_activity_pct):
            self._baseline_factor_activity_pct = clamp(float(factor_activity_pct), 8.0, 130.0)
            st.factor_activity_pct = self._baseline_factor_activity_pct
            self._ext_fac_conc = self._baseline_factor_activity_pct
        if cirrhosis_severity is not None and math.isfinite(cirrhosis_severity):
            self._cirrhosis_severity = clamp01(float(cirrhosis_severity))
        self.sync_hemostasis(
            temp_c=self._last_temp_c, ph=self._last_ph, ionized_calcium_mmol_l=self._last_ica,
        )

    def set_baseline_volumes(self, plasma_volume_ml: float, blood_volume_ml: float) -> None:
        """Anchor euvolemic reference volumes used for mass-conserving hemodilution."""
        pv = max(500.0, float(plasma_volume_ml)) if math.isfinite(plasma_volume_ml) else 3000.0
        bv = max(1000.0, float(blood_volume_ml)) if math.isfinite(blood_volume_ml) else 5000.0
        self._pv_mix_ml = self._last_target_pv_ml = self._baseline_pv_ml = pv
        self._bv_mix_ml = self._last_target_bv_ml = self._baseline_bv_ml = bv
        self._bled_blood_ml = 0.0
        self._bled_plasma_ml = 0.0
        self._unreplaced_bleed_blood_ml = 0.0
        self._unreplaced_bleed_plasma_ml = 0.0
        self._ext_fib_conc = self.state.fibrinogen_g_l
        self._ext_fac_conc = self.state.factor_activity_pct
        self._spleen_plt_conc = self.state.platelets_10e9_l
        self._last_capillary_leak_ml = 0.0
        self._last_target_leak_ml = 0.0
        self._leaked_fib_mass_g = 0.0
        self._leaked_fac_mass = 0.0

    @classmethod
    def neutralize_step_mg(
        cls,
        m_hep_mg_eq: float,
        m_prot_mg: float,
        v_mix_l: float,
        dt_min: float,
        circulation: float = 1.0,
    ) -> float:
        """Exact second-order heparin-protamine mass neutralized (mg protamine eq) over dt_min."""
        if (
            not math.isfinite(m_hep_mg_eq)
            or not math.isfinite(m_prot_mg)
            or not math.isfinite(v_mix_l)
            or not math.isfinite(dt_min)
            or not math.isfinite(circulation)
            or m_hep_mg_eq <= 0.0
            or m_prot_mg <= 0.0
            or dt_min <= 0.0
            or circulation <= 0.0
        ):
            return 0.0
        rate = cls.BINDING_RATE_L_MG_MIN * clamp01(circulation) / max(0.5, v_mix_l)
        x = min(m_hep_mg_eq, m_prot_mg)
        y = max(m_hep_mg_eq, m_prot_mg)
        delta = y - x
        if delta <= 1e-9 * y:
            rxh = rate * x * dt_min
            return x * rxh / (1.0 + rxh)
        om_e = -math.expm1(-rate * delta * dt_min)
        return (x * y * om_e) / (delta + x * om_e)

    def record_protamine_bolus(self, amount_mg: float, v1_l: float, *, circulation: float = 1.0) -> None:
        """Register an acute IV protamine bolus into the Type I rate-dependent exposure pool."""
        if (
            not (math.isfinite(amount_mg) and math.isfinite(v1_l) and math.isfinite(circulation))
            or amount_mg <= 0.0
        ):
            return
        self.cumulative_protamine_mg += amount_mg
        delta_conc = amount_mg / max(1.0, v1_l)
        circ = clamp01(circulation)
        self._vaso_exposure_ug_ml += delta_conc * circ
        self._pending_bolus_vaso_ug_ml += delta_conc * (1.0 - circ)
        has_heparin = self._arterial_hep_u_ml > 0.05 or self._last_central_hep_u_ml > 0.05
        if self.reaction_armed and has_heparin and self._vaso_exposure_ug_ml > 0.15:
            self.reaction_active = True
            self.reaction_armed = False
            self._reaction_quiet_s = 0.0
        elif self.reaction_active:
            self._reaction_quiet_s = 0.0

    @staticmethod
    def _compute_inr(
        factor_activity_pct: float,
        fibrinogen_g_l: float,
        *,
        cirrhosis_severity: float = 0.0,
    ) -> float:
        """Compute PT/INR from composite clotting factor activity (%), severe hypofibrinogenemia, and cirrhosis."""
        if factor_activity_pct == 100.0 and fibrinogen_g_l >= 1.0 and cirrhosis_severity <= 0.0:
            return 1.0
        fac = max(8.0, factor_activity_pct)
        # Rebalanced cirrhosis prolongs plasma PT/INR (~1.62 at hepatic_function=0.5;
        # Bedreli 2017 mean 1.61 +/- 0.05 SEM; Adam 2020 MELD >= 17 1.7 +/- 0.6 SD)
        # without reflecting equivalent whole-blood spontaneous bleeding risk (O'Leary 2019).
        inr = math.sqrt(100.0 / fac) * (1.0 + 0.62 * clamp01(cirrhosis_severity))
        if fibrinogen_g_l < 1.0:
            inr += 0.35 * clamp01((1.0 - fibrinogen_g_l) / 0.8)
        return clamp(inr, 0.8, 8.0)

    def _compute_bleeding_multiplier(
        self,
        act_s: float,
        *,
        temp_c: float = 37.0,
        ph: float = 7.4,
        ionized_calcium_mmol_l: float = 1.2,
    ) -> float:
        """Amplify active hemorrhage from anticoagulation, dilutional coagulopathy, lethal triad, and CPB."""
        st = self.state
        hep_per_prot = HEPARIN_UNITS_PER_MG_PROTAMINE / 1000.0
        excess_prot = max(0.0, float(self._arterial_prot_ug_ml) - float(self._arterial_hep_u_ml) / hep_per_prot)
        if (
            act_s <= 150.0
            and excess_prot <= 0.5
            and st.fibrinogen_g_l >= 1.5
            and st.platelets_10e9_l >= 80.0
            and st.factor_activity_pct >= 50.0
            and temp_c >= 35.5
            and ph >= 7.35
            and ionized_calcium_mmol_l >= 0.90
            and st.cpb_platelet_dysfunction <= 0.0
            and self._last_lysis <= 0.0
        ):
            return 1.0
        hep_bleed = 0.40 * clamp01((act_s - 150.0) / 330.0)
        prot_bleed = _excess_protamine_effects(excess_prot)[6]
        fib_def = clamp01((1.5 - st.fibrinogen_g_l) / 1.0)
        plt_def = clamp01((80.0 - st.platelets_10e9_l) / 60.0)
        fac_def = clamp01((50.0 - st.factor_activity_pct) / 35.0)
        dil_bleed = 0.35 * fib_def + 0.25 * plt_def + 0.25 * fac_def
        # Hypothermia (Meng 2003 in vitro Q10 ~2; Martini 2005 swine 32 °C +57% BT; Harker 1980 baboon <30 °C),
        # acidemia (Martini 2005 pH 7.1 +41% BT; Meng 2003 pH 7.0 -55/-70% enzyme activity), and
        # hypothermia x acidemia x dilution lethal-triad synergy (Dirkmann 2008; Martini 2005).
        cold_norm = clamp01((35.5 - temp_c) / 5.5)
        acid_norm = clamp01((7.35 - ph) / 0.35)
        cold_bleed = (
            0.25 * clamp01((35.5 - temp_c) / 3.5)
            + 0.15 * clamp01((32.0 - temp_c) / 6.0)
        )
        acid_bleed = 0.35 * acid_norm
        triad_synergy = 0.25 * cold_norm * acid_norm + 0.30 * dil_bleed * (cold_norm + acid_norm)
        ca_bleed = 0.25 * clamp01((0.90 - ionized_calcium_mmol_l) / 0.40)
        # Transient reversible CPB platelet alpha-granule dysfunction (Harker 1980, scaled conservatively
        # for modern membrane oxygenators per Ternström 2010).
        cpb_plt_bleed = 0.20 * clamp01(st.cpb_platelet_dysfunction)
        # Systemic fibrinolysis (alteplase/tPA or trauma hyperfibrinolysis) degrades hemostatic plugs;
        # calibrated to Marti 2015 bleeding OR 2.91 and reversibly inhibited by TXA (Picetti 2019).
        lysis_bleed = THROMBOLYSIS_BLEED_MULTIPLIER * clamp01(self._last_lysis)
        return (
            1.0
            + hep_bleed
            + prot_bleed
            + dil_bleed
            + cold_bleed
            + acid_bleed
            + triad_synergy
            + ca_bleed
            + cpb_plt_bleed
            + lysis_bleed
        )

    def _consume_pending_bleed(self) -> None:
        """Remove shed whole-blood volume from tracked mixing volumes at constant concentration."""
        if self._bled_blood_ml <= 0.0 and self._bled_plasma_ml <= 0.0:
            return
        if self._pv_mix_ml is not None and self._bled_plasma_ml > 0.0:
            self._pv_mix_ml = max(500.0, self._pv_mix_ml - self._bled_plasma_ml)
            if self._last_target_pv_ml is not None:
                self._last_target_pv_ml = max(500.0, self._last_target_pv_ml - self._bled_plasma_ml)
            self._unreplaced_bleed_plasma_ml += self._bled_plasma_ml
        if self._bv_mix_ml is not None and self._bled_blood_ml > 0.0:
            self._bv_mix_ml = max(1000.0, self._bv_mix_ml - self._bled_blood_ml)
            if self._last_target_bv_ml is not None:
                self._last_target_bv_ml = max(1000.0, self._last_target_bv_ml - self._bled_blood_ml)
            self._unreplaced_bleed_blood_ml += self._bled_blood_ml
        self._bled_blood_ml = 0.0
        self._bled_plasma_ml = 0.0

    def _capillary_leak_mass_delta(self, next_leak_ml: float, pv_ml: float) -> tuple[float, float]:
        """Compute conserved intravascular (dm_fib_g, dm_fac_pct_ml) for a capillary-leak change.

        Relative sieving fractions follow microvascular two-pore theory (Rippe and Haraldsson 1994:
        r_S ~43-45 Å, r_L ~225-250 Å, inflammatory gaps 250-500 Å): 340 kDa fibrinogen (~100-108 Å)
        is partially reflected (~0.55 sieving), smaller 50-150 kDa clotting factors sieve near 0.88,
        and cellular platelets remain intravascular. Lymphatic refill returns the conserved leaked mass.
        """
        prev_leak = self._last_capillary_leak_ml
        leak = max(0.0, float(next_leak_ml))
        d_leak = leak - prev_leak
        self._last_capillary_leak_ml = leak
        if d_leak == 0.0 or pv_ml <= 0.0:
            return 0.0, 0.0
        pv_l = pv_ml / 1000.0
        if d_leak > 0.0:
            fib_loss_frac = -math.expm1(-0.55 * d_leak / pv_ml)
            fac_loss_frac = -math.expm1(-0.88 * d_leak / pv_ml)
            dm_fib = self.state.fibrinogen_g_l * pv_l * fib_loss_frac
            dm_fac = self.state.factor_activity_pct * pv_ml * fac_loss_frac
            self._leaked_fib_mass_g += dm_fib
            self._leaked_fac_mass += dm_fac
            return -dm_fib, -dm_fac
        if prev_leak > 1e-6:
            ret_frac = clamp01(-d_leak / prev_leak)
            dm_fib = self._leaked_fib_mass_g * ret_frac
            dm_fac = self._leaked_fac_mass * ret_frac
            self._leaked_fib_mass_g = max(0.0, self._leaked_fib_mass_g - dm_fib)
            self._leaked_fac_mass = max(0.0, self._leaked_fac_mass - dm_fac)
            if self._last_capillary_leak_ml <= 1e-6:
                self._leaked_fib_mass_g = 0.0
                self._leaked_fac_mass = 0.0
            return dm_fib, dm_fac
        return 0.0, 0.0

    def _reflected_volumes(self, pv_pre: float, bv_pre: float) -> tuple[float, float]:
        """Return plasma and whole-blood volumes currently reflected in circulating concentrations."""
        pv_mix = self._pv_mix_ml if self._pv_mix_ml is not None else pv_pre
        bv_mix = self._bv_mix_ml if self._bv_mix_ml is not None else bv_pre
        return pv_mix, bv_mix

    @staticmethod
    def _advance_arterial_conc(
        current: float, prev_central: float, new_central: float, dt: float, circ: float,
    ) -> float:
        updated = max(0.0, advance_arterial_lag(current, prev_central, new_central, dt, circ, 15.0))
        return 0.0 if (updated < 1e-6 and new_central == 0.0) else updated

    @staticmethod
    def _sanitize_lab_env(
        temp_c: float,
        ph: float,
        hematocrit: float,
        baseline_hct: float,
        ionized_calcium_mmol_l: float,
    ) -> tuple[float, float, float, float, float]:
        if math.isfinite(temp_c + ph + hematocrit + baseline_hct + ionized_calcium_mmol_l):
            return (
                clamp(temp_c, 15.0, 44.0),
                clamp(ph, 6.0, 8.2),
                clamp(hematocrit, 0.05, 0.75),
                clamp(baseline_hct, 0.05, 0.75),
                clamp(ionized_calcium_mmol_l, 0.1, 10.0),
            )
        return (
            clamp_finite(temp_c, 15.0, 44.0, 37.0),
            clamp_finite(ph, 6.0, 8.2, 7.4),
            clamp_finite(hematocrit, 0.05, 0.75, 0.42),
            clamp_finite(baseline_hct, 0.05, 0.75, 0.42),
            clamp_finite(ionized_calcium_mmol_l, 0.1, 10.0, 1.2),
        )

    def _prepare_effective_volumes(
        self,
        plasma_volume_ml: float,
        blood_volume_ml: float | None,
    ) -> tuple[float, float, float, float]:
        """Anchor/consume bleed and return (pv_eff, bv_eff, prev_target_pv, prev_target_bv)."""
        pv_now = (
            max(500.0, float(plasma_volume_ml))
            if math.isfinite(plasma_volume_ml)
            else (self._pv_mix_ml if self._pv_mix_ml is not None else 3000.0)
        )
        bv_now = (
            max(1000.0, float(blood_volume_ml))
            if (blood_volume_ml is not None and math.isfinite(blood_volume_ml))
            else max(1000.0, pv_now / 0.58)
        )
        rem_pending_ret = (
            sum(r for _, r in self._pending_transfusions.values())
            if self._pending_transfusions
            else 0.0
        )
        pv_eff = max(500.0, pv_now - rem_pending_ret)
        bv_eff = max(1000.0, bv_now - rem_pending_ret)
        if self._pv_mix_ml is None:
            self._pv_mix_ml = self._last_target_pv_ml = pv_eff
        if self._baseline_pv_ml is None:
            self._baseline_pv_ml = self._pv_mix_ml
        if self._bv_mix_ml is None:
            self._bv_mix_ml = self._last_target_bv_ml = bv_eff
        if self._baseline_bv_ml is None:
            self._baseline_bv_ml = self._bv_mix_ml
        if self._bled_plasma_ml > 0.0 or self._bled_blood_ml > 0.0:
            self._consume_pending_bleed()
        prev_pv = self._pv_mix_ml if self._last_target_pv_ml is None else self._last_target_pv_ml
        prev_bv = self._bv_mix_ml if self._last_target_bv_ml is None else self._last_target_bv_ml
        return pv_eff, bv_eff, prev_pv, prev_bv

    @staticmethod
    def _equilibrate_reserve(
        c_circ: float,
        v_circ: float,
        c_res: float,
        v_res: float,
        dv_replenish: float,
        lo: float,
        hi: float,
    ) -> tuple[float, float]:
        """Mass-conserving two-compartment exchange between circulating pool and hemorrhage-mobilized reserve."""
        if v_res <= 0.0 or v_circ <= 0.0 or dv_replenish <= 0.0:
            return c_circ, c_res
        c_eq = (c_circ * v_circ + c_res * v_res) / (v_circ + v_res)
        alpha = -math.expm1(-dv_replenish * (1.0 / v_circ + 1.0 / v_res))
        c_circ_new = c_eq + (c_circ - c_eq) * (1.0 - alpha)
        c_res_new = c_eq + (c_res - c_eq) * (1.0 - alpha)
        return clamp(c_circ_new, lo, hi), clamp(c_res_new, lo, hi)

    def _apply_bleed_reserve_mobilization(
        self,
        *,
        pv_post: float | None = None,
        dv_p: float = 0.0,
        fib: bool = True,
        fac: bool = True,
        bv_post: float | None = None,
        dv_b: float = 0.0,
    ) -> None:
        """Equilibrate circulating pools with hemorrhage-mobilized reserves across replacement volume."""
        if pv_post is not None and dv_p > 0.0 and self._unreplaced_bleed_plasma_ml > 0.0:
            dv_p_rep = min(dv_p, self._unreplaced_bleed_plasma_ml)
            self._unreplaced_bleed_plasma_ml = max(0.0, self._unreplaced_bleed_plasma_ml - dv_p_rep)
            base_pv = self._baseline_pv_ml if self._baseline_pv_ml is not None else pv_post
            if fib:
                self.state.fibrinogen_g_l, self._ext_fib_conc = self._equilibrate_reserve(
                    self.state.fibrinogen_g_l, pv_post,
                    self._ext_fib_conc, _FIB_EXTRAVASC_POOL_RATIO * base_pv,
                    dv_p_rep, 0.2, 8.0,
                )
            if fac:
                self.state.factor_activity_pct, self._ext_fac_conc = self._equilibrate_reserve(
                    self.state.factor_activity_pct, pv_post,
                    self._ext_fac_conc, _FACTOR_EXTRAVASC_POOL_RATIO * base_pv,
                    dv_p_rep, 8.0, 130.0,
                )
        if bv_post is not None and dv_b > 0.0 and self._unreplaced_bleed_blood_ml > 0.0:
            dv_b_rep = min(dv_b, self._unreplaced_bleed_blood_ml)
            self._unreplaced_bleed_blood_ml = max(0.0, self._unreplaced_bleed_blood_ml - dv_b_rep)
            base_bv = self._baseline_bv_ml if self._baseline_bv_ml is not None else bv_post
            self.state.platelets_10e9_l, self._spleen_plt_conc = self._equilibrate_reserve(
                self.state.platelets_10e9_l, bv_post,
                self._spleen_plt_conc, _SPLEEN_PLATELET_POOL_RATIO * base_bv,
                dv_b_rep, 10.0, 600.0,
            )

    def _scale_mixing_volumes(
        self,
        next_pv: float,
        next_bv: float,
        *,
        next_leak_ml: float | None = None,
    ) -> bool:
        """Apply mass-conserving plasma and whole-blood dilution scaling and capillary-leak exchange."""
        changed = False
        pv_mix = self._pv_mix_ml
        if pv_mix is not None:
            dm_fib = 0.0
            dm_fac = 0.0
            if next_leak_ml is not None and abs(next_leak_ml - self._last_capillary_leak_ml) > 1e-9:
                dm_fib, dm_fac = self._capillary_leak_mass_delta(next_leak_ml, pv_mix)
                changed = True
            if abs(next_pv - pv_mix) > 1e-6 or dm_fib != 0.0 or dm_fac != 0.0:
                pv_mix_l = pv_mix / 1000.0
                next_pv_l = next_pv / 1000.0
                self.state.fibrinogen_g_l = clamp(
                    (self.state.fibrinogen_g_l * pv_mix_l + dm_fib) / next_pv_l, 0.2, 8.0,
                )
                self.state.factor_activity_pct = clamp(
                    (self.state.factor_activity_pct * pv_mix + dm_fac) / next_pv, 8.0, 130.0,
                )
                if next_pv > pv_mix:
                    self._apply_bleed_reserve_mobilization(pv_post=next_pv, dv_p=next_pv - pv_mix)
                self._pv_mix_ml = next_pv
                changed = True
        bv_mix = self._bv_mix_ml
        if bv_mix is not None and abs(next_bv - bv_mix) > 1e-6:
            b_scale = bv_mix / next_bv
            self.state.platelets_10e9_l = clamp(self.state.platelets_10e9_l * b_scale, 10.0, 600.0)
            if next_bv > bv_mix:
                self._apply_bleed_reserve_mobilization(bv_post=next_bv, dv_b=next_bv - bv_mix)
            self._bv_mix_ml = next_bv
            changed = True
        return changed

    def _commit_volume_targets(
        self,
        plasma_volume_ml: float,
        blood_volume_ml: float | None,
        commit_circ: float,
        *,
        capillary_leak_ml: float | None = None,
    ) -> None:
        """Commit unstepped volume and capillary-leak changes under commit_circ and refresh targets."""
        pv_eff, bv_eff, last_pv, last_bv = self._prepare_effective_volumes(
            plasma_volume_ml, blood_volume_ml,
        )
        leak_target = (
            max(0.0, float(capillary_leak_ml))
            if (capillary_leak_ml is not None and math.isfinite(capillary_leak_ml))
            else None
        )
        changed = False
        if commit_circ > 0.0 and self._pv_mix_ml is not None and self._bv_mix_ml is not None:
            next_pv = max(500.0, commit_arterial_step(self._pv_mix_ml, last_pv, pv_eff, commit_circ))
            next_bv = max(1000.0, commit_arterial_step(self._bv_mix_ml, last_bv, bv_eff, commit_circ))
            next_leak = (
                max(
                    0.0,
                    commit_arterial_step(
                        self._last_capillary_leak_ml, self._last_target_leak_ml, leak_target, commit_circ,
                    ),
                )
                if leak_target is not None
                else None
            )
            changed = self._scale_mixing_volumes(next_pv, next_bv, next_leak_ml=next_leak)
        self._last_target_pv_ml = pv_eff
        self._last_target_bv_ml = bv_eff
        if leak_target is not None:
            self._last_target_leak_ml = leak_target
        if changed:
            self.sync_hemostasis(
                temp_c=self._last_temp_c, ph=self._last_ph, ionized_calcium_mmol_l=self._last_ica,
            )

    def sync_circulation(
        self,
        circulation: float,
        heparin_pk: HeparinPK | None = None,
        protamine_pk: ProtaminePK | None = None,
        *,
        plasma_volume_ml: float | None = None,
        blood_volume_ml: float | None = None,
        capillary_leak_ml: float | None = None,
        commit_volumes: bool = True,
        txa_plasma_mg_l: float | None = None,
        hematocrit: float | None = None,
        baseline_hct: float | None = None,
    ) -> None:
        """Synchronize circulation fraction, volume lag targets, and central heparin/protamine/TXA baselines."""
        if hematocrit is not None and not math.isnan(hematocrit):
            self._last_hct = clamp_finite(hematocrit, 0.05, 0.75, self._last_hct)
        if baseline_hct is not None and not math.isnan(baseline_hct):
            self._last_baseline_hct = clamp_finite(baseline_hct, 0.05, 0.75, self._last_baseline_hct)
        prev_circ = self._circulation
        if commit_volumes and plasma_volume_ml is not None:
            self._commit_volume_targets(
                plasma_volume_ml, blood_volume_ml, prev_circ, capillary_leak_ml=capillary_leak_ml,
            )
        if heparin_pk is not None:
            hep_now = max(0.0, heparin_pk.state.c1 / 1000.0)
            self._arterial_hep_u_ml = max(0.0, commit_arterial_step(
                self._arterial_hep_u_ml, self._last_central_hep_u_ml, hep_now, prev_circ,
            ))
            self._last_central_hep_u_ml = hep_now
        if protamine_pk is not None:
            prot_now = max(0.0, protamine_pk.state.c1)
            self._arterial_prot_ug_ml = max(0.0, commit_arterial_step(
                self._arterial_prot_ug_ml, self._last_central_prot_ug_ml, prot_now, prev_circ,
            ))
            self._last_central_prot_ug_ml = prot_now
        if txa_plasma_mg_l is not None and not math.isnan(txa_plasma_mg_l):
            txa_now = clamp_finite(txa_plasma_mg_l, 0.0, 1e6, 0.0)
            self._arterial_txa_mg_l = max(0.0, commit_arterial_step(
                self._arterial_txa_mg_l, self._last_central_txa_mg_l, txa_now, prev_circ,
            ))
            self._last_central_txa_mg_l = txa_now
        if not math.isnan(circulation):
            self._circulation = clamp_finite(circulation, 0.0, 1.0, self._circulation)
        st = self.state
        txa_changed = abs(st.txa_plasma_mg_l - self._arterial_txa_mg_l) > 1e-12
        if txa_changed:
            st.txa_plasma_mg_l = self._arterial_txa_mg_l
        if (
            abs(st.heparin_u_ml - self._arterial_hep_u_ml) > 1e-12
            or abs(st.protamine_ug_ml - self._arterial_prot_ug_ml) > 1e-12
        ):
            st.heparin_u_ml = self._arterial_hep_u_ml
            st.protamine_ug_ml = self._arterial_prot_ug_ml
            self._refresh_act_and_hemostasis(
                st, self._last_temp_c, self._last_ph, self._last_hct, self._last_baseline_hct, self._last_ica,
            )

    def record_hemodilution(
        self,
        pv_pre_ml: float,
        pv_post_ml: float,
        bv_pre_ml: float,
        bv_post_ml: float,
        *,
        temp_c: float = 37.0,
        ph: float = 7.4,
        ionized_calcium_mmol_l: float = 1.2,
        circulation: float = 1.0,
    ) -> None:
        """Apply mass-conserving dilution from circuit prime or crystalloid cardioplegia (Ternström 2010; Harker 1980)."""
        if not (
            math.isfinite(pv_pre_ml)
            and math.isfinite(pv_post_ml)
            and math.isfinite(bv_pre_ml)
            and math.isfinite(bv_post_ml)
            and math.isfinite(circulation)
        ):
            return
        self._consume_pending_bleed()
        if self._pv_mix_ml is None and pv_pre_ml > 0.0:
            pv0 = max(500.0, float(pv_pre_ml))
            self._pv_mix_ml = self._last_target_pv_ml = pv0
            if self._baseline_pv_ml is None:
                self._baseline_pv_ml = pv0
        if self._bv_mix_ml is None and bv_pre_ml > 0.0:
            bv0 = max(1000.0, float(bv_pre_ml))
            self._bv_mix_ml = self._last_target_bv_ml = bv0
            if self._baseline_bv_ml is None:
                self._baseline_bv_ml = bv0

        circ = clamp01(circulation)
        st = self.state
        pv_mix_pre, bv_mix_pre = self._reflected_volumes(max(500.0, pv_pre_ml), max(1000.0, bv_pre_ml))
        if pv_pre_ml > 0.0 and pv_post_ml > pv_pre_ml:
            dv_pv = pv_post_ml - pv_pre_ml
            pv_mix_post = pv_mix_pre + dv_pv
            if circ > 0.0:
                p_ratio = (pv_mix_pre / pv_mix_post) ** circ
                st.fibrinogen_g_l = clamp(st.fibrinogen_g_l * p_ratio, 0.2, 8.0)
                st.factor_activity_pct = clamp(st.factor_activity_pct * p_ratio, 8.0, 130.0)
                pv_applied = pv_mix_pre / p_ratio
                self._apply_bleed_reserve_mobilization(
                    pv_post=pv_applied, dv_p=max(0.0, pv_applied - pv_mix_pre),
                )
                self._pv_mix_ml = pv_applied
            base_target_pv = pv_mix_pre if self._last_target_pv_ml is None else self._last_target_pv_ml
            self._last_target_pv_ml = max(
                self._pv_mix_ml if self._pv_mix_ml is not None else pv_mix_pre,
                base_target_pv + dv_pv,
            )
        if bv_pre_ml > 0.0 and bv_post_ml > bv_pre_ml:
            dv_bv = bv_post_ml - bv_pre_ml
            bv_mix_post = bv_mix_pre + dv_bv
            if circ > 0.0:
                b_ratio = (bv_mix_pre / bv_mix_post) ** circ
                st.platelets_10e9_l = clamp(st.platelets_10e9_l * b_ratio, 10.0, 600.0)
                bv_applied = bv_mix_pre / b_ratio
                self._apply_bleed_reserve_mobilization(
                    bv_post=bv_applied, dv_b=max(0.0, bv_applied - bv_mix_pre),
                )
                self._bv_mix_ml = bv_applied
            base_target_bv = bv_mix_pre if self._last_target_bv_ml is None else self._last_target_bv_ml
            self._last_target_bv_ml = max(
                self._bv_mix_ml if self._bv_mix_ml is not None else bv_mix_pre,
                base_target_bv + dv_bv,
            )
        if circ > 0.0:
            self.sync_hemostasis(
                temp_c=temp_c if math.isfinite(temp_c) else 37.0,
                ph=ph if math.isfinite(ph) else 7.4,
                ionized_calcium_mmol_l=(
                    ionized_calcium_mmol_l if math.isfinite(ionized_calcium_mmol_l) else 1.2
                ),
            )

    def record_blood_loss(
        self,
        loss_ml: float,
        cbv_ml: float | None = None,
        *,
        hematocrit: float | None = None,
    ) -> None:
        """Record whole-blood hemorrhage loss so subsequent resuscitation dilutes by mass conservation."""
        if not math.isfinite(loss_ml) or loss_ml <= 0.0:
            return
        if cbv_ml is not None and (not math.isfinite(cbv_ml) or cbv_ml <= 0.0):
            return
        self._bled_blood_ml += loss_ml
        if hematocrit is not None and math.isfinite(hematocrit):
            plasma_frac = clamp(1.0 - float(hematocrit), 0.0, 1.0)
        elif self._pv_mix_ml is not None and self._bv_mix_ml is not None:
            plasma_frac = clamp(self._pv_mix_ml / max(1.0, self._bv_mix_ml), 0.3, 0.85)
        else:
            plasma_frac = 0.58
        self._bled_plasma_ml += loss_ml * plasma_frac

    def record_transfusion(
        self,
        label: str,
        volume_ml: float,
        plasma_volume_ml: float,
        *,
        retained_ml: float | None = None,
        blood_volume_ml: float | None = None,
        circulation: float = 1.0,
    ) -> None:
        """Update dilutional hemostasis for plasma, platelet, or cryoprecipitate transfusion.

        plasma_volume_ml is the pre-infusion intravascular plasma volume; blood_volume_ml
        is the pre-infusion whole-blood volume (defaults to plasma_volume_ml / 0.58);
        retained_ml is the intravascular fraction retained from volume_ml (defaults to volume_ml).
        During zero-flow arrest (circulation <= 0), doses queue until flow resumes.
        """
        if (
            not math.isfinite(volume_ml)
            or not math.isfinite(plasma_volume_ml)
            or not math.isfinite(circulation)
            or volume_ml <= 0.0
            or label not in ("ffp", "platelets", "cryoprecipitate")
        ):
            return
        if retained_ml is not None and not math.isfinite(retained_ml):
            return
        if blood_volume_ml is not None and not math.isfinite(blood_volume_ml):
            blood_volume_ml = None
        eff_ret = max(0.0, volume_ml if retained_ml is None else retained_ml)
        circ = clamp01(circulation)
        if circ <= 0.0:
            prev_v, prev_r = self._pending_transfusions.get(label, (0.0, 0.0))
            self._pending_transfusions[label] = (prev_v + volume_ml, prev_r + eff_ret)
            return
        if circ < 1.0:
            rem_v = volume_ml * (1.0 - circ)
            rem_r = eff_ret * (1.0 - circ)
            if rem_v > 0.0:
                prev_v, prev_r = self._pending_transfusions.get(label, (0.0, 0.0))
                self._pending_transfusions[label] = (prev_v + rem_v, prev_r + rem_r)
            volume_ml *= circ
            eff_ret *= circ
        self._consume_pending_bleed()
        pv_pre = max(500.0, plasma_volume_ml)
        bv_pre = max(1000.0, (pv_pre / 0.58) if blood_volume_ml is None else blood_volume_ml)
        if self._baseline_pv_ml is None:
            self._baseline_pv_ml = pv_pre
        if self._baseline_bv_ml is None:
            self._baseline_bv_ml = bv_pre
        pv_mix_pre, bv_mix_pre = self._reflected_volumes(pv_pre, bv_pre)
        pv_mix_post = pv_mix_pre + eff_ret
        bv_mix_post = bv_mix_pre + eff_ret
        st = self.state
        if label == "ffp":
            # Retained plasma volume carries donor clotting factors (~90% thawed activity,
            # ~2.5 g/L fibrinogen; Chowdhury 2004), keeping intravascular factor concentration
            # consistent with FluidBalance colloid retention.
            st.fibrinogen_g_l = min(8.0, (st.fibrinogen_g_l * pv_mix_pre + 2.5 * eff_ret) / pv_mix_post)
            st.factor_activity_pct = min(130.0, (st.factor_activity_pct * pv_mix_pre + 90.0 * eff_ret) / pv_mix_post)
            st.platelets_10e9_l = max(10.0, st.platelets_10e9_l * bv_mix_pre / bv_mix_post)
            self._unreplaced_bleed_plasma_ml = max(0.0, self._unreplaced_bleed_plasma_ml - eff_ret)
            self._apply_bleed_reserve_mobilization(bv_post=bv_mix_post, dv_b=eff_ret)
        elif label == "platelets":
            # One 250 mL apheresis unit delivers ~175 x 10^9 circulating platelets (+35 x 10^9/L in 5 L blood).
            plt_pre = st.platelets_10e9_l
            plt_mass = 35.0 * 5000.0 * (volume_ml / 250.0)
            st.platelets_10e9_l = min(600.0, (plt_pre * bv_mix_pre + plt_mass) / bv_mix_post)
            if st.cpb_platelet_dysfunction > 0.0:
                # Fresh transfused platelets restore hemostatic function proportionally (Harker 1980).
                st.cpb_platelet_dysfunction *= (plt_pre * bv_mix_pre) / max(1e-6, plt_pre * bv_mix_pre + plt_mass)
            st.fibrinogen_g_l = min(8.0, (st.fibrinogen_g_l * pv_mix_pre + 2.2 * eff_ret) / pv_mix_post)
            st.factor_activity_pct = min(130.0, (st.factor_activity_pct * pv_mix_pre + 80.0 * eff_ret) / pv_mix_post)
            self._unreplaced_bleed_plasma_ml = max(0.0, self._unreplaced_bleed_plasma_ml - eff_ret)
            self._unreplaced_bleed_blood_ml = max(0.0, self._unreplaced_bleed_blood_ml - eff_ret)
        elif label == "cryoprecipitate":
            # One 100 mL adult 10-unit pool supplies ~1.8 g fibrinogen (~18 g/L; 340 kDa intravascular
            # macromolecule) plus FVIII/vWF/FXIII, with negligible PT/INR factors and no platelets.
            st.fibrinogen_g_l = min(8.0, (st.fibrinogen_g_l * pv_mix_pre + 18.0 * volume_ml) / pv_mix_post)
            st.factor_activity_pct = max(8.0, st.factor_activity_pct * pv_mix_pre / pv_mix_post)
            st.platelets_10e9_l = max(10.0, st.platelets_10e9_l * bv_mix_pre / bv_mix_post)
            self._apply_bleed_reserve_mobilization(
                pv_post=pv_mix_post, dv_p=eff_ret, fib=False, fac=True,
                bv_post=bv_mix_post, dv_b=eff_ret,
            )
        # Advance tracked mixing volumes by the transfusion's marginal volume only,
        # preserving any unapplied crystalloid hemodilution lag for step() to settle.
        if self._pv_mix_ml is not None:
            self._pv_mix_ml = pv_mix_post
            base_target_pv = pv_mix_pre if self._last_target_pv_ml is None else self._last_target_pv_ml
            self._last_target_pv_ml = max(500.0, base_target_pv + eff_ret)
        else:
            self._pv_mix_ml = self._last_target_pv_ml = pv_mix_post
        if self._bv_mix_ml is not None:
            self._bv_mix_ml = bv_mix_post
            base_target_bv = bv_mix_pre if self._last_target_bv_ml is None else self._last_target_bv_ml
            self._last_target_bv_ml = max(1000.0, base_target_bv + eff_ret)
        else:
            self._bv_mix_ml = self._last_target_bv_ml = bv_mix_post
        self.sync_hemostasis(
            temp_c=self._last_temp_c, ph=self._last_ph, ionized_calcium_mmol_l=self._last_ica,
        )

    def record_circuit_discard(
        self,
        pv_pre_ml: float,
        pv_post_ml: float,
        bv_pre_ml: float,
        bv_post_ml: float,
    ) -> None:
        """Remove discarded circuit volume from tracked mixing volumes at constant concentration."""
        if not (
            math.isfinite(pv_pre_ml)
            and math.isfinite(pv_post_ml)
            and math.isfinite(bv_pre_ml)
            and math.isfinite(bv_post_ml)
        ):
            return
        self._consume_pending_bleed()
        if self._pv_mix_ml is not None and pv_pre_ml > pv_post_ml > 0.0:
            dv_pv = pv_pre_ml - pv_post_ml
            last_pv = self._pv_mix_ml if self._last_target_pv_ml is None else self._last_target_pv_ml
            unmixed_pv = max(0.0, last_pv - self._pv_mix_ml)
            drop_mixed = max(0.0, dv_pv - min(dv_pv, unmixed_pv))
            self._pv_mix_ml = max(500.0, self._pv_mix_ml - drop_mixed)
            self._last_target_pv_ml = max(500.0, last_pv - dv_pv)
        if self._bv_mix_ml is not None and bv_pre_ml > bv_post_ml > 0.0:
            dv_bv = bv_pre_ml - bv_post_ml
            last_bv = self._bv_mix_ml if self._last_target_bv_ml is None else self._last_target_bv_ml
            unmixed_bv = max(0.0, last_bv - self._bv_mix_ml)
            drop_mixed = max(0.0, dv_bv - min(dv_bv, unmixed_bv))
            self._bv_mix_ml = max(1000.0, self._bv_mix_ml - drop_mixed)
            self._last_target_bv_ml = max(1000.0, last_bv - dv_bv)

    def _update_hemostasis_outputs(self, st: CoagulationState, t_c: float, p_h: float, ica: float) -> None:
        self._last_temp_c = t_c
        self._last_ph = p_h
        self._last_ica = ica
        st.inr = self._compute_inr(
            st.factor_activity_pct,
            st.fibrinogen_g_l,
            cirrhosis_severity=self._cirrhosis_severity,
        )
        st.bleeding_multiplier = self._compute_bleeding_multiplier(
            st.act_s, temp_c=t_c, ph=p_h, ionized_calcium_mmol_l=ica,
        )

    def sync_hemostasis(
        self,
        *,
        temp_c: float = 37.0,
        ph: float = 7.4,
        ionized_calcium_mmol_l: float = 1.2,
    ) -> None:
        """Recompute INR and active-hemorrhage bleeding multiplier from current hemostasis."""
        t_c = clamp_finite(temp_c, 15.0, 44.0, 37.0)
        p_h = clamp_finite(ph, 6.0, 8.2, 7.4)
        ica = clamp_finite(ionized_calcium_mmol_l, 0.1, 10.0, 1.2)
        self._update_hemostasis_outputs(self.state, t_c, p_h, ica)

    def _refresh_act_and_hemostasis(
        self,
        st: CoagulationState,
        t_c: float,
        p_h: float,
        hematocrit: float,
        baseline_hct: float,
        ica: float,
    ) -> None:
        st.act_s = self.compute_act(
            st.heparin_u_ml,
            st.protamine_ug_ml,
            temp_c=t_c,
            hematocrit=hematocrit,
            baseline_hct=baseline_hct,
        )
        self._update_hemostasis_outputs(st, t_c, p_h, ica)

    def _dilutional_act_s(self) -> float:
        """Heparin-independent ACT prolongation from factor dilution and hypofibrinogenemia (Baugh 1992; Huyzen 1996)."""
        fac_raw = self.state.factor_activity_pct
        fib_raw = self.state.fibrinogen_g_l
        if fac_raw >= 90.0 and fib_raw >= 1.6:
            return 0.0
        fac_def = clamp01((90.0 - max(8.0, float(fac_raw))) / 80.0)
        fib_def = clamp01((1.6 - max(0.0, float(fib_raw))) / 1.4)
        return 70.0 * (fac_def ** 1.15) + 35.0 * (fib_def ** 1.2)

    def compute_act(
        self,
        heparin_u_ml: float,
        free_protamine_ug_ml: float,
        *,
        temp_c: float = 37.0,
        hematocrit: float = 0.42,
        baseline_hct: float = 0.42,
    ) -> float:
        """Compute activated clotting time (s) from heparin, excess protamine, dilution, and temp."""
        if heparin_u_ml == 0.0 and free_protamine_ug_ml == 0.0:
            coag_act = self._dilutional_act_s()
            return self.baseline_act_s if coag_act == 0.0 else clamp(
                self.baseline_act_s + coag_act, self.baseline_act_s, MAX_ACT_S,
            )
        if math.isfinite(heparin_u_ml + free_protamine_ug_ml + temp_c + hematocrit + baseline_hct):
            hep = 0.0 if heparin_u_ml <= 0.0 else (1e6 if heparin_u_ml > 1e6 else heparin_u_ml)
            prot = 0.0 if free_protamine_ug_ml <= 0.0 else (1e6 if free_protamine_ug_ml > 1e6 else free_protamine_ug_ml)
            temp_c = clamp(temp_c, 15.0, 44.0)
            hematocrit = clamp(hematocrit, 0.05, 0.75)
            baseline_hct = clamp(baseline_hct, 0.05, 0.75)
        else:
            hep = clamp_finite(heparin_u_ml, 0.0, 1e6, 0.0)
            prot = clamp_finite(free_protamine_ug_ml, 0.0, 1e6, 0.0)
            temp_c = clamp_finite(temp_c, 15.0, 44.0, 37.0)
            hematocrit = clamp_finite(hematocrit, 0.05, 0.75, 0.42)
            baseline_hct = clamp_finite(baseline_hct, 0.05, 0.75, 0.42)

        # In the whole-blood ACT cuvette, co-existing free heparin and protamine neutralize
        # stoichiometrically (100 U heparin per mg protamine = 0.1 U/mL per mcg/mL).
        hep_per_prot = HEPARIN_UNITS_PER_MG_PROTAMINE / 1000.0
        net_hep = max(0.0, hep - prot * hep_per_prot)
        excess_prot = max(0.0, prot - hep / hep_per_prot)

        # Heparin prolongation (calibrated to Bull 1975 and Delavenne 2017): ~105 s per U/mL.
        hep_act = (
            105.0 * self.act_sensitivity_scale * net_hep / (1.0 + 0.025 * net_hep)
            if net_hep > 0.0
            else 0.0
        )

        # Excess free protamine paradox (in-vitro blood data in Mochizuki 1998): only protamine
        # above stoichiometric heparin neutralization independently prolongs ACT.
        prot_act = _excess_protamine_effects(excess_prot)[0]

        # Early hemodilution shift (Bull 1975) and calibrated mild hypothermia ACT prolongation,
        # blended smoothly so un-heparinized baseline ACT stays exact without a step jump.
        anticoag_blend = clamp01(max(net_hep / 0.15, excess_prot / 1.5))
        hct_drop = max(0.0, min(0.32, baseline_hct) - hematocrit)
        dilution_act = 120.0 * hct_drop * anticoag_blend if hct_drop > 0.0 and anticoag_blend > 0.0 else 0.0
        cold_dt = max(0.0, 35.0 - temp_c)
        temp_act = 3.0 * cold_dt * anticoag_blend if cold_dt > 0.0 and anticoag_blend > 0.0 else 0.0

        coag_act = self._dilutional_act_s()
        return clamp(
            self.baseline_act_s + hep_act + prot_act + dilution_act + temp_act + coag_act,
            self.baseline_act_s,
            MAX_ACT_S,
        )

    def compute_rotem(
        self,
        *,
        drawn_at: float,
        ph: float = 7.4,
        thrombolysis_level: float = 0.0,
        txa_plasma_mg_l: float | None = None,
        assay_temp_c: float = 37.0,
    ) -> ROTEMResult:
        """Compute recalcified whole-blood ROTEM channels (EXTEM, INTEM, HEPTEM, FIBTEM, APTEM).

        Calibrated to adult reference ranges and clinical algorithms in Schöchl 2010,
        Weber 2012, Haas 2012, Whiting and DiNardo 2014, and Baksaas-Aasen 2021.
        Standard bedside assays run at `assay_temp_c = 37.0` °C (masking patient
        hypothermia per Dirkmann 2008 and Martini 2005); passing a cooler
        `assay_temp_c` evaluates temperature-matched hypothermia x acidemia synergy
        (Dirkmann 2008) and hypothermic fibrinolysis attenuation (Dirkmann 2013).
        """
        st = self.state
        fib = max(0.0, float(st.fibrinogen_g_l))
        plt = max(0.0, float(st.platelets_10e9_l))
        fac = max(8.0, float(st.factor_activity_pct))
        dys = clamp01(float(st.cpb_platelet_dysfunction))
        lysis = clamp01(float(thrombolysis_level))

        ph_val = clamp_finite(ph, 6.0, 8.2, 7.4)
        temp_assay = clamp_finite(assay_temp_c, 24.0, 42.0, 37.0)
        ct_ex_mult, ct_in_mult, ta_tau_mult, ta_plt_scale = _thermal_acid_coag_factors(temp_assay, ph_val)

        hep = max(0.0, float(self._arterial_hep_u_ml))
        prot = max(0.0, float(self._arterial_prot_ug_ml))
        hep_per_prot = HEPARIN_UNITS_PER_MG_PROTAMINE / 1000.0
        net_hep = max(0.0, hep - prot * hep_per_prot)
        excess_prot = max(0.0, prot - hep / hep_per_prot)
        _, prot_intem_ct, prot_extem_ct, prot_intem_tau, prot_extem_tau, prot_plt_dys, _ = (
            _excess_protamine_effects(excess_prot)
        )

        # Fibrinogen-only clot elasticity (FIBTEM, cytochalasin D platelet inhibition):
        # Fib 3.2 g/L -> MCF ~18.5 mm / A10 ~18 mm; Fib 1.5 -> A10 ~10 mm; Fib 1.0 -> A10 ~6 mm
        # (Schöchl 2010; Haas 2012; Weber 2012). Unaffected by hypothermia, acidemia, or
        # excess protamine platelet inhibition (Dirkmann 2008 Fig. 3; Hanke 2021).
        fib_safe = min(fib, 1e6)
        fib_pow = fib_safe ** 1.35 if fib_safe > 0.0 else 0.0
        e_fib = 44.0 * (fib_pow / (fib_pow + 4.5))
        mcf_fib_raw = clamp(100.0 * e_fib / (100.0 + e_fib), 0.0, 45.0)
        mcf_fib = 0.0 if mcf_fib_raw < 2.0 else mcf_fib_raw

        # Combined fibrin + platelet elasticity (EXTEM/INTEM/HEPTEM; Whiting and DiNardo 2014):
        # E_tot = E_fib + E_plt; MCF = 100 * E_tot / (100 + E_tot).
        # Normal (Fib 3.2, Plt 250) -> EXTEM MCF ~64 mm, A10 ~60 mm (Schöchl 2010).
        plt_eff = min(plt * (1.0 - 0.45 * dys), 1e6)
        e_plt = (
            260.0
            * (plt_eff / (plt_eff + 75.0))
            * (fib_safe / (fib_safe + 0.90))
            * ta_plt_scale
            * (1.0 - prot_plt_dys)
        )
        e_tot = e_fib + e_plt
        mcf_ex_raw = clamp(100.0 * e_tot / (100.0 + e_tot), 0.0, 85.0)
        mcf_ex = 0.0 if mcf_ex_raw < 2.0 else mcf_ex_raw
        mcf_hep = 0.0 if mcf_ex < 2.0 else clamp(mcf_ex - 1.5, 0.0, 85.0)

        # Clotting times (s): EXTEM neutralizes routine heparin via polybrene up to ~3.5 U/mL;
        # HEPTEM neutralizes heparin via heparinase but retains factor deficiency and excess protamine.
        # Rebalanced cirrhosis adds modest whole-blood initiation delay (Adam 2020: EXTEM CT ~73 s,
        # INTEM CT ~202 s; Bedreli 2017: EXTEM CT ~73 s, INTEM CT ~213 s).
        fib_ct_pen = clamp01((1.0 - fib) / 0.8)
        cirr_sev = self._cirrhosis_severity
        ct_ex_val = clamp(
            (
                55.0 * (100.0 / fac) ** 0.55
                + 18.0 * cirr_sev
                + 45.0 * fib_ct_pen
                + prot_extem_ct
                + 35.0 * max(0.0, net_hep - 3.5)
            ) * ct_ex_mult,
            25.0,
            MAX_ROTEM_CT_S,
        )
        ct_hep_val = clamp(
            (
                165.0 * (100.0 / fac) ** 0.52
                + 40.0 * cirr_sev
                + 55.0 * fib_ct_pen
                + prot_intem_ct
            ) * ct_in_mult,
            80.0,
            MAX_ROTEM_CT_S,
        )
        hep_intem_s = 420.0 * self.act_sensitivity_scale * net_hep if net_hep > 0.0 else 0.0
        ct_in_val = clamp(ct_hep_val + hep_intem_s * ct_in_mult, 80.0, MAX_ROTEM_CT_S)

        txa_val = st.txa_plasma_mg_l if txa_plasma_mg_l is None else clamp_finite(txa_plasma_mg_l, 0.0, 1e6, 0.0)
        eff_lysis = _effective_fibrinolysis(
            lysis, ph_val, temp_assay, txa_val, include_basal_acid_lysis=True,
        )
        # Fulminant lysis (eff_lysis > 0.85, Schöchl 2009) drives ML toward 95-100%.
        fulm_extra = 25.0 * clamp01((eff_lysis - 0.85) / 0.15)
        ml_val = clamp(3.0 + 72.0 * eff_lysis + fulm_extra, 0.0, 100.0)
        li30_val = clamp(98.0 - 62.0 * eff_lysis - 24.0 * clamp01((eff_lysis - 0.85) / 0.15), 0.0, 100.0)

        def _build_channel(
            ct_s: float,
            mcf_mm: float,
            *,
            base_tau: float,
            ref_mcf: float,
            tau_mult: float = 1.0,
        ) -> ROTEMChannelResult:
            if mcf_mm < 2.0:
                return ROTEMChannelResult(
                    ct_s=MAX_ROTEM_CT_S,
                    cft_s=None,
                    alpha_deg=None,
                    a5_mm=0.0,
                    a10_mm=0.0,
                    mcf_mm=0.0,
                    li30_pct=None,
                    ml_pct=None,
                    tau_s=None,
                )
            # Single exponential growth curve A(t) = 2 + (MCF - 2) * (1 - exp(-t / tau))
            # guarantees continuous alpha across MCF = 20 mm and exact CFT < 600 <=> A10 > 20.
            tau_s = clamp(
                base_tau
                * (ref_mcf / max(6.0, mcf_mm)) ** 0.75
                * (100.0 / max(15.0, fac)) ** 0.30
                * tau_mult,
                45.0,
                2400.0,
            )
            a5_mm = 2.0 + (mcf_mm - 2.0) * (1.0 - math.exp(-300.0 / tau_s))
            a10_mm = 2.0 + (mcf_mm - 2.0) * (1.0 - math.exp(-600.0 / tau_s))
            slope_mm_min = 60.0 * (mcf_mm - 2.0) / tau_s
            alpha_val = clamp(math.degrees(math.atan(slope_mm_min / 3.2)), 15.0, 85.0)
            if mcf_mm < 4.5:
                weak_u = clamp01((4.5 - mcf_mm) / 2.5)
                eff_ct = ct_s + (MAX_ROTEM_CT_S - ct_s) * (weak_u * weak_u * (3.0 - 2.0 * weak_u))
            else:
                eff_ct = ct_s
            cft_val: float | None = None
            if mcf_mm > 20.0:
                cft_raw = -tau_s * math.log(1.0 - 18.0 / (mcf_mm - 2.0))
                if cft_raw <= 600.0:
                    cft_val = cft_raw
                else:
                    end_post = max(780.0, ROTEM_RUN_DURATION_S - eff_ct)
                    t_peak = ROTEMChannelResult._peak_time_post_for(tau_s, end_post)
                    hi_bound = min(1800.0, t_peak)
                    if hi_bound > 600.0 and ROTEMChannelResult._growth_amplitude_at_post(
                        hi_bound, mcf_mm, tau_s, t_peak,
                    ) >= 20.0:
                        lo, hi = 600.0, hi_bound
                        for _ in range(40):
                            mid = 0.5 * (lo + hi)
                            if ROTEMChannelResult._growth_amplitude_at_post(
                                mid, mcf_mm, tau_s, t_peak,
                            ) >= 20.0:
                                hi = mid
                            else:
                                lo = mid
                        if hi <= 1800.0:
                            cft_val = hi
            return ROTEMChannelResult(
                ct_s=eff_ct,
                cft_s=cft_val,
                alpha_deg=alpha_val,
                a5_mm=a5_mm,
                a10_mm=a10_mm,
                mcf_mm=mcf_mm,
                li30_pct=li30_val,
                ml_pct=ml_val,
                tau_s=tau_s,
            )

        extem = _build_channel(
            ct_ex_val,
            mcf_ex,
            base_tau=225.0,
            ref_mcf=64.0,
            tau_mult=ta_tau_mult * prot_extem_tau,
        )
        aptem = replace(extem, li30_pct=98.0, ml_pct=3.0) if extem.mcf_mm >= 2.0 else extem
        heptem = _build_channel(
            ct_hep_val,
            mcf_hep,
            base_tau=210.0,
            ref_mcf=62.5,
            tau_mult=ta_tau_mult * prot_intem_tau,
        )
        # Smooth heparin-specific attenuation of INTEM firmness down to flatline at CPB-level
        # heparin (in vitro Mittermayr 2005; Gertler 2011; post-CPB Mittermayr 2009; Whiting
        # and DiNardo 2014). Gated strictly on heparin-attributable CT prolongation so INTEM
        # equals HEPTEM whenever net heparin is zero, including in coagulopathy or excess protamine.
        hep_ct_add = hep_intem_s * ct_in_mult
        hep_mcf_scale = (
            1.0 - clamp01((hep_ct_add - 285.0) / (MAX_ROTEM_CT_S - 450.0)) ** 1.4
            if hep_ct_add > 285.0
            else 1.0
        )
        mcf_in = 0.0 if hep_mcf_scale <= 1e-6 else mcf_hep * hep_mcf_scale
        intem = _build_channel(
            ct_in_val,
            mcf_in,
            base_tau=210.0,
            ref_mcf=62.5,
            tau_mult=ta_tau_mult * prot_intem_tau * (1.0 + 0.8 * net_hep),
        )
        fibtem = _build_channel(
            clamp(ct_ex_val * 1.05, 25.0, MAX_ROTEM_CT_S),
            mcf_fib,
            base_tau=185.0,
            ref_mcf=18.5,
            tau_mult=1.0,
        )
        ct_ratio = (
            heptem.ct_s / intem.ct_s
            if (heptem.mcf_mm >= 2.0 and intem.ct_s > 0.0)
            else None
        )
        safe_drawn_at = float(drawn_at) if math.isfinite(drawn_at) else 0.0
        return ROTEMResult(
            drawn_at=safe_drawn_at,
            extem=extem,
            intem=intem,
            heptem=heptem,
            fibtem=fibtem,
            aptem=aptem,
            heptem_intem_ct_ratio=ct_ratio,
        )

    def sync_state(
        self,
        heparin_pk: HeparinPK,
        protamine_pk: ProtaminePK,
        *,
        temp_c: float = 37.0,
        ph: float = 7.4,
        hematocrit: float = 0.42,
        baseline_hct: float = 0.42,
        circulation: float = 1.0,
        ionized_calcium_mmol_l: float = 1.2,
        plasma_volume_ml: float = 3000.0,
        blood_volume_ml: float | None = None,
        cpb_active: bool = False,
        cpb_flow_fraction: float | None = None,
        capillary_leak_ml: float | None = None,
        thrombolysis_level: float = 0.0,
        txa_plasma_mg_l: float | None = None,
    ) -> CoagulationState:
        """Synchronize ACT, INR, and hemostasis state immediately without advancing time."""
        return self._advance(
            0.0,
            heparin_pk,
            protamine_pk,
            heparin_rate_u_s=0.0,
            protamine_rate_mg_s=0.0,
            temp_c=temp_c,
            ph=ph,
            hematocrit=hematocrit,
            baseline_hct=baseline_hct,
            circulation=circulation,
            ionized_calcium_mmol_l=ionized_calcium_mmol_l,
            plasma_volume_ml=plasma_volume_ml,
            blood_volume_ml=blood_volume_ml,
            cpb_active=cpb_active,
            cpb_flow_fraction=cpb_flow_fraction,
            capillary_leak_ml=capillary_leak_ml,
            thrombolysis_level=thrombolysis_level,
            txa_plasma_mg_l=txa_plasma_mg_l,
        )

    def step(
        self,
        dt: float,
        heparin_pk: HeparinPK,
        protamine_pk: ProtaminePK,
        *,
        heparin_rate_u_s: float = 0.0,
        protamine_rate_mg_s: float = 0.0,
        temp_c: float = 37.0,
        ph: float = 7.4,
        hematocrit: float = 0.42,
        baseline_hct: float = 0.42,
        circulation: float = 1.0,
        ionized_calcium_mmol_l: float = 1.2,
        plasma_volume_ml: float = 3000.0,
        blood_volume_ml: float | None = None,
        cpb_active: bool = False,
        cpb_flow_fraction: float | None = None,
        capillary_leak_ml: float | None = None,
        thrombolysis_level: float = 0.0,
        txa_plasma_mg_l: float | None = None,
        refresh_outputs: bool = True,
    ) -> CoagulationState:
        """Advance heparin PK, protamine PK, plasma neutralization, ACT, and protamine hemodynamics."""
        if not math.isfinite(dt) or dt <= 0.0:
            return self.state
        return self._advance(
            dt,
            heparin_pk,
            protamine_pk,
            heparin_rate_u_s=heparin_rate_u_s,
            protamine_rate_mg_s=protamine_rate_mg_s,
            temp_c=temp_c,
            ph=ph,
            hematocrit=hematocrit,
            baseline_hct=baseline_hct,
            circulation=circulation,
            ionized_calcium_mmol_l=ionized_calcium_mmol_l,
            plasma_volume_ml=plasma_volume_ml,
            blood_volume_ml=blood_volume_ml,
            cpb_active=cpb_active,
            cpb_flow_fraction=cpb_flow_fraction,
            capillary_leak_ml=capillary_leak_ml,
            thrombolysis_level=thrombolysis_level,
            txa_plasma_mg_l=txa_plasma_mg_l,
            refresh_outputs=refresh_outputs,
        )

    def _advance(
        self,
        dt: float,
        heparin_pk: HeparinPK,
        protamine_pk: ProtaminePK,
        *,
        heparin_rate_u_s: float = 0.0,
        protamine_rate_mg_s: float = 0.0,
        temp_c: float = 37.0,
        ph: float = 7.4,
        hematocrit: float = 0.42,
        baseline_hct: float = 0.42,
        circulation: float = 1.0,
        ionized_calcium_mmol_l: float = 1.2,
        plasma_volume_ml: float = 3000.0,
        blood_volume_ml: float | None = None,
        cpb_active: bool = False,
        cpb_flow_fraction: float | None = None,
        capillary_leak_ml: float | None = None,
        thrombolysis_level: float = 0.0,
        txa_plasma_mg_l: float | None = None,
        refresh_outputs: bool = True,
    ) -> CoagulationState:
        if not math.isfinite(dt) or dt < 0.0:
            return self.state
        dt = min(dt, 3600.0)
        temp_c, ph, hematocrit, baseline_hct, ionized_calcium_mmol_l = self._sanitize_lab_env(
            temp_c, ph, hematocrit, baseline_hct, ionized_calcium_mmol_l,
        )
        heparin_rate_u_s = clamp_finite(heparin_rate_u_s, 0.0, 1e6, 0.0)
        protamine_rate_mg_s = clamp_finite(protamine_rate_mg_s, 0.0, 1e6, 0.0)
        circ = clamp_finite(circulation, 0.0, 1.0, 0.0)
        if not math.isfinite(plasma_volume_ml):
            plasma_volume_ml = self._pv_mix_ml if self._pv_mix_ml is not None else 3000.0
        if blood_volume_ml is not None and not math.isfinite(blood_volume_ml):
            blood_volume_ml = self._bv_mix_ml
        self._last_hct = hematocrit
        self._last_baseline_hct = baseline_hct
        hep_pre = max(0.0, heparin_pk.state.c1 / 1000.0)
        prot_pre = max(0.0, protamine_pk.state.c1)
        txa_central = (
            clamp_finite(txa_plasma_mg_l, 0.0, 1e6, 0.0)
            if (txa_plasma_mg_l is not None and not math.isnan(txa_plasma_mg_l))
            else None
        )
        prev_central_txa = self._last_central_txa_mg_l
        commit_circ = min(self._circulation, circ)
        if commit_circ > 0.0:
            if self._arterial_hep_u_ml != 0.0 or self._last_central_hep_u_ml != 0.0 or hep_pre != 0.0:
                self._arterial_hep_u_ml = max(0.0, commit_arterial_step(
                    self._arterial_hep_u_ml, self._last_central_hep_u_ml, hep_pre, commit_circ,
                ))
            if self._arterial_prot_ug_ml != 0.0 or self._last_central_prot_ug_ml != 0.0 or prot_pre != 0.0:
                self._arterial_prot_ug_ml = max(0.0, commit_arterial_step(
                    self._arterial_prot_ug_ml, self._last_central_prot_ug_ml, prot_pre, commit_circ,
                ))
            # TXA PK is stepped externally before CoagulationModel.step(), so only
            # commit discrete step jumps on dt == 0.0 sync calls; dt > 0.0 applies
            # the single arterial lag update once below.
            if txa_central is not None and dt <= 0.0:
                self._arterial_txa_mg_l = max(0.0, commit_arterial_step(
                    self._arterial_txa_mg_l, prev_central_txa, txa_central, commit_circ,
                ))
        self._last_central_hep_u_ml = hep_pre
        self._last_central_prot_ug_ml = prot_pre
        if txa_central is not None:
            self._last_central_txa_mg_l = txa_central
        self._circulation = circ
        if circ <= 0.0:
            # Zero-flow arrest isolates arterial coagulation readings from peripheral IV doses
            # until circulation resumes; queued infusions accumulate directly in C1 without
            # clearance or peripheral distribution, alongside pending Type I exposure.
            self._commit_volume_targets(
                plasma_volume_ml, blood_volume_ml, 0.0, capillary_leak_ml=capillary_leak_ml,
            )
            if dt > 0.0:
                if heparin_rate_u_s > 0.0:
                    heparin_pk.state.c1 += (heparin_rate_u_s * dt) / max(0.5, heparin_pk.v1)
                if protamine_rate_mg_s > 0.0:
                    self.cumulative_protamine_mg += protamine_rate_mg_s * dt
                    infusion_delta = (protamine_rate_mg_s * dt) / max(0.5, protamine_pk.v1)
                    protamine_pk.state.c1 += infusion_delta
                    self._pending_bolus_vaso_ug_ml += infusion_delta
                self._last_central_hep_u_ml = max(0.0, heparin_pk.state.c1 / 1000.0)
                self._last_central_prot_ug_ml = max(0.0, protamine_pk.state.c1)
            st = self.state
            st.heparin_u_ml = self._arterial_hep_u_ml
            st.protamine_ug_ml = self._arterial_prot_ug_ml
            st.txa_plasma_mg_l = self._arterial_txa_mg_l
            raw_lysis = clamp_finite(thrombolysis_level, 0.0, 1.0, 0.0)
            self._last_lysis = _effective_fibrinolysis(
                raw_lysis, ph, temp_c, st.txa_plasma_mg_l, include_basal_acid_lysis=False,
            )
            if refresh_outputs:
                self._refresh_act_and_hemostasis(
                    st, temp_c, ph, hematocrit, baseline_hct, ionized_calcium_mmol_l,
                )
            return st

        if self._pending_transfusions and dt > 0.0:
            flush_frac = -math.expm1(-dt * circ / 15.0)
            total_pending_ret = sum(r for _, r in self._pending_transfusions.values())
            pv_now_tf = max(500.0, plasma_volume_ml)
            bv_now_tf = max(1000.0, (pv_now_tf / 0.58) if blood_volume_ml is None else blood_volume_ml)
            pv_mixed = max(500.0, pv_now_tf - total_pending_ret)
            bv_mixed = max(1000.0, bv_now_tf - total_pending_ret)
            for label in list(self._pending_transfusions):
                p_vol, p_ret = self._pending_transfusions[label]
                dv = p_vol * flush_frac
                dr = p_ret * flush_frac
                rem_v = max(0.0, p_vol - dv)
                rem_r = max(0.0, p_ret - dr)
                if rem_v < 1e-6 and rem_r < 1e-6 and circ >= 0.01:
                    dv = p_vol
                    dr = p_ret
                    del self._pending_transfusions[label]
                else:
                    self._pending_transfusions[label] = (rem_v, rem_r)
                if dv > 0.0:
                    self.record_transfusion(
                        label,
                        dv,
                        pv_mixed,
                        retained_ml=dr,
                        blood_volume_ml=bv_mixed,
                        circulation=1.0,
                    )
                    pv_mixed += dr
                    bv_mixed += dr

        # Reversible mass-conserving hemodilution across both hypervolemia and post-bleed/
        # post-discard/post-leak resuscitation (Mittermayr 2007; Ruttmann 2002).
        pv_eff, bv_eff, prev_target_pv, prev_target_bv = self._prepare_effective_volumes(
            plasma_volume_ml, blood_volume_ml,
        )
        leak_target = (
            max(0.0, float(capillary_leak_ml))
            if (capillary_leak_ml is not None and math.isfinite(capillary_leak_ml))
            else None
        )
        if dt > 0.0 and self._pv_mix_ml is not None and self._bv_mix_ml is not None:
            next_pv = max(500.0, advance_arterial_lag(self._pv_mix_ml, prev_target_pv, pv_eff, dt, circ, 15.0))
            next_bv = max(1000.0, advance_arterial_lag(self._bv_mix_ml, prev_target_bv, bv_eff, dt, circ, 15.0))
            next_leak = (
                max(
                    0.0,
                    advance_arterial_lag(
                        self._last_capillary_leak_ml, self._last_target_leak_ml, leak_target, dt, circ, 15.0,
                    ),
                )
                if leak_target is not None
                else None
            )
            self._scale_mixing_volumes(next_pv, next_bv, next_leak_ml=next_leak)
            self._last_target_pv_ml = pv_eff
            self._last_target_bv_ml = bv_eff
            if leak_target is not None:
                self._last_target_leak_ml = leak_target

        if txa_central is not None:
            if dt > 0.0 and (txa_central != 0.0 or self._arterial_txa_mg_l != 0.0 or prev_central_txa != 0.0):
                self._arterial_txa_mg_l = self._advance_arterial_conc(
                    self._arterial_txa_mg_l, prev_central_txa, txa_central, dt, circ,
                )
            self.state.txa_plasma_mg_l = self._arterial_txa_mg_l
        raw_lysis = clamp_finite(thrombolysis_level, 0.0, 1.0, 0.0)
        eff_lysis_live = _effective_fibrinolysis(
            raw_lysis,
            ph,
            temp_c,
            self.state.txa_plasma_mg_l,
            include_basal_acid_lysis=False,
        )
        self._last_lysis = eff_lysis_live
        if dt > 0.0 and eff_lysis_live > 1e-4:
            # Systemic alteplase/tPA fibrinogenolysis (Dalla-Volta 1992: -55.5% at 2 h;
            # Meneveau 1998: -72 +/- 25% SD at 2 h), attenuated by TXA (Picetti 2019).
            fib_decay = math.exp(-0.00018 * eff_lysis_live * dt * circ)
            fib_floor = min(0.3, self.state.fibrinogen_g_l)
            fac_floor = min(25.0, self.state.factor_activity_pct)
            self.state.fibrinogen_g_l = max(fib_floor, self.state.fibrinogen_g_l * fib_decay)
            self.state.factor_activity_pct = max(
                fac_floor,
                self.state.factor_activity_pct * math.exp(-0.00004 * eff_lysis_live * dt * circ),
            )

        if dt > 0.0:
            st_cpb = self.state
            cpb_frac = (
                clamp01(cpb_flow_fraction)
                if cpb_flow_fraction is not None
                else (1.0 if cpb_active else 0.0)
            )
            if cpb_frac > 0.0:
                # Mild membrane-CPB factor/platelet consumption (Ternström 2010: -9 to -14%
                # hemodilution-adjusted over ~72 min) and transient platelet dysfunction (Harker 1980).
                dt_hr = (dt * circ * cpb_frac) / 3600.0
                st_cpb.fibrinogen_g_l = max(
                    min(0.2, st_cpb.fibrinogen_g_l), st_cpb.fibrinogen_g_l * math.exp(-0.08 * dt_hr),
                )
                st_cpb.factor_activity_pct = max(
                    min(8.0, st_cpb.factor_activity_pct), st_cpb.factor_activity_pct * math.exp(-0.06 * dt_hr),
                )
                st_cpb.platelets_10e9_l = max(
                    min(10.0, st_cpb.platelets_10e9_l), st_cpb.platelets_10e9_l * math.exp(-0.06 * dt_hr),
                )
                k_up = (circ * cpb_frac) / 5400.0
                k_down = (circ * (1.0 - cpb_frac)) / 4800.0
                k_tot = k_up + k_down
                if k_tot > 0.0:
                    target_dys = k_up / k_tot
                    st_cpb.cpb_platelet_dysfunction += (
                        target_dys - st_cpb.cpb_platelet_dysfunction
                    ) * (-math.expm1(-dt * k_tot))
            elif st_cpb.cpb_platelet_dysfunction > 0.0:
                # Reversible post-CPB platelet recovery over 20 min to 2-4 h (Harker 1980).
                st_cpb.cpb_platelet_dysfunction *= math.exp(-dt * circ / 4800.0)
                if st_cpb.cpb_platelet_dysfunction < 1e-4:
                    st_cpb.cpb_platelet_dysfunction = 0.0

        has_hep = heparin_rate_u_s > 0.0 or heparin_pk.has_mass()
        has_prot = protamine_rate_mg_s > 0.0 or protamine_pk.has_mass()
        has_activity = (
            has_hep
            or has_prot
            or self._arterial_hep_u_ml > 1e-6
            or self._arterial_prot_ug_ml > 1e-6
            or self._pending_bolus_vaso_ug_ml > 0.0
            or self._vaso_exposure_ug_ml > 0.0
            or self._complex_rate_mg_min > 0.0
            or self.reaction_active
            or self.reaction_severity > 1e-4
        )
        if not has_activity:
            st = self.state
            st.heparin_u_ml = 0.0
            st.protamine_ug_ml = 0.0
            st.protamine_svr_factor = 1.0
            st.protamine_venous_pool_frac = 0.0
            st.protamine_pvr_factor = 1.0
            st.protamine_reaction_active = False
            if refresh_outputs:
                self._refresh_act_and_hemostasis(
                    st, temp_c, ph, hematocrit, baseline_hct, ionized_calcium_mmol_l,
                )
            return st

        # Substep when heparin/protamine interact, arrest bolus flushes, or a protamine reaction can trigger/evolve
        # so PK, second-order binding, and Type I/III reaction dynamics stay dt-invariant.
        interacting = has_hep and has_prot
        need_substep = (
            interacting
            or self._pending_bolus_vaso_ug_ml > 0.0
            or self.reaction_armed
            or self.reaction_active
            or self.reaction_severity > 1e-4
        )
        substeps = max(1, math.ceil(dt / 0.25)) if (need_substep and dt > 0.25) else 1
        h = dt / substeps
        h_min = h / 60.0

        for _ in range(substeps):
            if has_hep:
                heparin_pk.step(h, heparin_rate_u_s)
            if has_prot:
                protamine_pk.step(h, protamine_rate_mg_s)

            if self._pending_bolus_vaso_ug_ml > 0.0 and h > 0.0:
                flush_frac = -math.expm1(-h * circ / 10.0)
                transfer = self._pending_bolus_vaso_ug_ml * flush_frac
                rem_pending = max(0.0, self._pending_bolus_vaso_ug_ml - transfer)
                if protamine_rate_mg_s <= 0.0 and circ >= 0.01 and rem_pending < 1e-6:
                    transfer = self._pending_bolus_vaso_ug_ml
                    rem_pending = 0.0
                self._vaso_exposure_ug_ml += transfer
                self._pending_bolus_vaso_ug_ml = rem_pending
                has_hep_flush = heparin_pk.state.c1 > 50.0 or self._arterial_hep_u_ml > 0.05
                if self.reaction_armed and has_hep_flush and self._vaso_exposure_ug_ml > 0.15:
                    self.reaction_active = True
                    self.reaction_armed = False
                    self._reaction_quiet_s = 0.0

            # Track acute protamine input exposure (Type I rate-dependent vasodilation; Horrow 1985).
            # Slow infusions (<=15 mg/min) stay below the vasodilation deadband as endothelial
            # clearance (tau ~75 s) dissipates input, while fast infusions (>=40-50 mg/min) and
            # rapid boluses continuously cross into rate-dependent vasodilation without a bolus/rate jump.
            if protamine_rate_mg_s > 0.0:
                self.cumulative_protamine_mg += protamine_rate_mg_s * h
                infusion_delta = (protamine_rate_mg_s * h) / max(1.0, protamine_pk.v1)
                self._vaso_exposure_ug_ml += infusion_delta * circ
                self._pending_bolus_vaso_ug_ml += infusion_delta * (1.0 - circ)
            if h > 0.0 and self._vaso_exposure_ug_ml > 0.0:
                self._vaso_exposure_ug_ml *= math.exp(-h * circ / 75.0)
                if (
                    self._vaso_exposure_ug_ml < 1e-5
                    and protamine_rate_mg_s <= 0.0
                    and self._pending_bolus_vaso_ug_ml <= 0.0
                ):
                    self._vaso_exposure_ug_ml = 0.0

            # Exact second-order mass-conserving heparin-protamine neutralization in plasma.
            bound_this_substep = 0.0
            if heparin_pk.state.c1 > 0.0 and protamine_pk.state.c1 > 0.0 and h_min > 0.0:
                v_hep = max(0.5, heparin_pk.v1)
                v_prot = max(0.5, protamine_pk.v1)
                m_hep_mg_eq = (heparin_pk.state.c1 * v_hep) / HEPARIN_UNITS_PER_MG_PROTAMINE
                m_prot_mg = protamine_pk.state.c1 * v_prot
                v_mix = 0.5 * (v_hep + v_prot)
                d_mg = self.neutralize_step_mg(m_hep_mg_eq, m_prot_mg, v_mix, h_min, circ)
                if d_mg > 0.0:
                    heparin_pk.state.c1 = max(
                        0.0, heparin_pk.state.c1 - (d_mg * HEPARIN_UNITS_PER_MG_PROTAMINE) / v_hep
                    )
                    protamine_pk.state.c1 = max(0.0, protamine_pk.state.c1 - d_mg / v_prot)
                    bound_this_substep = d_mg

            inst_complex_rate = 0.0
            if h > 0.0:
                inst_complex_rate = bound_this_substep / h_min
                tau_c = 15.0 if inst_complex_rate > self._complex_rate_mg_min else 90.0
                self._complex_rate_mg_min += (inst_complex_rate - self._complex_rate_mg_min) * (
                    -math.expm1(-h * circ / tau_c)
                )
                if self._complex_rate_mg_min < 1e-5 and inst_complex_rate <= 0.0:
                    self._complex_rate_mg_min = 0.0

            has_heparin_complex = (
                heparin_pk.state.c1 > 50.0
                or self._arterial_hep_u_ml > 0.05
                or self._complex_rate_mg_min > 0.1
            )
            if self.reaction_armed and has_heparin_complex and (
                self._vaso_exposure_ug_ml > 0.15
                or protamine_pk.state.c1 * circ > 0.5
            ):
                self.reaction_active = True
                self.reaction_armed = False
                self._reaction_quiet_s = 0.0

            # Catastrophic Type III pulmonary vasoconstriction dynamics (Lowenstein 1983).
            # Stopping protamine allows thromboxane-mediated PVR surge to begin resolving
            # spontaneously once circulating protamine and complex formation clear (~5-20 min).
            if h > 0.0:
                if self.reaction_active:
                    if protamine_rate_mg_s <= 0.0 and inst_complex_rate < 0.5:
                        self._reaction_quiet_s += h * circ
                        if self._reaction_quiet_s + 1e-9 >= 300.0:
                            self.reaction_active = False
                            self._reaction_quiet_s = 0.0
                    else:
                        self._reaction_quiet_s = 0.0
                else:
                    self._reaction_quiet_s = 0.0
                target_sev = 1.0 if self.reaction_active else 0.0
                if target_sev != self.reaction_severity:
                    tau_r = 25.0 if target_sev > self.reaction_severity else 180.0
                    self.reaction_severity += (target_sev - self.reaction_severity) * (
                        -math.expm1(-h * circ / tau_r)
                    )
                    if self.reaction_severity < 1e-4 and not self.reaction_active:
                        self.reaction_severity = 0.0

        hep_u_ml = max(0.0, heparin_pk.state.c1 / 1000.0)
        prot_ug_ml = max(0.0, protamine_pk.state.c1)
        if dt > 0.0:
            self._arterial_hep_u_ml = self._advance_arterial_conc(
                self._arterial_hep_u_ml, hep_pre, hep_u_ml, dt, circ,
            )
            self._arterial_prot_ug_ml = self._advance_arterial_conc(
                self._arterial_prot_ug_ml, prot_pre, prot_ug_ml, dt, circ,
            )
        self._last_central_hep_u_ml = hep_u_ml
        self._last_central_prot_ug_ml = prot_ug_ml
        art_hep = self._arterial_hep_u_ml
        art_prot = self._arterial_prot_ug_ml

        # Type I rate-dependent vasodilation (Horrow 1985):
        # Slow infusions (<=15 mg/min) produce minimal SVR loss, fast infusions drop
        # SVR modestly, and rapid boluses drop SVR 25-45% and pool venous capacitance.
        vaso_drive = max(self._vaso_exposure_ug_ml, 0.55 * protamine_pk.state.ce)
        vaso_hill = hill_function(max(0.0, vaso_drive - 7.5), 18.0, 2.0) if vaso_drive > 7.5 else 0.0
        svr_factor = 1.0 - 0.45 * vaso_hill
        venous_pool_frac = 0.14 * vaso_hill

        # Pulmonary vascular resistance: mild transient complex-rate bump + severe Type III crisis.
        mild_pvr = (
            0.45 * hill_function(self._complex_rate_mg_min - 5.0, 55.0, 1.8)
            if self._complex_rate_mg_min > 5.0
            else 0.0
        )
        catastrophic_pvr = 3.2 * self.reaction_severity
        pvr_factor = 1.0 + mild_pvr + catastrophic_pvr

        st = self.state
        st.heparin_u_ml = art_hep
        st.protamine_ug_ml = art_prot
        st.protamine_svr_factor = clamp(svr_factor, 0.45, 1.0)
        st.protamine_venous_pool_frac = clamp(venous_pool_frac, 0.0, 0.18)
        st.protamine_pvr_factor = clamp(pvr_factor, 1.0, 4.8)
        st.protamine_reaction_active = self.reaction_active
        if refresh_outputs:
            self._refresh_act_and_hemostasis(
                st, temp_c, ph, hematocrit, baseline_hct, ionized_calcium_mmol_l,
            )
        return st

    def refresh_post_physiology(
        self,
        dt: float,
        *,
        temp_c: float,
        ph: float,
        hematocrit: float,
        baseline_hct: float,
        ionized_calcium_mmol_l: float,
        plasma_volume_ml: float,
        blood_volume_ml: float | None = None,
        capillary_leak_ml: float = 0.0,
        circulation: float = 1.0,
    ) -> CoagulationState:
        """Refresh hemostasis modifiers and post-step volume dilution without re-stepping PK."""
        circ = clamp_finite(circulation, 0.0, 1.0, 0.0)
        temp_c, ph, hematocrit, baseline_hct, ionized_calcium_mmol_l = self._sanitize_lab_env(
            temp_c, ph, hematocrit, baseline_hct, ionized_calcium_mmol_l,
        )
        self._last_hct = hematocrit
        self._last_baseline_hct = baseline_hct
        if circ > 0.0 and math.isfinite(plasma_volume_ml):
            pv_eff, bv_eff, prev_t_pv, prev_t_bv = self._prepare_effective_volumes(
                plasma_volume_ml, blood_volume_ml,
            )
            leak_target = (
                max(0.0, float(capillary_leak_ml))
                if math.isfinite(capillary_leak_ml)
                else None
            )
            pv_mix = self._pv_mix_ml
            bv_mix = self._bv_mix_ml
            assert pv_mix is not None and bv_mix is not None
            leak_mix = self._last_capillary_leak_ml
            prev_t_leak = self._last_target_leak_ml
            if circ >= 1.0:
                next_pv = max(
                    500.0,
                    pv_eff if pv_mix == prev_t_pv else clamp(pv_mix + (pv_eff - prev_t_pv), min(pv_mix, pv_eff), max(pv_mix, pv_eff)),
                )
                next_bv = max(
                    1000.0,
                    bv_eff if bv_mix == prev_t_bv else clamp(bv_mix + (bv_eff - prev_t_bv), min(bv_mix, bv_eff), max(bv_mix, bv_eff)),
                )
                next_leak = (
                    max(
                        0.0,
                        leak_target
                        if leak_mix == prev_t_leak
                        else clamp(
                            leak_mix + (leak_target - prev_t_leak),
                            min(leak_mix, leak_target),
                            max(leak_mix, leak_target),
                        ),
                    )
                    if leak_target is not None
                    else None
                )
            else:
                k_dt = (dt * circ / 15.0) if (math.isfinite(dt) and dt > 0.0) else 0.0
                lag_ramp = (1.0 - (-math.expm1(-k_dt)) / k_dt) if k_dt > 1e-9 else (0.5 * k_dt)
                ramp_gain = circ + (1.0 - circ) * lag_ramp
                next_pv = (
                    max(500.0, clamp(pv_mix + (pv_eff - prev_t_pv) * ramp_gain, min(pv_mix, pv_eff), max(pv_mix, pv_eff)))
                    if abs(pv_eff - prev_t_pv) > 1e-6
                    else pv_mix
                )
                next_bv = (
                    max(1000.0, clamp(bv_mix + (bv_eff - prev_t_bv) * ramp_gain, min(bv_mix, bv_eff), max(bv_mix, bv_eff)))
                    if abs(bv_eff - prev_t_bv) > 1e-6
                    else bv_mix
                )
                next_leak = (
                    (
                        max(
                            0.0,
                            clamp(
                                leak_mix + (leak_target - prev_t_leak) * ramp_gain,
                                min(leak_mix, leak_target),
                                max(leak_mix, leak_target),
                            ),
                        )
                        if abs(leak_target - prev_t_leak) > 1e-6
                        else leak_mix
                    )
                    if leak_target is not None
                    else None
                )
            self._scale_mixing_volumes(next_pv, next_bv, next_leak_ml=next_leak)
            self._last_target_pv_ml = pv_eff
            self._last_target_bv_ml = bv_eff
            if leak_target is not None:
                self._last_target_leak_ml = leak_target
        st = self.state
        self._refresh_act_and_hemostasis(
            st, temp_c, ph, hematocrit, baseline_hct, ionized_calcium_mmol_l,
        )
        return st
