"""Heparin-protamine anticoagulation, ACT, heparin rebound, protamine reactions, and dilutional hemostasis."""

from __future__ import annotations

import math
from dataclasses import dataclass

from anasim.core.utils import advance_arterial_lag, clamp, clamp01, hill_function
from anasim.patient.pk_models import HeparinPK, ProtaminePK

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
# First-order washout exponents per blood volume lost (Hiippala 1995):
# - Fibrinogen < 1.0 g/L at 142% CBV (95% CI 117-169%): ln(3.2/1.0)/1.42 ~= 0.82
# - Prothrombin / FV / FVII critical depletion at 201-236% CBV: k ~= 0.70
# - Platelets < 50e9/L at 230% CBV (95% CI 169-294%): ln(250/50)/2.30 ~= 0.70
WASHOUT_K_FIBRINOGEN = 0.82
WASHOUT_K_FACTORS = 0.70
WASHOUT_K_PLATELETS = 0.70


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

    def _lysis_env_at(self, t_post: float) -> float:
        """Monotonic fibrinolysis envelope (1.0 -> ml_frac) for post-CT time t_post."""
        if t_post <= 720.0:
            return 1.0
        end_post = max(780.0, ROTEM_RUN_DURATION_S - self.ct_s)
        li30_frac = (self.li30_pct / 100.0) if self.li30_pct is not None else 0.98
        ml_frac = min(li30_frac, (1.0 - self.ml_pct / 100.0) if self.ml_pct is not None else 0.97)
        if end_post > 1800.0:
            # Blend the t_post=1800 knot smoothly from ml_frac toward li30_frac over [1800, 2100]
            # to keep amplitude continuous across ct_s = 900 s (end_post = 1800 s).
            knot_w = clamp01((end_post - 1800.0) / 300.0)
            knot_frac = ml_frac + knot_w * (li30_frac - ml_frac)
            if t_post <= 1800.0:
                u = (t_post - 720.0) / 1080.0
                return 1.0 - (1.0 - knot_frac) * (u * u * (3.0 - 2.0 * u))
            u = clamp01((t_post - 1800.0) / (end_post - 1800.0))
            return knot_frac - (knot_frac - ml_frac) * (u * u * (3.0 - 2.0 * u))
        u = clamp01((t_post - 720.0) / (end_post - 720.0))
        return 1.0 - (1.0 - ml_frac) * (u * u * (3.0 - 2.0 * u))

    def amplitude_at(self, elapsed_run_s: float) -> float:
        """Continuous temogram amplitude (mm) at elapsed_run_s seconds after assay start."""
        if self.mcf_mm < 2.0 or self.tau_s is None or elapsed_run_s < self.ct_s:
            return 0.0
        end_post = max(780.0, ROTEM_RUN_DURATION_S - self.ct_s)
        t_post = min(end_post, elapsed_run_s - self.ct_s)
        a_grow = 2.0 + (self.mcf_mm - 2.0) * (1.0 - math.exp(-t_post / self.tau_s))
        return max(0.0, a_grow * self._lysis_env_at(t_post))

    def _max_amplitude_interval(self, t_lo: float, t_hi: float) -> tuple[float, float]:
        if t_hi <= t_lo:
            return t_lo, self.amplitude_at(self.ct_s + t_lo)
        phi = 0.6180339887498949
        lo, hi = t_lo, t_hi
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc = self.amplitude_at(self.ct_s + c)
        fd = self.amplitude_at(self.ct_s + d)
        for _ in range(32):
            if fc >= fd:
                hi = d
                d, fd = c, fc
                c = hi - phi * (hi - lo)
                fc = self.amplitude_at(self.ct_s + c)
            else:
                lo = c
                c, fc = d, fd
                d = lo + phi * (hi - lo)
                fd = self.amplitude_at(self.ct_s + d)
        t_best = 0.5 * (lo + hi)
        best = self.amplitude_at(self.ct_s + t_best)
        f_lo = self.amplitude_at(self.ct_s + t_lo)
        f_hi = self.amplitude_at(self.ct_s + t_hi)
        if f_lo > best:
            t_best, best = t_lo, f_lo
        if f_hi > best:
            t_best, best = t_hi, f_hi
        return t_best, best

    def _max_amplitude_up_to(self, t_post: float) -> tuple[float, float]:
        if t_post <= 720.0:
            return t_post, self.amplitude_at(self.ct_s + t_post)
        end_post = max(780.0, ROTEM_RUN_DURATION_S - self.ct_s)
        if end_post > 1800.0 and t_post > 1800.0:
            t1, v1 = self._max_amplitude_interval(720.0, 1800.0)
            t2, v2 = self._max_amplitude_interval(1800.0, t_post)
            return (t1, v1) if v1 >= v2 else (t2, v2)
        return self._max_amplitude_interval(720.0, t_post)

    def progress_at(self, elapsed_run_s: float) -> dict[str, float | bool | None]:
        """Time-gated channel metrics available at elapsed_run_s seconds after assay start."""
        if elapsed_run_s < self.ct_s:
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
        t_post = min(end_post, elapsed_run_s - self.ct_s)
        cft_val = self.cft_s if (self.cft_s is not None and t_post >= self.cft_s) else None
        alpha_ready = (
            (self.cft_s is not None and t_post >= self.cft_s)
            or (self.cft_s is None and t_post >= 120.0)
        )
        a5_val = self.a5_mm if t_post >= 300.0 else None
        a10_val = self.a10_mm if t_post >= 600.0 else None
        # Live running peak amplitude updates smoothly once clot starts forming (>=60 s post-CT).
        if t_post < 60.0:
            mcf_live: float | None = None
        elif t_post <= 720.0:
            mcf_live = self.amplitude_at(self.ct_s + t_post)
        else:
            _, mcf_live = self._max_amplitude_up_to(t_post)
        if t_post >= 780.0 and mcf_live and mcf_live > 0.0:
            env_now = self._lysis_env_at(t_post)
            env_end = self._lysis_env_at(end_post)
            raw_drop = clamp(100.0 * (1.0 - env_now), 0.0, 100.0)
            if self.ml_pct is not None:
                end_drop = max(0.0, 100.0 * (1.0 - env_end))
                ml_live: float | None = (
                    clamp(raw_drop * (self.ml_pct / end_drop), 0.0, 100.0)
                    if end_drop > 1e-6
                    else 0.0
                )
            else:
                ml_live = raw_drop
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
            "complete": elapsed_run_s >= ROTEM_RUN_DURATION_S,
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
        elapsed = now - self.started_at
        if elapsed < 0.0:
            return {"status": "preparing", "elapsed_run_s": 0.0}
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
        return {
            "status": "complete" if elapsed >= ROTEM_RUN_DURATION_S else "running",
            "elapsed_run_s": min(ROTEM_RUN_DURATION_S, elapsed),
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
    inr: float = 1.0  # International normalized ratio
    cpb_platelet_dysfunction: float = 0.0  # Reversible CPB platelet dysfunction (0-1; Harker 1980)
    bleeding_multiplier: float = 1.0  # Surgical hemorrhage amplification (>= 1.0)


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
        self.baseline_act_s = BASELINE_ACT_S
        self.act_sensitivity_scale = max(0.35, float(act_sensitivity_scale))
        self.state = CoagulationState(act_s=self.baseline_act_s)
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
        # Zero-flow arrest queues plasma-product transfusions and circuit prime dilution until flow resumes.
        self._pending_transfusions: dict[str, tuple[float, float]] = {}
        self._pending_p_dil_log: float = 0.0
        self._pending_b_dil_log: float = 0.0
        # Reference intravascular volumes for reversible hypervolemic hemodilution (Mittermayr 2007; Ruttmann 2002).
        self._pv_base_ml: float | None = None
        self._bv_base_ml: float | None = None
        self._pv_ref_ml: float | None = None
        self._bv_ref_ml: float | None = None
        self._pv_expand: float = 1.0
        self._bv_expand: float = 1.0
        self._last_target_pv_expand: float = 1.0
        self._last_target_bv_expand: float = 1.0
        self._bled_blood_ml: float = 0.0
        self._bled_plasma_ml: float = 0.0
        # Arterial-sample heparin/protamine concentrations lag central venous plasma during low flow.
        self._arterial_hep_u_ml: float = 0.0
        self._arterial_prot_ug_ml: float = 0.0
        self._last_central_hep_u_ml: float = 0.0
        self._last_central_prot_ug_ml: float = 0.0
        self._circulation: float = 1.0

    def reset(self) -> None:
        self.state = CoagulationState(act_s=self.baseline_act_s)
        self._vaso_exposure_ug_ml = 0.0
        self._pending_bolus_vaso_ug_ml = 0.0
        self._complex_rate_mg_min = 0.0
        self.cumulative_protamine_mg = 0.0
        self.reaction_armed = False
        self.reaction_active = False
        self.reaction_severity = 0.0
        self._pending_transfusions.clear()
        self._pending_p_dil_log = 0.0
        self._pending_b_dil_log = 0.0
        self._pv_base_ml = None
        self._bv_base_ml = None
        self._pv_ref_ml = None
        self._bv_ref_ml = None
        self._pv_expand = 1.0
        self._bv_expand = 1.0
        self._last_target_pv_expand = 1.0
        self._last_target_bv_expand = 1.0
        self._bled_blood_ml = 0.0
        self._bled_plasma_ml = 0.0
        self._arterial_hep_u_ml = 0.0
        self._arterial_prot_ug_ml = 0.0
        self._last_central_hep_u_ml = 0.0
        self._last_central_prot_ug_ml = 0.0
        self._circulation = 1.0

    def set_baseline_volumes(self, plasma_volume_ml: float, blood_volume_ml: float) -> None:
        """Anchor euvolemic reference volumes used for reversible hypervolemic hemodilution."""
        pv = max(500.0, float(plasma_volume_ml))
        bv = max(1000.0, float(blood_volume_ml))
        self._pv_base_ml = self._pv_ref_ml = pv
        self._bv_base_ml = self._bv_ref_ml = bv
        self._pv_expand = 1.0
        self._bv_expand = 1.0
        self._last_target_pv_expand = 1.0
        self._last_target_bv_expand = 1.0
        self._bled_blood_ml = 0.0
        self._bled_plasma_ml = 0.0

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
        if amount_mg <= 0.0:
            return
        self.cumulative_protamine_mg += amount_mg
        delta_conc = amount_mg / max(1.0, v1_l)
        circ = clamp01(circulation)
        self._vaso_exposure_ug_ml += delta_conc * circ
        self._pending_bolus_vaso_ug_ml += delta_conc * (1.0 - circ)
        if self.reaction_armed and self._vaso_exposure_ug_ml > 0.15:
            self.reaction_active = True
            self.reaction_armed = False

    @staticmethod
    def _compute_inr(factor_activity_pct: float, fibrinogen_g_l: float) -> float:
        """Compute PT/INR from composite clotting factor activity (%) and severe hypofibrinogenemia."""
        fac = max(8.0, factor_activity_pct)
        inr = (100.0 / fac) ** 0.50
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
        hep_bleed = 0.40 * clamp01((act_s - 150.0) / 330.0)
        fib_def = clamp01((1.5 - st.fibrinogen_g_l) / 1.0)
        plt_def = clamp01((80.0 - st.platelets_10e9_l) / 60.0)
        fac_def = clamp01((50.0 - st.factor_activity_pct) / 35.0)
        dil_bleed = 0.35 * fib_def + 0.25 * plt_def + 0.25 * fac_def
        # Hypothermia (Meng 2003 Q10 ~2; Martini 2005 swine 32 C +57% BT; Harker 1980 baboon <30 C)
        # and acidemia (Martini 2005 pH 7.1 +41% BT; Meng 2003 pH 7.0 -55/-70% enzyme activity).
        cold_bleed = (
            0.25 * clamp01((35.5 - temp_c) / 3.5)
            + 0.15 * clamp01((32.0 - temp_c) / 6.0)
        )
        acid_bleed = 0.35 * clamp01((7.35 - ph) / 0.35)
        ca_bleed = 0.25 * clamp01((0.90 - ionized_calcium_mmol_l) / 0.40)
        # Transient reversible CPB platelet alpha-granule dysfunction (Harker 1980, scaled conservatively
        # for modern membrane oxygenators per Ternström 2010).
        cpb_plt_bleed = 0.20 * clamp01(st.cpb_platelet_dysfunction)
        return 1.0 + hep_bleed + dil_bleed + cold_bleed + acid_bleed + ca_bleed + cpb_plt_bleed

    def _consume_pending_bleed(self) -> None:
        """Apply pending whole-blood hemorrhage volume drops to hypervolemic expansion tracking."""
        if self._bled_blood_ml <= 0.0:
            return
        if self._pv_ref_ml is not None:
            pv_drop = self._bled_plasma_ml / self._pv_ref_ml
            self._pv_expand = max(1.0, self._pv_expand - pv_drop)
            self._last_target_pv_expand = max(1.0, self._last_target_pv_expand - pv_drop)
        if self._bv_ref_ml is not None:
            bv_drop = self._bled_blood_ml / self._bv_ref_ml
            self._bv_expand = max(1.0, self._bv_expand - bv_drop)
            self._last_target_bv_expand = max(1.0, self._last_target_bv_expand - bv_drop)
        self._bled_blood_ml = 0.0
        self._bled_plasma_ml = 0.0

    def _reflected_volumes(self, pv_pre: float, bv_pre: float) -> tuple[float, float]:
        """Return plasma and whole-blood volumes currently reflected in circulating concentrations."""
        pv_mix = (
            max(500.0, self._pv_ref_ml * self._pv_expand)
            if (self._pv_ref_ml is not None and (pv_pre > self._pv_ref_ml or self._pv_expand > 1.0))
            else pv_pre
        )
        bv_mix = (
            max(1000.0, self._bv_ref_ml * self._bv_expand)
            if (self._bv_ref_ml is not None and (bv_pre > self._bv_ref_ml or self._bv_expand > 1.0))
            else bv_pre
        )
        return pv_mix, bv_mix

    def sync_circulation(
        self,
        circulation: float,
        heparin_pk: HeparinPK | None = None,
        protamine_pk: ProtaminePK | None = None,
    ) -> None:
        """Synchronize circulation fraction and central heparin/protamine baselines across rhythm transitions."""
        self._circulation = clamp01(circulation)
        if heparin_pk is not None:
            self._last_central_hep_u_ml = max(0.0, heparin_pk.state.c1 / 1000.0)
        if protamine_pk is not None:
            self._last_central_prot_ug_ml = max(0.0, protamine_pk.state.c1)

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
        if self._pv_ref_ml is None and pv_pre_ml > 0.0:
            self._pv_base_ml = self._pv_ref_ml = max(500.0, float(pv_pre_ml))
        if self._bv_ref_ml is None and bv_pre_ml > 0.0:
            self._bv_base_ml = self._bv_ref_ml = max(1000.0, float(bv_pre_ml))

        self._consume_pending_bleed()
        circ = clamp01(circulation)
        st = self.state
        pv_mix_pre, bv_mix_pre = self._reflected_volumes(max(500.0, pv_pre_ml), max(1000.0, bv_pre_ml))
        if pv_pre_ml > 0.0 and pv_post_ml > pv_pre_ml:
            dv_pv = pv_post_ml - pv_pre_ml
            pv_mix_post = pv_mix_pre + dv_pv
            total_p_log = math.log(pv_mix_post / pv_mix_pre)
            if circ > 0.0:
                p_ratio = math.exp(-circ * total_p_log)
                st.fibrinogen_g_l = max(0.2, st.fibrinogen_g_l * p_ratio)
                st.factor_activity_pct = max(8.0, st.factor_activity_pct * p_ratio)
            if circ < 1.0:
                self._pending_p_dil_log += (1.0 - circ) * total_p_log
            if self._pv_ref_ml is not None:
                old_ref = self._pv_ref_ml
                self._pv_ref_ml = old_ref + dv_pv
                self._pv_expand = max(1.0, pv_mix_post / self._pv_ref_ml)
                self._last_target_pv_expand = max(
                    1.0, (old_ref * self._last_target_pv_expand + dv_pv) / self._pv_ref_ml,
                )
        if bv_pre_ml > 0.0 and bv_post_ml > bv_pre_ml:
            dv_bv = bv_post_ml - bv_pre_ml
            bv_mix_post = bv_mix_pre + dv_bv
            total_b_log = math.log(bv_mix_post / bv_mix_pre)
            if circ > 0.0:
                b_ratio = math.exp(-circ * total_b_log)
                st.platelets_10e9_l = max(10.0, st.platelets_10e9_l * b_ratio)
            if circ < 1.0:
                self._pending_b_dil_log += (1.0 - circ) * total_b_log
            if self._bv_ref_ml is not None:
                old_ref = self._bv_ref_ml
                self._bv_ref_ml = old_ref + dv_bv
                self._bv_expand = max(1.0, bv_mix_post / self._bv_ref_ml)
                self._last_target_bv_expand = max(
                    1.0, (old_ref * self._last_target_bv_expand + dv_bv) / self._bv_ref_ml,
                )
        if circ > 0.0:
            self.sync_hemostasis(
                temp_c=temp_c, ph=ph, ionized_calcium_mmol_l=ionized_calcium_mmol_l,
            )

    def record_blood_loss(
        self, loss_ml: float, cbv_ml: float, *, hematocrit: float | None = None,
    ) -> None:
        """Wash out fibrinogen, clotting factors, and platelets during hemorrhage (Hiippala 1995)."""
        if loss_ml <= 0.0 or cbv_ml <= 0.0:
            return
        self._bled_blood_ml += loss_ml
        if hematocrit is not None:
            self._bled_plasma_ml += loss_ml * clamp(1.0 - hematocrit, 0.0, 1.0)
        else:
            plasma_frac = (
                clamp(self._pv_ref_ml / max(1.0, self._bv_ref_ml), 0.3, 0.85)
                if (self._pv_ref_ml is not None and self._bv_ref_ml is not None)
                else 0.58
            )
            self._bled_plasma_ml += loss_ml * plasma_frac
        frac = loss_ml / max(500.0, cbv_ml)
        st = self.state
        st.fibrinogen_g_l = max(0.2, st.fibrinogen_g_l * math.exp(-WASHOUT_K_FIBRINOGEN * frac))
        st.factor_activity_pct = max(8.0, st.factor_activity_pct * math.exp(-WASHOUT_K_FACTORS * frac))
        st.platelets_10e9_l = max(10.0, st.platelets_10e9_l * math.exp(-WASHOUT_K_PLATELETS * frac))
        st.inr = self._compute_inr(st.factor_activity_pct, st.fibrinogen_g_l)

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
        if volume_ml <= 0.0 or label not in ("ffp", "platelets", "cryoprecipitate"):
            return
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
        pv_mix_pre, bv_mix_pre = self._reflected_volumes(pv_pre, bv_pre)
        pv_mix_post = pv_mix_pre + eff_ret
        bv_mix_post = bv_mix_pre + eff_ret
        st = self.state
        if label == "ffp":
            st.fibrinogen_g_l = min(6.0, (st.fibrinogen_g_l * pv_mix_pre + 2.5 * eff_ret) / pv_mix_post)
            st.factor_activity_pct = min(130.0, (st.factor_activity_pct * pv_mix_pre + 100.0 * eff_ret) / pv_mix_post)
            st.platelets_10e9_l = max(10.0, st.platelets_10e9_l * bv_mix_pre / bv_mix_post)
        elif label == "platelets":
            # One 250 mL apheresis unit delivers ~175 x 10^9 circulating platelets (+35 x 10^9/L in 5 L blood).
            plt_pre = st.platelets_10e9_l
            plt_mass = 35.0 * 5000.0 * (volume_ml / 250.0)
            st.platelets_10e9_l = min(600.0, (plt_pre * bv_mix_pre + plt_mass) / bv_mix_post)
            if st.cpb_platelet_dysfunction > 0.0:
                # Fresh transfused platelets restore hemostatic function proportionally (Harker 1980).
                st.cpb_platelet_dysfunction *= (plt_pre * bv_mix_pre) / max(1e-6, plt_pre * bv_mix_pre + plt_mass)
            st.fibrinogen_g_l = min(6.0, (st.fibrinogen_g_l * pv_mix_pre + 2.2 * eff_ret) / pv_mix_post)
            st.factor_activity_pct = min(130.0, (st.factor_activity_pct * pv_mix_pre + 80.0 * eff_ret) / pv_mix_post)
        elif label == "cryoprecipitate":
            # One 100 mL adult 10-unit pool supplies ~1.8 g fibrinogen (~18 g/L; 340 kDa intravascular
            # macromolecule) plus FVIII/vWF/FXIII, with negligible PT/INR factors and no platelets.
            st.fibrinogen_g_l = min(8.0, (st.fibrinogen_g_l * pv_mix_pre + 18.0 * volume_ml) / pv_mix_post)
            st.factor_activity_pct = max(8.0, st.factor_activity_pct * pv_mix_pre / pv_mix_post)
            st.platelets_10e9_l = max(10.0, st.platelets_10e9_l * bv_mix_pre / bv_mix_post)
        # Advance applied hypervolemic expansion by the transfusion's marginal volume only,
        # preserving any unapplied crystalloid hemodilution lag for step() to settle.
        if self._pv_ref_ml is not None and pv_mix_post > 0.0:
            prev_pv_exp = self._pv_expand
            new_pv_exp = max(1.0, pv_mix_post / self._pv_ref_ml)
            self._pv_expand = new_pv_exp
            self._last_target_pv_expand = max(1.0, self._last_target_pv_expand + (new_pv_exp - prev_pv_exp))
        if self._bv_ref_ml is not None and bv_mix_post > 0.0:
            prev_bv_exp = self._bv_expand
            new_bv_exp = max(1.0, bv_mix_post / self._bv_ref_ml)
            self._bv_expand = new_bv_exp
            self._last_target_bv_expand = max(1.0, self._last_target_bv_expand + (new_bv_exp - prev_bv_exp))
        st.inr = self._compute_inr(st.factor_activity_pct, st.fibrinogen_g_l)

    def record_circuit_discard(
        self,
        pv_pre_ml: float,
        pv_post_ml: float,
        bv_pre_ml: float,
        bv_post_ml: float,
    ) -> None:
        """Sync hypervolemic expansion factors when whole extracorporeal circuit blood is discarded."""
        self._consume_pending_bleed()
        if self._pv_ref_ml is not None and pv_pre_ml > pv_post_ml > 0.0:
            dv_pv = pv_pre_ml - pv_post_ml
            old_ref = self._pv_ref_ml
            base_pv = self._pv_base_ml if self._pv_base_ml is not None else old_ref
            new_ref = max(base_pv, old_ref - dv_pv)
            self._pv_ref_ml = new_ref
            self._pv_expand = max(1.0, (old_ref * self._pv_expand - dv_pv) / new_ref)
            self._last_target_pv_expand = max(
                1.0, (old_ref * self._last_target_pv_expand - dv_pv) / new_ref,
            )
        if self._bv_ref_ml is not None and bv_pre_ml > bv_post_ml > 0.0:
            dv_bv = bv_pre_ml - bv_post_ml
            old_ref = self._bv_ref_ml
            base_bv = self._bv_base_ml if self._bv_base_ml is not None else old_ref
            new_ref = max(base_bv, old_ref - dv_bv)
            self._bv_ref_ml = new_ref
            self._bv_expand = max(1.0, (old_ref * self._bv_expand - dv_bv) / new_ref)
            self._last_target_bv_expand = max(
                1.0, (old_ref * self._last_target_bv_expand - dv_bv) / new_ref,
            )

    def record_circuit_reinfusion(self) -> None:
        """Re-anchor reference volumes to patient baseline when extracorporeal support stops.

        Converts any retained prime volume above baseline into reversible hypervolemic
        expansion without shifting current concentrations so post-bypass diuresis and
        Starling extravasation reconcentrate fibrinogen, factors, and platelets.
        """
        self._consume_pending_bleed()
        if self._pv_ref_ml is not None and self._pv_base_ml is not None and self._pv_ref_ml > self._pv_base_ml:
            old_ref = self._pv_ref_ml
            new_ref = self._pv_base_ml
            self._pv_ref_ml = new_ref
            self._pv_expand = max(1.0, (old_ref * self._pv_expand) / new_ref)
            self._last_target_pv_expand = max(1.0, (old_ref * self._last_target_pv_expand) / new_ref)
        if self._bv_ref_ml is not None and self._bv_base_ml is not None and self._bv_ref_ml > self._bv_base_ml:
            old_ref = self._bv_ref_ml
            new_ref = self._bv_base_ml
            self._bv_ref_ml = new_ref
            self._bv_expand = max(1.0, (old_ref * self._bv_expand) / new_ref)
            self._last_target_bv_expand = max(1.0, (old_ref * self._last_target_bv_expand) / new_ref)

    def sync_hemostasis(
        self,
        *,
        temp_c: float = 37.0,
        ph: float = 7.4,
        ionized_calcium_mmol_l: float = 1.2,
    ) -> None:
        """Recompute INR and active-hemorrhage bleeding multiplier from current hemostasis."""
        st = self.state
        st.inr = self._compute_inr(st.factor_activity_pct, st.fibrinogen_g_l)
        st.bleeding_multiplier = self._compute_bleeding_multiplier(
            st.act_s, temp_c=temp_c, ph=ph, ionized_calcium_mmol_l=ionized_calcium_mmol_l,
        )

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
        hep = max(0.0, heparin_u_ml)
        prot = max(0.0, free_protamine_ug_ml)

        # In the whole-blood ACT cuvette, co-existing free heparin and protamine neutralize
        # stoichiometrically (100 U heparin per mg protamine = 0.1 U/mL per mcg/mL).
        hep_per_prot = HEPARIN_UNITS_PER_MG_PROTAMINE / 1000.0
        net_hep = max(0.0, hep - prot * hep_per_prot)
        excess_prot = max(0.0, prot - hep / hep_per_prot)

        # Heparin prolongation (calibrated to Bull 1975 and Delavenne 2017): ~105 s per U/mL
        # at clinical concentrations, gently saturating toward the 999 s analyzer cap.
        hep_act = (
            105.0 * self.act_sensitivity_scale * net_hep / (1.0 + 0.025 * net_hep)
            if net_hep > 0.0
            else 0.0
        )

        # Excess free protamine paradox (in-vitro blood data in Mochizuki 1998): only protamine
        # above stoichiometric heparin neutralization independently prolongs ACT.
        prot_act = 95.0 * hill_function(excess_prot - 0.5, 26.0, 1.8) if excess_prot > 0.5 else 0.0

        # Early hemodilution shift (Bull 1975) and calibrated mild hypothermia ACT prolongation,
        # blended smoothly so un-heparinized baseline ACT stays exact without a step jump.
        anticoag_blend = clamp01(max(net_hep / 0.15, excess_prot / 1.5))
        hct_drop = max(0.0, min(0.32, baseline_hct) - hematocrit)
        dilution_act = 120.0 * hct_drop * anticoag_blend if hct_drop > 0.0 and anticoag_blend > 0.0 else 0.0
        cold_dt = max(0.0, 35.0 - temp_c)
        temp_act = 3.0 * cold_dt * anticoag_blend if cold_dt > 0.0 and anticoag_blend > 0.0 else 0.0

        # Heparin-independent ACT prolongation from intrinsic clotting-factor dilution and
        # severe hypofibrinogenemia (Baugh 1992: +25.7 s mean on-CPB heparinase ACT;
        # Huyzen 1996: intrinsic factor dilution drives celite ACT prolongation). Zero at baseline.
        fac = max(8.0, float(self.state.factor_activity_pct))
        fib = max(0.0, float(self.state.fibrinogen_g_l))
        fac_def = clamp01((90.0 - fac) / 80.0)
        fib_def = clamp01((1.6 - fib) / 1.4)
        coag_act = 70.0 * (fac_def ** 1.15) + 35.0 * (fib_def ** 1.2)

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
    ) -> ROTEMResult:
        """Compute 37 °C recalcified whole-blood ROTEM channels (EXTEM, INTEM, HEPTEM, FIBTEM, APTEM).

        Calibrated to adult reference ranges and clinical algorithms in Schöchl 2010,
        Weber 2012, Haas 2012, Whiting and DiNardo 2014, and Baksaas-Aasen 2021.
        Citrated whole blood is recalcified and warmed to 37 °C in the cuvette, so
        hypothermia and hypocalcemia are normalized in vitro while blood acidemia,
        dilutional/CPB coagulopathy, heparin/protamine balance, and systemic
        fibrinolysis persist.
        """
        st = self.state
        fib = max(0.0, float(st.fibrinogen_g_l))
        plt = max(0.0, float(st.platelets_10e9_l))
        fac = max(8.0, float(st.factor_activity_pct))
        dys = clamp01(float(st.cpb_platelet_dysfunction))
        lysis = clamp01(float(thrombolysis_level))

        acid_frac = clamp01((7.35 - float(ph)) / 0.35)
        acid_ct = 1.0 + 0.35 * acid_frac
        acid_clot = 1.0 - 0.18 * acid_frac

        hep = max(0.0, float(self._arterial_hep_u_ml))
        prot = max(0.0, float(self._arterial_prot_ug_ml))
        hep_per_prot = HEPARIN_UNITS_PER_MG_PROTAMINE / 1000.0
        net_hep = max(0.0, hep - prot * hep_per_prot)
        excess_prot = max(0.0, prot - hep / hep_per_prot)
        prot_hill = hill_function(max(0.0, excess_prot - 0.5), 26.0, 1.8) if excess_prot > 0.5 else 0.0

        # Fibrinogen-only clot elasticity (FIBTEM, cytochalasin D platelet inhibition):
        # Fib 3.2 g/L -> MCF ~18.5 mm / A10 ~18 mm; Fib 1.5 -> A10 ~10 mm; Fib 1.0 -> A10 ~6 mm
        # (Schöchl 2010; Haas 2012; Weber 2012).
        fib_pow = fib ** 1.35 if fib > 0.0 else 0.0
        e_fib = 44.0 * (fib_pow / (fib_pow + 4.5)) * acid_clot
        mcf_fib_raw = clamp(100.0 * e_fib / (100.0 + e_fib), 0.0, 45.0)
        mcf_fib = 0.0 if mcf_fib_raw < 2.0 else mcf_fib_raw

        # Combined fibrin + platelet elasticity (EXTEM/INTEM/HEPTEM; Whiting and DiNardo 2014):
        # E_tot = E_fib + E_plt; MCF = 100 * E_tot / (100 + E_tot).
        # Normal (Fib 3.2, Plt 250) -> EXTEM MCF ~64 mm, A10 ~60 mm (Schöchl 2010).
        plt_eff = plt * (1.0 - 0.45 * dys)
        e_plt = 260.0 * (plt_eff / (plt_eff + 75.0)) * (fib / (fib + 0.90)) * acid_clot
        e_tot = e_fib + e_plt
        mcf_ex_raw = clamp(100.0 * e_tot / (100.0 + e_tot), 0.0, 85.0)
        mcf_ex = 0.0 if mcf_ex_raw < 2.0 else mcf_ex_raw
        mcf_hep = 0.0 if mcf_ex < 2.0 else clamp(mcf_ex - 1.5, 0.0, 85.0)

        # Clotting times (s): EXTEM neutralizes routine heparin via polybrene up to ~3.5 U/mL;
        # HEPTEM neutralizes heparin via heparinase but retains factor deficiency and excess protamine.
        fib_ct_pen = clamp01((1.0 - fib) / 0.8)
        ct_ex_val = clamp(
            (
                55.0 * (100.0 / fac) ** 0.55
                + 45.0 * fib_ct_pen
                + 25.0 * prot_hill
                + 35.0 * max(0.0, net_hep - 3.5)
            ) * acid_ct,
            25.0,
            MAX_ROTEM_CT_S,
        )
        ct_hep_val = clamp(
            (
                165.0 * (100.0 / fac) ** 0.52
                + 55.0 * fib_ct_pen
                + 80.0 * prot_hill
            ) * acid_ct,
            80.0,
            MAX_ROTEM_CT_S,
        )
        hep_intem_s = 420.0 * self.act_sensitivity_scale * net_hep if net_hep > 0.0 else 0.0
        ct_in_val = clamp(ct_hep_val + hep_intem_s * acid_ct, 80.0, MAX_ROTEM_CT_S)

        ml_val = clamp(3.0 + 72.0 * lysis, 0.0, 100.0)
        li30_val = clamp(98.0 - 62.0 * lysis, 0.0, 100.0)

        def _build_channel(
            ct_s: float,
            mcf_mm: float,
            *,
            base_tau: float,
            ref_mcf: float,
            tau_hep_mult: float = 1.0,
            inhibit_lysis: bool = False,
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
                * acid_ct
                * tau_hep_mult,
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
            eff_li30 = 98.0 if inhibit_lysis else li30_val
            eff_ml = 3.0 if inhibit_lysis else ml_val
            cft_val: float | None = None
            if mcf_mm > 20.0:
                cft_raw = -tau_s * math.log(1.0 - 18.0 / (mcf_mm - 2.0))
                if cft_raw <= 720.0:
                    cft_val = cft_raw
                else:
                    probe = ROTEMChannelResult(
                        ct_s=eff_ct,
                        cft_s=None,
                        alpha_deg=alpha_val,
                        a5_mm=a5_mm,
                        a10_mm=a10_mm,
                        mcf_mm=mcf_mm,
                        li30_pct=eff_li30,
                        ml_pct=eff_ml,
                        tau_s=tau_s,
                    )
                    search_hi = min(1800.0, max(780.0, ROTEM_RUN_DURATION_S - eff_ct))
                    t_peak, peak_amp = probe._max_amplitude_up_to(search_hi)
                    if peak_amp >= 20.0 and t_peak > 720.0:
                        lo, hi = 720.0, t_peak
                        for _ in range(40):
                            mid = 0.5 * (lo + hi)
                            if probe.amplitude_at(eff_ct + mid) >= 20.0:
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
                li30_pct=eff_li30,
                ml_pct=eff_ml,
                tau_s=tau_s,
            )

        extem = _build_channel(ct_ex_val, mcf_ex, base_tau=225.0, ref_mcf=64.0)
        aptem = _build_channel(ct_ex_val, mcf_ex, base_tau=225.0, ref_mcf=64.0, inhibit_lysis=True)
        heptem = _build_channel(ct_hep_val, mcf_hep, base_tau=210.0, ref_mcf=62.5)
        # Smooth heparin attenuation of INTEM firmness down to flatline at CPB-level heparin (Whiting and DiNardo 2014).
        hep_mcf_scale = 1.0 - clamp01((ct_in_val - 450.0) / (MAX_ROTEM_CT_S - 450.0)) ** 1.4
        mcf_in = 0.0 if ct_in_val >= MAX_ROTEM_CT_S - 1e-6 else mcf_hep * hep_mcf_scale
        intem = _build_channel(
            ct_in_val,
            mcf_in,
            base_tau=210.0,
            ref_mcf=62.5,
            tau_hep_mult=1.0 + 0.8 * net_hep,
        )
        fibtem = _build_channel(
            clamp(ct_ex_val * 1.05, 25.0, MAX_ROTEM_CT_S),
            mcf_fib,
            base_tau=185.0,
            ref_mcf=18.5,
        )
        ct_ratio = (
            heptem.ct_s / intem.ct_s
            if (heptem.mcf_mm >= 2.0 and intem.ct_s > 0.0)
            else None
        )
        return ROTEMResult(
            drawn_at=float(drawn_at),
            extem=extem,
            intem=intem,
            heptem=heptem,
            fibtem=fibtem,
            aptem=aptem,
            heptem_intem_ct_ratio=ct_ratio,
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
    ) -> CoagulationState:
        """Advance heparin PK, protamine PK, plasma neutralization, ACT, and protamine hemodynamics."""
        if not math.isfinite(dt) or dt < 0.0:
            return self.state
        circ = clamp01(circulation)
        hep_pre = max(0.0, heparin_pk.state.c1 / 1000.0)
        prot_pre = max(0.0, protamine_pk.state.c1)
        prev_circ = self._circulation
        if prev_circ > 0.0:
            self._arterial_hep_u_ml = max(
                0.0,
                self._arterial_hep_u_ml + prev_circ * (hep_pre - self._last_central_hep_u_ml),
            )
            self._arterial_prot_ug_ml = max(
                0.0,
                self._arterial_prot_ug_ml + prev_circ * (prot_pre - self._last_central_prot_ug_ml),
            )
        self._last_central_hep_u_ml = hep_pre
        self._last_central_prot_ug_ml = prot_pre
        self._circulation = circ
        if circ <= 0.0:
            # Zero-flow arrest isolates arterial coagulation readings from peripheral IV doses
            # until circulation resumes; queued infusions accumulate directly in C1 without
            # clearance or peripheral distribution, alongside pending Type I exposure.
            if dt > 0.0:
                if heparin_rate_u_s > 0.0:
                    heparin_pk.state.c1 += (heparin_rate_u_s * dt) / max(0.5, heparin_pk.v1)
                if protamine_rate_mg_s > 0.0:
                    self.cumulative_protamine_mg += protamine_rate_mg_s * dt
                    infusion_delta = (protamine_rate_mg_s * dt) / max(0.5, protamine_pk.v1)
                    protamine_pk.state.c1 += infusion_delta
                    self._pending_bolus_vaso_ug_ml += 0.35 * infusion_delta
                self._last_central_hep_u_ml = max(0.0, heparin_pk.state.c1 / 1000.0)
                self._last_central_prot_ug_ml = max(0.0, protamine_pk.state.c1)
            return self.state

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
                rem_v = max(0.0, p_vol - dv)
                rem_r = max(0.0, p_ret - dr)
                if rem_v < 1e-3:
                    del self._pending_transfusions[label]
                else:
                    self._pending_transfusions[label] = (rem_v, rem_r)

        pv_now = max(500.0, plasma_volume_ml)
        bv_now = max(1000.0, (pv_now / 0.58) if blood_volume_ml is None else blood_volume_ml)
        if self._pv_ref_ml is None:
            self._pv_base_ml = self._pv_ref_ml = pv_now
        if self._bv_ref_ml is None:
            self._bv_base_ml = self._bv_ref_ml = bv_now
        if (self._pending_p_dil_log > 0.0 or self._pending_b_dil_log > 0.0) and dt > 0.0:
            flush_frac = -math.expm1(-dt * circ / 15.0)
            st_dil = self.state
            if self._pending_p_dil_log > 0.0:
                dp = self._pending_p_dil_log * flush_frac
                p_mult = math.exp(-dp)
                st_dil.fibrinogen_g_l = max(0.2, st_dil.fibrinogen_g_l * p_mult)
                st_dil.factor_activity_pct = max(8.0, st_dil.factor_activity_pct * p_mult)
                self._pending_p_dil_log = max(0.0, self._pending_p_dil_log - dp)
                if self._pending_p_dil_log < 1e-6:
                    self._pending_p_dil_log = 0.0
            if self._pending_b_dil_log > 0.0:
                db = self._pending_b_dil_log * flush_frac
                st_dil.platelets_10e9_l = max(10.0, st_dil.platelets_10e9_l * math.exp(-db))
                self._pending_b_dil_log = max(0.0, self._pending_b_dil_log - db)
                if self._pending_b_dil_log < 1e-6:
                    self._pending_b_dil_log = 0.0
        # Reversible mass-conserving hypervolemic hemodilution from non-bleeding fluid loading
        # (Mittermayr 2007; Ruttmann 2002). Subtract remaining unmixed arrest transfusions so
        # ROSC plasma flush never double-dilutes, and subtract whole-blood hemorrhage volume
        # directly so minor concurrent bleeding does not block urinary/extravasation reconcentration.
        rem_pending_ret = sum(r for _, r in self._pending_transfusions.values())
        pv_eff = max(500.0, pv_now - rem_pending_ret)
        bv_eff = max(1000.0, bv_now - rem_pending_ret)
        self._consume_pending_bleed()
        target_pv_expand = max(1.0, pv_eff / self._pv_ref_ml)
        target_bv_expand = max(1.0, bv_eff / self._bv_ref_ml)
        if dt > 0.0:
            prev_target_pv = self._last_target_pv_expand
            prev_target_bv = self._last_target_bv_expand
            next_pv_expand = max(
                1.0,
                advance_arterial_lag(self._pv_expand, prev_target_pv, target_pv_expand, dt, circ, 15.0),
            )
            if abs(next_pv_expand - self._pv_expand) > 1e-9:
                p_scale = self._pv_expand / next_pv_expand
                self.state.fibrinogen_g_l = clamp(self.state.fibrinogen_g_l * p_scale, 0.2, 8.0)
                self.state.factor_activity_pct = clamp(self.state.factor_activity_pct * p_scale, 8.0, 130.0)
                self._pv_expand = next_pv_expand
            next_bv_expand = max(
                1.0,
                advance_arterial_lag(self._bv_expand, prev_target_bv, target_bv_expand, dt, circ, 15.0),
            )
            if abs(next_bv_expand - self._bv_expand) > 1e-9:
                b_scale = self._bv_expand / next_bv_expand
                self.state.platelets_10e9_l = clamp(self.state.platelets_10e9_l * b_scale, 10.0, 600.0)
                self._bv_expand = next_bv_expand
            self._last_target_pv_expand = target_pv_expand
            self._last_target_bv_expand = target_bv_expand

        if self._pending_bolus_vaso_ug_ml > 0.0 and dt > 0.0:
            # Flush queued arrest/low-flow bolus exposure continuously with circulation
            # so low-flow ROSC or CPB weaning neither deletes dose nor diverges with dt.
            flush_frac = -math.expm1(-dt * circ / 10.0)
            transfer = self._pending_bolus_vaso_ug_ml * flush_frac
            self._vaso_exposure_ug_ml += transfer
            self._pending_bolus_vaso_ug_ml = max(0.0, self._pending_bolus_vaso_ug_ml - transfer)
            if self._pending_bolus_vaso_ug_ml < 1e-6:
                self._pending_bolus_vaso_ug_ml = 0.0
            if self.reaction_armed and self._vaso_exposure_ug_ml > 0.15:
                self.reaction_active = True
                self.reaction_armed = False

        if dt > 0.0:
            st_cpb = self.state
            if cpb_active:
                # Mild membrane-CPB factor/platelet consumption (Ternström 2010: -9 to -14%
                # hemodilution-adjusted over ~72 min) and transient platelet dysfunction (Harker 1980).
                dt_hr = (dt * circ) / 3600.0
                st_cpb.fibrinogen_g_l = max(0.2, st_cpb.fibrinogen_g_l * math.exp(-0.08 * dt_hr))
                st_cpb.factor_activity_pct = max(8.0, st_cpb.factor_activity_pct * math.exp(-0.06 * dt_hr))
                st_cpb.platelets_10e9_l = max(10.0, st_cpb.platelets_10e9_l * math.exp(-0.06 * dt_hr))
                st_cpb.cpb_platelet_dysfunction += (1.0 - st_cpb.cpb_platelet_dysfunction) * (
                    -math.expm1(-dt * circ / 5400.0)
                )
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
            or self._vaso_exposure_ug_ml > 1e-4
            or self._complex_rate_mg_min > 1e-4
            or self.reaction_active
            or self.reaction_severity > 1e-4
        )
        if not has_activity:
            st = self.state
            st.heparin_u_ml = 0.0
            st.protamine_ug_ml = 0.0
            st.act_s = self.compute_act(
                0.0,
                0.0,
                temp_c=temp_c,
                hematocrit=hematocrit,
                baseline_hct=baseline_hct,
            )
            st.protamine_svr_factor = 1.0
            st.protamine_venous_pool_frac = 0.0
            st.protamine_pvr_factor = 1.0
            st.protamine_reaction_active = False
            st.inr = self._compute_inr(st.factor_activity_pct, st.fibrinogen_g_l)
            st.bleeding_multiplier = self._compute_bleeding_multiplier(
                st.act_s, temp_c=temp_c, ph=ph, ionized_calcium_mmol_l=ionized_calcium_mmol_l,
            )
            return st

        # Substep when both heparin and protamine are interacting so PK and second-order binding stay dt-invariant.
        interacting = has_hep and has_prot
        substeps = max(1, math.ceil(dt / 0.25)) if (interacting and dt > 0.25) else 1
        h = dt / substeps
        h_min = h / 60.0

        for _ in range(substeps):
            if has_hep:
                heparin_pk.update_nonlinear_clearance()
                heparin_pk.step(h, heparin_rate_u_s)
            if has_prot:
                protamine_pk.step(h, protamine_rate_mg_s)

            # Track acute protamine input exposure (Type I rate-dependent vasodilation).
            # Slow infusions (e.g., <= 15-25 mg/min) stay below the vasodilation knee
            # because endothelial/histamine clearance (tau ~ 110 s) dissipates input,
            # whereas rapid boluses spike _vaso_exposure_ug_ml sharply.
            if protamine_rate_mg_s > 0.0:
                self.cumulative_protamine_mg += protamine_rate_mg_s * h
                infusion_delta = 0.35 * (protamine_rate_mg_s * h) / max(1.0, protamine_pk.v1)
                self._vaso_exposure_ug_ml += infusion_delta * circ
                self._pending_bolus_vaso_ug_ml += infusion_delta * (1.0 - circ)
            if h > 0.0 and self._vaso_exposure_ug_ml > 0.0:
                self._vaso_exposure_ug_ml *= math.exp(-h * circ / 110.0)
                if self._vaso_exposure_ug_ml < 1e-5:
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

            if h > 0.0:
                inst_complex_rate = bound_this_substep / h_min
                tau_c = 15.0 if inst_complex_rate > self._complex_rate_mg_min else 90.0
                self._complex_rate_mg_min += (inst_complex_rate - self._complex_rate_mg_min) * (
                    -math.expm1(-h * circ / tau_c)
                )
                if self._complex_rate_mg_min < 1e-5:
                    self._complex_rate_mg_min = 0.0

        if self.reaction_armed and (
            self._vaso_exposure_ug_ml > 0.15
            or protamine_pk.state.c1 * circ > 0.5
        ):
            self.reaction_active = True
            self.reaction_armed = False

        # Catastrophic Type III pulmonary vasoconstriction dynamics (Lowenstein 1983).
        if dt > 0.0:
            target_sev = 1.0 if self.reaction_active else 0.0
            if target_sev != self.reaction_severity:
                tau_r = 25.0 if target_sev > self.reaction_severity else 180.0
                self.reaction_severity += (target_sev - self.reaction_severity) * (
                    -math.expm1(-dt * circ / tau_r)
                )
                if self.reaction_severity < 1e-4 and not self.reaction_active:
                    self.reaction_severity = 0.0

        hep_u_ml = max(0.0, heparin_pk.state.c1 / 1000.0)
        prot_ug_ml = max(0.0, protamine_pk.state.c1)
        if dt > 0.0:
            self._arterial_hep_u_ml = max(
                0.0,
                advance_arterial_lag(self._arterial_hep_u_ml, hep_pre, hep_u_ml, dt, circ, 15.0),
            )
            self._arterial_prot_ug_ml = max(
                0.0,
                advance_arterial_lag(self._arterial_prot_ug_ml, prot_pre, prot_ug_ml, dt, circ, 15.0),
            )
            if self._arterial_hep_u_ml < 1e-6 and hep_u_ml == 0.0:
                self._arterial_hep_u_ml = 0.0
            if self._arterial_prot_ug_ml < 1e-6 and prot_ug_ml == 0.0:
                self._arterial_prot_ug_ml = 0.0
        self._last_central_hep_u_ml = hep_u_ml
        self._last_central_prot_ug_ml = prot_ug_ml
        art_hep = self._arterial_hep_u_ml
        art_prot = self._arterial_prot_ug_ml
        act_s = self.compute_act(
            art_hep,
            art_prot,
            temp_c=temp_c,
            hematocrit=hematocrit,
            baseline_hct=baseline_hct,
        )

        # Type I rate-dependent vasodilation (Horrow 1985):
        # Slow infusions produce minimal SVR loss, while rapid boluses drop SVR
        # 25-45% and pool venous capacitance.
        vaso_drive = max(self._vaso_exposure_ug_ml, 0.55 * protamine_pk.state.ce)
        vaso_hill = hill_function(max(0.0, vaso_drive - 4.0), 16.0, 2.0) if vaso_drive > 4.0 else 0.0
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
        st.act_s = act_s
        st.protamine_svr_factor = clamp(svr_factor, 0.45, 1.0)
        st.protamine_venous_pool_frac = clamp(venous_pool_frac, 0.0, 0.18)
        st.protamine_pvr_factor = clamp(pvr_factor, 1.0, 4.8)
        st.protamine_reaction_active = self.reaction_active
        st.inr = self._compute_inr(st.factor_activity_pct, st.fibrinogen_g_l)
        st.bleeding_multiplier = self._compute_bleeding_multiplier(
            act_s, temp_c=temp_c, ph=ph, ionized_calcium_mmol_l=ionized_calcium_mmol_l,
        )
        return st
