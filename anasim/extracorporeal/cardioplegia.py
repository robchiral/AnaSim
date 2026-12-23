"""CPB cardioplegia protocols (Buckberg 4:1 blood and del Nido 1:4) and cannula pressure-flow.

Protocol compositions, dosing volumes, and redose windows follow Buckberg 1995,
Ikonomidis 1994, Matte and del Nido 2012, and Ad 2018.
Antegrade versus retrograde myocardial distribution, right-ventricular perfusion
limits, and coronary sinus pressure ceilings follow Partington 1989 (canine),
Ikonomidis 1994, and Allen 1995.
Cannula pressure-flow M-number scaling follows Sinard 1991.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.patient.domain import bounded_number

CARDIOPLEGIA_PROTOCOLS = ("buckberg", "del_nido")
CARDIOPLEGIA_ROUTES = ("antegrade", "retrograde")
CARDIOPLEGIA_PHASES = ("induction", "maintenance", "hot_shot")

# Sinard 1991 Table 2 & 3 cannula M-numbers (DeltaP = 10^M / 7.161e6 * mu^0.25 * Q^1.75 * (rho/0.9982)^0.75).
ARTERIAL_CANNULA_M: dict[int, float] = {
    15: 3.30,
    17: 3.00,
    19: 2.80,
    20: 2.70,
    22: 2.50,
    24: 2.38,
}
VENOUS_CANNULA_M: dict[int, float] = {
    20: 3.60,
    24: 3.25,
    28: 2.85,
    32: 2.55,
    36: 2.45,
}
DEFAULT_ARTERIAL_CANNULA_FR = 22
DEFAULT_VENOUS_CANNULA_FR = 32
ARTERIAL_LINE_HIGH_MMHG = 300.0
CORONARY_SINUS_HIGH_MMHG = 40.0  # Ikonomidis 1994 safe ceiling <=40 mmHg (50 mmHg max in canine Partington 1989)
_BLOOD_DENSITY_G_ML = 1.055
_REFERENCE_VISCOSITY_POISE = 0.030  # Whole blood viscosity at Hct ~41%, 37 °C (Sinard 1991)
_REF_BLOOD_K_MEQ_L = 4.0  # Normal reference autologous blood [K+] for crystalloid bag stoichiometry
_REF_BLOOD_MG_MMOL_L = 0.85  # Normal reference autologous blood [Mg2+] for crystalloid bag stoichiometry


def cannula_m_number(french: int, table: dict[int, float]) -> float:
    """Interpolate Sinard 1991 M-number for an arterial or venous cannula French size."""
    if french in table:
        return table[french]
    sizes = sorted(table)
    fr = clamp(float(french), float(sizes[0]), float(sizes[-1]))
    for idx in range(len(sizes) - 1):
        lo, hi = sizes[idx], sizes[idx + 1]
        if lo <= fr <= hi:
            t = (fr - lo) / (hi - lo)
            return table[lo] + t * (table[hi] - table[lo])
    return table[sizes[-1]]


def sinard_pressure_drop_mmhg(
    flow_ml_min: float,
    m_number: float,
    *,
    viscosity_ratio: float = 1.0,
    density_g_ml: float = _BLOOD_DENSITY_G_ML,
) -> float:
    """Pressure drop (mmHg) across an extracorporeal cannula (Sinard 1991 Eq. 4)."""
    if (
        math.isnan(flow_ml_min)
        or math.isnan(m_number)
        or math.isnan(viscosity_ratio)
        or math.isnan(density_g_ml)
    ):
        return 0.0
    q = clamp_finite(flow_ml_min, 0.0, 1e6, 0.0)
    if q <= 1e-6:
        return 0.0
    m_safe = clamp_finite(m_number, -20.0, 20.0, 0.0)
    mu = max(0.007, _REFERENCE_VISCOSITY_POISE * clamp_finite(viscosity_ratio, 0.25, 1e4, 1.0))
    rho = clamp_finite(density_g_ml, 0.1, 100.0, _BLOOD_DENSITY_G_ML)
    return (
        (10.0 ** m_safe)
        / 7.161e6
        * (mu ** 0.25)
        * (q ** 1.75)
        * ((rho / 0.9982) ** 0.75)
    )


def venous_drainage_cannula_scale(venous_fr: int) -> float:
    """Relative CPB gravity venous drainage conductance normalized to a 32 Fr cannula."""
    m_ref = cannula_m_number(DEFAULT_VENOUS_CANNULA_FR, VENOUS_CANNULA_M)
    m_cur = cannula_m_number(venous_fr, VENOUS_CANNULA_M)
    # Conductance scales inversely with (10^M)^(1/1.75) at equal driving head.
    return clamp((10.0 ** ((m_ref - m_cur) / 1.75)), 0.35, 1.35)


@dataclass(frozen=True, slots=True)
class CardioplegiaRecipe:
    """Delivered mixture composition and protection parameters for one protocol + phase."""

    protocol: str
    phase: str
    crystalloid_fraction: float  # 0.20 for Buckberg 4:1 blood; 0.80 for del Nido 1:4
    delivered_k_meq_l: float
    delivered_mg_mmol_l: float
    delivered_lidocaine_mg_l: float
    default_volume_ml: float
    default_flow_ml_min: float
    default_temp_c: float
    protection_window_s: float  # Cold redose window (s)


CARDIOPLEGIA_RECIPES: dict[tuple[str, str], CardioplegiaRecipe] = {
    # Buckberg 4:1 blood:crystalloid (Buckberg 1995; Ikonomidis 1994; Ad 2018)
    ("buckberg", "induction"): CardioplegiaRecipe(
        protocol="buckberg",
        phase="induction",
        crystalloid_fraction=0.20,
        delivered_k_meq_l=25.0,
        delivered_mg_mmol_l=2.0,
        delivered_lidocaine_mg_l=0.0,
        default_volume_ml=1000.0,
        default_flow_ml_min=250.0,
        default_temp_c=8.0,
        protection_window_s=1200.0,  # 20 min cold redose window
    ),
    ("buckberg", "maintenance"): CardioplegiaRecipe(
        protocol="buckberg",
        phase="maintenance",
        crystalloid_fraction=0.20,
        delivered_k_meq_l=10.0,
        delivered_mg_mmol_l=1.5,
        delivered_lidocaine_mg_l=0.0,
        default_volume_ml=500.0,
        default_flow_ml_min=250.0,
        default_temp_c=8.0,
        protection_window_s=1200.0,  # 20 min redose window
    ),
    ("buckberg", "hot_shot"): CardioplegiaRecipe(
        protocol="buckberg",
        phase="hot_shot",
        crystalloid_fraction=0.20,
        delivered_k_meq_l=10.0,
        delivered_mg_mmol_l=2.0,
        delivered_lidocaine_mg_l=0.0,
        default_volume_ml=500.0,
        default_flow_ml_min=200.0,
        default_temp_c=37.0,
        protection_window_s=600.0,
    ),
    # del Nido 1:4 blood:crystalloid (Matte and del Nido 2012; Ad 2018)
    ("del_nido", "induction"): CardioplegiaRecipe(
        protocol="del_nido",
        phase="induction",
        crystalloid_fraction=0.80,
        delivered_k_meq_l=24.0,
        delivered_mg_mmol_l=7.3,
        delivered_lidocaine_mg_l=98.0,
        default_volume_ml=1000.0,
        default_flow_ml_min=250.0,
        default_temp_c=10.0,
        protection_window_s=4500.0,  # 75 min (60-90 min single-dose protection)
    ),
    ("del_nido", "maintenance"): CardioplegiaRecipe(
        protocol="del_nido",
        phase="maintenance",
        crystalloid_fraction=0.80,
        delivered_k_meq_l=24.0,
        delivered_mg_mmol_l=7.3,
        delivered_lidocaine_mg_l=98.0,
        default_volume_ml=500.0,
        default_flow_ml_min=250.0,
        default_temp_c=10.0,
        protection_window_s=3600.0,  # 60 min redose window
    ),
    ("del_nido", "hot_shot"): CardioplegiaRecipe(
        protocol="del_nido",
        phase="hot_shot",
        crystalloid_fraction=0.80,
        delivered_k_meq_l=12.0,
        delivered_mg_mmol_l=4.0,
        delivered_lidocaine_mg_l=45.0,
        default_volume_ml=400.0,
        default_flow_ml_min=200.0,
        default_temp_c=37.0,
        protection_window_s=600.0,
    ),
}


@dataclass(slots=True)
class CardioplegiaStepOutput:
    """Net biochemical, fluid, thermal, and protection increments from one cardioplegia step."""

    delivered_total_ml: float = 0.0
    net_crystalloid_ml: float = 0.0
    net_k_meq: float = 0.0
    net_mg_mmol: float = 0.0
    net_lidocaine_mg: float = 0.0
    infusate_temp_c: float = 10.0
    hot_shot_energy_boost: float = 0.0
    delivery_pressure_mmhg: float = 0.0
    coronary_sinus_pressure_mmhg: float = 0.0


class CardioplegiaController:
    """Manages Buckberg/del Nido infusion delivery, cannula pressures, and redose protection."""

    def __init__(self) -> None:
        self.myocardial_temp_c: float = 37.0
        self.myocardial_temp_tracked: bool = False
        self.reset()

    def reset(
        self,
        *,
        core_temp_c: float = 37.0,
        preserve_myocardial_temp: bool = False,
        track_myocardial_temp: bool = False,
    ) -> None:
        prev_myo_temp = self.myocardial_temp_c
        prev_tracked = self.myocardial_temp_tracked
        self.protocol: str = "buckberg"
        self.route: str = "antegrade"
        self.phase: str = "induction"
        self.active_infusion: bool = False
        self.infusion_stalled: bool = False
        self.remaining_ml: float = 0.0
        self.flow_ml_min: float = 250.0
        self.temp_c: float = 8.0
        self.total_crystalloid_ml: float = 0.0
        self.dose_count: int = 0
        self.doses_this_clamp: int = 0
        self.had_antegrade_this_clamp: bool = False
        self.had_retrograde_this_clamp: bool = False
        self.protection: float = 0.0  # 0-1 myocardial cardioplegic arrest & metabolic protection
        self._arrest_achieved: bool = False
        if preserve_myocardial_temp and prev_tracked and math.isfinite(prev_myo_temp):
            self.myocardial_temp_c = clamp(float(prev_myo_temp), 4.0, 42.0)
            self.myocardial_temp_tracked = True
        else:
            self.myocardial_temp_c = clamp(float(core_temp_c), 4.0, 42.0) if math.isfinite(core_temp_c) else 37.0
            self.myocardial_temp_tracked = bool(track_myocardial_temp)
        self.protection_window_s: float = 1200.0
        self.time_since_dose_s: float = 0.0
        self.manual_arrest_hold: bool = False  # Manual arrest-hold toggle via set_cpb_cardioplegia(True)
        self.breakthrough: bool = False
        self.last_cs_pressure_mmhg: float = 0.0
        self.last_protocol_used: str = ""
        self.reperfusion_pending: bool = False
        self._dose_recorded: bool = True
        self._dose_delivered_ml: float = 0.0

    def step_myocardial_temperature(
        self,
        dt: float,
        *,
        core_temp_c: float,
        coronary_perfusion: float = 1.0,
    ) -> float:
        """Advance passive and coronary-perfused myocardial rewarming toward core temperature."""
        if not math.isfinite(dt) or dt <= 0.0:
            return self.myocardial_temp_c
        core_t = clamp_finite(core_temp_c, 10.0, 44.0, self.myocardial_temp_c)
        perf = clamp_finite(coronary_perfusion, 0.0, 1.0, 0.0)
        rewarm_rate = perf / 30.0 + (1.0 - perf) / 1800.0
        self.myocardial_temp_c += (core_t - self.myocardial_temp_c) * -math.expm1(-dt * rewarm_rate)
        if abs(self.myocardial_temp_c - core_t) <= 0.01:
            self.myocardial_temp_c = core_t
            self.myocardial_temp_tracked = False
        return self.myocardial_temp_c

    @staticmethod
    def recipe(protocol: str, phase: str) -> CardioplegiaRecipe:
        p = str(protocol).strip().lower()
        if p not in CARDIOPLEGIA_PROTOCOLS:
            choices = ", ".join(CARDIOPLEGIA_PROTOCOLS)
            raise ValueError(f"Unsupported cardioplegia protocol {protocol!r}; choose one of: {choices}")
        ph = str(phase).strip().lower()
        if ph not in CARDIOPLEGIA_PHASES:
            choices = ", ".join(CARDIOPLEGIA_PHASES)
            raise ValueError(f"Unsupported cardioplegia phase {phase!r}; choose one of: {choices}")
        return CARDIOPLEGIA_RECIPES[(p, ph)]

    def start_dose(
        self,
        protocol: str = "buckberg",
        *,
        route: str = "antegrade",
        phase: str = "induction",
        volume_ml: float | None = None,
        flow_ml_min: float | None = None,
        temp_c: float | None = None,
        viscosity_ratio: float = 1.0,
        can_infuse: bool = True,
    ) -> CardioplegiaRecipe:
        """Start an antegrade or retrograde Buckberg or del Nido cardioplegia dose."""
        rec = self.recipe(protocol, phase)
        norm_route = str(route).strip().lower()
        if norm_route not in CARDIOPLEGIA_ROUTES:
            choices = ", ".join(CARDIOPLEGIA_ROUTES)
            raise ValueError(f"Unsupported cardioplegia route {route!r}; choose one of: {choices}")
        vol = rec.default_volume_ml if volume_ml is None else bounded_number(
            "cardioplegia volume", volume_ml, 50.0, 2000.0, unit="mL",
        )
        flow = rec.default_flow_ml_min if flow_ml_min is None else bounded_number(
            "cardioplegia flow", flow_ml_min, 50.0, 500.0, unit="mL/min",
        )
        temp = rec.default_temp_c if temp_c is None else bounded_number(
            "cardioplegia temperature", temp_c, 4.0, 38.0, unit="°C",
        )
        self.protocol = rec.protocol
        self.route = norm_route
        self.phase = rec.phase
        self.remaining_ml = vol
        self.flow_ml_min = flow
        self.temp_c = temp
        self.active_infusion = True
        self.infusion_stalled = not can_infuse
        self.manual_arrest_hold = False
        self._dose_recorded = False
        self._dose_delivered_ml = 0.0
        self.protection_window_s = rec.protection_window_s
        # Preview initial CS pressure with patient viscosity so paused readouts match step 1.
        visc_safe = clamp_finite(viscosity_ratio, 0.2, 10.0, 1.0)
        eff_visc = visc_safe * (1.0 - 0.35 * rec.crystalloid_fraction)
        if norm_route == "antegrade" or not can_infuse:
            self.last_cs_pressure_mmhg = 0.0
        else:
            cold_cs_scale = 1.0 - 0.35 * clamp01((temp - 10.0) / 27.0)
            self.last_cs_pressure_mmhg = flow * 0.145 * (0.75 + 0.25 * max(0.4, eff_visc)) * cold_cs_scale
        return rec

    def stop_infusion(self) -> None:
        self.active_infusion = False
        self.infusion_stalled = False
        self.remaining_ml = 0.0
        self._dose_recorded = True
        self._dose_delivered_ml = 0.0
        self.last_cs_pressure_mmhg = 0.0

    def set_manual_hold(self, arrested: bool) -> None:
        """Hold arrest protection steady under manual toggle until unclamped or stopped."""
        if arrested:
            self.manual_arrest_hold = True
            self.protection = 1.0
            self.time_since_dose_s = 0.0
            self._arrest_achieved = True
            self.breakthrough = False
        else:
            self.manual_arrest_hold = False
            self.stop_infusion()
            self.protection = 0.0
            self._arrest_achieved = False
            self.breakthrough = False
            self.reperfusion_pending = False

    def estimate_cs_pressure(self, *, viscosity_ratio: float = 1.0) -> float:
        """Estimate retrograde coronary sinus pressure (mmHg) for current active infusion settings."""
        if not self.active_infusion or self.infusion_stalled or self.route != "retrograde":
            return 0.0
        rec = self.recipe(self.protocol, self.phase)
        visc_safe = clamp_finite(viscosity_ratio, 0.2, 10.0, 1.0)
        eff_visc = visc_safe * (1.0 - 0.35 * rec.crystalloid_fraction)
        cold_cs_scale = 1.0 - 0.35 * clamp01((self.temp_c - 10.0) / 27.0)
        return self.flow_ml_min * 0.145 * (0.75 + 0.25 * max(0.4, eff_visc)) * cold_cs_scale

    def step(
        self,
        dt: float,
        *,
        cross_clamped: bool,
        core_temp_c: float,
        patient_k_meq_l: float = 4.0,
        patient_mg_mmol_l: float = 0.9,
        coronary_flow_reserve: float = 3.5,
        viscosity_ratio: float = 1.0,
        max_delivered_ml: float | None = None,
        blood_supply_available: bool = True,
        coronary_perfusion: float = 1.0,
        oxygen_availability: float = 1.0,
    ) -> CardioplegiaStepOutput:
        """Advance infusion delivery, cannula/CS pressures, myocardial temperature, and protection."""
        out = CardioplegiaStepOutput(infusate_temp_c=self.temp_c)
        if not math.isfinite(dt) or dt <= 0.0:
            return out

        if not cross_clamped:
            self.stop_infusion()
            self.manual_arrest_hold = False
            self.breakthrough = False
            # Reperfusion washes out cardioplegic arrest and rewarms myocardium in proportion
            # to coronary perfusion; during unclamped zero-flow circulatory arrest (DHCA),
            # cardioplegia protection decays along the same metabolic window until washed out.
            core_t = clamp(core_temp_c, 10.0, 44.0) if math.isfinite(core_temp_c) else self.myocardial_temp_c
            perf = clamp01(coronary_perfusion)
            rewarm_rate = perf / 30.0 + (1.0 - perf) / 1800.0
            self.myocardial_temp_c += (core_t - self.myocardial_temp_c) * -math.expm1(-dt * rewarm_rate)
            if self.protection > 0.0:
                self.time_since_dose_s += dt * (1.0 - perf)
                warm_rate = 1.0 + 0.50 * clamp01((self.myocardial_temp_c - 24.0) / 13.0)
                window = max(300.0, self.protection_window_s / warm_rate)
                overdue_blend = clamp01((self.time_since_dose_s - 0.95 * window) / (0.10 * window))
                intrinsic_decay = (1.0 - overdue_blend) / (window * 2.4) + overdue_blend / 180.0
                washout_rate = perf / 15.0 + (1.0 - perf) * intrinsic_decay
                self.protection = max(0.0, self.protection * math.exp(-dt * washout_rate))
                if self.protection < 1e-3:
                    self.protection = 0.0
            if self.protection < 0.25:
                self._arrest_achieved = False
                self.doses_this_clamp = 0
                self.had_antegrade_this_clamp = False
                self.had_retrograde_this_clamp = False
                self.reperfusion_pending = False
                self.last_protocol_used = ""
            if self.protection <= 0.0:
                self.time_since_dose_s = 0.0
            return out

        cad_severity = clamp01((2.5 - coronary_flow_reserve) / 1.5)
        delivered_ml = 0.0
        unthrottled_ml = 0.0
        rec: CardioplegiaRecipe | None = None
        blood_frac = 0.0
        max_del: float | None = None
        if self.active_infusion and self.remaining_ml > 0.0:
            rec = self.recipe(self.protocol, self.phase)
            blood_frac = 1.0 - rec.crystalloid_fraction
            unthrottled_ml = min(self.remaining_ml, self.flow_ml_min * (dt / 60.0))
            delivered_ml = unthrottled_ml
            if blood_frac > 0.0 and not blood_supply_available:
                delivered_ml = 0.0
            else:
                if max_delivered_ml is not None:
                    max_del = clamp_finite(max_delivered_ml, 0.0, 1e9, 0.0)
                    delivered_ml = min(delivered_ml, max_del)
            self.infusion_stalled = delivered_ml <= 1e-9
        else:
            self.infusion_stalled = False

        if rec is not None and delivered_ml > 1e-9:
            rem_after = max(0.0, self.remaining_ml - delivered_ml)
            if rem_after <= 1e-6 and (max_del is None or delivered_ml + rem_after <= max_del + 1e-12):
                delivered_ml = self.remaining_ml
                rem_after = 0.0
            self._dose_delivered_ml += delivered_ml
            self.remaining_ml = rem_after
            if self.remaining_ml <= 0.0:
                self.active_infusion = False
                self.remaining_ml = 0.0
            meaningful_dose = self._dose_delivered_ml >= 1.0 or self.remaining_ml <= 1e-6
            if not self._dose_recorded and meaningful_dose:
                self._dose_recorded = True
                self.dose_count += 1
                self.doses_this_clamp += 1
                if not self.last_protocol_used or self.doses_this_clamp == 1:
                    self.last_protocol_used = rec.protocol
                self.reperfusion_pending = True

            delivered_l = delivered_ml / 1000.0
            out.delivered_total_ml = delivered_ml
            out.net_crystalloid_ml = delivered_ml * rec.crystalloid_fraction
            # Autologous blood mixed from the circuit contributes zero net electrolyte mass;
            # net K+ and Mg2+ added equal the fixed crystalloid cardioplegia bag stoichiometry.
            out.net_k_meq = max(0.0, (rec.delivered_k_meq_l - blood_frac * _REF_BLOOD_K_MEQ_L) * delivered_l)
            out.net_mg_mmol = max(0.0, (rec.delivered_mg_mmol_l - blood_frac * _REF_BLOOD_MG_MMOL_L) * delivered_l)
            out.net_lidocaine_mg = rec.delivered_lidocaine_mg_l * delivered_l
            out.infusate_temp_c = self.temp_c

            self.total_crystalloid_ml += out.net_crystalloid_ml

            # Delivery pressure mechanics (Partington 1989; Ikonomidis 1994; Allen 1995).
            if delivered_ml >= unthrottled_ml - 1e-9:
                realized_flow = self.flow_ml_min
            else:
                realized_flow = min(self.flow_ml_min, delivered_ml / (dt / 60.0))
            visc_safe = clamp_finite(viscosity_ratio, 0.2, 10.0, 1.0)
            eff_visc = visc_safe * (1.0 - 0.35 * rec.crystalloid_fraction)
            if self.route == "antegrade":
                # Aortic root pressure ~70-100 mmHg at 250 mL/min; rises modestly with CAD stenosis.
                root_r = (0.31 + 0.14 * cad_severity) * max(0.5, eff_visc)
                out.delivery_pressure_mmhg = clamp(realized_flow * root_r, 0.0, 250.0)
                out.coronary_sinus_pressure_mmhg = 0.0
                # Partington 1989 (canine): antegrade maldistribution behind severe CAD limits full arrest coverage;
                # combined antegrade + retrograde perfusion closes the distribution gap (Allen 1995).
                base_cov = 1.0 - 0.30 * cad_severity
                coverage = max(base_cov, 0.98) if self.had_retrograde_this_clamp else base_cov
            else:
                # Retrograde CS catheter: target <=40 mmHg (Ikonomidis 1994; canine Partington 1989).
                # Warm perfusate (37 °C) runs lower CS pressure (~16-28 mmHg at 200-300 mL/min)
                # than cold perfusate (8-10 °C), which exceeds 40 mmHg above ~280-320 mL/min.
                cold_cs_scale = 1.0 - 0.35 * clamp01((self.temp_c - 10.0) / 27.0)
                cs_p = realized_flow * 0.145 * (0.75 + 0.25 * max(0.4, eff_visc)) * cold_cs_scale
                out.delivery_pressure_mmhg = cs_p
                out.coronary_sinus_pressure_mmhg = cs_p
                # Retrograde bypasses epicardial stenoses but underperfuses the RV free wall
                # (canine Partington 1989; human Allen 1995); warm retrograde requires >=200 mL/min
                # to limit coronary venous acidosis (Ikonomidis 1994). Blend smoothly across 22-26 °C.
                warm_blend = clamp01((self.temp_c - 22.0) / 4.0)
                warm_cov = 0.84 * (0.72 + 0.28 * clamp01((realized_flow - 50.0) / 150.0))
                base_cov = 0.90 + warm_blend * (warm_cov - 0.90)
                if self.had_antegrade_this_clamp:
                    combo_floor = 0.98 - 0.06 * warm_blend
                    base_cov = max(base_cov, combo_floor)
                # Excess CS pressure (>60 mmHg) increases arteriovenous shunting and edema (canine Partington 1989).
                coverage = base_cov * (1.0 - 0.15 * clamp01((cs_p - 60.0) / 30.0))

            self.last_cs_pressure_mmhg = (
                out.coronary_sinus_pressure_mmhg if self.active_infusion else 0.0
            )

            # Cooling/warming myocardial temperature during cardioplegia perfusion (~300 g myocardium).
            self.myocardial_temp_c += (self.temp_c - self.myocardial_temp_c) * -math.expm1(-delivered_ml / 350.0)
            target_prot = coverage if rec.phase != "hot_shot" else max(self.protection, 0.70 * coverage)
            self.protection = max(self.protection, min(1.0, self.protection + (target_prot - self.protection) * -math.expm1(-delivered_ml / 220.0)))
            if self.protection >= 0.25:
                self._arrest_achieved = True
            adequate_vol_ml = min(100.0, 0.25 * rec.default_volume_ml)
            adequate_dose = self._dose_delivered_ml + 1e-6 >= adequate_vol_ml and self.protection >= 0.25
            if adequate_dose:
                self.time_since_dose_s = 0.0
                self.breakthrough = False
                self.last_protocol_used = rec.protocol
                if self.route == "antegrade":
                    self.had_antegrade_this_clamp = True
                else:
                    self.had_retrograde_this_clamp = True
            elif self.time_since_dose_s > 0.0:
                self.time_since_dose_s *= math.exp(-delivered_ml / max(50.0, adequate_vol_ml))
            if rec.phase == "hot_shot":
                # Retrograde-only warm reperfusion leaves RV free-wall O2 extraction elevated (Allen 1995);
                # aerobic energy recovery requires oxygenated post-oxygenator perfusate.
                o2_avail = clamp_finite(oxygen_availability, 0.0, 1.0, 0.0)
                hot_shot_base = (
                    0.13 if (self.route == "retrograde" and not self.had_antegrade_this_clamp) else 0.18
                )
                out.hot_shot_energy_boost = (
                    hot_shot_base * o2_avail * (delivered_ml / max(100.0, rec.default_volume_ml))
                )
        else:
            self.last_cs_pressure_mmhg = 0.0
            # Passive ambient/mediastinal equilibration continues under cross-clamp regardless of hold/protection.
            core_t = clamp(core_temp_c, 10.0, 44.0) if math.isfinite(core_temp_c) else self.myocardial_temp_c
            self.myocardial_temp_c += (core_t - self.myocardial_temp_c) * -math.expm1(-dt / 1800.0)
            if not self.manual_arrest_hold and self.protection > 0.0:
                self.time_since_dose_s += dt
                # Warmer myocardium (>24 °C) consumes arrest protection faster (Buckberg 1995; Ad 2018).
                warm_rate = 1.0 + 0.50 * clamp01((self.myocardial_temp_c - 24.0) / 13.0)
                # Protection falls slowly during the safe window and drops sharply once overdue.
                window = max(300.0, self.protection_window_s / warm_rate)
                overdue_blend = clamp01((self.time_since_dose_s - 0.95 * window) / (0.10 * window))
                decay_rate = (1.0 - overdue_blend) / (window * 2.4) + overdue_blend / 180.0
                self.protection = max(0.0, self.protection * math.exp(-dt * decay_rate))
                if self._arrest_achieved and self.protection < 0.25:
                    self.breakthrough = True
        return out

    @property
    def arrest_maintained(self) -> bool:
        """Whether cardioplegic arrest is currently suppressing electromechanical activity."""
        return self.manual_arrest_hold or self.protection >= 0.25

    @property
    def redose_due_s(self) -> float:
        """Estimated seconds remaining before cardioplegia redose is recommended (0 if due)."""
        if self.manual_arrest_hold or self.protection <= 0.0:
            return 0.0
        warm_rate = 1.0 + 0.50 * clamp01((self.myocardial_temp_c - 24.0) / 13.0)
        window = max(300.0, self.protection_window_s / warm_rate)
        return max(0.0, window - self.time_since_dose_s)
