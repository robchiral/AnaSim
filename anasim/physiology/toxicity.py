"""Local anesthetic systemic toxicity (lidocaine, bupivacaine, ropivacaine),
lipid emulsion rescue, ASRA resuscitation pharmacology, and opioid rigidity /
reversal dynamics.

Concentrations are mcg/mL for local anesthetics and ng/mL for opioids,
naloxone, flumazenil, and epinephrine; vasopressin is mU/L.

Sources:
- Lidocaine CNS/CV thresholds: Foldes 1960; Jorfeldt 1968; Tucker and Boas 1971;
  Armstrong 1988.
- Bupivacaine and ropivacaine comparative CNS/CV potency, CC/CNS ratios, and
  pregnancy sensitivity: Knudsen 1997 (human volunteers); Feldman 1989 (beagles);
  Reiz 1989 (porcine LAD); Morishima 1985 and Santos 1995 (pregnant vs
  nonpregnant ewes; note Santos 1995 found no pregnancy shift in a blinded design).
- Slow bupivacaine cardiac Na+-channel recovery and rate-dependent conduction
  block: Clarkson and Hondeghem 1985 (guinea pig ventricular muscle).
- Lipophilicity-scaled lipid emulsion partitioning, whole-serum acidemic
  extraction, shuttle, and cardiotonic rescue: Mazoit 2009 (in vitro buffer);
  Ruan 2012 (whole human serum at pH 7.4 vs 6.9); Zausig 2009 (rat heart);
  Litonius 2012, Heinonen 2015, and Dureau 2016 (human volunteers); Kuo and Akpa
  2013 (human PBPK); Fettiplace 2014 (rat bupivacaine); Neal 2018 (ASRA).
- Human two-site (AAG + HSA) Henderson-Hasselbalch pH-dependent protein binding:
  McNamara 1981; Denson 1984; Coyle 1984; Mazoit 1996; Taheri 2003.
- ASRA LAST resuscitation pharmacology: Hiller 2009 (rat high-dose epinephrine
  threshold >= 10 mcg/kg); Di Gregorio 2009 (rat vasopressin ROSC failure,
  acidosis, and pulmonary edema); Zaballos 2019 (porcine NaHCO3 QRS relief).
- Opioid rigidity and glottic closure: Benthuysen 1986; Bennett 1997.
- Competitive opioid and benzodiazepine antagonism: Yassen 2007b; Moss 2020;
  Klotz and Kanto 1988.
"""

from __future__ import annotations

import math

from anasim.core.utils import (
    clamp,
    clamp01,
    clamp_finite,
    hill_function,
    saturate_nonneg,
)

# Sodium-channel block at which no beats are conducted.
SILENT_BLOCK = 0.99

# Competitive antagonist equilibrium dissociation constants (ng/mL at effect site).
# Naloxone Kb is anchored between Moss 2020 (Ki 1.115 nM ~ 0.37 ng/mL free),
# Dowling 2008, and Yassen 2007b (KD 1.87 ng/mL vs high-affinity buprenorphine).
NALOXONE_KB_NG_ML = 0.85
# Flumazenil Kb calibrated to Klotz and Kanto 1988 (10-20 ng/mL plasma reverses
# midazolam sedation; 0.2 mg IV wakes light-moderate sedation within 1-2 min).
FLUMAZENIL_KB_NG_ML = 1.8
# Flumazenil competitive antagonism against remimazolam (Masui 2023 population
# PD model: C50_flum / gamma_ratio = 2.70 / 0.686 = 3.936 ng/mL; Oh 2023; Li 2026).
FLUMAZENIL_REMIMAZOLAM_KB_NG_ML = 2.70 / 0.686

# Comparative local anesthetic toxic potency relative to lidocaine (mcg/mL basis).
# Lidocaine = 1.0 across all endpoints so lidocaine-only kinetics are unchanged.
_BUPI_CNS_POTENCY = 2.0          # Human CNS symptom threshold (Knudsen 1997); animal seizures ~2.5-4.75 mcg/mL (beagle Feldman 1989; ovine Morishima 1985)
_BUPI_CONTRACTILITY_POTENCY = 4.2  # 4:1 vs lidocaine (Reiz 1989)
_BUPI_CONDUCTION_POTENCY = 6.2   # Narrow CC/CNS ~1.4-1.8 with rate-dependent block (Clarkson and Hondeghem 1985; Reiz 1989)
_BUPI_ARRHYTHMIA_POTENCY = 7.0   # High VT/VF incidence (Feldman 1989; Reiz 1989)

_ROPI_CNS_POTENCY = 1.55         # Higher free/total CNS threshold than bupi (Knudsen 1997; Feldman 1989)
_ROPI_CONTRACTILITY_POTENCY = 3.0  # 3:1 vs lidocaine (Reiz 1989)
_ROPI_CONDUCTION_POTENCY = 3.2   # ~2x wider electrophysiologic margin vs bupi (Reiz 1989; Knudsen 1997)
_ROPI_ARRHYTHMIA_POTENCY = 3.4   # Lower malignant arrhythmia propensity vs bupi (Feldman 1989)

# Two-site human serum protein binding (site 1: saturable AAG; site 2: high-capacity HSA)
# at 37 C, pH 7.40: (mw_g_mol, pka_37c, n1p1_uM, k1_per_uM, n2p2_uM, k2_per_uM, ruan_2pct_extract).
# - Lidocaine: McNamara 1981 (n1P1 17 uM, K1 0.13 /uM, n2P2*K2 0.442, pKa 7.87).
# - Bupivacaine: Denson 1984 / Coyle 1984 (n1P1 15.6 uM, K1 1.69 /uM, b2 1.56) reconciled with
#   Mazoit 1996 serum capacity (~20-25 uM); Ruan 2012 (22.3% at 10 mcg/mL + 2% Intralipid).
# - Ropivacaine: Taheri 2003 (AAG KD 2.78 vs 2.97 uM for bupivacaine); Ruan 2012 (~94% bound, 16.5% at 2% Intralipid).
_LA_BINDING_PARAMS: dict[str, tuple[float, float, float, float, float, float, float]] = {
    "lidocaine": (234.34, 7.87, 17.0, 0.130, 6900.0, 6.4e-5, 0.06),
    "bupivacaine": (288.43, 8.10, 20.0, 1.10, 450.0, 0.0045, 0.223),
    "ropivacaine": (274.40, 8.07, 20.0, 1.05, 450.0, 0.0033, 0.165),
}
# Taheri 2003 Eq. A5: neutral LA binds AAG >=8x tighter than cationic LA, with
# QX-314 protein-pocket ionization shift chi = 0.58 over +1 pH unit (10^0.237).
_AAG_CATION_RATIO = 0.02
_AAG_PROTEIN_PH_SLOPE = 0.22
# Denson 1984 Table II / Coyle 1984 Fig. 1A: modest pH effect on HSA hydrophobic binding.
_HSA_CATION_RATIO = 0.20
# Mazoit 2009: pH 7.4 -> 7.0 raises protein-free emulsion Kd 1.68x (K_lip 0.595x).
_LIPID_CATION_RATIO = 0.075


def _hh_affinity_scale(ph: float, pka: float, cation_ratio: float, prot_slope: float = 0.0) -> float:
    """Henderson-Hasselbalch affinity multiplier relative to pH 7.40 (Taheri 2003 Eq. A5)."""
    p = clamp_finite(float(ph), 6.6, 7.8, 7.4)
    f0_p = 1.0 / (1.0 + 10.0 ** (pka - p))
    f0_ref = 1.0 / (1.0 + 10.0 ** (pka - 7.4))
    num = f0_p + cation_ratio * (1.0 - f0_p)
    den = f0_ref + cation_ratio * (1.0 - f0_ref)
    scale = num / den
    if prot_slope != 0.0:
        scale *= 10.0 ** (prot_slope * (p - 7.4))
    return scale


def _solve_two_site_free_uM(
    c_tot_uM: float,
    n1p1_uM: float,
    k1_per_uM: float,
    n2p2_uM: float,
    k2_per_uM: float,
    lipid_kv: float = 0.0,
) -> float:
    """Solve exact two-site (AAG + HSA) + optional linear lipid sink mass balance for free LA (uM)."""
    if not math.isfinite(c_tot_uM):
        return math.inf if c_tot_uM > 0.0 else 0.0
    if c_tot_uM <= 0.0:
        return 0.0
    if c_tot_uM > 1e100:
        return max(0.0, (c_tot_uM - n1p1_uM - n2p2_uM) / (1.0 + lipid_kv))
    b2 = n2p2_uM * k2_per_uM
    lin = 1.0 + lipid_kv + b2
    a = lin * k1_per_uM
    b = lin + n1p1_uM * k1_per_uM - c_tot_uM * k1_per_uM
    c = -c_tot_uM
    scale = max(abs(b), math.sqrt(max(0.0, -4.0 * a * c)))
    if scale > 0.0:
        bs = b / scale
        disc_s = bs * bs - (4.0 * (a / scale)) * (c / scale)
        sqrt_disc = scale * math.sqrt(max(0.0, disc_s))
    else:
        sqrt_disc = 0.0
    if a <= 0.0:
        cf = c_tot_uM / lin
    elif b >= 0.0:
        cf = (-2.0 * c) / (b + sqrt_disc)
    else:
        cf = (-b + sqrt_disc) / (2.0 * a)
    if k2_per_uM > 0.0 and (k2_per_uM > 1e-4 or k2_per_uM * cf > 1e-3):
        for _ in range(5):
            d1 = 1.0 + k1_per_uM * cf
            d2 = 1.0 + k2_per_uM * cf
            f = cf * (1.0 + lipid_kv) + (n1p1_uM * k1_per_uM * cf) / d1 + (n2p2_uM * k2_per_uM * cf) / d2 - c_tot_uM
            df = (1.0 + lipid_kv) + (n1p1_uM * k1_per_uM) / (d1 * d1) + (n2p2_uM * k2_per_uM) / (d2 * d2)
            step = f / df
            cf = max(0.0, cf - step)
            if abs(step) <= 1e-11 * max(1.0, cf):
                break
    return cf


# French 2011 (Clin Toxicol 49:801-809): in vitro 2% Intralipid human-serum
# extraction regression on logP and log10(Vd) (R^2 = 0.88 across 11 tested drugs,
# 55-drug Table 4):
#   % decrease ~ -12.36 + 10.02 * logP + 10.18 * log10(Vd_L_kg).
# Used to quantify concurrent lipid-emulsion sequestration of non-LA lipophilic
# drugs (amiodarone 83%, fentanyl 35%, verapamil 34% in French 2011; propofol ~32%,
# nicardipine ~26%, midazolam ~21%, dexmedetomidine ~18%, and remimazolam ~10%
# are AnaSim extrapolations from the same regression).
_LIPOPHILIC_DRUG_PROPS: dict[str, tuple[float, float]] = {
    # drug: (logP, Vd_L_kg)
    "amiodarone": (7.6, 83.0),
    "fentanyl": (4.0, 5.5),
    "propofol": (3.8, 4.0),
    "nicardipine": (3.8, 1.1),
    "midazolam": (3.1, 1.5),
    "dexmedetomidine": (2.8, 1.7),
    "remimazolam": (2.5, 0.5),
    "verapamil": (3.8, 4.5),
    "bupivacaine": (3.4, 0.7),
    "ropivacaine": (2.9, 0.6),
    "mepivacaine": (1.9, 1.2),
    "lidocaine": (2.3, 1.3),
}
MAX_CUMULATIVE_LIPID_ML_KG = 12.0  # ASRA maximum recommended 20% lipid emulsion dose (Neal 2018)


def french_2011_lipid_extraction(
    drug_or_logp: str | float,
    vd_l_kg: float | None = None,
) -> float:
    """Predicted 2% Intralipid fractional serum extraction (0-0.85) from French 2011 logP + log10(Vd)."""
    if isinstance(drug_or_logp, str):
        props = _LIPOPHILIC_DRUG_PROPS.get(drug_or_logp.strip().lower())
        if props is None:
            return 0.0
        logp, vd = props
    else:
        if not math.isfinite(drug_or_logp) or vd_l_kg is None or not math.isfinite(vd_l_kg) or vd_l_kg <= 0.0:
            return 0.0
        logp, vd = float(drug_or_logp), float(vd_l_kg)
    pct = -12.36 + 10.02 * logp + 10.18 * math.log10(max(0.05, vd))
    return clamp(pct / 100.0, 0.0, 0.85)


def la_free_fraction(
    drug: str,
    conc_ug_ml: float,
    ph: float = 7.4,
    *,
    albumin_g_l: float = 42.0,
    aag_scale: float = 1.0,
) -> float:
    """Human serum unbound fraction fu(C, pH, albumin, AAG) from two-site Henderson-Hasselbalch binding."""
    params = _LA_BINDING_PARAMS.get(drug)
    if params is None:
        return 1.0
    mw, pka, n1p1_ref, k1_ref, n2p2_ref, k2_ref, _ = params
    alb_scale = clamp_finite(float(albumin_g_l) / 42.0, 0.25, 1.5, 1.0)
    aag_s = clamp_finite(float(aag_scale), 0.25, 2.5, 1.0)
    n1p1 = n1p1_ref * aag_s
    n2p2 = n2p2_ref * alb_scale
    ph_safe = clamp_finite(float(ph), 6.6, 7.8, 7.4)
    k1 = k1_ref * _hh_affinity_scale(ph_safe, pka, _AAG_CATION_RATIO, _AAG_PROTEIN_PH_SLOPE)
    k2 = k2_ref * _hh_affinity_scale(ph_safe, pka, _HSA_CATION_RATIO, 0.0)
    if not math.isfinite(conc_ug_ml) or conc_ug_ml > 1e100:
        if math.isnan(conc_ug_ml) or conc_ug_ml <= 0.0:
            return 1.0 / (1.0 + n1p1 * k1 + n2p2 * k2)
        return 1.0
    c_uM = max(0.0, float(conc_ug_ml)) * 1000.0 / mw
    if c_uM <= 1e-9:
        return 1.0 / (1.0 + n1p1 * k1 + n2p2 * k2)
    return _solve_two_site_free_uM(c_uM, n1p1, k1, n2p2, k2) / c_uM


def la_acidemia_free_multiplier(
    drug: str,
    conc_ug_ml: float,
    ph: float,
    *,
    albumin_g_l: float = 42.0,
    aag_scale: float = 1.0,
) -> float:
    """Free-fraction elevation fu(C, pH, alb, AAG) / fu(C, 7.40, 42, 1.0) from acidemia or hypoproteinemia."""
    ph_eff = min(7.40, clamp_finite(float(ph), 6.6, 7.8, 7.40))
    alb_eff = clamp_finite(float(albumin_g_l), 10.5, 63.0, 42.0)
    aag_eff = clamp_finite(float(aag_scale), 0.25, 2.5, 1.0)
    if ph_eff >= 7.40 and abs(alb_eff - 42.0) < 1e-6 and abs(aag_eff - 1.0) < 1e-6:
        return 1.0
    fu_ref = la_free_fraction(drug, conc_ug_ml, 7.40)
    fu_now = la_free_fraction(drug, conc_ug_ml, ph_eff, albumin_g_l=alb_eff, aag_scale=aag_eff)
    return clamp(fu_now / max(1e-9, fu_ref), 0.65, 2.8)


def la_serum_lipid_ph_factor(drug: str, conc_ug_ml: float, ph: float) -> float:
    """Relative whole-serum lipid extraction efficiency at pH vs pH 7.40 (Ruan 2012; Kuo and Akpa 2013).

    In protein-free buffer, acidemia lowers emulsion affinity (Mazoit 2009: Kd 1.68x at pH 7.0).
    In whole human serum, concurrent AAG unbinding releases more free drug into the lipid phase,
    leaving net extraction nearly preserved at clinically relevant concentrations (Ruan 2012:
    22.3% at pH 7.4 vs 23.4% at pH 6.9, P = 0.17) and showing only modest residual impairment
    at extreme concentrations where AAG is saturated.
    """
    if math.isnan(ph) or ph >= 7.40 or drug == "lidocaine" or drug not in _LA_BINDING_PARAMS:
        return 1.0
    mw, pka, n1p1, k1_ref, n2p2, k2_ref, ref_ext = _LA_BINDING_PARAMS[drug]
    # Anchor 2% Intralipid partition capacity K_lip * V_lip at 10 mcg/mL, pH 7.40 (Ruan 2012 Table 2).
    c_anchor_uM = 10.0 * 1000.0 / mw
    cf_anchor = _solve_two_site_free_uM(c_anchor_uM, n1p1, k1_ref, n2p2, k2_ref)
    bf_anchor = (c_anchor_uM - cf_anchor) / max(1e-12, cf_anchor)
    kv_74 = (ref_ext / (1.0 - ref_ext)) * (1.0 + bf_anchor)

    kv_ph = kv_74 * _hh_affinity_scale(ph, pka, _LIPID_CATION_RATIO, 0.0)
    if not math.isfinite(conc_ug_ml) or conc_ug_ml > 1e100:
        if math.isnan(conc_ug_ml) or conc_ug_ml <= 0.0:
            return 1.0
        # At saturating concentrations protein binding is negligible; extraction approaches kv / (1 + kv).
        ext_74 = kv_74 / (1.0 + kv_74)
        ext_ph = kv_ph / (1.0 + kv_ph)
        return clamp(ext_ph / max(1e-9, ext_74), 0.75, 1.05)
    c_uM = max(0.1, float(conc_ug_ml)) * 1000.0 / mw
    cf_74_lip = _solve_two_site_free_uM(c_uM, n1p1, k1_ref, n2p2, k2_ref, lipid_kv=kv_74)
    ext_74 = (cf_74_lip * kv_74) / c_uM

    k1_ph = k1_ref * _hh_affinity_scale(ph, pka, _AAG_CATION_RATIO, _AAG_PROTEIN_PH_SLOPE)
    k2_ph = k2_ref * _hh_affinity_scale(ph, pka, _HSA_CATION_RATIO, 0.0)
    cf_ph_lip = _solve_two_site_free_uM(c_uM, n1p1, k1_ph, n2p2, k2_ph, lipid_kv=kv_ph)
    ext_ph = (cf_ph_lip * kv_ph) / c_uM
    return clamp(ext_ph / max(1e-9, ext_74), 0.75, 1.05)


def _response(concentration: float, onset: float, full: float) -> float:
    fraction = clamp01((concentration - onset) / (full - onset))
    return fraction * fraction * (3.0 - 2.0 * fraction)


def _diastolic_block_rate_factor(hr_bpm: float, tau_recovery_s: float) -> float:
    """Use-dependent cardiac Na+-channel block multiplier vs 60 bpm (Clarkson and Hondeghem 1985).

    Higher heart rates shorten diastolic recovery time T_d relative to channel
    unbinding tau_recovery_s, raising steady-state block for slow-unbinding
    bupivacaine (tau ~ 1.56 s) while leaving fast-unbinding lidocaine (~0.15 s)
    essentially flat at normal rates.
    """
    hr = clamp(hr_bpm, 25.0, 220.0)
    rr_s = 60.0 / hr
    systole_s = min(0.32, 0.35 * math.sqrt(rr_s))
    diastole_s = max(0.06, rr_s - systole_s)
    unrecovered = math.exp(-diastole_s / tau_recovery_s)
    ref_unrecovered = math.exp(-(1.0 - 0.32) / tau_recovery_s)
    # Map channel residual fraction into a bounded conduction potency multiplier (1.0 at 60 bpm).
    return clamp(0.65 + 0.35 * (unrecovered / max(1e-6, ref_unrecovered)), 0.65, 1.55)


class LocalAnestheticToxicity:
    LIPID_HALF_TIME_S = 1200.0
    LIPID_DELIVERY_TAU_S = 60.0

    def __init__(self, weight: float, *, pregnant: bool = False, gestational_age_weeks: float = 0.0):
        if isinstance(weight, bool):
            raise ValueError("weight must be a number, not a boolean")
        if not isinstance(pregnant, bool):
            raise ValueError("pregnant must be a boolean")
        if isinstance(gestational_age_weeks, bool):
            raise ValueError("gestational_age_weeks must be a number, not a boolean")
        self.weight = clamp(float(weight), 1.0, 400.0) if math.isfinite(weight) else 70.0
        ga = float(gestational_age_weeks) if math.isfinite(gestational_age_weeks) else 0.0
        if ga <= 0.0 and pregnant:
            ga = 39.0
        self.gestational_age_weeks = clamp(ga, 0.0, 42.0)
        self.pregnant = self.gestational_age_weeks > 0.0
        self.lipid_ml = 0.0
        self.total_lipid_ml = 0.0
        self.lipid_effect = 0.0
        self.seizure_activity = 0.0
        self.convulsion_intensity = 0.0
        self.neural_depression = 0.0
        self.sympathetic_drive = 0.0
        self.heart_rate_increase = 0.0
        self.svr_increase = 0.0
        self.conduction_block = 0.0
        self._non_lidocaine_conduction_block = 0.0
        self.contractility_loss = 0.0
        self.cardiac_stress = 0.0
        # Slow-unbinding myocardial Na+-channel pools (mcg/mL equivalent, Clarkson and Hondeghem 1985).
        self._bupi_channel_ce = 0.0
        self._ropi_channel_ce = 0.0
        # Multi-beat filtered HR for use-dependent Na+-channel equilibration (~5-10 beats,
        # Clarkson and Hondeghem 1985), preventing discrete-step feedback oscillation with bradycardia.
        self._rate_hr: float | None = None
        # ASRA resuscitation pharmacology harm states (Hiller 2009; Di Gregorio 2009; Neal 2018).
        self.epi_last_harm = 0.0
        self.vaso_last_harm = 0.0
        self.vaso_lung_water_ml_min = 0.0
        self.vaso_lactate_mmol_kg_min = 0.0
        # Track active LAST burden for clinical safety checks and scenario evaluation.
        self.last_severity = 0.0
        self.dominant_agent = "none"
        self.prodromal_cns = 0.0  # Awake pre-convulsive CNS prodrome (tinnitus, perioral numbness, 0-1)

    @property
    def cumulative_lipid_ml_kg(self) -> float:
        return self.total_lipid_ml / self.weight

    @property
    def lipid_overload(self) -> bool:
        """True once cumulative 20% lipid emulsion exceeds ASRA 12 mL/kg ceiling."""
        return self.cumulative_lipid_ml_kg > MAX_CUMULATIVE_LIPID_ML_KG

    def effect_input_fraction_for_lipophilic(self, drug: str) -> float:
        """Lipid-sink effect-site extraction multiplier for non-LA lipophilic drugs (French 2011)."""
        if self.lipid_effect <= 0.0:
            return 1.0
        ext = french_2011_lipid_extraction(drug)
        if ext <= 0.0:
            return 1.0
        return clamp(1.0 - ext * self.lipid_effect, 0.15, 1.0)

    def add_lipid(self, amount_ml: float) -> None:
        if not math.isfinite(amount_ml) or amount_ml <= 0.0:
            return
        self.lipid_ml += amount_ml
        self.total_lipid_ml += amount_ml

    def step_lipid(self, dt: float, circulation: float) -> None:
        if not math.isfinite(dt) or dt <= 0.0 or (self.lipid_ml == 0.0 and self.lipid_effect == 0.0):
            return
        circ = clamp01(circulation)
        # Lipid acts and clears only as blood circulates.
        self.lipid_ml *= math.exp(-math.log(2.0) * dt * circ / self.LIPID_HALF_TIME_S)
        target = self.lipid_ml / (self.lipid_ml + 1.5 * self.weight)
        self.lipid_effect += (target - self.lipid_effect) * -math.expm1(
            -dt * circ / self.LIPID_DELIVERY_TAU_S,
        )

    @property
    def effect_input_fraction(self) -> float:
        """Lidocaine effect-site input fraction under lipid emulsion (Heinonen 2015)."""
        return self.effect_input_fraction_for("lidocaine")

    def effect_input_fraction_for(self, drug: str, *, ph: float = 7.4, concentration_ug_ml: float = 10.0) -> float:
        """Lipophilicity- and whole-serum pH-scaled effect-site input reduction under 20% lipid emulsion.

        - Lidocaine: 0.35 max reduction calibrated to Heinonen 2015 (23% lower 30-min AUC).
        - Ropivacaine: 0.48 max reduction (Dureau 2016: V_IL 5.71 L, -26% Cmax; Ruan 2012).
        - Bupivacaine: 0.68 max reduction (Dureau 2016: V_IL 12.2 L, -30% Cmax; Ruan 2012;
          Litonius 2012 shorter context-sensitive t1/2).
        In whole human serum, AAG unbinding in acidemia offsets lower intrinsic emulsion
        affinity (Mazoit 2009), keeping net extraction nearly preserved at typical LAST
        concentrations (Ruan 2012; Kuo and Akpa 2013).
        """
        if self.lipid_effect <= 0.0:
            return 1.0
        if drug == "lidocaine":
            return 1.0 - 0.35 * self.lipid_effect
        acid_keep = la_serum_lipid_ph_factor(drug, concentration_ug_ml, ph)
        eff_lipid = self.lipid_effect * acid_keep
        if drug == "bupivacaine":
            return 1.0 - 0.68 * eff_lipid
        if drug == "ropivacaine":
            return 1.0 - 0.48 * eff_lipid
        return 1.0 - 0.35 * self.lipid_effect

    @property
    def active(self) -> bool:
        """Whether clinically meaningful local anesthetic systemic toxicity is present."""
        return (
            self.last_severity >= 0.15
            or self.seizure_activity >= 0.10
            or self.conduction_block >= 0.10
            or self.contractility_loss >= 0.10
        )

    def step(
        self,
        dt: float,
        *,
        neural_ce: float,
        cardiac_ce: float,
        ph: float,
        propofol_ce: float,
        midazolam_ce: float,
        mac_sevo: float,
        motor_strength: float,
        cortical_function: float,
        mac_n2o: float = 0.0,
        etomidate_ce: float = 0.0,
        remimazolam_ce: float = 0.0,
        sodium: float = 140.0,
        bupivacaine_neuro_ce: float = 0.0,
        bupivacaine_cv_ce: float = 0.0,
        ropivacaine_neuro_ce: float = 0.0,
        ropivacaine_cv_ce: float = 0.0,
        hr: float = 70.0,
        epi_ce: float = 0.0,
        vaso_ce: float = 0.0,
        flumazenil_ce: float = 0.0,
        txa_cp: float = 0.0,
        circulation: float = 1.0,
        brainstem_viability: float = 1.0,
        albumin_g_l: float = 42.0,
        aag_scale: float = 1.0,
        potassium_meq_l: float = 4.2,
        sao2_pct: float = 98.0,
    ) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            return
        if math.isfinite(
            circulation
            + neural_ce
            + cardiac_ce
            + bupivacaine_neuro_ce
            + bupivacaine_cv_ce
            + ropivacaine_neuro_ce
            + ropivacaine_cv_ce
            + hr
        ):
            circ = clamp01(circulation)
            lido_neuro = 0.0 if neural_ce <= 0.0 else (1e6 if neural_ce > 1e6 else neural_ce)
            lido_cv = 0.0 if cardiac_ce <= 0.0 else (1e6 if cardiac_ce > 1e6 else cardiac_ce)
            bupi_neuro = 0.0 if bupivacaine_neuro_ce <= 0.0 else (1e6 if bupivacaine_neuro_ce > 1e6 else bupivacaine_neuro_ce)
            bupi_cv = 0.0 if bupivacaine_cv_ce <= 0.0 else (1e6 if bupivacaine_cv_ce > 1e6 else bupivacaine_cv_ce)
            ropi_neuro = 0.0 if ropivacaine_neuro_ce <= 0.0 else (1e6 if ropivacaine_neuro_ce > 1e6 else ropivacaine_neuro_ce)
            ropi_cv = 0.0 if ropivacaine_cv_ce <= 0.0 else (1e6 if ropivacaine_cv_ce > 1e6 else ropivacaine_cv_ce)
            hr = clamp(hr, 0.0, 400.0)
        else:
            circ = clamp01(circulation) if math.isfinite(circulation) else (1.0 if circulation > 0.0 else 0.0)
            lido_neuro = max(0.0, min(neural_ce, 1e6)) if math.isfinite(neural_ce) else (1e6 if neural_ce > 0.0 else 0.0)
            lido_cv = max(0.0, min(cardiac_ce, 1e6)) if math.isfinite(cardiac_ce) else (1e6 if cardiac_ce > 0.0 else 0.0)
            bupi_neuro = max(0.0, min(bupivacaine_neuro_ce, 1e6)) if math.isfinite(bupivacaine_neuro_ce) else (1e6 if bupivacaine_neuro_ce > 0.0 else 0.0)
            bupi_cv = max(0.0, min(bupivacaine_cv_ce, 1e6)) if math.isfinite(bupivacaine_cv_ce) else (1e6 if bupivacaine_cv_ce > 0.0 else 0.0)
            ropi_neuro = max(0.0, min(ropivacaine_neuro_ce, 1e6)) if math.isfinite(ropivacaine_neuro_ce) else (1e6 if ropivacaine_neuro_ce > 0.0 else 0.0)
            ropi_cv = max(0.0, min(ropivacaine_cv_ce, 1e6)) if math.isfinite(ropivacaine_cv_ce) else (1e6 if ropivacaine_cv_ce > 0.0 else 0.0)
            hr = clamp(hr, 0.0, 400.0) if math.isfinite(hr) else (400.0 if hr > 0.0 else 70.0)
        if self._rate_hr is None:
            self._rate_hr = hr
        if (
            lido_neuro <= 0.0
            and lido_cv <= 0.0
            and bupi_neuro <= 0.0
            and bupi_cv <= 0.0
            and ropi_neuro <= 0.0
            and ropi_cv <= 0.0
            and self._bupi_channel_ce <= 0.0
            and self._ropi_channel_ce <= 0.0
            and self.seizure_activity == 0.0
            and self.sympathetic_drive == 0.0
            and self.neural_depression == 0.0
            and self.conduction_block == 0.0
            and self.contractility_loss == 0.0
            and self.cardiac_stress == 0.0
            and self.epi_last_harm == 0.0
            and self.vaso_last_harm == 0.0
        ):
            eff_dt = dt * circ if dt > 0.0 else 0.0
            if eff_dt > 0.0 and hr != self._rate_hr:
                self._rate_hr += (hr - self._rate_hr) * -math.expm1(-eff_dt / 8.0)
            self.vaso_lung_water_ml_min = 0.0
            self.vaso_lactate_mmol_kg_min = 0.0
            self.last_severity = 0.0
            self.prodromal_cns = 0.0
            self.dominant_agent = "none"
            self._non_lidocaine_conduction_block = 0.0
            return

        if math.isfinite(
            ph
            + sodium
            + epi_ce
            + vaso_ce
            + midazolam_ce
            + remimazolam_ce
            + propofol_ce
            + etomidate_ce
            + mac_sevo
            + mac_n2o
            + flumazenil_ce
            + txa_cp
        ):
            ph = clamp(ph, 6.5, 7.8)
            sodium = clamp(sodium, 100.0, 180.0)
            epi_ce = 0.0 if epi_ce <= 0.0 else (1e6 if epi_ce > 1e6 else epi_ce)
            vaso_ce = 0.0 if vaso_ce <= 0.0 else (1e6 if vaso_ce > 1e6 else vaso_ce)
            midazolam_ce = midazolam_ce if midazolam_ce > 0.0 else 0.0
            remimazolam_ce = remimazolam_ce if remimazolam_ce > 0.0 else 0.0
            propofol_ce = propofol_ce if propofol_ce > 0.0 else 0.0
            etomidate_ce = etomidate_ce if etomidate_ce > 0.0 else 0.0
            mac_sevo = mac_sevo if mac_sevo > 0.0 else 0.0
            mac_n2o = mac_n2o if mac_n2o > 0.0 else 0.0
            flumazenil_ce = flumazenil_ce if flumazenil_ce > 0.0 else 0.0
            txa_cp = 0.0 if txa_cp <= 0.0 else (1e6 if txa_cp > 1e6 else txa_cp)
        else:
            ph = clamp_finite(ph, 6.5, 7.8, 7.4)
            sodium = clamp_finite(sodium, 100.0, 180.0, 140.0)
            epi_ce = saturate_nonneg(epi_ce, 1e6)
            vaso_ce = saturate_nonneg(vaso_ce, 1e6)
            midazolam_ce = saturate_nonneg(midazolam_ce, 1e6)
            remimazolam_ce = saturate_nonneg(remimazolam_ce, 1e6)
            propofol_ce = saturate_nonneg(propofol_ce, 1e6)
            etomidate_ce = saturate_nonneg(etomidate_ce, 1e6)
            mac_sevo = saturate_nonneg(mac_sevo, 1e6)
            mac_n2o = saturate_nonneg(mac_n2o, 1e6)
            flumazenil_ce = saturate_nonneg(flumazenil_ce, 1e6)
            txa_cp = saturate_nonneg(txa_cp, 1e6)

        # Alkalinization and extracellular Na+ loading accelerate Na+-channel
        # recovery and QRS narrowing (porcine bupivacaine in Zaballos 2019,
        # extrapolated conservatively to lidocaine and ropivacaine).
        alkalemia_relief = 0.22 * clamp01((ph - 7.40) / 0.25)
        sodium_relief = 0.18 * clamp01((sodium - 140.0) / 10.0)
        bicarb_conduction_factor = 1.0 - clamp01(alkalemia_relief + sodium_relief)

        has_long_acting = (
            bupi_neuro > 0.0
            or bupi_cv > 0.0
            or ropi_neuro > 0.0
            or ropi_cv > 0.0
            or self._bupi_channel_ce > 0.0
            or self._ropi_channel_ce > 0.0
        )
        # Pregnancy cardiotoxicity sensitivity for long-acting amide LAs
        # (Morishima 1985 and ASRA Neal 2018; conservative because blinded
        # Santos 1995 did not replicate a pregnancy shift in ewes), ramped across
        # gestation in parallel with hormonal and alpha-1-acid glycoprotein changes (Dallmann 2017).
        preg_scale = clamp01((self.gestational_age_weeks - 6.0) / 28.0)
        preg_bupi = 1.0 + 0.22 * preg_scale
        preg_ropi = 1.0 + 0.08 * preg_scale

        alb_val = clamp_finite(float(albumin_g_l), 10.5, 63.0, 42.0)
        aag_val = clamp_finite(float(aag_scale), 0.25, 2.5, 1.0)
        # Hyperkalemia (>5.5 mEq/L) and hypoxemia (SaO2 <88%) synergistically worsen cardiac LA block.
        k_val = clamp_finite(float(potassium_meq_l), 0.0, 20.0, 4.2)
        sao2_val = clamp_finite(float(sao2_pct), 0.0, 100.0, 98.0)
        metabolic_cv_synergy = (
            1.0
            + 0.22 * clamp01((k_val - 5.5) / 2.0)
            + 0.20 * clamp01((88.0 - sao2_val) / 25.0)
        )

        lido_neuro_eff = (
            lido_neuro * la_acidemia_free_multiplier("lidocaine", lido_neuro, ph, albumin_g_l=alb_val, aag_scale=aag_val)
            if lido_neuro > 0.0
            else 0.0
        )
        bupi_neuro_eff = (
            bupi_neuro * la_acidemia_free_multiplier("bupivacaine", bupi_neuro, ph, albumin_g_l=alb_val, aag_scale=aag_val)
            if bupi_neuro > 0.0
            else 0.0
        )
        ropi_neuro_eff = (
            ropi_neuro * la_acidemia_free_multiplier("ropivacaine", ropi_neuro, ph, albumin_g_l=alb_val, aag_scale=aag_val)
            if ropi_neuro > 0.0
            else 0.0
        )
        neural_raw = (
            lido_neuro_eff
            + _BUPI_CNS_POTENCY * bupi_neuro_eff
            + _ROPI_CNS_POTENCY * ropi_neuro_eff
        )
        # Flumazenil removes tonic GABA-A restraint and slightly lowers LAST seizure threshold
        # (Klotz and Kanto 1988), in addition to antagonizing midazolam_ce.
        flum_proconvulsant = (
            1.0 + 0.18 * hill_function(flumazenil_ce, 5.0, 1.5)
            if flumazenil_ce > 0.0 and neural_raw > 0.0
            else 1.0
        )
        # High plasma tranexamic acid (>40 mcg/mL, especially with renal impairment)
        # competitively inhibits tonic CNS glycine receptors and lowers seizure threshold
        # (mouse neurons/slices and human cardiac-surgery CSF in Lecker 2012); isoflurane
        # (extended to sevoflurane) and propofol reverse this inhibition whereas midazolam does not.
        if txa_cp > 40.0 and neural_raw > 0.0:
            vol_prop_protect = 1.0 - (1.0 - hill_function(mac_sevo, 0.65, 2.0)) * (
                1.0 - hill_function(propofol_ce, 3.0, 2.0)
            )
            txa_proconvulsant = 1.0 + 0.25 * hill_function(txa_cp - 40.0, 120.0, 1.5) * (
                1.0 - 0.70 * vol_prop_protect
            )
        else:
            txa_proconvulsant = 1.0
        neural = neural_raw * flum_proconvulsant * txa_proconvulsant
        lido_cardiac = (
            lido_cv
            * la_acidemia_free_multiplier("lidocaine", lido_cv, ph, albumin_g_l=alb_val, aag_scale=aag_val)
            * metabolic_cv_synergy
            if lido_cv > 0.0
            else 0.0
        )

        # CNS targets depend only on step-constant inputs; integrate alongside cardiac states.
        self.neural_depression = _response(neural_raw, 10.5, 20.0)
        excitation = _response(neural, 5.0, 9.5) * (1.0 - self.neural_depression)
        inhaled_mac = max(0.0, mac_sevo) + 0.5 * max(0.0, mac_n2o)
        remaining_excitation = (
            (1.0 - hill_function(midazolam_ce, 30.0, 2.0))
            * (1.0 - hill_function(remimazolam_ce, 0.18, 2.0))
            * (1.0 - hill_function(propofol_ce, 1.5, 2.0))
            * (1.0 - hill_function(etomidate_ce, 0.25, 2.0))
            * (1.0 - hill_function(inhaled_mac, 0.75, 2.0))
        )
        cortical = clamp01(cortical_function)
        brainstem = clamp_finite(float(brainstem_viability), 0.0, 1.0, 1.0)
        # Awake prodromal CNS symptoms (tinnitus, metallic taste, perioral numbness) emerge before seizures.
        self.prodromal_cns = _response(neural, 2.4, 5.5) * (1.0 - self.neural_depression) * remaining_excitation * cortical
        seizure_target = excitation * remaining_excitation * cortical
        sympathetic_target = (
            _response(neural, 4.2, 9.0)
            * (1.0 - _response(neural_raw, 9.5, 13.5))
            * remaining_excitation
            * cortical
            * brainstem
        )

        # Substep fast coupled Na+-channel, pressor-harm, and CNS onset dynamics at <= 0.25 s,
        # capping standalone huge steps so exponential relaxation stays O(1) without OverflowError.
        dt_eff = min(dt, 86400.0)
        substeps = min(512, max(1, math.ceil(dt_eff / 0.25))) if dt_eff > 0.25 else 1
        h = dt_eff / substeps
        eff_h = h * circ if h > 0.0 else 0.0
        acid_lipid_bupi = 1.0
        acid_lipid_ropi = 1.0
        bupi_rate_mult = 1.0
        ropi_rate_mult = 1.0
        bupi_eff_cv = 0.0
        ropi_eff_cv = 0.0
        cardiac_contract = lido_cardiac
        cardiac_cond = lido_cardiac
        cardiac_arr = lido_cardiac
        for _ in range(substeps):
            if eff_h > 0.0 and hr != self._rate_hr:
                self._rate_hr += (hr - self._rate_hr) * -math.expm1(-eff_h / 8.0)
            if self.lipid_effect > 0.0 and has_long_acting:
                bupi_ref_c = max(bupi_cv, self._bupi_channel_ce)
                ropi_ref_c = max(ropi_cv, self._ropi_channel_ce)
                acid_lipid_bupi = la_serum_lipid_ph_factor("bupivacaine", bupi_ref_c if bupi_ref_c > 0.0 else 10.0, ph)
                acid_lipid_ropi = la_serum_lipid_ph_factor("ropivacaine", ropi_ref_c if ropi_ref_c > 0.0 else 10.0, ph)

            # Slow myocardial Na+-channel unbinding for bupivacaine ("fast-in, slow-out",
            # Clarkson and Hondeghem 1985) and intermediate kinetics for ropivacaine.
            if has_long_acting and eff_h > 0.0:
                shuttle_keep = max(0.25, 1.0 - 0.55 * self.epi_last_harm) * max(0.20, 1.0 - 0.60 * self.vaso_last_harm)
                bupi_shuttle = 1.0 + 3.2 * self.lipid_effect * acid_lipid_bupi * shuttle_keep + 0.8 * (
                    1.0 - bicarb_conduction_factor
                )
                ropi_shuttle = 1.0 + 1.6 * self.lipid_effect * acid_lipid_ropi * shuttle_keep + 0.6 * (
                    1.0 - bicarb_conduction_factor
                )
                bupi_tau = 15.0 if bupi_cv >= self._bupi_channel_ce else (220.0 / bupi_shuttle)
                self._bupi_channel_ce += (bupi_cv - self._bupi_channel_ce) * -math.expm1(-eff_h / bupi_tau)
                if self._bupi_channel_ce < 1e-6 and bupi_cv == 0.0:
                    self._bupi_channel_ce = 0.0
                ropi_tau = 15.0 if ropi_cv >= self._ropi_channel_ce else (75.0 / ropi_shuttle)
                self._ropi_channel_ce += (ropi_cv - self._ropi_channel_ce) * -math.expm1(-eff_h / ropi_tau)
                if self._ropi_channel_ce < 1e-6 and ropi_cv == 0.0:
                    self._ropi_channel_ce = 0.0

            rate_hr = self._rate_hr if self._rate_hr is not None else hr
            bupi_cv_base = max(bupi_cv, self._bupi_channel_ce)
            ropi_cv_base = max(ropi_cv, self._ropi_channel_ce)
            bupi_rate_mult = _diastolic_block_rate_factor(rate_hr, 1.56) if bupi_cv_base > 0.0 else 1.0
            ropi_rate_mult = _diastolic_block_rate_factor(rate_hr, 0.55) if ropi_cv_base > 0.0 else 1.0
            bupi_eff_cv = (
                bupi_cv_base
                * la_acidemia_free_multiplier("bupivacaine", bupi_cv_base, ph, albumin_g_l=alb_val, aag_scale=aag_val)
                * preg_bupi
                * metabolic_cv_synergy
                if bupi_cv_base > 0.0
                else 0.0
            )
            ropi_eff_cv = (
                ropi_cv_base
                * la_acidemia_free_multiplier("ropivacaine", ropi_cv_base, ph, albumin_g_l=alb_val, aag_scale=aag_val)
                * preg_ropi
                * metabolic_cv_synergy
                if ropi_cv_base > 0.0
                else 0.0
            )
            cardiac_contract = (
                lido_cardiac
                + _BUPI_CONTRACTILITY_POTENCY * bupi_eff_cv
                + _ROPI_CONTRACTILITY_POTENCY * ropi_eff_cv
            )
            cardiac_cond = (
                lido_cardiac
                + _BUPI_CONDUCTION_POTENCY * bupi_eff_cv * bupi_rate_mult
                + _ROPI_CONDUCTION_POTENCY * ropi_eff_cv * ropi_rate_mult
            )
            cardiac_arr = (
                lido_cardiac
                + _BUPI_ARRHYTHMIA_POTENCY * bupi_eff_cv * (0.7 + 0.3 * bupi_rate_mult)
                + _ROPI_ARRHYTHMIA_POTENCY * ropi_eff_cv
            )

            # ASRA resuscitation pharmacology (Hiller 2009; Di Gregorio 2009; Neal 2018):
            # With EpinephrinePK v1 = 1.474 L, an ASRA-recommended <=1 mcg/kg bolus peaks at
            # ~18-22 ng/mL (zero harm), whereas >=10 mcg/kg boluses peak at ~180-260 ng/mL and
            # impair lipid rescue and cardiac recovery.
            cardiac_toxic_weight = max(
                clamp01((cardiac_cond - 8.5) / 3.0),
                clamp01((cardiac_contract - 11.5) / 3.0),
            )
            epi_harm_target = _response(max(0.0, epi_ce), 45.0, 140.0) * cardiac_toxic_weight
            vaso_harm_target = _response(max(0.0, vaso_ce), 10.0, 45.0) * cardiac_toxic_weight
            if eff_h > 0.0:
                self.epi_last_harm += (epi_harm_target - self.epi_last_harm) * -math.expm1(
                    -eff_h / (20.0 if epi_harm_target > self.epi_last_harm else 90.0),
                )
                self.vaso_last_harm += (vaso_harm_target - self.vaso_last_harm) * -math.expm1(
                    -eff_h / (25.0 if vaso_harm_target > self.vaso_last_harm else 120.0),
                )
                if self.epi_last_harm < 1e-4 and epi_harm_target == 0.0:
                    self.epi_last_harm = 0.0
                if self.vaso_last_harm < 1e-4 and vaso_harm_target == 0.0:
                    self.vaso_last_harm = 0.0
            if h > 0.0:
                self.seizure_activity += (seizure_target - self.seizure_activity) * -math.expm1(-h / 2.0)
                self.sympathetic_drive += (sympathetic_target - self.sympathetic_drive) * -math.expm1(-h / 5.0)
                if seizure_target == 0.0 and self.seizure_activity < 1e-12:
                    self.seizure_activity = 0.0
                if sympathetic_target == 0.0 and self.sympathetic_drive < 1e-12:
                    self.sympathetic_drive = 0.0

        # Track dominant toxic agent for telemetry/UI/clinical checks.
        bupi_score = max(_BUPI_CNS_POTENCY * bupi_neuro, _BUPI_CONDUCTION_POTENCY * bupi_eff_cv)
        ropi_score = max(_ROPI_CNS_POTENCY * ropi_neuro, _ROPI_CONDUCTION_POTENCY * ropi_eff_cv)
        lido_score = max(lido_neuro, lido_cardiac)
        if bupi_score >= ropi_score and bupi_score >= lido_score and bupi_score > 0.5:
            self.dominant_agent = "bupivacaine"
        elif ropi_score >= lido_score and ropi_score > 0.5:
            self.dominant_agent = "ropivacaine"
        elif lido_score > 0.5:
            self.dominant_agent = "lidocaine"
        else:
            self.dominant_agent = "none"

        # Di Gregorio 2009: vasopressin during LAST arrest causes hemorrhagic pulmonary
        # edema (6/6 rats) and severe lactic acidosis (7.5 vs 2.2 mmol/L).
        self.vaso_lung_water_ml_min = 35.0 * self.vaso_last_harm
        self.vaso_lactate_mmol_kg_min = 0.06 * self.vaso_last_harm
        self.convulsion_intensity = self.seizure_activity * clamp01(motor_strength)
        self.heart_rate_increase = 17.5 * self.sympathetic_drive
        self.svr_increase = 2.4 * self.sympathetic_drive

        # Drug-specific lipophilicity-weighted lipid rescue (Mazoit 2009; Zausig 2009;
        # Kuo and Akpa 2013; Fettiplace 2014; Neal 2018); lidocaine-only uses fixed weights.
        if not has_long_acting:
            eff_lipid = self.lipid_effect * (1.0 - 0.55 * self.epi_last_harm) * (1.0 - 0.60 * self.vaso_last_harm)
            cond_lipid_gain = 0.22
            cont_lipid_gain = 0.35
            arr_lipid_gain = 0.35
            w_long = 0.0
        else:
            total_c = max(1e-9, cardiac_cond)
            w_bupi = (_BUPI_CONDUCTION_POTENCY * bupi_eff_cv * bupi_rate_mult) / total_c
            w_ropi = (_ROPI_CONDUCTION_POTENCY * ropi_eff_cv * ropi_rate_mult) / total_c
            w_lido = lido_cardiac / total_c
            w_long = clamp01(w_bupi + w_ropi)
            # Whole-serum lipid extraction stays nearly preserved in acidemia (Ruan 2012),
            # whereas high-dose epi and vasopressin blunt rescue (Hiller 2009; Di Gregorio 2009).
            pressors_keep = (1.0 - 0.55 * self.epi_last_harm) * (1.0 - 0.60 * self.vaso_last_harm)
            eff_lipid = self.lipid_effect * (
                w_lido + w_bupi * acid_lipid_bupi + w_ropi * acid_lipid_ropi
            ) * pressors_keep
            # Zausig 2009 (isolated rat hearts: bupivacaine, ropivacaine, mepivacaine) found
            # stronger lipid recovery for lipophilic bupivacaine than less lipophilic agents;
            # extended here to lidocaine.
            cond_lipid_gain = 0.22 * w_lido + 0.30 * w_ropi + 0.52 * w_bupi
            cont_lipid_gain = 0.35 * w_lido + 0.42 * w_ropi + 0.64 * w_bupi
            arr_lipid_gain = 0.35 * w_lido + 0.40 * w_ropi + 0.60 * w_bupi

        eff_cardiac_cond = cardiac_cond * (1.0 - cond_lipid_gain * eff_lipid) * bicarb_conduction_factor
        self.conduction_block = _response(eff_cardiac_cond, 18.0, 48.0)
        non_lido_cond = (
            _BUPI_CONDUCTION_POTENCY * bupi_eff_cv * bupi_rate_mult
            + _ROPI_CONDUCTION_POTENCY * ropi_eff_cv * ropi_rate_mult
        )
        if non_lido_cond > 0.0:
            w_bupi_nl = (_BUPI_CONDUCTION_POTENCY * bupi_eff_cv * bupi_rate_mult) / non_lido_cond
            w_ropi_nl = 1.0 - w_bupi_nl
            eff_lipid_nl = self.lipid_effect * (
                w_bupi_nl * acid_lipid_bupi + w_ropi_nl * acid_lipid_ropi
            ) * pressors_keep
            cond_lipid_gain_nl = 0.52 * w_bupi_nl + 0.30 * w_ropi_nl
            eff_non_lido_cond = (
                non_lido_cond
                * (1.0 - cond_lipid_gain_nl * eff_lipid_nl)
                * bicarb_conduction_factor
            )
            self._non_lidocaine_conduction_block = min(
                self.conduction_block,
                _response(eff_non_lido_cond, 18.0, 48.0),
            )
        else:
            self._non_lidocaine_conduction_block = 0.0

        # Direct cardiotonic lipid rescue strengthens once Na+-channel block drops below
        # complete channel paralysis (Neal 2018), weighted smoothly by long-acting LA share.
        cardiotonic_gate = 1.0 - 0.45 * w_long * clamp01((self.conduction_block - 0.75) / 0.25)
        raw_contract = _response(cardiac_contract, 13.0, 42.0) * (
            1.0 - cont_lipid_gain * eff_lipid * cardiotonic_gate
        )
        self.contractility_loss = clamp01(raw_contract + 0.20 * self.vaso_last_harm * (1.0 - raw_contract))

        raw_stress = (
            _response(cardiac_arr, 22.0, 44.0)
            * (1.0 - arr_lipid_gain * eff_lipid)
            * (1.0 - 0.50 * (1.0 - bicarb_conduction_factor))
        )
        pressor_stress = 0.25 * self.epi_last_harm + 0.30 * self.vaso_last_harm
        self.cardiac_stress = clamp01(raw_stress + pressor_stress * (1.0 - raw_stress))
        self.last_severity = clamp01(
            max(self.seizure_activity, self.neural_depression, self.conduction_block, self.contractility_loss)
        )

    @property
    def non_lidocaine_conduction_block(self) -> float:
        """Continuous conduction-block contribution (0-1) from bupivacaine and ropivacaine."""
        return self._non_lidocaine_conduction_block

    @property
    def electrically_silent(self) -> bool:
        return self.conduction_block >= SILENT_BLOCK

    @property
    def unresponsiveness(self) -> float:
        return max(self.neural_depression, clamp01(self.seizure_activity / 0.5))

    @property
    def respiratory_drive(self) -> float:
        return (1.0 - self.neural_depression) * (1.0 - 0.6 * self.seizure_activity)

    @property
    def metabolic_factor(self) -> float:
        # Cerebral seizure activity and muscular convulsions both raise metabolism.
        return 1.0 + 0.3 * self.seizure_activity + 1.2 * self.convulsion_intensity


class OpioidToxicityModel:
    """Rapid-bolus opioid chest-wall/glottic rigidity and acute naloxone withdrawal surge.

    Rigidity ("wooden chest"): rapid high-dose lipophilic opioid administration
    (calibrated for fentanyl >= ~5-7 mcg/kg or remifentanil >= ~2 mcg/kg IV
    bolus, extrapolated from alfentanil 175 mcg/kg in Benthuysen 1986 and
    sufentanil 3 mcg/kg in Bennett 1997) causes supraspinal skeletal-muscle
    rigidity and predominantly glottic vocal-cord closure during mask
    ventilation. Both are abolished by neuromuscular blockade or competitive
    naloxone reversal, and attenuated by concurrent GABAergic induction agents.

    Acute naloxone withdrawal surge: abrupt competitive displacement of high
    mu-opioid occupancy during surgical nociception or hypercapnia precipitates
    a transient catecholamine surge (tachycardia and hypertension).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._adapted_fast_opioid = 0.0
        self._prior_opioid_occ = 0.0
        self.central_rigidity = 0.0     # Supraspinal motor rigidity drive, 0-1 (pre-NMBA)
        self.rigidity = 0.0             # Effective skeletal/laryngeal rigidity, 0-1 (post-NMBA)
        self.glottic_obstruction = 0.0  # Upper-airway vocal cord closure, 0-1
        self.chest_wall_stiffness_add = 0.0  # Added chest-wall elastance ratio
        self.withdrawal_surge = 0.0     # Abrupt naloxone reversal sympathetic surge, 0-1
        self.heart_rate_increase = 0.0  # bpm
        self.svr_increase = 0.0         # Wood units

    @staticmethod
    def _effective_opioid_exposure(
        fentanyl_ce: float,
        remi_ce: float,
        opioid_ce_raw: float,
        naloxone_ce: float,
    ) -> tuple[float, float]:
        fent = saturate_nonneg(fentanyl_ce, 1e6)
        remi = saturate_nonneg(remi_ce, 1e6)
        opioid_raw = saturate_nonneg(opioid_ce_raw, 1e6)
        nal = saturate_nonneg(naloxone_ce, 1e6)
        nal_dr = 1.0 + nal / NALOXONE_KB_NG_ML if nal > 0.0 else 1.0
        eff_fast = (1.4 * fent + remi) / nal_dr
        eff_total = opioid_raw / nal_dr
        curr_occ = hill_function(eff_total, 1.5, 1.5) if eff_total > 0.0 else 0.0
        return eff_fast, curr_occ

    def clear_active_effects(
        self,
        *,
        fentanyl_ce: float = 0.0,
        remi_ce: float = 0.0,
        opioid_ce_raw: float = 0.0,
        naloxone_ce: float = 0.0,
    ) -> None:
        """Clear active rigidity/withdrawal manifestations while preserving adaptation to onboard opioids."""
        eff_fast, curr_occ = self._effective_opioid_exposure(
            fentanyl_ce, remi_ce, opioid_ce_raw, naloxone_ce,
        )
        # Keep adaptation at least equal to current fast-opioid exposure so stop_events()
        # never manufactures new wooden-chest rigidity on steady maintenance opioids.
        self._adapted_fast_opioid = max(self._adapted_fast_opioid, eff_fast)
        self._prior_opioid_occ = curr_occ
        self.central_rigidity = self.rigidity = 0.0
        self.glottic_obstruction = self.chest_wall_stiffness_add = 0.0
        self.withdrawal_surge = self.heart_rate_increase = self.svr_increase = 0.0

    def step(
        self,
        dt: float,
        *,
        fentanyl_ce: float,
        remi_ce: float,
        opioid_ce_raw: float,
        naloxone_ce: float,
        muscle_strength: float,
        propofol_ce: float = 0.0,
        midazolam_ce: float = 0.0,
        remimazolam_ce: float = 0.0,
        mac_sevo: float = 0.0,
        surgical_stress: float = 0.0,
        paco2: float = 40.0,
        circulation: float = 1.0,
        cortical_function: float = 1.0,
        brainstem_viability: float = 1.0,
    ) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            return
        if math.isfinite(fentanyl_ce + remi_ce + opioid_ce_raw + naloxone_ce):
            fent = 0.0 if fentanyl_ce <= 0.0 else (1e6 if fentanyl_ce > 1e6 else fentanyl_ce)
            remi = 0.0 if remi_ce <= 0.0 else (1e6 if remi_ce > 1e6 else remi_ce)
            opioid_raw = 0.0 if opioid_ce_raw <= 0.0 else (1e6 if opioid_ce_raw > 1e6 else opioid_ce_raw)
            nal = 0.0 if naloxone_ce <= 0.0 else (1e6 if naloxone_ce > 1e6 else naloxone_ce)
        else:
            fent = saturate_nonneg(fentanyl_ce, 1e6)
            remi = saturate_nonneg(remi_ce, 1e6)
            opioid_raw = saturate_nonneg(opioid_ce_raw, 1e6)
            nal = saturate_nonneg(naloxone_ce, 1e6)
        nal_dr = 1.0 + nal / NALOXONE_KB_NG_ML if nal > 0.0 else 1.0
        eff_fast = (1.4 * fent + remi) / nal_dr
        eff_total = opioid_raw / nal_dr
        if (
            eff_fast <= 0.0
            and eff_total <= 0.0
            and self._adapted_fast_opioid <= 1e-6
            and self._prior_opioid_occ <= 1e-6
            and self.central_rigidity <= 1e-6
            and self.withdrawal_surge <= 1e-6
        ):
            self.central_rigidity = self.rigidity = 0.0
            self.glottic_obstruction = self.chest_wall_stiffness_add = 0.0
            self.withdrawal_surge = self.heart_rate_increase = self.svr_increase = 0.0
            return

        if math.isfinite(
            circulation + cortical_function + brainstem_viability
            + propofol_ce + midazolam_ce + remimazolam_ce + mac_sevo + muscle_strength
        ):
            circ = clamp01(circulation)
            cortical = clamp01(cortical_function)
            brainstem = clamp01(brainstem_viability)
            propofol_ce = propofol_ce if propofol_ce > 0.0 else 0.0
            midazolam_ce = midazolam_ce if midazolam_ce > 0.0 else 0.0
            remimazolam_ce = remimazolam_ce if remimazolam_ce > 0.0 else 0.0
            mac_sevo = mac_sevo if mac_sevo > 0.0 else 0.0
        else:
            circ = clamp_finite(circulation, 0.0, 1.0, 0.0)
            cortical = clamp_finite(cortical_function, 0.0, 1.0, 0.0)
            brainstem = clamp_finite(brainstem_viability, 0.0, 1.0, 0.0)
            propofol_ce = saturate_nonneg(propofol_ce, 1e6)
            midazolam_ce = saturate_nonneg(midazolam_ce, 1e6)
            remimazolam_ce = saturate_nonneg(remimazolam_ce, 1e6)
            mac_sevo = saturate_nonneg(mac_sevo, 1e6)
            muscle_strength = clamp_finite(muscle_strength, 0.0, 1.0, 0.0)

        # Slow adaptation prevents steady maintenance TIVA infusions from triggering
        # wooden-chest rigidity while preserving rapid-bolus onset (~45-90 s, Benthuysen 1986).
        gaba_attenuation: float | None = None
        curr_occ = hill_function(eff_total, 1.5, 1.5) if eff_total > 0.0 else 0.0
        nal_gate = clamp01((nal - 0.15) / 0.25)
        if nal_gate > 0.0:
            paco2_val = clamp_finite(paco2, 0.0, 200.0, 40.0)
            hypercapnia_stress = clamp01((paco2_val - 46.0) / 18.0)
            stress_mult = 0.35 + 0.65 * max(clamp01(surgical_stress), hypercapnia_stress)
        else:
            stress_mult = 0.0
        cns_intact = cortical * brainstem

        dt_eff = min(dt, 86400.0)
        if (
            dt_eff > 0.25
            and (
                nal_gate > 0.0
                or self.central_rigidity > 0.0
                or self.withdrawal_surge > 0.0
                or (cns_intact > 0.0 and eff_fast - 0.65 * min(self._adapted_fast_opioid, eff_fast) > 7.5)
            )
        ):
            substeps = min(1024, max(1, math.ceil(dt_eff / 0.25)))
        else:
            substeps = 1
        h = dt_eff / substeps
        eff_h = h * circ if h > 0.0 else 0.0
        for _ in range(substeps):
            if eff_h > 0.0 and eff_fast != self._adapted_fast_opioid:
                adapt_tau = 420.0 if eff_fast >= self._adapted_fast_opioid else 180.0
                self._adapted_fast_opioid += (eff_fast - self._adapted_fast_opioid) * -math.expm1(-eff_h / adapt_tau)
            surge = max(0.0, eff_fast - 0.65 * self._adapted_fast_opioid)
            if surge > 7.5 and cns_intact > 0.0:
                if gaba_attenuation is None:
                    gaba_attenuation = (
                        (1.0 - 0.35 * hill_function(propofol_ce, 3.0, 2.0))
                        * (1.0 - 0.30 * hill_function(midazolam_ce, 80.0, 2.0))
                        * (1.0 - 0.30 * hill_function(remimazolam_ce, 0.45, 2.0))
                        * (1.0 - 0.30 * hill_function(mac_sevo, 1.0, 2.0))
                    )
                target_rigidity = _response(surge, 7.5, 16.0) * gaba_attenuation * cns_intact
            else:
                target_rigidity = 0.0
            if target_rigidity != self.central_rigidity:
                rig_dt = max(eff_h, h * (1.0 - cns_intact)) if target_rigidity < self.central_rigidity else eff_h
                if rig_dt > 0.0:
                    tau_rig = 20.0 if target_rigidity > self.central_rigidity else 15.0
                    self.central_rigidity += (target_rigidity - self.central_rigidity) * -math.expm1(-rig_dt / tau_rig)
                    if self.central_rigidity < 1e-4 and target_rigidity == 0.0:
                        self.central_rigidity = 0.0
            if h > 0.0:
                surge_target = 0.0
                if nal_gate > 0.0 and self._prior_opioid_occ > curr_occ + 0.05:
                    displaced = clamp01((self._prior_opioid_occ - curr_occ) / 0.55)
                    surge_target = clamp01(displaced * stress_mult * nal_gate * brainstem)
                if surge_target > self.withdrawal_surge and eff_h > 0.0:
                    self.withdrawal_surge += (surge_target - self.withdrawal_surge) * -math.expm1(-eff_h / 12.0)
                elif self.withdrawal_surge > surge_target:
                    wd_dt = max(eff_h, h * (1.0 - brainstem))
                    if wd_dt > 0.0:
                        self.withdrawal_surge += (surge_target - self.withdrawal_surge) * -math.expm1(-wd_dt / 180.0)
                        if self.withdrawal_surge < 1e-4 and surge_target == 0.0:
                            self.withdrawal_surge = 0.0
                if eff_h > 0.0 and curr_occ != self._prior_opioid_occ:
                    occ_tau = 30.0 if curr_occ >= self._prior_opioid_occ else 120.0
                    self._prior_opioid_occ += (curr_occ - self._prior_opioid_occ) * -math.expm1(-eff_h / occ_tau)

        strength = clamp01(muscle_strength)
        self.rigidity = clamp01(self.central_rigidity * strength)
        # Bennett 1997: closed vocal cords dominate difficult mask ventilation (28/30),
        # while Benthuysen 1986 shows concurrent thoracoabdominal stiffness.
        self.glottic_obstruction = 0.90 * self.rigidity
        self.chest_wall_stiffness_add = 0.85 * self.rigidity
        self.heart_rate_increase = 28.0 * self.withdrawal_surge
        self.svr_increase = 4.5 * self.withdrawal_surge

    def seed_steady_state(
        self,
        fentanyl_ce: float = 0.0,
        remi_ce: float = 0.0,
        opioid_ce_raw: float = 0.0,
        naloxone_ce: float = 0.0,
    ) -> None:
        """Seed opioid adaptation and baseline receptor occupancy for steady-state startup."""
        eff_fast, curr_occ = self._effective_opioid_exposure(
            fentanyl_ce, remi_ce, opioid_ce_raw, naloxone_ce,
        )
        self._adapted_fast_opioid = eff_fast
        self._prior_opioid_occ = curr_occ
        self.central_rigidity = self.rigidity = 0.0
        self.glottic_obstruction = self.chest_wall_stiffness_add = 0.0
        self.withdrawal_surge = self.heart_rate_increase = self.svr_increase = 0.0

    @property
    def metabolic_factor_add(self) -> float:
        """Excess skeletal-muscle O2 consumption during tonic opioid rigidity (Benthuysen 1986)."""
        return 0.25 * self.rigidity
