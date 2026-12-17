from __future__ import annotations

import math
from collections import deque

from anasim.core.constants import CONCENTRATION_RATIO_SATURATION
from anasim.core.utils import clamp, clamp01, hill_function
from anasim.patient.patient import Patient
from anasim.patient.variability import TYPICAL, OpioidRateVariability

# Sevoflurane BIS follows an inhibitory sigmoid-Emax curve to an oscillatory
# surgical plateau around 0.75-1.3 MAC before deep burst suppression
# (Olofsen and Dahan 1999 Table 2 and Fig. 5: IC50 1.14% ~= 0.56 MAC at age 42,
# BIS ~47 at 0.75 MAC, ~40-41 at 1 MAC [Kanazawa 2017; Ryu 2018], ~30-35 at
# 1.5 MAC [Paraskeva 2005]). Older adults display higher processed BIS values
# at equal age-adjusted MAC (~+0.9 to +1.6 BIS/decade) because EEG power falls
# and the 1/f spectral slope flattens with age (Purdon 2015; Ni 2019; Kreuzer 2020).
SEVO_BIS_IC50_MAC = 0.54
SEVO_BIS_GAMMA = 3.8
SEVO_BIS_PLATEAU_REF = 36.0  # Oscillatory surgical plateau at reference age 45 yr
SEVO_BIS_AGE_REF = 45.0
SEVO_BIS_AGE_SLOPE = 0.13  # BIS per year of age at equal age-adjusted MAC
SEVO_BIS_BS_C50 = 2.4  # Age-adjusted MAC for 50% deep burst-suppression roll-off
SEVO_BIS_BS_GAMMA = 4.0
# Extra cortical-EEG equilibration lag beyond cerebral perfusion (VolatilePK t1/2 ~2.2 min)
# so end-tidal sevoflurane to BIS t1/2 ke0 matches Olofsen and Dahan 1999 Table 2 (3.5 ± 2.0 min, mean ± SD).
SEVO_BIS_EEG_TAU_S = 90.0
OPIOID_NARCOSIS_THRESHOLD = 4.0  # ng/mL remifentanil-equivalent above analgesic range

# Fentanyl counts as remifentanil at 1.37/1.67 of its concentration: a 50%
# isoflurane MAC reduction needs 1.37 ng/mL remifentanil (Lang 1996) and 1.67
# ng/mL fentanyl (McEwan 1993).
FENTANYL_REMI_POTENCY = 1.37 / 1.67

# Fentanyl attenuation of the pressure response to stimulation, fitted to
# Kazama 1997 Tables 2-3 (measured fentanyl concentrations, absolute intubation
# SBP rises). The effect scales with propofol-equivalent depth; the C50 applies
# at propofol 3.4 mcg/mL.
FENTANYL_PRESSURE_C50 = 6.7
FENTANYL_PRESSURE_GAMMA = 1.9

# Fentanyl attenuation of the HR response, fitted to Kazama 1997 Table 3
# (propofol 7.9-32.6 mcg/mL) with saturating propofol-depth scaling so routine
# clinical bolus inductions (2-4 mcg/mL propofol; Billard 1994; Sawano 2013;
# VitalDB) retain realistic intubation tachycardia while deep propofol reproduces
# Kazama's curve and pure sevoflurane matches Katoh 1999b and equipotent opioids.
FENTANYL_HR_C50 = 1.15  # ng/mL
FENTANYL_HR_GAMMA = 1.32
FENTANYL_HR_PROP_C50 = 3.8  # mcg/mL
FENTANYL_HR_PROP_GAMMA = 3.0
FENTANYL_HR_LONE_FLOOR = 0.56

# Fentanyl lowers the sevoflurane concentration that blocks HR and MAP rises
# to incision (MAC-BAR) by 50, 57, 83, and 92% at 0.78, 1, 3, and 6 ng/mL
# (Katoh 1999a), which 1 / (1 + (C / 0.78)**1.14) reproduces.
FENTANYL_MAC_BAR_C50 = 0.78  # ng/mL
FENTANYL_MAC_BAR_GAMMA = 1.14

# Eleveld-to-Bouillon 2004a propofol scale for loss of response, calibrated to BIS at
# loss of response during stepped induction (Lysakowski 2009).
PROPOFOL_LOC_TRANSFER = 1.3

# Midazolam converts to a saturating propofol equivalent (mcg/mL). At its
# loss-of-response Ce (Albrecht 1999: 499 ng/mL at 26 years, 210 at 71) it
# equals the Bouillon 2004a Bayesian shaking/shouting Ce50 of 3.21 mcg/mL, and
# half the maximum. AnaSim calibrates the maximum.
PROPOFOL_LOSS_OF_RESPONSE = 6.68 * 0.48
MIDAZOLAM_MAX_PROPOFOL_EQUIVALENT = 2.0 * PROPOFOL_LOSS_OF_RESPONSE
MIDAZOLAM_BIS_MAX_PROPOFOL_EQUIVALENT = 0.85 * PROPOFOL_LOSS_OF_RESPONSE
# Benzodiazepines alone cannot abolish movement to surgical incision (Inagaki 1993;
# Hendrickx 2008), capping direct immobility below 1 MAC while volatile/propofol
# GABA-A co-occupancy activates saturable allosteric synergy.
MIDAZOLAM_NOXIOUS_MAX_PROPOFOL_EQUIVALENT = 0.85 * PROPOFOL_LOSS_OF_RESPONSE
MIDAZOLAM_SEVO_SYNERGY_MAC50 = 0.20  # Calibrated MAC at half-maximal volatile-BDZ synergy (Inagaki 1993 halothane extended to sevoflurane)
# Marty 1986a: 0.3 mg/kg IV midazolam with low-flow nasal O2 raised PaCO2 from
# 38 to 45-46 mmHg while preserving spontaneous breathing; the ceiling is a calibration.
MIDAZOLAM_RESPIRATORY_MAX_PROPOFOL_EQUIVALENT = 1.25
# Short 1992: midazolam with propofol needs 37% less than additive doses for
# hypnosis (u_p = u_m = 0.315 at the 50% isobole). Because midazolam converts
# through a saturating Hill-1 curve (2 u_m / (1 + u_m) = 0.479 at u_m = 0.315),
# an interaction coefficient of 1.364 hits P(LOC) = 0.50 at equal shares. The
# propofol share is capped at loss of response, the endpoint Short measured.
# EEG/BIS sparing is smaller than clinical-hypnosis synergy (~20% cumulative propofol
# ED50 reduction to EEG burst suppression after premedication in Wilder-Smith 2001;
# AnaSim caps midazolam EEG contribution consistently with Glass 1997's ceiling).
MIDAZOLAM_PROPOFOL_SYNERGY = 1.364
MIDAZOLAM_PROPOFOL_BIS_SYNERGY = 0.25

# Etomidate (mcg/mL whole blood) converts to propofol at equal
# loss-of-response concentrations: the plasma OAA/S Ce50 is 0.554 mcg/mL
# (Kaneda 2011), about 0.50 in whole blood (Arden 1986 plasma:blood ratio).
# Its respiratory conversion is calibrated separately: in Choi 1985, 0.3 mg/kg
# IV etomidate cut hypercapnic CO2-response slope to 24% while preserving tidal
# volume and resting ventilation better than methohexital (review: Valk and Struys 2021).
ETOMIDATE_LOSS_OF_RESPONSE = 0.50
ETOMIDATE_RESPIRATORY_PROPOFOL_RATIO = 2.0  # Calibrated independently of clinical response.

# Ketamine (mcg/mL; Idvall 1979 reports umol/L): patients woke at 0.64 mcg/mL,
# and 2.2 mcg/mL with 65% nitrous oxide (about 0.65 MAC) gave adequate surgical
# conditions under neuromuscular block. Taking that combination as about 1.3
# MAC makes 3.5 mcg/mL 1 MAC; the study measured no MAC endpoint. Ketamine
# raises BIS paradoxically during GABAergic anesthesia via high-frequency EEG.
KETAMINE_LOSS_OF_RESPONSE = 0.64
KETAMINE_MAC_EQUIVALENT = 3.5

# Bouillon 2004a pre-opioid intensity of laryngoscopy for movement, and smooth
# extubation airway-reflex intensity (Inomata 1999; Lee 2009a).
LARYNGOSCOPY_INTENSITY = 0.83
# Supraglottic airway tolerance requires deeper hypnosis than extubation
# (Casati 1999: propofol Cpt 4.3 ± 0.8 mcg/mL [mean ± SD], Cpt95 6 mcg/mL; Tanaka 1999:
# sevoflurane MAC_LMA 2.00%; Heyse 2012: sevoflurane C50 2.09%).
SGA_INTENSITY = 0.72
# Oropharyngeal airway tolerance lies between extubation and SGA
# (Casati 1999: COPA Cpt 3.2 ± 0.6 mcg/mL [mean ± SD]; Tanaka 1999: MAC_COPA 1.17-1.33%).
OPA_INTENSITY = 0.52
EXTUBATION_INTENSITY = 0.44

# Lidocaine blunts stimulation without a baseline hypnotic or BIS effect
# (Hans 2010; Altermatt 2012). The 4.2% attenuation per mcg/mL is calibrated
# from human N2O / canine halothane data (Himes 1977) and intubation-response data.
LIDOCAINE_BLOCK_PER_MCG_ML = 0.042

# Nitrous oxide is less than additive with sevoflurane for response to command.
# Katoh 1997's logistic fit (Table 1) gives the 50% isobole s + n - k s n = 1
# in MAC-awake fractions, with k = b12 x (N2O MAC-awake) / b_sevo. Fractions in
# the product are capped near the studied range so each agent always adds effect.
N2O_SEVO_AWAKE_INTERACTION = 0.135 * (11.06 / 0.1677) / 16.653


def hypothermia_narcosis_fraction(temp_c: float) -> float:
    """Loss of consciousness (0-1) from direct hypothermic cerebral depression below 33 °C."""
    if temp_c >= 33.0:
        return 0.0
    return clamp01((33.0 - temp_c) / 5.5) ** 1.6


def midazolam_loss_of_response(age: float) -> float:
    """Midazolam Ce (ng/mL) for loss of response, log-linear in age (Albrecht 1999)."""
    safe_age = clamp(float(age), 18.0, 110.0) if math.isfinite(age) else 40.0
    return 499.0 * (210.0 / 499.0) ** ((safe_age - 26.0) / 45.0)


_LN2 = math.log(2.0)


def _nonneg_drug_value(val: float) -> float:
    """Sanitize a drug concentration/MAC: NaN or <=0 -> 0.0, +inf -> finite saturating ceiling."""
    if math.isnan(val) or val <= 0.0:
        return 0.0
    return 1e9 if math.isinf(val) else float(val)


def hypnotic_equivalent(
    ce_prop: float,
    ce_etomidate: float,
    ce_midazolam: float,
    midazolam_c50: float,
    age_factor: float = 1.0,
    ventilation: bool = False,
    bis: bool = False,
    *,
    mac_sevo: float = 0.0,
    noxious: bool = False,
) -> float:
    """Propofol-equivalent Ce (mcg/mL) of propofol, etomidate, and midazolam (ng/mL).

    Etomidate and midazolam convert at the patient's propofol potency for the
    endpoint (`age_factor`), so they keep only their own age effects (Arden
    1986; Albrecht 1999). With `ventilation`, etomidate and midazolam use their
    separate respiratory conversions. With `bis`, midazolam reflects its EEG beta
    ceiling and modest propofol/volatile EEG synergy (Glass 1997; Wilder-Smith
    2001). With `noxious`, midazolam caps direct immobility below 1 MAC while
    retaining saturable volatile/propofol synergy (Inagaki 1993; Hendrickx 2008).
    """
    age_f = age_factor if (math.isfinite(age_factor) and age_factor > 0.0) else 1.0
    loss_of_response = PROPOFOL_LOSS_OF_RESPONSE * age_f
    ce_eto_v = _nonneg_drug_value(ce_etomidate)
    if ce_eto_v > 0.0:
        etomidate = (
            ce_eto_v * ETOMIDATE_RESPIRATORY_PROPOFOL_RATIO
            if ventilation
            else ce_eto_v * loss_of_response / ETOMIDATE_LOSS_OF_RESPONSE
        )
    else:
        etomidate = 0.0
    ce_prop = _nonneg_drug_value(ce_prop) + etomidate
    if math.isnan(ce_midazolam) or ce_midazolam <= 0.0:
        return ce_prop
    if bis:
        midaz_max = MIDAZOLAM_BIS_MAX_PROPOFOL_EQUIVALENT
    elif ventilation:
        midaz_max = MIDAZOLAM_RESPIRATORY_MAX_PROPOFOL_EQUIVALENT
    elif noxious:
        midaz_max = MIDAZOLAM_NOXIOUS_MAX_PROPOFOL_EQUIVALENT
    else:
        midaz_max = MIDAZOLAM_MAX_PROPOFOL_EQUIVALENT
    if math.isinf(ce_midazolam):
        midaz_frac = 1.0
    else:
        c50 = midazolam_c50 if (math.isfinite(midazolam_c50) and midazolam_c50 > 0.0) else 1.0
        midaz_frac = ce_midazolam / (ce_midazolam + c50)
    midazolam = midaz_max * age_f * midaz_frac
    propofol_share = min(ce_prop / loss_of_response, 1.0)
    sevo_val = _nonneg_drug_value(mac_sevo)
    sevo_share = sevo_val / (sevo_val + MIDAZOLAM_SEVO_SYNERGY_MAC50) if sevo_val > 0.0 else 0.0
    gaba_share = 1.0 - (1.0 - propofol_share) * (1.0 - sevo_share)
    synergy = MIDAZOLAM_PROPOFOL_BIS_SYNERGY if bis else MIDAZOLAM_PROPOFOL_SYNERGY
    return ce_prop + midazolam * (1.0 + synergy * gaba_share)


def opioid_equivalent(remi: float, fentanyl: float, morphine: float = 0.0, hydromorphone: float = 0.0) -> float:
    """Remifentanil equivalent (ng/mL).

    Morphine and hydromorphone add their Olofsen 2026 Table 1 limit-temperature
    shifts at a calibrated 1.01 ng/mL per degree C, plus supratherapeutic
    overdose narcosis scaling above normal analgesic peaks (>45 ng/mL morphine,
    >12 ng/mL hydromorphone).
    """
    if math.isfinite(remi + fentanyl + morphine + hydromorphone):
        remi_v = remi if remi > 0.0 else 0.0
        fent_v = fentanyl if fentanyl > 0.0 else 0.0
        morph_v = morphine if morphine > 0.0 else 0.0
        hydro_v = hydromorphone if hydromorphone > 0.0 else 0.0
    else:
        remi_v = _nonneg_drug_value(remi)
        fent_v = _nonneg_drug_value(fentanyl)
        morph_v = _nonneg_drug_value(morphine)
        hydro_v = _nonneg_drug_value(hydromorphone)
    total = remi_v + FENTANYL_REMI_POTENCY * fent_v
    if morph_v > 0.0:
        total += 1.01 * (morph_v / (14.9 / 0.316)) ** (0.83 / 0.863)
        if morph_v > 45.0:
            total += 0.045 * (morph_v - 45.0)
    if hydro_v > 0.0:
        total += 1.01 * (hydro_v / (14.9 * 0.316)) ** (0.83 * 0.863)
        if hydro_v > 12.0:
            total += 0.20 * (hydro_v - 12.0)
    return total


def opioid_controller_fraction(
    morphine: float, hydromorphone: float, *, c50_factor: float = 1.0,
) -> float:
    """Share of ventilatory controller output left (Olofsen 2026 supplement Table 4).

    Morphine and hydromorphone potency units are assumed to add. ``c50_factor``
    applies anesthetic leftward C50 shifting (Olofsen 2010 propofol-remifentanil;
    Dahan 2001 alfentanil-sevoflurane extended across opioids), reducing
    identically to single-drug Olofsen 2026 values when ``c50_factor == 1.0``.
    """
    morph_v = _nonneg_drug_value(morphine)
    hydro_v = _nonneg_drug_value(hydromorphone)
    if morph_v <= 0.0 and hydro_v <= 0.0:
        return 1.0
    scale = clamp(float(c50_factor), 0.2, 10.0) if math.isfinite(c50_factor) else 1.0
    units = 0.0
    if morph_v > 0.0:
        units += (morph_v / (5.5 * scale / 0.616)) ** (0.72 / 1.04)
    if hydro_v > 0.0:
        units += (hydro_v / (5.5 * scale * 0.616)) ** (0.72 * 1.04)
    return 1.0 / (1.0 + units) if units > 0.0 else 1.0


def opioid_rate_fraction(
    morphine: float,
    hydromorphone: float,
    *,
    variability: OpioidRateVariability = TYPICAL.opioid_rate,
    c50_factor: float = 1.0,
) -> float:
    """Fraction of baseline RR (Olofsen 2026 Eq. 8, supplement Table 3).

    C25 reduces rate by 25%; the two drugs' potency units are assumed to add,
    and ``c50_factor`` scales C25 under concomitant propofol, midazolam, or
    sevoflurane (Olofsen 2010; Dahan 2001 alfentanil-sevoflurane extended).
    """
    morph_v = _nonneg_drug_value(morphine)
    hydro_v = _nonneg_drug_value(hydromorphone)
    if morph_v <= 0.0 and hydro_v <= 0.0:
        return 1.0
    scale = clamp(float(c50_factor), 0.2, 10.0) if math.isfinite(c50_factor) else 1.0
    c25, gamma = 7.7 * variability.c25 * scale, 0.43 * variability.gamma
    units = 0.0
    if morph_v > 0.0:
        units += (morph_v / (c25 / 0.518)) ** (gamma / 1.08)
    if hydro_v > 0.0:
        units += (hydro_v / (c25 * 0.518)) ** (gamma * 1.08)
    return 1.0 / (1.0 + units / 3.0)


class BISModel:
    """Eleveld 2018 BIS with calibrated sevoflurane, ketamine, high-dose opioid,
    and hypothermia adjustments.

    Propofol uses Eleveld's age-dependent delay; non-propofol and arousal inputs
    use an age-independent monitor lag capped at 18 s (Pilge 2006), and
    ischemic cortical failure uses a separate lag capped at 20 s.
    """

    def __init__(self, patient: Patient):
        self.age_factor = math.exp(-0.00634837 * (patient.age - 35.0))
        self.c50_typical = 3.079446890954557 * self.age_factor
        self.c50 = self.c50_typical * patient.variability.propofol.ce50
        self.baseline = 92.9824
        self.gamma_above = 1.4736185873429664
        self.gamma_below = 1.8939053122841638
        self.delay = 15.0 + math.exp(0.0517399 * patient.age)
        self.monitor_delay = min(self.delay, 18.0)
        self.ischemia_delay = min(self.delay, 20.0)
        self.mac50 = SEVO_BIS_IC50_MAC
        sevo_sens = patient.variability.propofol.ce50
        self._sevo_mac50 = self.mac50 * sevo_sens
        self._sevo_bs_c50 = SEVO_BIS_BS_C50 * sevo_sens
        self._sevo_plateau = clamp(
            SEVO_BIS_PLATEAU_REF + SEVO_BIS_AGE_SLOPE * (patient.age - SEVO_BIS_AGE_REF),
            25.0,
            45.0,
        )
        self._midazolam_c50 = midazolam_loss_of_response(patient.age)
        self.initialize(self.baseline)

    def _effective_hypnotic_ce(
        self,
        ce_prop: float,
        ce_adjunct: float = 0.0,
        ce_etomidate: float = 0.0,
        ce_midazolam: float = 0.0,
        mac_sevo: float = 0.0,
    ) -> float:
        if ce_etomidate <= 0.0 and ce_midazolam <= 0.0:
            return max(0.0, ce_prop) + max(0.0, ce_adjunct)
        return (
            hypnotic_equivalent(
                ce_prop,
                ce_etomidate,
                ce_midazolam,
                self._midazolam_c50,
                self.age_factor,
                bis=True,
                mac_sevo=mac_sevo,
            )
            + max(0.0, ce_adjunct)
        )

    def initialize(
        self,
        bis: float,
        cortical_function: float = 1.0,
        *,
        ce_prop: float = 0.0,
        ce_adjunct: float = 0.0,
        ce_etomidate: float = 0.0,
        ce_midazolam: float = 0.0,
        mac_sevo: float = 0.0,
        ce_ketamine: float = 0.0,
        ce_opioid: float = 0.0,
        temp_c: float = 37.0,
    ) -> None:
        self._clock = 0.0
        self._prev_clock = 0.0
        prop = max(0.0, ce_prop)
        adj = max(0.0, ce_adjunct)
        eto = max(0.0, ce_etomidate)
        midaz = max(0.0, ce_midazolam)
        sevo = max(0.0, mac_sevo)
        ket = max(0.0, ce_ketamine)
        opioid = max(0.0, ce_opioid)
        self._prop_history: deque[tuple[float, float]] = deque([(0.0, prop)])
        self._sevo_eeg_mac = sevo
        eff_hyp = self._effective_hypnotic_ce(prop, adj, eto, midaz, sevo)
        init_base = self.compute_bis(eff_hyp, sevo, ket, opioid, temp_c=temp_c)
        # Shared queue for all signals delayed by monitor_delay:
        # (clock, ce_adjunct, ce_etomidate, ce_midazolam, mac_sevo, ce_ketamine, ce_opioid, temp_c, arousal, init_offset).
        self._monitor_history: deque[tuple[float, float, float, float, float, float, float, float, float, float]] = deque(
            [(0.0, adj, eto, midaz, sevo, ket, opioid, float(temp_c), 0.0, float(bis) - init_base)]
        )
        cortical = clamp01(cortical_function)
        self._cortical_history: deque[tuple[float, float]] = deque([(0.0, cortical)])
        self.cortical_function = cortical

    def _propofol_bis(self, ce_prop: float) -> float:
        """Exact Eleveld 2018 BIS for propofol-equivalent Ce (mcg/mL)."""
        if ce_prop <= 0.0 or self.c50 <= 0.0:
            return self.baseline
        # NONMEM's smooth slope transition is on the concentration scale.
        switch = 1.0 / (1.0 + math.exp(-30.0 * max(-20.0, min(20.0, ce_prop - self.c50))))
        gamma = switch * self.gamma_above + (1.0 - switch) * self.gamma_below
        ratio = ce_prop / self.c50
        return (
            0.0
            if ratio > CONCENTRATION_RATIO_SATURATION * 1e6
            else self.baseline / (1.0 + ratio**gamma)
        )

    def _sevoflurane_bis(self, mac_sevo: float) -> float:
        """Sevoflurane BIS with Olofsen and Dahan 1999 plateau, age shift, and deep burst suppression."""
        if mac_sevo <= 0.0 or self._sevo_mac50 <= 0.0:
            return self.baseline
        ratio = mac_sevo / self._sevo_mac50
        if ratio > CONCENTRATION_RATIO_SATURATION * 1e6:
            return 0.0
        osc_bis = self._sevo_plateau + (self.baseline - self._sevo_plateau) / (
            1.0 + ratio**SEVO_BIS_GAMMA
        )
        bs_ratio = mac_sevo / self._sevo_bs_c50
        bs_keep = (
            0.0
            if bs_ratio > CONCENTRATION_RATIO_SATURATION * 1e6
            else 1.0 / (1.0 + bs_ratio**SEVO_BIS_BS_GAMMA)
        )
        return osc_bis * bs_keep

    def _propofol_ce_for_bis(self, target_bis: float) -> float:
        """Invert _propofol_bis(ce) = target_bis for ce >= 0."""
        if target_bis >= self.baseline:
            return 0.0
        if target_bis <= 0.0 or self.c50 <= 0.0:
            return self.c50 * CONCENTRATION_RATIO_SATURATION * 1e6
        odds = self.baseline / target_bis - 1.0
        gamma0 = self.gamma_above if target_bis < 0.5 * self.baseline else self.gamma_below
        ce = self.c50 * (odds ** (1.0 / gamma0))
        if abs(ce - self.c50) < 0.35:
            lo = max(0.0, self.c50 - 0.35)
            hi = self.c50 + 0.35
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                if self._propofol_bis(mid) > target_bis:
                    lo = mid
                else:
                    hi = mid
            ce = 0.5 * (lo + hi)
        return ce

    def compute_bis(
        self,
        ce_prop: float,
        mac_sevo: float = 0.0,
        ce_ketamine: float = 0.0,
        ce_opioid: float = 0.0,
        temp_c: float = 37.0,
    ) -> float:
        prop = max(0.0, ce_prop)
        sevo = max(0.0, mac_sevo)
        if prop <= 0.0 and sevo <= 0.0:
            drug_bis = self.baseline
        elif sevo <= 0.0:
            drug_bis = self._propofol_bis(prop)
        elif prop <= 0.0:
            drug_bis = self._sevoflurane_bis(sevo)
        else:
            sevo_bis = self._sevoflurane_bis(sevo)
            drug_bis = self._propofol_bis(prop + self._propofol_ce_for_bis(sevo_bis))
        # Pure high-dose opioid EEG slowing above normal analgesic exposure.
        opioid_excess = ce_opioid - OPIOID_NARCOSIS_THRESHOLD
        if opioid_excess > 0.0:
            drug_bis *= 1.0 - 0.38 * hill_function(opioid_excess, 8.0, 2.0)
        if ce_ketamine > 0.0:
            ket_effect = hill_function(ce_ketamine, 0.4, 1.5)
            ket_shift = (
                12.0
                * ket_effect
                * clamp01(drug_bis / 25.0)
                * clamp01((self.baseline - drug_bis) / 25.0)
            )
            drug_bis = min(self.baseline, drug_bis + ket_shift)
        if temp_c < 34.0:
            # Hypothermia progressively slows cortical EEG activity below 34 °C
            # toward burst suppression (~24-27 °C) and electrocerebral silence
            # (~18-21 °C; Stecker 2001).
            moderate = 0.55 * (clamp01((34.0 - temp_c) / 9.0) ** 1.3)
            deep = 0.45 * clamp01((25.0 - temp_c) / 7.0)
            drug_bis *= max(0.0, 1.0 - moderate - deep)
        return drug_bis

    @staticmethod
    def _advance_delay_queue(
        history: deque[tuple[float, float]],
        clock: float,
        value: float,
        delay: float,
        prev_clock: float = -math.inf,
    ) -> float:
        if history and history[-1][0] == clock:
            if len(history) >= 2 and history[-1][1] != value and history[-2][0] < prev_clock < clock:
                old_val = history[-1][1]
                history[-1] = (prev_clock, old_val)
                history.append((clock, value))
            else:
                history[-1] = (clock, value)
        elif len(history) >= 2 and history[-1][1] == value and history[-2][1] == value:
            history[-1] = (clock, value)
        else:
            history.append((clock, value))
        target = clock - delay
        while len(history) > 1 and history[1][0] <= target:
            history.popleft()
        t0, y0 = history[0]
        if target <= t0 or len(history) == 1:
            return y0
        t1, y1 = history[1]
        if y0 == y1:
            return y0
        weight = (target - t0) / (t1 - t0) if t1 > t0 else 0.0
        return y0 + (y1 - y0) * weight

    def _read_monitor_history(
        self, target: float,
    ) -> tuple[float, float, float, float, float, float, float, float, float]:
        hist = self._monitor_history
        r0 = hist[0]
        if target <= r0[0] or len(hist) == 1:
            return r0[1], r0[2], r0[3], r0[4], r0[5], r0[6], r0[7], r0[8], r0[9]
        r1 = hist[1]
        if (
            r0[1] == r1[1]
            and r0[2] == r1[2]
            and r0[3] == r1[3]
            and r0[4] == r1[4]
            and r0[5] == r1[5]
            and r0[6] == r1[6]
            and r0[7] == r1[7]
            and r0[8] == r1[8]
            and r0[9] == r1[9]
        ):
            return r0[1], r0[2], r0[3], r0[4], r0[5], r0[6], r0[7], r0[8], r0[9]
        t0, t1 = r0[0], r1[0]
        w = (target - t0) / (t1 - t0) if t1 > t0 else 0.0
        return (
            r0[1] + (r1[1] - r0[1]) * w,
            r0[2] + (r1[2] - r0[2]) * w,
            r0[3] + (r1[3] - r0[3]) * w,
            r0[4] + (r1[4] - r0[4]) * w,
            r0[5] + (r1[5] - r0[5]) * w,
            r0[6] + (r1[6] - r0[6]) * w,
            r0[7] + (r1[7] - r0[7]) * w,
            r0[8] + (r1[8] - r0[8]) * w,
            r0[9] + (r1[9] - r0[9]) * w,
        )

    def step(
        self, dt: float, ce_prop: float, mac_sevo: float = 0.0, cortical_function: float = 1.0,
        ce_ketamine: float = 0.0, ce_opioid: float = 0.0, temp_c: float = 37.0,
        disturbance_bis: float = 0.0, *, ce_adjunct: float = 0.0,
        ce_etomidate: float = 0.0, ce_midazolam: float = 0.0,
    ) -> float:
        """Return the delayed BIS after dt seconds; cortical_function (0-1) scales it.

        Propofol uses Eleveld's age-dependent delay; non-propofol IV hypnotics,
        volatile, adjunct, temperature, and noxious-arousal effects use the
        age-independent monitor processing delay (Pilge 2006). Propofol-midazolam
        synergy is evaluated after each drug exits its own delay queue. The delayed
        cortical function is kept in self.cortical_function.
        """
        if not math.isfinite(dt) or dt < 0.0:
            p_hist = self._prop_history
            p_target = self._clock - self.delay
            p0 = p_hist[0]
            if p_target <= p0[0] or len(p_hist) == 1:
                d_prop = p0[1]
            else:
                p1 = p_hist[1]
                pw = (p_target - p0[0]) / (p1[0] - p0[0]) if p1[0] > p0[0] else 0.0
                d_prop = p0[1] + (p1[1] - p0[1]) * pw
            d_adjunct, d_eto, d_midaz, d_sevo, d_ket, d_opioid, d_temp, d_arousal, d_init_offset = (
                self._read_monitor_history(self._clock - self.monitor_delay)
            )
            eff_hyp = self._effective_hypnotic_ce(d_prop, d_adjunct, d_eto, d_midaz, d_sevo)
            bis = self.compute_bis(eff_hyp, d_sevo, d_ket, d_opioid, temp_c=d_temp) + d_init_offset
            return max(0.0, min(100.0, (bis + d_arousal) * self.cortical_function))
        if dt > 0.0:
            self._prev_clock = self._clock
        clock = self._clock + dt
        self._clock = clock
        prev_clock = self._prev_clock
        if math.isfinite(
            ce_prop + mac_sevo + ce_adjunct + ce_etomidate + ce_midazolam
            + ce_ketamine + ce_opioid + temp_c + disturbance_bis + cortical_function
        ):
            prop_in = ce_prop if ce_prop > 0.0 else 0.0
            sevo_in = mac_sevo if mac_sevo > 0.0 else 0.0
            adj_in = ce_adjunct if ce_adjunct > 0.0 else 0.0
            eto_in = ce_etomidate if ce_etomidate > 0.0 else 0.0
            midaz_in = ce_midazolam if ce_midazolam > 0.0 else 0.0
            ket_in = ce_ketamine if ce_ketamine > 0.0 else 0.0
            opioid_in = ce_opioid if ce_opioid > 0.0 else 0.0
            temp_in = float(temp_c)
            dist_in = float(disturbance_bis)
            cort_in = clamp01(cortical_function)
        else:
            prop_in = max(0.0, ce_prop) if math.isfinite(ce_prop) else 0.0
            sevo_in = max(0.0, mac_sevo) if math.isfinite(mac_sevo) else self._sevo_eeg_mac
            adj_in = max(0.0, ce_adjunct) if math.isfinite(ce_adjunct) else 0.0
            eto_in = max(0.0, ce_etomidate) if math.isfinite(ce_etomidate) else 0.0
            midaz_in = max(0.0, ce_midazolam) if math.isfinite(ce_midazolam) else 0.0
            ket_in = max(0.0, ce_ketamine) if math.isfinite(ce_ketamine) else 0.0
            opioid_in = max(0.0, ce_opioid) if math.isfinite(ce_opioid) else 0.0
            temp_in = float(temp_c) if math.isfinite(temp_c) else 37.0
            dist_in = float(disturbance_bis) if math.isfinite(disturbance_bis) else 0.0
            cort_in = clamp01(cortical_function) if math.isfinite(cortical_function) else self.cortical_function
        d_prop = self._advance_delay_queue(self._prop_history, clock, prop_in, self.delay, prev_clock)
        if dt > 0.0 and sevo_in != self._sevo_eeg_mac:
            self._sevo_eeg_mac += -math.expm1(-dt / SEVO_BIS_EEG_TAU_S) * (sevo_in - self._sevo_eeg_mac)
        hist = self._monitor_history
        sevo_eeg = self._sevo_eeg_mac
        if hist and hist[-1][0] == clock:
            last = hist[-1]
            if (
                len(hist) >= 2
                and hist[-2][0] < prev_clock < clock
                and (
                    last[1] != adj_in
                    or last[2] != eto_in
                    or last[3] != midaz_in
                    or last[4] != sevo_eeg
                    or last[5] != ket_in
                    or last[6] != opioid_in
                    or last[7] != temp_in
                    or last[8] != dist_in
                )
            ):
                hist[-1] = (prev_clock, last[1], last[2], last[3], last[4], last[5], last[6], last[7], last[8], last[9])
                hist.append((clock, adj_in, eto_in, midaz_in, sevo_eeg, ket_in, opioid_in, temp_in, dist_in, last[9]))
            else:
                hist[-1] = (clock, adj_in, eto_in, midaz_in, sevo_eeg, ket_in, opioid_in, temp_in, dist_in, last[9])
        elif len(hist) >= 2:
            last = hist[-1]
            prev = hist[-2]
            if (
                last[9] == 0.0
                and prev[9] == 0.0
                and last[1] == adj_in == prev[1]
                and last[2] == eto_in == prev[2]
                and last[3] == midaz_in == prev[3]
                and last[4] == sevo_eeg == prev[4]
                and last[5] == ket_in == prev[5]
                and last[6] == opioid_in == prev[6]
                and last[7] == temp_in == prev[7]
                and last[8] == dist_in == prev[8]
            ):
                hist[-1] = (clock, adj_in, eto_in, midaz_in, sevo_eeg, ket_in, opioid_in, temp_in, dist_in, 0.0)
            else:
                hist.append((clock, adj_in, eto_in, midaz_in, sevo_eeg, ket_in, opioid_in, temp_in, dist_in, 0.0))
        else:
            hist.append((clock, adj_in, eto_in, midaz_in, sevo_eeg, ket_in, opioid_in, temp_in, dist_in, 0.0))
        target = clock - self.monitor_delay
        while len(hist) > 1 and hist[1][0] <= target:
            hist.popleft()
        d_adjunct, d_eto, d_midaz, d_sevo, d_ket, d_opioid, d_temp, d_arousal, d_init_offset = (
            self._read_monitor_history(target)
        )
        eff_hyp = self._effective_hypnotic_ce(d_prop, d_adjunct, d_eto, d_midaz, d_sevo)
        bis = self.compute_bis(eff_hyp, d_sevo, d_ket, d_opioid, temp_c=d_temp) + d_init_offset
        self.cortical_function = self._advance_delay_queue(
            self._cortical_history, clock, cort_in, self.ischemia_delay, prev_clock,
        )
        return max(0.0, min(100.0, (bis + d_arousal) * self.cortical_function))

    def clear_disturbance_history(self) -> None:
        """Zero buffered arousal disturbance offsets across the monitor delay queue."""
        self._monitor_history = deque(
            (row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], 0.0, row[9])
            for row in self._monitor_history
        )

    def sync_cortical_function(self, cortical_function: float) -> None:
        """Immediately align cortical-function delay history (e.g., on paused event teardown)."""
        cf = clamp01(cortical_function)
        self._cortical_history = deque([(self._clock, cf)])
        self.cortical_function = cf


class ClinicalResponseModel:
    """Bouillon 2004a Bayesian hierarchy for shaking/shouting and laryngoscopy.

    Propofol and remifentanil inputs represent clinical effect-site concentrations.
    The engine calibrates Eleveld propofol's LOC input to Lysakowski 2009;
    the other PK transfers remain assumptions. Sevoflurane potency is
    anchored to Kuizenga 2019 shaking/shouting and Hannivoort 2016
    laryngoscopy; the combined volatile surface and shared slope are simulator
    approximations.
    """

    def __init__(self, age: float, sevoflurane_mac: float = 1.0):
        # Heyse 2012 found one sevoflurane C50 shift for all clinical endpoints.
        self.sevoflurane_mac = sevoflurane_mac
        # Schnider 1999 LOC Ce50 = 2.9 - 0.022 x age mcg/mL, scaled relative
        # to Bouillon's median age of 33.5. Noxious tolerance uses Eleveld's
        # gentler hypnotic age slope so elderly TIVA setup does not raise opioid targets.
        self.age_factor = (2.9 - 0.022 * age) / (2.9 - 0.022 * 33.5)
        self.noxious_age_factor = math.exp(-0.00634837 * (age - 33.5))
        self.c50_prop = 6.68
        self.c50_remi = 1.01
        self.gamma_prop = 6.9
        self.gamma_remi = 0.72
        # Convert thresholds to MAC at reference age 35; inputs already include
        # the patient's age adjustment.
        self.mac_reference = 1.80 * 10.0 ** (-0.00269 * (35.0 - 40.0))
        self._inv_c50_prop_age = 1.0 / (self.c50_prop * self.age_factor)
        self._inv_c50_prop_noxious = 1.0 / (self.c50_prop * self.noxious_age_factor)
        self._sevo_awake_scale = self.mac_reference / (0.90 * self.sevoflurane_mac)
        self._inv_sevo_mac = 1.0 / self.sevoflurane_mac
        self._noxious_mac_scale = LARYNGOSCOPY_INTENSITY * self.mac_reference / 2.59

    def _effect(
        self, hypnotic_units: float, ce_remi: float, intensity: float, ce_ketamine: float = 0.0,
    ) -> float:
        if hypnotic_units <= 0.0 or not math.isfinite(intensity):
            return 0.0
        if intensity <= 0.0:
            return 1e35 ** self.gamma_prop
        if ce_remi > 0.0:
            r_remi = min(ce_remi / (self.c50_remi * intensity), 1e100)
            opioid_denom = 1.0 + r_remi ** self.gamma_remi
        else:
            opioid_denom = 1.0
        if ce_ketamine > 0.0:
            r_ket = min(ce_ketamine / 0.65, 1e100)
            ket_denom = 1.0 + 0.25 * (r_ket ** 1.1)
        else:
            ket_denom = 1.0
        post_opioid = intensity / (opioid_denom * ket_denom)
        ratio = min(hypnotic_units / max(1e-300, post_opioid), 1e35)
        return ratio ** self.gamma_prop

    def _probability(
        self, hypnotic_units: float, ce_remi: float, intensity: float, ce_ketamine: float = 0.0,
    ) -> float:
        if not math.isfinite(intensity):
            return 0.0
        if intensity <= 0.0:
            return 1.0
        effect = self._effect(hypnotic_units, ce_remi, intensity, ce_ketamine=ce_ketamine)
        # Increasing nonresponse matches the paper's surfaces. Its printed
        # equation 4 appears to reverse the probability with a complement.
        return effect / (1.0 + effect)

    def loss_of_response(
        self, ce_prop: float, ce_remi: float, mac_sevo: float = 0.0,
        mac_n2o: float = 0.0, ce_ketamine: float = 0.0,
    ) -> float:
        """Shaking/shouting nonresponse probability with endpoint-specific adjunct potency."""
        ce_prop = _nonneg_drug_value(ce_prop)
        ce_remi = _nonneg_drug_value(ce_remi)
        mac_sevo = _nonneg_drug_value(mac_sevo)
        mac_n2o = _nonneg_drug_value(mac_n2o)
        ce_ketamine = _nonneg_drug_value(ce_ketamine)
        intensity = 0.48
        units = ce_prop * self._inv_c50_prop_age
        sevo_awake = mac_sevo * self._sevo_awake_scale
        n2o_awake = mac_n2o / 0.61
        interaction = N2O_SEVO_AWAKE_INTERACTION * min(sevo_awake, 1.0) * min(n2o_awake, 1.0)
        units += intensity * (sevo_awake + n2o_awake - interaction)
        units += intensity * ce_ketamine / KETAMINE_LOSS_OF_RESPONSE
        p_base = self._probability(units, ce_remi, intensity)
        # High-dose opioid narcosis above analgesic range (EC50 ~10 ng/mL remi-equiv).
        opioid_excess = max(0.0, ce_remi - OPIOID_NARCOSIS_THRESHOLD)
        p_opioid = hill_function(opioid_excess, 6.0, 2.2) if opioid_excess > 0.0 else 0.0
        return 1.0 - (1.0 - p_base) * (1.0 - p_opioid)

    def _noxious_units(self, ce_prop: float, mac_sevo: float, mac_n2o: float,
                       ce_ketamine: float) -> float:
        # MAC fractions add at the laryngoscopy endpoint.
        mac = (max(0.0, mac_sevo) * self._inv_sevo_mac + max(0.0, mac_n2o)
               + max(0.0, ce_ketamine) / KETAMINE_MAC_EQUIVALENT)
        return (
            max(0.0, ce_prop) * self._inv_c50_prop_noxious
            + mac * self._noxious_mac_scale
        )

    def tolerance(
        self, ce_prop: float, ce_remi: float, mac_sevo: float = 0.0,
        mac_n2o: float = 0.0, ce_ketamine: float = 0.0, ce_lidocaine: float = 0.0,
        intensity: float = LARYNGOSCOPY_INTENSITY,
    ) -> float:
        """Probability of no response to a stimulus; laryngoscopy by default."""
        units = self._noxious_units(ce_prop, mac_sevo, mac_n2o, ce_ketamine)
        lidocaine_sparing = min(0.30, 0.030 * max(0.0, ce_lidocaine))
        tolerance = self._probability(
            units, ce_remi, intensity * (1.0 - lidocaine_sparing), ce_ketamine=ce_ketamine,
        )
        lidocaine_block = min(0.25, LIDOCAINE_BLOCK_PER_MCG_ML * max(0.0, ce_lidocaine))
        return 1.0 - (1.0 - tolerance) * (1.0 - lidocaine_block)

    def cardiovascular_response_fractions(
        self, ce_prop: float, ce_remi: float, mac_sevo: float = 0.0,
        mac_n2o: float = 0.0, ce_ketamine: float = 0.0, ce_lidocaine: float = 0.0,
        *, intensity: float, ce_fentanyl: float = 0.0,
    ) -> tuple[float, float]:
        """Pressure and HR fractions of the sympathetic stimulus left after drugs.

        Kazama 1997: propofol alone lowers baseline BP without blunting the
        stimulus-related rise, so IV hypnotics only potentiate the other drugs.
        ce_remi excludes fentanyl, which has separate fits with propofol and
        lowers the inhaled agents' requirement; other opioids use the Bouillon 2004a
        surface.
        """
        ce_fentanyl = _nonneg_drug_value(ce_fentanyl)
        ce_remi = _nonneg_drug_value(ce_remi)
        ce_prop_pos = _nonneg_drug_value(ce_prop)
        ce_ket_pos = _nonneg_drug_value(ce_ketamine)
        mac_sevo = _nonneg_drug_value(mac_sevo)
        mac_n2o = _nonneg_drug_value(mac_n2o)
        ce_lidocaine = _nonneg_drug_value(ce_lidocaine)
        if not math.isfinite(intensity) or intensity <= 0.0:
            return 1.0, 1.0
        sevo_mac = max(0.0, mac_sevo) / self.sevoflurane_mac
        base_prop_units = ce_prop_pos / self.c50_prop
        ket_units = LARYNGOSCOPY_INTENSITY * ce_ket_pos / KETAMINE_MAC_EQUIVALENT * self.mac_reference / 2.59
        mac_bar_c50 = FENTANYL_MAC_BAR_C50 * (max(0.5, intensity / 1.25) ** 5.0)
        ket_analgesia = (
            1.0 + 0.25 * (min(ce_ket_pos / 0.65, 1e100) ** 1.1)
            if ce_ket_pos > 0.0
            else 1.0
        )
        one_minus_lido = 1.0 - min(1.0, LIDOCAINE_BLOCK_PER_MCG_ML * max(0.0, ce_lidocaine))
        if one_minus_lido <= 0.0:
            return 0.0, 0.0
        # Kazama 1997 fentanyl fits were calibrated at intubation intensity (1.64);
        # milder stimuli (e.g. incision 1.25) require proportionally less fentanyl.
        intensity_scale = clamp(intensity / 1.64, 0.5, 1.5)
        fent_p_c50 = FENTANYL_PRESSURE_C50 * intensity_scale
        fent_hr_c50 = FENTANYL_HR_C50 * intensity_scale
        prop_ket_scale = ce_prop_pos / 3.4 + 1.2 * ce_ket_pos / KETAMINE_MAC_EQUIVALENT
        prop_hr_depth = (
            hill_function(ce_prop_pos, FENTANYL_HR_PROP_C50, FENTANYL_HR_PROP_GAMMA)
            if ce_prop_pos > 0.0
            else 0.0
        )
        sevo_hr_weight = clamp01((sevo_mac - 0.10) / 0.30) if sevo_mac > 0.10 else 0.0
        gm1 = self.gamma_prop - 1.0

        def _eval_opioid(remi_val: float, fent_val: float) -> tuple[float, float]:
            # Daniel 1998: Katoh's volatile MAC-BAR opioid shift applies to volatile
            # agents while N2O adds linearly (~0.55 MAC) without multiplying by shift.
            # Katoh 1999a calibrated FENTANYL_MAC_BAR_C50 at skin incision (1.25);
            # stronger stimuli like intubation (1.64) require much higher opioid
            # concentrations to blunt volatile MAC-BAR (Albertin 2005; Takaki 2024).
            remi_as_fent = remi_val / FENTANYL_REMI_POTENCY
            effective_fent_mac_bar = fent_val + (remi_as_fent if sevo_mac > 0.0 else 0.0)
            inhaled_shift = (
                1.0 + (min(effective_fent_mac_bar, 8.0) / mac_bar_c50) ** FENTANYL_MAC_BAR_GAMMA
                if effective_fent_mac_bar > 0.0 and sevo_mac > 0.0
                else 1.0
            )
            opioid_boost = (
                1.0 + min(remi_val / (self.c50_remi * intensity), 1e100) ** self.gamma_remi
                if remi_val > 0.0
                else 1.0
            )
            inhaled_units = self._noxious_units(0.0, mac_sevo * inhaled_shift, mac_n2o, 0.0)
            additive_scaled = (ket_units * opioid_boost + inhaled_units) * ket_analgesia / intensity
            slope_boost = opioid_boost * ket_analgesia
            prop_units = base_prop_units
            prop_scaled = min(prop_units / intensity, 1e35)
            if additive_scaled > 0.0 and prop_scaled > 0.0:
                def _ratio_slope(x: float) -> float:
                    xc = min(x, 1e35)
                    xg1 = xc**gm1
                    ux = min(slope_boost * xc + additive_scaled, 1e35)
                    ug1 = ux**gm1
                    return xg1 / (1.0 + xg1 * xc) - slope_boost * ug1 / (1.0 + ug1 * ux)

                if _ratio_slope(prop_scaled) > 0.0:
                    lo, hi = 0.0, prop_scaled
                    for _ in range(28):
                        mid = 0.5 * (lo + hi)
                        if _ratio_slope(mid) < 0.0:
                            lo = mid
                        else:
                            hi = mid
                    prop_scaled = 0.5 * (lo + hi)
                    prop_units = prop_scaled * intensity
            units = (prop_units + ket_units) * opioid_boost + inhaled_units
            effect = self._effect(units, 0.0, intensity, ce_ketamine=ce_ket_pos)
            baseline = self._effect(prop_units, 0.0, intensity)
            # Ratio of survival probabilities, evaluated without subtracting near-one values.
            if prop_units > 0.0 and (prop_units / intensity > 1e25 or units * ket_analgesia / intensity > 1e25):
                unit_ratio = min(prop_units / max(1e-300, units * ket_analgesia), 1.0)
                remaining = unit_ratio ** self.gamma_prop
            else:
                remaining = (1.0 + baseline) / (1.0 + effect)
            fent_exposure = (
                min(fent_val / fent_p_c50, 1e60) ** FENTANYL_PRESSURE_GAMMA
                if fent_val > 0.0
                else 0.0
            )
            p_main = (
                remaining * math.exp(-min(700.0, _LN2 * fent_exposure * prop_ket_scale))
                if fent_exposure > 0.0 and prop_ket_scale > 0.0
                else remaining
            )
            # Monotonic direct-opioid ceilings so lone opioids blunt stimulation
            # without distorting the calibrated propofol-remifentanil or
            # sevoflurane MAC-BAR surfaces (Kazama 1997; Katoh 1999a; Albertin 2005).
            lone_remi = (
                1.0 / (1.0 + min(remi_val / (12.0 * intensity_scale), 1e60) ** 3.0)
                if remi_val > 0.0
                else 1.0
            )
            direct_fent_p = math.exp(-min(700.0, _LN2 * fent_exposure * 0.65)) if fent_exposure > 0.0 else 1.0
            p_out = min(p_main, direct_fent_p * lone_remi)
            # Kazama's fentanyl HR denominator applies alongside IV hypnotics and
            # lone opioids; under volatile anesthesia, equipotent remifentanil (and
            # morphine/hydromorphone mapped to remi) shares the same HR attenuation
            # ceiling (Katoh 1999a, 1999b; Albertin 2004). Taking min(remaining, ...)
            # keeps attenuation strictly monotonic across all seven drugs, avoids
            # double-counting at incision, and matches equipotent opioids across
            # incision and intubation under pure sevoflurane.
            hr_opioid_sevo = fent_val + sevo_hr_weight * remi_as_fent
            hr_denom = (
                1.0
                + FENTANYL_HR_LONE_FLOOR
                * (min(hr_opioid_sevo / fent_hr_c50, 1e60) ** FENTANYL_HR_GAMMA if hr_opioid_sevo > 0.0 else 0.0)
                + (1.0 - FENTANYL_HR_LONE_FLOOR)
                * prop_hr_depth
                * (min(fent_val / fent_hr_c50, 1e60) ** FENTANYL_HR_GAMMA if fent_val > 0.0 else 0.0)
            )
            h_out = min(remaining, lone_remi / hr_denom)
            return p_out, h_out

        # Single-opioid (or opioid-free) fast path preserves calibrated surfaces exactly.
        if ce_remi <= 0.0 or ce_fentanyl <= 0.0:
            p_val, h_val = _eval_opioid(ce_remi, ce_fentanyl)
            return p_val * one_minus_lido, h_val * one_minus_lido

        # Combined remifentanil + fentanyl: solve the exact Loewe additivity isobole
        # f_R(R / lambda) = f_F(F / (1 - lambda)) for lambda in (0, 1). Because f_R and f_F
        # are non-increasing in every drug, this preserves exact single-opioid limits,
        # eliminates infra-additive humps on opioid splits, and stays strictly monotonic.
        p_r_self, h_r_self = _eval_opioid(ce_remi, 0.0)
        p_f_self, h_f_self = _eval_opioid(0.0, ce_fentanyl)

        def _loewe_root(idx: int, bound: float) -> float:
            if bound <= 0.0:
                return 0.0
            # Bisect on log-odds u = logit(lambda) so extreme opioid ratios remain
            # resolved without 1 - lambda float cancellation.
            r_cap = min(ce_remi, 1e9)
            f_cap = min(ce_fentanyl, 1e9)
            lo, hi = -60.0, 60.0
            val_r = val_f = bound
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                r_scaled = min(r_cap * (1.0 + math.exp(-mid)), 1e9)
                f_scaled = min(f_cap * (1.0 + math.exp(mid)), 1e9)
                val_r = _eval_opioid(r_scaled, 0.0)[idx]
                val_f = _eval_opioid(0.0, f_scaled)[idx]
                if val_r < val_f:
                    lo = mid
                else:
                    hi = mid
                if abs(val_r - val_f) <= 1e-12:
                    break
            return min(bound, 0.5 * (val_r + val_f))

        pressure = _loewe_root(0, min(p_r_self, p_f_self)) * one_minus_lido
        hr = _loewe_root(1, min(h_r_self, h_f_self)) * one_minus_lido
        return pressure, hr


__all__ = [
    "EXTUBATION_INTENSITY", "LARYNGOSCOPY_INTENSITY", "BISModel", "ClinicalResponseModel",
    "hypnotic_equivalent", "hypothermia_narcosis_fraction", "midazolam_loss_of_response",
    "opioid_equivalent",
]
