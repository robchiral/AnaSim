from __future__ import annotations

import math
from collections import deque

from anasim.core.constants import CONCENTRATION_RATIO_SATURATION
from anasim.core.utils import clamp, clamp01, clamp_finite, hill_function
from anasim.patient.patient import Patient
from anasim.patient.variability import TYPICAL, OpioidRateVariability

# Sevoflurane BIS follows an inhibitory sigmoid-Emax curve to an oscillatory
# surgical plateau across ~0.85-1.6 MAC before sharp deep burst suppression.
# On the Nickalls and Mapleson 2003 MAC40 = 1.80% scale (MAC = 1.78% at age 42),
# Olofsen and Dahan 1999 Table 2 and Fig. 5 give IC50 1.14% (0.64 MAC at
# Emin 22.8, shifting to 0.60 MAC at the 36.0 oscillatory plateau), gamma 4.5,
# BIS ~46 at 1.5% (0.84 MAC), ~41 at 1.8% (1.0 MAC; Kanazawa 2017 median 41
# across ages; Ryu 2018 median 37 pre- / 41 post-stimulation), and ~35 at 3.0%
# (1.69 MAC; Paraskeva 2005 mean 29-32 at age 30, 3.0% = 1.57 MAC). Older
# adults show higher BIS at equal age-adjusted MAC (~+0.9 to +1.6 BIS/decade;
# Purdon 2015; Ni 2019; Kreuzer 2020). Because the BIS algorithm stays flat
# while burst-suppression ratio is below 40% before dropping linearly toward 0
# (Bruhn 2000 for propofol; Ellerkmann 2004 Fig. 4B for sevoflurane), deep
# burst-suppression roll-off uses a steep Hill transition centered at 2.4 MAC
# (~4.3% at age 42; Soehle 2008).
SEVO_BIS_IC50_MAC = 0.60
SEVO_BIS_GAMMA = 4.5
SEVO_BIS_PLATEAU_REF = 36.0  # Oscillatory surgical plateau at reference age 45 yr
SEVO_BIS_AGE_REF = 45.0
SEVO_BIS_AGE_SLOPE = 0.13  # BIS per year of age at equal age-adjusted MAC
SEVO_BIS_BS_C50 = 2.4  # Age-adjusted MAC for 50% deep burst-suppression roll-off
SEVO_BIS_BS_GAMMA = 8.0
# Extra cortical-EEG equilibration lag beyond cerebral perfusion (VolatilePK
# t1/2 ~2.2 min) and the 18 s monitor calculation lag so combined end-tidal
# sevoflurane-to-BIS equilibration (equivalent 1-exp ke0 ~0.194 min^-1, t1/2
# ~3.6 min, mean transit time ~5.0 min) matches Olofsen and Dahan 1999 Table 2
# (t1/2 ke0 3.5 ± 2.0 min, mean ± SD) and Soehle 2008 NONMEM (ke0 0.20 min^-1).
SEVO_BIS_EEG_TAU_S = 90.0
# Etomidate BIS follows a sigmoid-Emax curve to a high-amplitude delta/theta
# floor before late burst suppression (Kaneda 2011 Table III: plasma EC50_BIS
# 0.526 mcg/mL ~= 0.475 mcg/mL whole blood via Arden 1986 Eq. 2, gamma 2.25,
# E0 94.4, Emax drop 67.1 -> plateau 27.3; Lallemand 2003: 0.2-0.4 mg/kg
# nadirs ~37-41; Arden 1986: age-invariant PD, no burst suppression up to
# 1 mg/kg infusion).
ETOMIDATE_BIS_C50 = 0.475  # mcg/mL whole blood
ETOMIDATE_BIS_GAMMA = 2.25
ETOMIDATE_BIS_PLATEAU = 27.3
ETOMIDATE_BIS_BS_C50 = 3.2  # mcg/mL whole blood; calibrated above Arden 1986 range
ETOMIDATE_BIS_BS_GAMMA = 4.0

# Midazolam BIS approaches an EEG plateau above burst suppression because
# benzodiazepines increase beta power without electrocerebral silence
# (Glass 1997: BIS50 70 at Cp50 270 ng/mL, BIS95 49, plateau ~46-50;
# Morse 2002: 0.075 mg/kg drops BIS from ~95 to ~83). C50 scales with
# age-dependent midazolam potency (Albrecht 1999).
MIDAZOLAM_BIS_C50_RATIO = 0.75
MIDAZOLAM_BIS_GAMMA = 2.0
MIDAZOLAM_BIS_PLATEAU = 48.0

# Remimazolam BIS follows Eleveld 2025 Table 1 (Ce50 = 0.982 * exp(-0.0164*(age-35))
# mcg/mL, >2x steeper age slope than MOAA/S) with a benzodiazepine EEG plateau above
# burst suppression (Shirozu 2022; Doi 2020: BIS 53-56 post-intubation) and modest
# opioid EEG deepening (Vellinga 2025: remifentanil C50 = 7.96 ng/mL).
REMIMAZOLAM_BIS_C50_REF = 0.982  # mcg/mL at age 35 (Eleveld 2025)
REMIMAZOLAM_BIS_AGE_SLOPE = -0.0164  # yr^-1 (Eleveld 2025)
REMIMAZOLAM_BIS_GAMMA = 1.65
REMIMAZOLAM_BIS_PLATEAU = 46.0
REMIMAZOLAM_BIS_OP_C50 = 7.96  # ng/mL remifentanil-equivalent (Vellinga 2025)

# Ketamine raises processed BIS during GABAergic anesthesia via cortical
# beta/gamma activation without shifting awake baseline or deep flatline EEG
# (Suzuki 1998: 0.1-0.5 mg/kg solo flat BIS; Faraoni 2009 and Sengupta 2011:
# 0.2 mg/kg minimal/NS; Vereecke 2003 and Hirota 1999: 0.4 mg/kg + 1 mg/kg/h
# +6 to +15; Hans 2005: 0.5 mg/kg on 2% sevoflurane +13; Hayashi 2007:
# 1.0 mg/kg on propofol median +21.4; Maksimow 2006: cortical gamma persists
# under neuromuscular block).
KETAMINE_BIS_EMAX = 22.0
KETAMINE_BIS_C50 = 0.65  # mcg/mL
KETAMINE_BIS_GAMMA = 3.0
KETAMINE_BIS_UPPER_SPAN = 50.0  # Ensures d(BIS)/d(drug_bis) >= 1 - 22/50 > 0
KETAMINE_BIS_LOW_SPAN = 25.0

OPIOID_NARCOSIS_THRESHOLD = 4.0  # ng/mL remifentanil-equivalent above analgesic range

# Fentanyl counts as remifentanil at 1.37/1.67 of its concentration: a 50%
# isoflurane MAC reduction needs 1.37 ng/mL remifentanil (Lang 1996) and 1.67
# ng/mL fentanyl (McEwan 1993).
FENTANYL_REMI_POTENCY = 1.37 / 1.67

# Continuous cardiovascular stimulus attenuation (separate from movement/EEG).
# Three orthogonal pathways preserve Kazama 1997's finding that propofol alone
# does not blunt stimulus-evoked BP/HR surges while unifying mu-opioids via
# FENTANYL_REMI_POTENCY (Lang 1996; McEwan 1993), excluding etomidate and
# midazolam (Samuelson 1981; Stockham 1988; No 2015; Jiang 2023; Hao 2025)
# and extending that benzodiazepine exclusion to remimazolam (Takaki 2024
# measured comparable post-intubation MAP under sevoflurane + remifentanil;
# Wei 2023 measured remimazolam intubation blunting with dexmedetomidine/sufentanil).
#
# 1. Mu-opioid pathway with saturable propofol and alpha-2 potentiation, calibrated across
#    lone/etomidate intubation (Jiang 2023; Hao 2025), clinical propofol-opioid
#    intubation (Guignard 2000; Albertin 2005; Billard 1994; Sawano 2013),
#    skin incision (Kazama 1998b), and deep propofol-fentanyl intubation
#    (Kazama 1997 Tables 2-3).
CV_OPIOID_PRESSURE_C50 = 5.80  # ng/mL remi-equivalent at intubation (intensity 1.64)
CV_OPIOID_PRESSURE_GAMMA = 1.95
CV_OPIOID_PRESSURE_PROP_ALPHA = 2.75
CV_OPIOID_PRESSURE_PROP_C50 = 16.0  # mcg/mL propofol
CV_OPIOID_PRESSURE_INTENSITY_EXP = 2.15

CV_OPIOID_HR_C50 = 4.65  # ng/mL remi-equivalent at intubation (intensity 1.64; Jiang 2023; Hao 2025)
CV_OPIOID_HR_GAMMA = 1.40
CV_OPIOID_HR_PROP_ALPHA = 3.99  # preserves Kazama 1997 deep-propofol HR ratio (1 + alpha) / C50
CV_OPIOID_HR_PROP_C50 = 6.8  # mcg/mL propofol
CV_OPIOID_HR_PROP_GAMMA = 4.2
CV_OPIOID_HR_INTENSITY_EXP = 3.4

# Separate subcortical nociceptive BIS-arousal attenuation anchored to Guignard 2000
# (N=50, Prop Ce 4 + Remi 0-16 ng/mL: ~45-55% remaining at 4 ng/mL, <30% by 8 ng/mL)
# so cardiovascular HR calibration stays decoupled from cortical EEG arousal.
CV_OPIOID_BIS_C50 = 4.05
CV_OPIOID_BIS_GAMMA = 1.40
CV_OPIOID_BIS_PROP_ALPHA = 3.35
CV_OPIOID_BIS_PROP_C50 = 6.8
CV_OPIOID_BIS_PROP_GAMMA = 4.2
CV_OPIOID_BIS_INTENSITY_EXP = 3.4

# 2. Inhaled (volatile MAC-BAR + additive N2O) with bounded opioid, ketamine, and
#    dexmedetomidine potency shifts, calibrated to Katoh 1999a, Albertin 2004, Bi 2013,
#    Takaki 2024, Chen 2021 (~38-40% saturating ketamine MAC-BAR ceiling), and Yuan 2025.
CV_INH_MAC_BAR_50 = 2.03  # Age-adjusted MAC at skin incision (intensity 1.25)
CV_INH_GAMMA = 3.05
CV_INH_INTENSITY_EXP = 1.68
CV_SEVO_OPIOID_SHIFT_C50 = 0.72  # ng/mL remi-equivalent at incision
CV_SEVO_OPIOID_SHIFT_GAMMA = 1.12
CV_SEVO_OPIOID_SHIFT_MAX = 7.0  # Saturating opioid MAC-BAR shift (Katoh 1999a; Bi 2013)
CV_SEVO_OPIOID_SHIFT_INTENSITY_EXP = 1.95

# 3. Bounded NMDA antinociception for ketamine (Satsumae 2001; Chen 2021) and
#    central alpha-2 sympatholysis for dexmedetomidine (Ebert 2000;
#    Lawrence and De Lange 1997; Kunisawa 2009); Pathway 1/2 adjunct shifts follow below.
CV_KETAMINE_C50 = 0.35  # mcg/mL
CV_KETAMINE_GAMMA = 1.6
CV_KETAMINE_DIRECT_EMAX = 0.20
CV_KETAMINE_SEVO_SHIFT = 0.50  # With CV_KETAMINE_DIRECT_EMAX gives ~39.5% solo MAC-BAR ceiling (Chen 2021)

CV_DEX_C50 = 0.85  # ng/mL central alpha-2A sympatholytic site (ce_cv)
CV_DEX_GAMMA = 1.4
CV_DEX_PRESSURE_EMAX = 0.78
CV_DEX_HR_EMAX = 0.58
CV_DEX_BIS_EMAX = 0.35
CV_DEX_OPIOID_SYNERGY = 1.8  # Spinal alpha-2 / mu-opioid intubation synergy (Kunisawa 2009; Lawrence and De Lange 1997)
CV_DEX_OPIOID_C50 = 0.45
CV_DEX_OPIOID_GAMMA = 1.3
CV_DEX_SEVO_SHIFT = 2.0  # Yuan 2025: sevoflurane MAC-BAR -38% at 0.3, -60% at 0.6 ng/mL
CV_DEX_SEVO_C50 = 0.52
CV_DEX_SEVO_GAMMA = 1.5

# Dexmedetomidine BIS and clinical sedation/sparing constants:
# Colin 2017a (C50 2.63 ng/mL unstimulated; reversible stimulation shift +171%,
# kin 0.130 min^-1), Kasuya 2009 (floor ~24.5 at OAA/S 1, 16-21.5 below propofol
# at matched OAA/S), Kaskinoro 2011 (BIS 55.8 at 1.93 ng/mL), Weerink 2019
# (TOSS 9.2, TOL 35 ng/mL, age slope -0.0481 yr^-1, zero remi synergy on clinical
# tolerance but EEG synergy EC50_R 1.6 ng/mL, gamma 2.3), Dutta 2001, Peden 2001,
# Le Guen 2014 (-23%/-29% propofol at BIS 50), and Fragen and Fitzgerald 1999 (-17% sevo MAC at 0.70).
DEX_BIS_PLATEAU = 20.0
DEX_BIS_C50 = 2.0
DEX_BIS_GAMMA = 1.15
DEX_BIS_AROUSAL_DELTA_C50 = 1.71
DEX_BIS_RELAX_KIN_PER_S = 0.130 / 60.0
DEX_BIS_SUBADDITIVE_P = 1.4
DEX_TOSS_C50 = 6.0  # ng/mL at age 35 (Colin 2017a 4.1-6.0; Weerink 2019 9.2)
DEX_TOL_C50 = 35.0  # ng/mL at age 35 (Weerink 2019)
DEX_LOC_EMAX = 0.85
DEX_AGE_SLOPE = -0.0481  # Weerink 2019 Eq. 4 (yr^-1, ref age 35)
DEX_LOC_SPARING_MAX = 0.85
DEX_LOC_SPARING_C50 = 0.50
DEX_MAC_SPARING_MAX = 0.35
DEX_MAC_SPARING_C50 = 0.75
DEX_MAC_SPARING_GAMMA = 1.5

# Shifts Bouillon 2004a's opioid-free hypnosis Ce50 to match stepped-induction BIS
# (Lysakowski 2009) and arterial loss-of-response concentrations (Doufas 2004).
PROPOFOL_LOC_TRANSFER = 1.3

# Midazolam converts to a saturating propofol equivalent (mcg/mL). At its
# loss-of-response Ce (Albrecht 1999: 499 ng/mL at 26 years, 210 at 71) it
# equals the Bouillon 2004a Bayesian shaking/shouting Ce50 of 3.21 mcg/mL, and
# half the maximum. AnaSim calibrates the maximum.
PROPOFOL_LOSS_OF_RESPONSE = 6.68 * 0.48
MIDAZOLAM_MAX_PROPOFOL_EQUIVALENT = 2.0 * PROPOFOL_LOSS_OF_RESPONSE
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
# ED50 reduction to EEG burst suppression after premedication in Wilder-Smith 2001).
MIDAZOLAM_PROPOFOL_SYNERGY = 1.364
MIDAZOLAM_PROPOFOL_BIS_SYNERGY = 0.25

# Remimazolam (mcg/mL) acts at the same GABA-A benzodiazepine site with strong
# propofol/sevoflurane/opioid hypnosis synergy (Zhou 2024; Vellinga 2025;
# sevoflurane MAC_LMA sparing in Huang 2024) but poor solo noxious/upper-airway
# reflex suppression without opioids or neuromuscular block (Vellinga 2025) and
# mild solo respiratory depression with strong opioid apnea synergy (Schüttler
# 2020; Doi 2020; Oh 2024). Respiratory synergy with propofol/sevoflurane uses a
# smaller coefficient than hypnosis synergy so benzodiazepine co-administration
# remains consistent across volatile and IV maintenance.
REMIMAZOLAM_MAX_PROPOFOL_EQUIVALENT = 2.0 * PROPOFOL_LOSS_OF_RESPONSE
REMIMAZOLAM_NOXIOUS_MAX_PROPOFOL_EQUIVALENT = 0.80 * PROPOFOL_LOSS_OF_RESPONSE
REMIMAZOLAM_AIRWAY_MAX_PROPOFOL_EQUIVALENT = 0.55 * PROPOFOL_LOSS_OF_RESPONSE
REMIMAZOLAM_RESPIRATORY_MAX_PROPOFOL_EQUIVALENT = 1.40
REMIMAZOLAM_PROPOFOL_SYNERGY = 1.45
REMIMAZOLAM_PROPOFOL_BIS_SYNERGY = 0.25
BDZ_RESPIRATORY_SYNERGY = 0.35

# Etomidate (mcg/mL whole blood) converts to propofol at equal
# loss-of-response concentrations: the plasma OAA/S Ce50 is 0.554 mcg/mL
# (Kaneda 2011), about 0.50 in whole blood (Arden 1986 plasma:blood ratio).
# Its respiratory conversion is calibrated separately: in Choi 1985, 0.3 mg/kg
# IV etomidate cut hypercapnic CO2-response slope to 24% while preserving tidal
# volume and resting ventilation better than methohexital (review: Valk and Struys 2021).
ETOMIDATE_LOSS_OF_RESPONSE = 0.50
ETOMIDATE_RESPIRATORY_PROPOFOL_RATIO = 2.0  # Calibrated independently of clinical response.
# Etomidate lacks propofol's upper-airway and laryngeal reflex suppression
# (Erhan 2003: 40% vs 93% acceptable non-paralyzed intubating conditions with
# remifentanil 3 mcg/kg; Uzun 2007: 24% vs 64% good LMA insertion with
# remifentanil), capping its airway-reflex propofol equivalent well below propofol.
ETOMIDATE_AIRWAY_MAX_PROPOFOL_EQUIVALENT = 0.36 * PROPOFOL_LOSS_OF_RESPONSE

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
# (Hans 2010; Altermatt 2012). Somatic attenuation uses 4.2%/mcg/mL capped at 0.25
# (human N2O / canine halothane in Himes 1977), while cardiovascular intubation
# attenuation saturates around ~25% ceiling (Qi 2013 37-RCT meta-analysis:
# MAP -2.72 to -4.24 mmHg, HR -3.77 to -4.28 bpm; Kindler 1996; Wilson 1991).
LIDOCAINE_BLOCK_PER_MCG_ML = 0.042
LIDOCAINE_CV_BLOCK_MAX = 0.25

# Nitrous oxide is less than additive with sevoflurane for response to command.
# Katoh 1997's logistic fit (Table 1) gives the 50% isobole s + n - k s n = 1
# in MAC-awake fractions, with k = b12 x (N2O MAC-awake) / b_sevo. Fractions in
# the product are capped near the studied range so each agent always adds effect.
N2O_SEVO_AWAKE_INTERACTION = 0.135 * (11.06 / 0.1677) / 16.653


def hypothermia_narcosis_fraction(temp_c: float) -> float:
    """Loss of consciousness (0-1) from direct hypothermic cerebral depression below 33 °C."""
    if math.isnan(temp_c) or temp_c >= 33.0:
        return 0.0
    return clamp01((33.0 - temp_c) / 5.5) ** 1.6


def midazolam_loss_of_response(age: float) -> float:
    """Midazolam Ce (ng/mL) for loss of response, log-linear in age (Albrecht 1999)."""
    safe_age = clamp(float(age), 18.0, 110.0) if math.isfinite(age) else 40.0
    return 499.0 * (210.0 / 499.0) ** ((safe_age - 26.0) / 45.0)


def remimazolam_loss_of_response(age: float) -> float:
    """Remimazolam Ce (mcg/mL) for loss of response (MOAA/S <= 1), log-linear in age.

    Anchored to Eleveld 2025 Table 1 MOAA/S age slope (-0.00763/yr around age 35,
    sedation Ce50 = 0.182 mcg/mL, GA target 5.25x = 0.96 mcg/mL) and calibrated to
    Chae 2022 bolus LoC ED50 (0.14 / 0.11 / 0.082 mg/kg at ages 40 / 60 / 80) and
    Doi 2020 6 and 12 mg/kg/h induction times (102 and 89 s).
    """
    safe_age = clamp(float(age), 18.0, 110.0) if math.isfinite(age) else 40.0
    return 0.38 * math.exp(-0.00763 * (safe_age - 35.0))


_LN2 = math.log(2.0)


def _nonneg_drug_value(val: float) -> float:
    """Sanitize a drug concentration/MAC: NaN or <=0 -> 0.0, huge/+inf -> finite ceiling."""
    if math.isnan(val) or val <= 0.0:
        return 0.0
    return 1e9 if (math.isinf(val) or val >= 1e9) else float(val)


def hypnotic_equivalent(
    ce_prop: float,
    ce_etomidate: float,
    ce_midazolam: float,
    midazolam_c50: float,
    age_factor: float = 1.0,
    ventilation: bool = False,
    *,
    mac_sevo: float = 0.0,
    noxious: bool = False,
    airway_reflex: bool = False,
    ce_remimazolam: float = 0.0,
    remimazolam_c50: float = 0.38,
) -> float:
    """Propofol-equivalent Ce (mcg/mL) of propofol, etomidate, midazolam (ng/mL), and remimazolam (mcg/mL).

    Etomidate, midazolam, and remimazolam convert at the patient's propofol potency
    for the endpoint (`age_factor`), so they keep only their own age effects (Arden
    1986; Albrecht 1999; Eleveld 2025). Midazolam and remimazolam share the GABA-A
    benzodiazepine receptor site via normalized potency additivity. With `ventilation`,
    etomidate and benzodiazepines use their separate respiratory conversions. With
    `noxious`, benzodiazepines cap direct immobility below 1 MAC while retaining
    saturable volatile/propofol synergy (Inagaki 1993; Hendrickx 2008; Vellinga 2025).
    With `airway_reflex`, etomidate (Erhan 2003; Uzun 2007) and remimazolam (Huang 2024)
    also cap at low upper-airway ceilings reflecting preserved laryngeal reflexes.
    """
    age_f = (
        clamp_finite(float(age_factor), 1e-3, 100.0, 1.0)
        if (not math.isnan(age_factor) and age_factor > 0.0)
        else 1.0
    )
    loss_of_response = PROPOFOL_LOSS_OF_RESPONSE * age_f
    ce_eto_v = _nonneg_drug_value(ce_etomidate)
    if ce_eto_v > 0.0:
        if ventilation:
            etomidate = ce_eto_v * ETOMIDATE_RESPIRATORY_PROPOFOL_RATIO
        elif airway_reflex:
            eto_frac = ce_eto_v / (ce_eto_v + ETOMIDATE_LOSS_OF_RESPONSE)
            etomidate = ETOMIDATE_AIRWAY_MAX_PROPOFOL_EQUIVALENT * age_f * eto_frac
        else:
            etomidate = ce_eto_v * loss_of_response / ETOMIDATE_LOSS_OF_RESPONSE
    else:
        etomidate = 0.0
    ce_prop = _nonneg_drug_value(ce_prop) + etomidate
    ce_midaz_v = _nonneg_drug_value(ce_midazolam)
    ce_remim_v = _nonneg_drug_value(ce_remimazolam)
    if ce_midaz_v <= 0.0 and ce_remim_v <= 0.0:
        return ce_prop
    c50_m = (
        clamp_finite(float(midazolam_c50), 1e-6, 1e9, 1.0)
        if (not math.isnan(midazolam_c50) and midazolam_c50 > 0.0)
        else 1.0
    )
    c50_r = (
        clamp_finite(float(remimazolam_c50), 1e-6, 1e9, 0.38)
        if (not math.isnan(remimazolam_c50) and remimazolam_c50 > 0.0)
        else 0.38
    )
    u_m = ce_midaz_v / c50_m if ce_midaz_v > 0.0 else 0.0
    u_r = ce_remim_v / c50_r if ce_remim_v > 0.0 else 0.0
    u_bdz = u_m + u_r
    if u_bdz <= 0.0:
        return ce_prop
    if ventilation:
        max_m, max_r = MIDAZOLAM_RESPIRATORY_MAX_PROPOFOL_EQUIVALENT, REMIMAZOLAM_RESPIRATORY_MAX_PROPOFOL_EQUIVALENT
        syn_m = syn_r = BDZ_RESPIRATORY_SYNERGY
    elif airway_reflex:
        max_m, max_r = MIDAZOLAM_NOXIOUS_MAX_PROPOFOL_EQUIVALENT, REMIMAZOLAM_AIRWAY_MAX_PROPOFOL_EQUIVALENT
        syn_m, syn_r = MIDAZOLAM_PROPOFOL_SYNERGY, REMIMAZOLAM_PROPOFOL_SYNERGY
    elif noxious:
        max_m, max_r = MIDAZOLAM_NOXIOUS_MAX_PROPOFOL_EQUIVALENT, REMIMAZOLAM_NOXIOUS_MAX_PROPOFOL_EQUIVALENT
        syn_m, syn_r = MIDAZOLAM_PROPOFOL_SYNERGY, REMIMAZOLAM_PROPOFOL_SYNERGY
    else:
        max_m, max_r = MIDAZOLAM_MAX_PROPOFOL_EQUIVALENT, REMIMAZOLAM_MAX_PROPOFOL_EQUIVALENT
        syn_m, syn_r = MIDAZOLAM_PROPOFOL_SYNERGY, REMIMAZOLAM_PROPOFOL_SYNERGY
    propofol_share = min(ce_prop / loss_of_response, 1.0)
    sevo_val = _nonneg_drug_value(mac_sevo)
    sevo_share = sevo_val / (sevo_val + MIDAZOLAM_SEVO_SYNERGY_MAC50) if sevo_val > 0.0 else 0.0
    gaba_share = 1.0 - (1.0 - propofol_share) * (1.0 - sevo_share)
    eff_m = max_m * age_f * (1.0 + syn_m * gaba_share)
    eff_r = max_r * age_f * (1.0 + syn_r * gaba_share)
    bdz_blend = (eff_m * u_m + eff_r * u_r) / (u_bdz + 1.0)
    if u_m > 0.0 and u_r > 0.0:
        bdz_eq = max(bdz_blend, eff_m * (u_m / (u_m + 1.0)), eff_r * (u_r / (u_r + 1.0)))
    else:
        bdz_eq = bdz_blend
    return ce_prop + bdz_eq


def opioid_equivalent(remi: float, fentanyl: float, morphine: float = 0.0, hydromorphone: float = 0.0) -> float:
    """Remifentanil equivalent (ng/mL).

    Morphine and hydromorphone add their Olofsen 2026 Table 1 limit-temperature
    shifts at a calibrated 1.01 ng/mL per degree C, plus supratherapeutic
    overdose narcosis scaling above normal analgesic peaks (>45 ng/mL morphine,
    >12 ng/mL hydromorphone).
    """
    if (
        0.0 <= remi < 1e9
        and 0.0 <= fentanyl < 1e9
        and morphine == 0.0
        and hydromorphone == 0.0
    ):
        return remi + FENTANYL_REMI_POTENCY * fentanyl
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
    scale = clamp_finite(float(c50_factor), 0.2, 10.0, 1.0)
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
    and ``c50_factor`` scales C25 under concomitant IV hypnotics or sevoflurane
    (Olofsen 2010 propofol-remifentanil; Dahan 2001 alfentanil-sevoflurane extended).
    """
    morph_v = _nonneg_drug_value(morphine)
    hydro_v = _nonneg_drug_value(hydromorphone)
    if morph_v <= 0.0 and hydro_v <= 0.0:
        return 1.0
    scale = clamp_finite(float(c50_factor), 0.2, 10.0, 1.0)
    c25, gamma = 7.7 * variability.c25 * scale, 0.43 * variability.gamma
    units = 0.0
    if morph_v > 0.0:
        units += (morph_v / (c25 / 0.518)) ** (gamma / 1.08)
    if hydro_v > 0.0:
        units += (hydro_v / (c25 * 0.518)) ** (gamma * 1.08)
    return 1.0 / (1.0 + units / 3.0)


# Eleveld 2018 population propofol BIS Ce50 anchored at age 40 (matching VolatilePK.mac_age).
PROPOFOL_BIS_C50_REF_40 = 3.079446890954557 * math.exp(-0.00634837 * 5.0)


class BISModel:
    """Eleveld 2018 BIS with calibrated sevoflurane, etomidate, midazolam,
    remimazolam, dexmedetomidine, ketamine, high-dose opioid, and hypothermia curves.

    Propofol uses Eleveld's age-dependent delay; non-propofol and arousal inputs
    use an age-independent monitor lag capped at 18 s (Pilge 2006), and
    ischemic cortical failure uses a separate lag capped at 20 s.
    """

    def __init__(self, patient: Patient):
        self.age_factor = math.exp(-0.00634837 * (patient.age - 35.0))
        preg_prop = patient.pregnancy.propofol_c50_factor
        self.c50_typical = 3.079446890954557 * self.age_factor * preg_prop
        raw_sens = float(patient.variability.propofol.ce50)
        hyp_sens = raw_sens if (math.isfinite(raw_sens) and raw_sens > 0.0) else 1.0
        self.c50 = self.c50_typical * hyp_sens
        self.baseline = 92.9824
        self.gamma_above = 1.4736185873429664
        self.gamma_below = 1.8939053122841638
        self.delay = 15.0 + math.exp(0.0517399 * patient.age)
        self.monitor_delay = min(self.delay, 18.0)
        self.ischemia_delay = min(self.delay, 20.0)
        self.mac50 = SEVO_BIS_IC50_MAC
        self._sevo_mac50 = self.mac50 * hyp_sens
        self._sevo_bs_c50 = SEVO_BIS_BS_C50 * hyp_sens
        self._sevo_plateau = clamp(
            SEVO_BIS_PLATEAU_REF + SEVO_BIS_AGE_SLOPE * (patient.age - SEVO_BIS_AGE_REF),
            25.0,
            45.0,
        )
        self._etomidate_c50 = ETOMIDATE_BIS_C50 * hyp_sens
        self._etomidate_bs_c50 = ETOMIDATE_BIS_BS_C50 * hyp_sens
        self._midazolam_c50 = midazolam_loss_of_response(patient.age)
        self._midazolam_bis_c50 = self._midazolam_c50 * MIDAZOLAM_BIS_C50_RATIO * hyp_sens
        self._remimazolam_bis_c50 = (
            REMIMAZOLAM_BIS_C50_REF
            * math.exp(REMIMAZOLAM_BIS_AGE_SLOPE * (patient.age - 35.0))
            * hyp_sens
        )
        self._dex_bis_c50 = DEX_BIS_C50 * hyp_sens
        self._dex_relax = 1.0
        self.initialize(self.baseline)

    def _etomidate_bis(self, ce_etomidate: float) -> float:
        """Etomidate BIS with Kaneda 2011 sigmoid-Emax floor and late supratherapeutic burst suppression."""
        eto = _nonneg_drug_value(ce_etomidate)
        if eto <= 0.0 or self._etomidate_c50 <= 0.0:
            return self.baseline
        ratio = eto / self._etomidate_c50
        if ratio > CONCENTRATION_RATIO_SATURATION * 1e6:
            return 0.0
        osc_bis = ETOMIDATE_BIS_PLATEAU + (self.baseline - ETOMIDATE_BIS_PLATEAU) / (
            1.0 + ratio**ETOMIDATE_BIS_GAMMA
        )
        bs_ratio = eto / self._etomidate_bs_c50
        bs_keep = (
            0.0
            if bs_ratio > CONCENTRATION_RATIO_SATURATION * 1e6
            else 1.0 / (1.0 + bs_ratio**ETOMIDATE_BIS_BS_GAMMA)
        )
        return osc_bis * bs_keep

    def _midazolam_bis(self, ce_midazolam: float) -> float:
        """Midazolam BIS with Glass 1997 / Morse 2002 ceiling above burst suppression."""
        midaz = _nonneg_drug_value(ce_midazolam)
        if midaz <= 0.0 or self._midazolam_bis_c50 <= 0.0:
            return self.baseline
        ratio = midaz / self._midazolam_bis_c50
        if ratio > CONCENTRATION_RATIO_SATURATION * 1e6:
            return MIDAZOLAM_BIS_PLATEAU
        return MIDAZOLAM_BIS_PLATEAU + (self.baseline - MIDAZOLAM_BIS_PLATEAU) / (
            1.0 + ratio**MIDAZOLAM_BIS_GAMMA
        )

    def _remimazolam_bis(self, ce_remimazolam: float, ce_opioid: float = 0.0) -> float:
        """Remimazolam BIS with Eleveld 2025 age-dependent Ce50 and benzodiazepine plateau."""
        rmz = _nonneg_drug_value(ce_remimazolam)
        if rmz <= 0.0 or self._remimazolam_bis_c50 <= 0.0:
            return self.baseline
        op = _nonneg_drug_value(ce_opioid)
        # Vellinga 2025: modest additive opioid BIS deepening (remifentanil C50 = 7.96 ng/mL).
        op_mult = 1.0 + min(0.8, op / REMIMAZOLAM_BIS_OP_C50) if op > 0.0 else 1.0
        ratio = (rmz * op_mult) / self._remimazolam_bis_c50
        if ratio > CONCENTRATION_RATIO_SATURATION * 1e6:
            return REMIMAZOLAM_BIS_PLATEAU
        return REMIMAZOLAM_BIS_PLATEAU + (self.baseline - REMIMAZOLAM_BIS_PLATEAU) / (
            1.0 + ratio**REMIMAZOLAM_BIS_GAMMA
        )

    def _dexmedetomidine_bis(
        self, ce_dex: float, ce_opioid: float = 0.0, dex_relax: float = 1.0,
    ) -> float:
        """Dexmedetomidine sleep-like BIS (Colin 2017a; Kasuya 2009; Weerink 2019)."""
        dex = _nonneg_drug_value(ce_dex)
        if dex <= 0.0 or self._dex_bis_c50 <= 0.0:
            return self.baseline
        relax = clamp01(dex_relax)
        c50 = self._dex_bis_c50 * (1.0 + DEX_BIS_AROUSAL_DELTA_C50 * (1.0 - relax))
        op = _nonneg_drug_value(ce_opioid)
        # Weerink 2019: remifentanil deepens solo dexmedetomidine EEG (gamma 2.3).
        op_mult = 1.0 + 1.5 * hill_function(op, 2.2, 2.3) if op > 0.0 else 1.0
        ratio = (dex * op_mult) / c50
        if ratio > CONCENTRATION_RATIO_SATURATION * 1e6:
            return DEX_BIS_PLATEAU
        return DEX_BIS_PLATEAU + (self.baseline - DEX_BIS_PLATEAU) / (
            1.0 + ratio**DEX_BIS_GAMMA
        )

    def _effective_hypnotic_ce(
        self,
        ce_prop: float,
        ce_adjunct: float = 0.0,
        ce_etomidate: float = 0.0,
        ce_midazolam: float = 0.0,
        mac_sevo: float = 0.0,
        ce_dex: float = 0.0,
        ce_opioid: float = 0.0,
        dex_relax: float = 1.0,
        ce_remimazolam: float = 0.0,
    ) -> float:
        if (
            0.0 <= ce_prop < 1e9
            and 0.0 <= ce_adjunct < 1e9
            and ce_etomidate == 0.0
            and ce_midazolam == 0.0
            and ce_remimazolam == 0.0
            and ce_dex == 0.0
        ):
            return ce_prop + ce_adjunct
        prop = _nonneg_drug_value(ce_prop)
        adj = _nonneg_drug_value(ce_adjunct)
        eto = _nonneg_drug_value(ce_etomidate)
        midaz = _nonneg_drug_value(ce_midazolam)
        remim = _nonneg_drug_value(ce_remimazolam)
        dex = _nonneg_drug_value(ce_dex)
        if eto <= 0.0 and midaz <= 0.0 and remim <= 0.0 and dex <= 0.0:
            return prop + adj
        eto_peq = self._propofol_ce_for_bis(self._etomidate_bis(eto)) if eto > 0.0 else 0.0
        base_iv = prop + eto_peq
        sevo = _nonneg_drug_value(mac_sevo)
        if midaz > 0.0 or remim > 0.0:
            iv_share = min(base_iv / self.c50, 1.0) if self.c50 > 0.0 else 0.0
            sevo_share = sevo / (sevo + MIDAZOLAM_SEVO_SYNERGY_MAC50) if sevo > 0.0 else 0.0
            gaba_share = 1.0 - (1.0 - iv_share) * (1.0 - sevo_share)
            if midaz > 0.0 and remim > 0.0:
                u_m = midaz / self._midazolam_bis_c50 if self._midazolam_bis_c50 > 0.0 else 0.0
                op = _nonneg_drug_value(ce_opioid)
                op_mult = 1.0 + min(0.8, op / REMIMAZOLAM_BIS_OP_C50) if op > 0.0 else 1.0
                u_r = (remim * op_mult) / self._remimazolam_bis_c50 if self._remimazolam_bis_c50 > 0.0 else 0.0
                u_tot = u_m + u_r
                w_r = u_r / u_tot if u_tot > 0.0 else 0.0
                plat = (1.0 - w_r) * MIDAZOLAM_BIS_PLATEAU + w_r * REMIMAZOLAM_BIS_PLATEAU
                gam = (1.0 - w_r) * MIDAZOLAM_BIS_GAMMA + w_r * REMIMAZOLAM_BIS_GAMMA
                bdz_bis = (
                    plat
                    if u_tot > CONCENTRATION_RATIO_SATURATION * 1e6
                    else plat + (self.baseline - plat) / (1.0 + u_tot**gam)
                )
                solo_m_bis = self._midazolam_bis(midaz)
                solo_r_bis = self._remimazolam_bis(remim, ce_opioid=ce_opioid)
                bdz_bis = min(bdz_bis, solo_m_bis, solo_r_bis)
                bdz_syn = (
                    (1.0 - w_r) * MIDAZOLAM_PROPOFOL_BIS_SYNERGY
                    + w_r * REMIMAZOLAM_PROPOFOL_BIS_SYNERGY
                )
                bdz_peq = max(
                    self._propofol_ce_for_bis(bdz_bis) * (1.0 + bdz_syn * gaba_share),
                    self._propofol_ce_for_bis(solo_m_bis) * (1.0 + MIDAZOLAM_PROPOFOL_BIS_SYNERGY * gaba_share),
                    self._propofol_ce_for_bis(solo_r_bis) * (1.0 + REMIMAZOLAM_PROPOFOL_BIS_SYNERGY * gaba_share),
                )
                base_iv += bdz_peq
            elif midaz > 0.0:
                midaz_peq = self._propofol_ce_for_bis(self._midazolam_bis(midaz))
                base_iv += midaz_peq * (1.0 + MIDAZOLAM_PROPOFOL_BIS_SYNERGY * gaba_share)
            else:
                remim_peq = self._propofol_ce_for_bis(self._remimazolam_bis(remim, ce_opioid=ce_opioid))
                base_iv += remim_peq * (1.0 + REMIMAZOLAM_PROPOFOL_BIS_SYNERGY * gaba_share)
        if dex > 0.0:
            # Combine dexmedetomidine symmetrically across IV hypnotics and sevoflurane
            # (Ohtani 2008: ~27-30% BIS-45 sparing for both; Le Guen 2014: -29% propofol
            # with remifentanil) while preserving solo dex+opioid EEG deepening (Weerink 2019)
            # and global monotonicity across all hypnotic and opioid concentrations.
            sevo_peq = self._propofol_ce_for_bis(self._sevoflurane_bis(sevo)) if sevo > 0.0 else 0.0
            primary_ga = base_iv + sevo_peq
            dex_base_peq = self._propofol_ce_for_bis(
                self._dexmedetomidine_bis(dex, ce_opioid=0.0, dex_relax=dex_relax)
            )
            dex_op_peq = (
                self._propofol_ce_for_bis(
                    self._dexmedetomidine_bis(dex, ce_opioid=ce_opioid, dex_relax=dex_relax)
                )
                if _nonneg_drug_value(ce_opioid) > 0.0
                else dex_base_peq
            )
            if primary_ga <= 0.0:
                base_iv = dex_op_peq
            elif dex_base_peq > 0.0 or dex_op_peq > 0.0:
                p = DEX_BIS_SUBADDITIVE_P
                if dex_base_peq > 0.0:
                    scale = max(primary_ga, dex_base_peq)
                    ga_plus_dex = scale * (
                        (primary_ga / scale) ** p + (dex_base_peq / scale) ** p
                    ) ** (1.0 / p)
                else:
                    ga_plus_dex = primary_ga
                combined = max(ga_plus_dex, dex_op_peq)
                base_iv = max(base_iv, combined - sevo_peq)
        return base_iv + adj

    def initialize(
        self,
        bis: float,
        cortical_function: float = 1.0,
        *,
        ce_prop: float = 0.0,
        ce_adjunct: float = 0.0,
        ce_etomidate: float = 0.0,
        ce_midazolam: float = 0.0,
        ce_remimazolam: float = 0.0,
        mac_sevo: float = 0.0,
        ce_ketamine: float = 0.0,
        ce_opioid: float = 0.0,
        temp_c: float = 37.0,
        ce_dex: float = 0.0,
        dex_relax: float = 1.0,
        disturbance_bis: float = 0.0,
    ) -> None:
        self._clock = 0.0
        self._prev_clock = 0.0
        relax = clamp_finite(float(dex_relax), 0.0, 1.0, 1.0)
        self._dex_relax = relax
        prop = _nonneg_drug_value(ce_prop)
        adj = _nonneg_drug_value(ce_adjunct)
        eto = _nonneg_drug_value(ce_etomidate)
        midaz = _nonneg_drug_value(ce_midazolam)
        remim = _nonneg_drug_value(ce_remimazolam)
        dex = _nonneg_drug_value(ce_dex)
        sevo = _nonneg_drug_value(mac_sevo)
        ket = _nonneg_drug_value(ce_ketamine)
        opioid = _nonneg_drug_value(ce_opioid)
        safe_temp = clamp_finite(float(temp_c), 18.0, 45.0, 37.0)
        safe_bis = float(bis) if math.isfinite(bis) else self.baseline
        self._prop_history: deque[tuple[float, float]] = deque([(0.0, prop)])
        self._sevo_eeg_mac = sevo
        eff_hyp = self._effective_hypnotic_ce(
            prop, adj, eto, midaz, sevo, ce_dex=dex, ce_opioid=opioid, dex_relax=relax,
            ce_remimazolam=remim,
        )
        init_base = self.compute_bis(eff_hyp, sevo, ket, opioid, temp_c=safe_temp)
        safe_arousal = clamp_finite(float(disturbance_bis), -100.0, 100.0, 0.0)
        # Shared queue for all signals delayed by monitor_delay:
        # (clock, ce_adjunct, ce_etomidate, ce_midazolam, mac_sevo, ce_ketamine, ce_opioid, temp_c, arousal, init_offset, ce_dex, dex_relax, ce_remimazolam).
        self._monitor_history: deque[tuple[float, float, float, float, float, float, float, float, float, float, float, float, float]] = deque(
            [(0.0, adj, eto, midaz, sevo, ket, opioid, safe_temp, safe_arousal, safe_bis - init_base, dex, relax, remim)]
        )
        cortical = clamp01(cortical_function)
        self._cortical_history: deque[tuple[float, float]] = deque([(0.0, cortical)])
        self.cortical_function = cortical

    def _propofol_bis(self, ce_prop: float) -> float:
        """Exact Eleveld 2018 BIS for propofol-equivalent Ce (mcg/mL)."""
        if ce_prop <= 0.0 or not math.isfinite(self.c50) or self.c50 <= 0.0:
            return self.baseline
        if ce_prop >= 1e9:
            return 0.0
        # NONMEM's smooth slope transition is on the concentration scale.
        switch = 1.0 / (1.0 + math.exp(-30.0 * max(-20.0, min(20.0, ce_prop - self.c50))))
        gamma = switch * self.gamma_above + (1.0 - switch) * self.gamma_below
        ratio = ce_prop / self.c50
        return (
            0.0
            if ratio >= CONCENTRATION_RATIO_SATURATION * 1e6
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
        if (
            math.isnan(target_bis)
            or target_bis >= self.baseline
            or not math.isfinite(self.c50)
            or self.c50 <= 0.0
        ):
            return 0.0
        ce_sat = min(1e9, self.c50 * CONCENTRATION_RATIO_SATURATION * 1e6)
        if target_bis <= 0.0:
            return ce_sat
        odds = self.baseline / target_bis - 1.0
        gamma0 = self.gamma_above if target_bis < 0.5 * self.baseline else self.gamma_below
        max_ratio = ce_sat / self.c50
        if odds >= max_ratio**gamma0:
            return ce_sat
        ce = self.c50 * (odds ** (1.0 / gamma0))
        if abs(ce - self.c50) < 0.45:
            lo = max(0.0, self.c50 - 0.45)
            hi = self.c50 + 0.45
            c50 = self.c50
            inv_c50 = 1.0 / c50
            base = self.baseline
            g_below = self.gamma_below
            g_diff = self.gamma_above - g_below
            x = min(max(ce, lo), hi)
            for _ in range(12):
                if x <= 0.0:
                    f_val = base - target_bis
                    slope = 0.0
                else:
                    arg = 30.0 * max(-20.0, min(20.0, x - c50))
                    switch = 1.0 / (1.0 + math.exp(-arg))
                    gamma = g_below + switch * g_diff
                    ratio = x * inv_c50
                    rg = ratio**gamma
                    bis_x = base / (1.0 + rg)
                    f_val = bis_x - target_bis
                    dgamma = 30.0 * switch * (1.0 - switch) * g_diff
                    slope = -(bis_x * rg / (1.0 + rg)) * (gamma / x + dgamma * math.log(ratio))
                if abs(f_val) <= 1e-11:
                    ce = x
                    break
                if f_val > 0.0:
                    lo = x
                else:
                    hi = x
                if hi - lo <= 1e-12:
                    ce = 0.5 * (lo + hi)
                    break
                if slope < -1e-15:
                    cand = x - f_val / slope
                    x = cand if (lo < cand < hi) else 0.5 * (lo + hi)
                else:
                    x = 0.5 * (lo + hi)
            else:
                ce = 0.5 * (lo + hi)
        return min(ce, ce_sat)

    @staticmethod
    def _hypothermia_eeg_keep(temp_c: float) -> float:
        """Fractional cortical EEG activity preserved below 34 °C (Stecker 2001)."""
        if math.isnan(temp_c) or temp_c >= 34.0:
            return 1.0
        moderate = 0.55 * (clamp01((34.0 - temp_c) / 9.0) ** 1.3)
        deep = 0.45 * clamp01((25.0 - temp_c) / 7.0)
        return max(0.0, 1.0 - moderate - deep)

    def compute_bis(
        self,
        ce_prop: float,
        mac_sevo: float = 0.0,
        ce_ketamine: float = 0.0,
        ce_opioid: float = 0.0,
        temp_c: float = 37.0,
    ) -> float:
        prop = ce_prop if 0.0 <= ce_prop < 1e9 else _nonneg_drug_value(ce_prop)
        sevo = mac_sevo if 0.0 <= mac_sevo < 1e9 else _nonneg_drug_value(mac_sevo)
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
        opioid_v = ce_opioid if 0.0 <= ce_opioid < 1e9 else _nonneg_drug_value(ce_opioid)
        opioid_excess = opioid_v - OPIOID_NARCOSIS_THRESHOLD
        if opioid_excess > 0.0:
            drug_bis *= 1.0 - 0.38 * hill_function(opioid_excess, 8.0, 2.0)
        ket = ce_ketamine if 0.0 <= ce_ketamine < 1e9 else _nonneg_drug_value(ce_ketamine)
        if ket > 0.0:
            ket_effect = hill_function(ket, KETAMINE_BIS_C50, KETAMINE_BIS_GAMMA)
            ket_shift = (
                KETAMINE_BIS_EMAX
                * ket_effect
                * (clamp01(drug_bis / KETAMINE_BIS_LOW_SPAN) ** 2)
                * clamp01((self.baseline - drug_bis) / KETAMINE_BIS_UPPER_SPAN)
            )
            drug_bis = min(self.baseline, drug_bis + ket_shift)
        hypo_keep = self._hypothermia_eeg_keep(temp_c)
        if hypo_keep < 1.0:
            # Hypothermia progressively slows cortical EEG activity below 34 °C
            # toward burst suppression (~24-27 °C) and electrocerebral silence
            # (~18-21 °C; Stecker 2001).
            drug_bis *= hypo_keep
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
    ) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
        hist = self._monitor_history
        r0 = hist[0]
        if target <= r0[0] or len(hist) == 1:
            return r0[1], r0[2], r0[3], r0[4], r0[5], r0[6], r0[7], r0[8], r0[9], r0[10], r0[11], r0[12]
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
            and r0[10] == r1[10]
            and r0[11] == r1[11]
            and r0[12] == r1[12]
        ):
            return r0[1], r0[2], r0[3], r0[4], r0[5], r0[6], r0[7], r0[8], r0[9], r0[10], r0[11], r0[12]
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
            r0[10] + (r1[10] - r0[10]) * w,
            r0[11] + (r1[11] - r0[11]) * w,
            r0[12] + (r1[12] - r0[12]) * w,
        )

    def step(
        self, dt: float, ce_prop: float, mac_sevo: float = 0.0, cortical_function: float = 1.0,
        ce_ketamine: float = 0.0, ce_opioid: float = 0.0, temp_c: float = 37.0,
        disturbance_bis: float = 0.0, *, ce_adjunct: float = 0.0,
        ce_etomidate: float = 0.0, ce_midazolam: float = 0.0,
        ce_remimazolam: float = 0.0,
        ce_dex: float = 0.0,
    ) -> float:
        """Return the delayed BIS after dt seconds; cortical_function (0-1) scales it.

        Propofol uses Eleveld's age-dependent delay; non-propofol IV hypnotics,
        volatile, adjunct, temperature, and noxious-arousal effects use the
        age-independent monitor processing delay (Pilge 2006). Propofol-benzodiazepine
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
            d_adjunct, d_eto, d_midaz, d_sevo, d_ket, d_opioid, d_temp, d_arousal, d_init_offset, d_dex, d_relax, d_remim = (
                self._read_monitor_history(self._clock - self.monitor_delay)
            )
            eff_hyp = self._effective_hypnotic_ce(
                d_prop, d_adjunct, d_eto, d_midaz, d_sevo,
                ce_dex=d_dex, ce_opioid=d_opioid, dex_relax=d_relax,
                ce_remimazolam=d_remim,
            )
            bis = self.compute_bis(eff_hyp, d_sevo, d_ket, d_opioid, temp_c=d_temp) + d_init_offset
            arousal = d_arousal * self._hypothermia_eeg_keep(d_temp) if d_arousal > 0.0 else d_arousal
            return max(0.0, min(100.0, (bis + arousal) * self.cortical_function))
        if dt > 0.0:
            self._prev_clock = self._clock
        clock = self._clock + dt
        self._clock = clock
        prev_clock = self._prev_clock
        if math.isfinite(
            ce_prop + mac_sevo + ce_adjunct + ce_etomidate + ce_midazolam + ce_remimazolam + ce_dex
            + ce_ketamine + ce_opioid + temp_c + disturbance_bis + cortical_function
        ):
            prop_in = 0.0 if ce_prop <= 0.0 else (1e9 if ce_prop >= 1e9 else float(ce_prop))
            sevo_in = 0.0 if mac_sevo <= 0.0 else (1e9 if mac_sevo >= 1e9 else float(mac_sevo))
            adj_in = 0.0 if ce_adjunct <= 0.0 else (1e9 if ce_adjunct >= 1e9 else float(ce_adjunct))
            eto_in = 0.0 if ce_etomidate <= 0.0 else (1e9 if ce_etomidate >= 1e9 else float(ce_etomidate))
            midaz_in = 0.0 if ce_midazolam <= 0.0 else (1e9 if ce_midazolam >= 1e9 else float(ce_midazolam))
            remim_in = 0.0 if ce_remimazolam <= 0.0 else (1e9 if ce_remimazolam >= 1e9 else float(ce_remimazolam))
            dex_in = 0.0 if ce_dex <= 0.0 else (1e9 if ce_dex >= 1e9 else float(ce_dex))
            ket_in = 0.0 if ce_ketamine <= 0.0 else (1e9 if ce_ketamine >= 1e9 else float(ce_ketamine))
            opioid_in = 0.0 if ce_opioid <= 0.0 else (1e9 if ce_opioid >= 1e9 else float(ce_opioid))
            temp_in = 18.0 if temp_c < 18.0 else (45.0 if temp_c > 45.0 else float(temp_c))
            dist_in = -100.0 if disturbance_bis < -100.0 else (100.0 if disturbance_bis > 100.0 else float(disturbance_bis))
            cort_in = clamp01(cortical_function)
        else:
            prop_in = _nonneg_drug_value(ce_prop)
            sevo_in = (
                self._sevo_eeg_mac
                if math.isnan(mac_sevo)
                else _nonneg_drug_value(mac_sevo)
            )
            adj_in = _nonneg_drug_value(ce_adjunct)
            eto_in = _nonneg_drug_value(ce_etomidate)
            midaz_in = _nonneg_drug_value(ce_midazolam)
            remim_in = _nonneg_drug_value(ce_remimazolam)
            dex_in = _nonneg_drug_value(ce_dex)
            ket_in = _nonneg_drug_value(ce_ketamine)
            opioid_in = _nonneg_drug_value(ce_opioid)
            temp_in = clamp_finite(float(temp_c), 18.0, 45.0, 37.0)
            dist_in = clamp_finite(float(disturbance_bis), -100.0, 100.0, 0.0)
            cort_in = clamp_finite(float(cortical_function), 0.0, 1.0, self.cortical_function)
        d_prop = self._advance_delay_queue(self._prop_history, clock, prop_in, self.delay, prev_clock)
        if dt > 0.0 and sevo_in != self._sevo_eeg_mac:
            self._sevo_eeg_mac += -math.expm1(-dt / SEVO_BIS_EEG_TAU_S) * (sevo_in - self._sevo_eeg_mac)
        # Colin 2017a: transient stimulation shifts dexmedetomidine BIS C50 rightward
        # by +171% and relaxes back toward unstimulated sleep with kin = 0.130 min^-1.
        if dt > 0.0 and (dex_in > 0.0 or self._dex_relax < 1.0):
            if self._dex_relax < 1.0:
                self._dex_relax += (1.0 - self._dex_relax) * -math.expm1(-dt * DEX_BIS_RELAX_KIN_PER_S)
                if 1.0 - self._dex_relax < 1e-6:
                    self._dex_relax = 1.0
            if dex_in > 0.0 and dist_in > 0.0:
                eto_peq = self._propofol_ce_for_bis(self._etomidate_bis(eto_in)) if eto_in > 0.0 else 0.0
                midaz_peq = self._propofol_ce_for_bis(self._midazolam_bis(midaz_in)) if midaz_in > 0.0 else 0.0
                remim_peq = self._propofol_ce_for_bis(self._remimazolam_bis(remim_in, ce_opioid=opioid_in)) if remim_in > 0.0 else 0.0
                ga_suppress = clamp01((prop_in + eto_peq + midaz_peq + remim_peq + 3.0 * self._sevo_eeg_mac) / 2.5)
                arousal_reset = clamp01(dist_in / 8.0) * (1.0 - ga_suppress)
                if arousal_reset > 0.0:
                    self._dex_relax = min(self._dex_relax, 1.0 - arousal_reset)
        relax_in = self._dex_relax
        hist = self._monitor_history
        sevo_eeg = self._sevo_eeg_mac
        if hist and hist[-1][0] == clock:
            last = hist[-1]
            entry = (clock, adj_in, eto_in, midaz_in, sevo_eeg, ket_in, opioid_in, temp_in, dist_in, last[9], dex_in, relax_in, remim_in)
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
                    or last[10] != dex_in
                    or last[11] != relax_in
                    or last[12] != remim_in
                )
            ):
                hist[-1] = (prev_clock, *last[1:])
                hist.append(entry)
            else:
                hist[-1] = entry
        else:
            entry = (clock, adj_in, eto_in, midaz_in, sevo_eeg, ket_in, opioid_in, temp_in, dist_in, 0.0, dex_in, relax_in, remim_in)
            if len(hist) >= 2:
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
                    and last[10] == dex_in == prev[10]
                    and last[11] == relax_in == prev[11]
                    and last[12] == remim_in == prev[12]
                ):
                    hist[-1] = entry
                else:
                    hist.append(entry)
            else:
                hist.append(entry)
        target = clock - self.monitor_delay
        while len(hist) > 1 and hist[1][0] <= target:
            hist.popleft()
        d_adjunct, d_eto, d_midaz, d_sevo, d_ket, d_opioid, d_temp, d_arousal, d_init_offset, d_dex, d_relax, d_remim = (
            self._read_monitor_history(target)
        )
        eff_hyp = self._effective_hypnotic_ce(
            d_prop, d_adjunct, d_eto, d_midaz, d_sevo,
            ce_dex=d_dex, ce_opioid=d_opioid, dex_relax=d_relax,
            ce_remimazolam=d_remim,
        )
        bis = self.compute_bis(eff_hyp, d_sevo, d_ket, d_opioid, temp_c=d_temp) + d_init_offset
        self.cortical_function = self._advance_delay_queue(
            self._cortical_history, clock, cort_in, self.ischemia_delay, prev_clock,
        )
        arousal = d_arousal * self._hypothermia_eeg_keep(d_temp) if d_arousal > 0.0 else d_arousal
        return max(0.0, min(100.0, (bis + arousal) * self.cortical_function))

    def clear_disturbance_history(self) -> None:
        """Zero buffered arousal disturbance offsets across the monitor delay queue."""
        self._dex_relax = 1.0
        self._monitor_history = deque(
            (row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], 0.0, row[9], row[10], 1.0, row[12])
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

    def __init__(self, age: float, sevoflurane_mac: float = 1.0, propofol_c50_factor: float = 1.0):
        if (
            isinstance(age, bool)
            or isinstance(sevoflurane_mac, bool)
            or isinstance(propofol_c50_factor, bool)
        ):
            raise ValueError("ClinicalResponseModel numeric parameters must not be booleans")
        # Heyse 2012 found one sevoflurane C50 shift for all clinical endpoints.
        self.sevoflurane_mac = (
            float(sevoflurane_mac)
            if math.isfinite(sevoflurane_mac) and sevoflurane_mac > 0.0
            else 1.0
        )
        prop_factor = (
            clamp(float(propofol_c50_factor), 0.5, 2.0)
            if math.isfinite(propofol_c50_factor) and propofol_c50_factor > 0.0
            else 1.0
        )
        # Schnider 1999 LOC Ce50 = 2.9 - 0.022 x age mcg/mL, scaled relative
        # to Bouillon's median age of 33.5. Noxious tolerance uses Eleveld's
        # gentler hypnotic age slope so elderly TIVA setup does not raise opioid targets.
        safe_age = clamp_finite(float(age), 18.0, 110.0, 40.0)
        self.age_factor = (2.9 - 0.022 * safe_age) / (2.9 - 0.022 * 33.5)
        self.noxious_age_factor = math.exp(-0.00634837 * (safe_age - 33.5))
        # Weerink 2019 Eq. 4: strong age sensitivity on dexmedetomidine clinical tolerance
        # (clamped beyond the studied 18-67 yr range).
        self.dex_age_factor = clamp(
            math.exp(DEX_AGE_SLOPE * (clamp(safe_age, 18.0, 85.0) - 35.0)), 0.35, 1.8,
        )
        self.c50_prop = 6.68 * prop_factor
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
        ce_dex: float = 0.0, *, dex_loc_mode: bool = False,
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
        if ce_dex > 0.0:
            if dex_loc_mode:
                dex_denom = 1.0 + DEX_LOC_SPARING_MAX * hill_function(ce_dex, DEX_LOC_SPARING_C50, 1.0)
            else:
                dex_denom = 1.0 + DEX_MAC_SPARING_MAX * hill_function(
                    ce_dex, DEX_MAC_SPARING_C50, DEX_MAC_SPARING_GAMMA,
                )
        else:
            dex_denom = 1.0
        post_opioid = intensity / (opioid_denom * ket_denom * dex_denom)
        ratio = min(hypnotic_units / max(1e-300, post_opioid), 1e35)
        return ratio ** self.gamma_prop

    def _probability(
        self, hypnotic_units: float, ce_remi: float, intensity: float, ce_ketamine: float = 0.0,
        ce_dex: float = 0.0, *, dex_loc_mode: bool = False,
    ) -> float:
        if math.isnan(intensity):
            return 0.0
        if intensity <= 0.0:
            return 1.0
        if not math.isfinite(intensity):
            return 0.0
        effect = self._effect(
            hypnotic_units, ce_remi, intensity, ce_ketamine=ce_ketamine,
            ce_dex=ce_dex, dex_loc_mode=dex_loc_mode,
        )
        # Increasing nonresponse matches the paper's surfaces. Its printed
        # equation 4 appears to reverse the probability with a complement.
        return effect / (1.0 + effect)

    def loss_of_response(
        self, ce_prop: float, ce_remi: float, mac_sevo: float = 0.0,
        mac_n2o: float = 0.0, ce_ketamine: float = 0.0, ce_dex: float = 0.0,
        *, include_dex_sedation: bool = True,
    ) -> float:
        """Shaking/shouting nonresponse probability with endpoint-specific adjunct potency."""
        if not (
            0.0 <= ce_prop < 1e9
            and 0.0 <= ce_remi < 1e9
            and 0.0 <= mac_sevo < 1e9
            and 0.0 <= mac_n2o < 1e9
            and 0.0 <= ce_ketamine < 1e9
            and 0.0 <= ce_dex < 1e9
        ):
            ce_prop = _nonneg_drug_value(ce_prop)
            ce_remi = _nonneg_drug_value(ce_remi)
            mac_sevo = _nonneg_drug_value(mac_sevo)
            mac_n2o = _nonneg_drug_value(mac_n2o)
            ce_ketamine = _nonneg_drug_value(ce_ketamine)
            ce_dex = _nonneg_drug_value(ce_dex)
        intensity = 0.48
        units = ce_prop * self._inv_c50_prop_age
        sevo_awake = mac_sevo * self._sevo_awake_scale
        n2o_awake = mac_n2o / 0.61
        interaction = N2O_SEVO_AWAKE_INTERACTION * min(sevo_awake, 1.0) * min(n2o_awake, 1.0)
        units += intensity * (sevo_awake + n2o_awake - interaction)
        units += intensity * ce_ketamine / KETAMINE_LOSS_OF_RESPONSE
        p_base = self._probability(units, ce_remi, intensity, ce_dex=ce_dex, dex_loc_mode=True)
        # High-dose opioid narcosis above analgesic range (EC50 ~10 ng/mL remi-equiv).
        opioid_excess = max(0.0, ce_remi - OPIOID_NARCOSIS_THRESHOLD)
        p_opioid = hill_function(opioid_excess, 6.0, 2.2) if opioid_excess > 0.0 else 0.0
        # Solo dexmedetomidine TOSS (MOAA/S <= 1) is independent of remifentanil
        # (Weerink 2019: zero remifentanil synergy on clinical stimulus tolerance).
        p_dex = (
            DEX_LOC_EMAX * hill_function(ce_dex, DEX_TOSS_C50 * self.dex_age_factor, 1.0)
            if include_dex_sedation and ce_dex > 0.0
            else 0.0
        )
        return 1.0 - (1.0 - p_base) * (1.0 - p_opioid) * (1.0 - p_dex)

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
        intensity: float = LARYNGOSCOPY_INTENSITY, ce_dex: float = 0.0,
    ) -> float:
        """Probability of no response to a stimulus; laryngoscopy by default."""
        if math.isnan(intensity) or not math.isfinite(intensity):
            return 0.0
        if intensity <= 0.0:
            return 1.0
        ce_prop = _nonneg_drug_value(ce_prop)
        ce_remi = _nonneg_drug_value(ce_remi)
        mac_sevo = _nonneg_drug_value(mac_sevo)
        mac_n2o = _nonneg_drug_value(mac_n2o)
        ce_ketamine = _nonneg_drug_value(ce_ketamine)
        ce_lidocaine = _nonneg_drug_value(ce_lidocaine)
        ce_dex = _nonneg_drug_value(ce_dex)
        units = self._noxious_units(ce_prop, mac_sevo, mac_n2o, ce_ketamine)
        lidocaine_sparing = min(0.30, 0.030 * ce_lidocaine)
        tolerance = self._probability(
            units, ce_remi, intensity * (1.0 - lidocaine_sparing),
            ce_ketamine=ce_ketamine, ce_dex=ce_dex,
        )
        lidocaine_block = min(0.25, LIDOCAINE_BLOCK_PER_MCG_ML * ce_lidocaine)
        dex_tol = (
            hill_function(ce_dex, DEX_TOL_C50 * self.dex_age_factor, 1.0)
            if ce_dex > 0.0
            else 0.0
        )
        return 1.0 - (1.0 - tolerance) * (1.0 - lidocaine_block) * (1.0 - dex_tol)

    def stimulus_response_fractions(
        self, ce_prop: float, ce_remi: float, mac_sevo: float = 0.0,
        mac_n2o: float = 0.0, ce_ketamine: float = 0.0, ce_lidocaine: float = 0.0,
        *, intensity: float, ce_fentanyl: float = 0.0, magnesium_mmol_l: float = 0.85,
        ce_dex: float = 0.0,
    ) -> tuple[float, float, float]:
        """Pressure, HR, and cortical BIS-arousal fractions of a stimulus left after drugs.

        Uses three smooth, intrinsically monotonic pathways separated from the
        somatic response surface: (1) unified mu-opioid exposure with saturable
        propofol potentiation (propofol alone leaves stimulus rises intact; Kazama 1997),
        (2) volatile MAC-BAR plus additive N2O shifted by unified mu-opioid,
        ketamine, and dexmedetomidine up to saturating ceilings (Daniel 1998;
        Katoh 1999a; Bi 2013; Chen 2021; Yuan 2025), and (3) bounded ketamine
        NMDA antinociception, lidocaine block, magnesium, and central alpha-2
        sympatholysis (dexmedetomidine: Ebert 2000; Lawrence and De Lange 1997; Kunisawa 2009).
        """
        ce_fentanyl = _nonneg_drug_value(ce_fentanyl)
        ce_remi = _nonneg_drug_value(ce_remi)
        ce_prop_pos = _nonneg_drug_value(ce_prop)
        ce_ket_pos = _nonneg_drug_value(ce_ketamine)
        ce_dex_pos = _nonneg_drug_value(ce_dex)
        mac_sevo = _nonneg_drug_value(mac_sevo)
        mac_n2o = _nonneg_drug_value(mac_n2o)
        ce_lidocaine = _nonneg_drug_value(ce_lidocaine)
        if math.isnan(intensity) or intensity <= 0.0:
            return 1.0, 1.0, 1.0

        lido_block = (
            LIDOCAINE_CV_BLOCK_MAX * math.tanh(LIDOCAINE_BLOCK_PER_MCG_ML * ce_lidocaine / LIDOCAINE_CV_BLOCK_MAX)
            if ce_lidocaine > 0.0
            else 0.0
        )
        one_minus_lido = 1.0 - lido_block

        # Exact Loewe additivity across mu-opioids in remifentanil equivalents (ng/mL).
        op_eq = ce_remi + FENTANYL_REMI_POTENCY * ce_fentanyl
        i_intub = clamp(intensity / 1.64, 0.35, 2.5)
        i_inc = clamp(intensity / 1.25, 0.4, 2.5)

        # Pathway 1: mu-opioid suppression with saturable propofol and alpha-2 potentiation.
        if op_eq > 0.0:
            op_eff = (
                op_eq * (1.0 + CV_DEX_OPIOID_SYNERGY * hill_function(ce_dex_pos, CV_DEX_OPIOID_C50, CV_DEX_OPIOID_GAMMA))
                if ce_dex_pos > 0.0
                else op_eq
            )
            m_prop_p = (
                1.0 + CV_OPIOID_PRESSURE_PROP_ALPHA * hill_function(
                    ce_prop_pos, CV_OPIOID_PRESSURE_PROP_C50, 1.0,
                )
                if ce_prop_pos > 0.0
                else 1.0
            )
            c50_op_p = CV_OPIOID_PRESSURE_C50 * (i_intub ** CV_OPIOID_PRESSURE_INTENSITY_EXP)
            u_op_p = min(op_eff * m_prop_p / c50_op_p, 1e6)
            s_op_p = math.exp(-min(700.0, _LN2 * (u_op_p ** CV_OPIOID_PRESSURE_GAMMA)))

            m_prop_h = (
                1.0 + CV_OPIOID_HR_PROP_ALPHA * hill_function(
                    ce_prop_pos, CV_OPIOID_HR_PROP_C50, CV_OPIOID_HR_PROP_GAMMA,
                )
                if ce_prop_pos > 0.0
                else 1.0
            )
            c50_op_h = CV_OPIOID_HR_C50 * (i_intub ** CV_OPIOID_HR_INTENSITY_EXP)
            u_op_h = min(op_eff * m_prop_h / c50_op_h, 1e6)
            s_op_h = 1.0 / (1.0 + (u_op_h ** CV_OPIOID_HR_GAMMA))

            m_prop_b = (
                1.0 + CV_OPIOID_BIS_PROP_ALPHA * hill_function(
                    ce_prop_pos, CV_OPIOID_BIS_PROP_C50, CV_OPIOID_BIS_PROP_GAMMA,
                )
                if ce_prop_pos > 0.0
                else 1.0
            )
            c50_op_b = CV_OPIOID_BIS_C50 * (i_intub ** CV_OPIOID_BIS_INTENSITY_EXP)
            u_op_b = min(op_eff * m_prop_b / c50_op_b, 1e6)
            s_op_b = 1.0 / (1.0 + (u_op_b ** CV_OPIOID_BIS_GAMMA))
        else:
            s_op_p = 1.0
            s_op_h = 1.0
            s_op_b = 1.0

        ket_frac = hill_function(ce_ket_pos, CV_KETAMINE_C50, CV_KETAMINE_GAMMA) if ce_ket_pos > 0.0 else 0.0

        # Pathway 2: volatile MAC-BAR + additive N2O with shared bounded opioid/ketamine/dex shift.
        sevo_scale = (
            self.sevoflurane_mac
            if math.isfinite(self.sevoflurane_mac) and self.sevoflurane_mac > 0.0
            else 1.0
        )
        sevo_mac = mac_sevo / sevo_scale if mac_sevo > 0.0 else 0.0
        if sevo_mac > 0.0 or mac_n2o > 0.0:
            if sevo_mac > 0.0 and (op_eq > 0.0 or ket_frac > 0.0 or ce_dex_pos > 0.0):
                if op_eq > 0.0:
                    c50_sh = CV_SEVO_OPIOID_SHIFT_C50 * (i_inc ** CV_SEVO_OPIOID_SHIFT_INTENSITY_EXP)
                    x_op = min(op_eq / c50_sh, 1e6) ** CV_SEVO_OPIOID_SHIFT_GAMMA
                else:
                    x_op = 0.0
                x_dex = (
                    CV_DEX_SEVO_SHIFT * hill_function(ce_dex_pos, CV_DEX_SEVO_C50, CV_DEX_SEVO_GAMMA)
                    if ce_dex_pos > 0.0
                    else 0.0
                )
                x_shift = x_op + CV_KETAMINE_SEVO_SHIFT * ket_frac + x_dex
                shift_tot = 1.0 + x_shift / (1.0 + x_shift / CV_SEVO_OPIOID_SHIFT_MAX)
            else:
                shift_tot = 1.0
            mac_bar_50 = CV_INH_MAC_BAR_50 * (i_inc ** CV_INH_INTENSITY_EXP)
            u_inh = min((sevo_mac * shift_tot + mac_n2o) / mac_bar_50, 1e6)
            s_inh = math.exp(-min(700.0, _LN2 * (u_inh ** CV_INH_GAMMA)))
        else:
            s_inh = 1.0

        # Pathway 3: bounded NMDA antinociception for ketamine, lidocaine block,
        # magnesium catecholamine attenuation, and central alpha-2 sympatholysis.
        mg_val = clamp_finite(float(magnesium_mmol_l), 0.0, 1e6, 0.85)
        if mg_val > 1.1:
            mg_hill = hill_function(mg_val - 1.1, 0.95, 2.0)
            mg_p_keep = 1.0 - 0.65 * mg_hill
            mg_h_keep = 1.0 - 0.35 * mg_hill
        else:
            mg_p_keep = mg_h_keep = 1.0
        if ce_dex_pos > 0.0:
            dex_symp = hill_function(ce_dex_pos, CV_DEX_C50, CV_DEX_GAMMA)
            dex_p_keep = 1.0 - CV_DEX_PRESSURE_EMAX * dex_symp
            dex_h_keep = 1.0 - CV_DEX_HR_EMAX * dex_symp
            dex_b_keep = 1.0 - CV_DEX_BIS_EMAX * dex_symp
        else:
            dex_p_keep = dex_h_keep = dex_b_keep = 1.0
        shared = s_inh * (1.0 - CV_KETAMINE_DIRECT_EMAX * ket_frac) * one_minus_lido
        return (
            s_op_p * shared * mg_p_keep * dex_p_keep,
            s_op_h * shared * mg_h_keep * dex_h_keep,
            s_op_b * shared * mg_h_keep * dex_b_keep,
        )

    def cardiovascular_response_fractions(
        self, ce_prop: float, ce_remi: float, mac_sevo: float = 0.0,
        mac_n2o: float = 0.0, ce_ketamine: float = 0.0, ce_lidocaine: float = 0.0,
        *, intensity: float, ce_fentanyl: float = 0.0, magnesium_mmol_l: float = 0.85,
        ce_dex: float = 0.0,
    ) -> tuple[float, float]:
        """Pressure and HR fractions of the sympathetic stimulus left after drugs."""
        p, h, _ = self.stimulus_response_fractions(
            ce_prop, ce_remi, mac_sevo=mac_sevo, mac_n2o=mac_n2o,
            ce_ketamine=ce_ketamine, ce_lidocaine=ce_lidocaine,
            intensity=intensity, ce_fentanyl=ce_fentanyl,
            magnesium_mmol_l=magnesium_mmol_l, ce_dex=ce_dex,
        )
        return p, h


__all__ = [
    "EXTUBATION_INTENSITY", "LARYNGOSCOPY_INTENSITY", "BISModel", "ClinicalResponseModel",
    "hypnotic_equivalent", "hypothermia_narcosis_fraction", "midazolam_loss_of_response",
    "opioid_equivalent", "remimazolam_loss_of_response",
]
