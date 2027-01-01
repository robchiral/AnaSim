from dataclasses import dataclass


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class HemodynamicConfig:
    """Parameters for HemodynamicModel. Sources are in docs/REFERENCES.md."""

    # Su 2023 turnover rate, for the slow tone that MAP feedback,
    # chemoreflex, blood loss, and temperature adjust.
    kout: float = 0.072

    cardiac_index: float = 3.0  # L/min/m²

    # Signed RMAP exponent. Su 2023 reports FB = 0.66 and applies -FB.
    fb: float = -0.66
    hr_sv_coupling: float = 0.312
    # Resting ventriculo-arterial coupling ratio Ea/Ees in normal left ventricles
    # (Asanoi 1989 Group A: 0.46 ± 0.17 mean ± SD; Chen 1998: 0.96 ± 0.36 mean ± SD; normal range 0.5-1.0 reviewed in Schwartzenberg 2012).
    normal_coupling_ratio: float = 0.70
    k_drift: float = 0.067
    tau_hr_fast: float = 5.0  # s

    # Cardiovagal aging follows Kardos 2001. Reflex/beta HR scaling is calibrated
    # to Laitinen 2004, Bullington 1989, and Leenen 2005; baroreflex vascular
    # control is preserved (Monahan 2007).
    age_reference: float = 40.0
    age_sympathetic_hr: float = -0.0085  # Fraction per year
    age_vagal_baroreflex: float = -0.026  # ln gain per year

    # Fast baroreflex gains around a slowly resetting MAP set point. Propofol
    # depresses pressor bradycardia 65-73% (Sato 2005) and depresses the
    # hypotensive tachycardic limb even more strongly (Ebert and Muzi 1994),
    # while sevoflurane depresses cardiovagal gain (Umehara 2006). When
    # muscarinic block or a fixed rhythm prevents sinus slowing, arterial
    # sympathoinhibition lowers endogenous resistance up to baro_vasc_max
    # (Weissler 1957; Tweed 1972).
    baro_gain_brady: float = 0.8
    baro_gain_tachy: float = 0.5
    baro_gain_vasc: float = 0.05  # Fractional TPR withdrawal per mmHg
    baro_vasc_max: float = 0.38
    baro_anesthetic_depression: float = 0.7
    baro_tachy_anesthetic_depression: float = 0.80
    # Opioids also suppress reflex tachycardia, but not reflex slowing: HR fell
    # 20% as SAP fell 30% after propofol-remifentanil induction (Sjøen 2024).
    # Remifentanil-equivalent effect-site concentration (ng/mL) giving full
    # depth; calibrated.
    opioid_reflex_ce: float = 3.0
    baro_max_hr_change: float = 35.0
    baro_reset_tau_s: float = 1800.0

    # MAP-to-HR feedback is weak under propofol (Garraza-Obaldia 2024). Share of
    # the slow tachycardic feedback removed at full depth, calibrated to Sawano 2013.
    hr_feedback_anesthetic_depression: float = 1.0

    # Myocardial hypoxia: 83% of emergency-intubation arrests were associated
    # with SpO2 < 70% (Mort 2004a). Depression grows from SaO2 70% to full at 30%.
    hypoxia_sao2_onset: float = 70.0
    hypoxia_sao2_full: float = 30.0
    hypoxia_tau_on_s: float = 45.0
    hypoxia_tau_off_s: float = 60.0
    hypoxia_hr_depression: float = 0.75
    hypoxia_sv_depression: float = 0.85

    # Adequate coronary supply during CPR for this long restarts beats after
    # primary asystole while energy reserve remains, a teaching calibration.
    asystole_recovery_time_s: float = 30.0

    # Acute IV amiodarone effects, calibrated to Kosinski 1984 and Munoz 1988.
    # Vasodilation follows the rise in concentration during a rapid bolus and
    # fades within minutes. Contractility falls within minutes, which lowers
    # output more when EF is reduced. HR slows and its sympathetic reflexes
    # weaken over 15-30 minutes.
    amiodarone_c50: float = 4.0  # mcg/mL
    amiodarone_hr_reduction: float = 0.165
    amiodarone_sv_reduction: float = 0.055
    amiodarone_ees_reduction: float = 0.255
    amiodarone_beta_reflex_block: float = 0.65
    amiodarone_vasc_c50: float = 3.3  # mcg/mL rise above the adapted level
    amiodarone_vasc_gamma: float = 2.5
    amiodarone_vasc_adaptation_s: float = 90.0
    amiodarone_tpr_reduction: float = 0.24

    # Propofol, remifentanil, and their interaction (Su 2023), acting
    # through hemodynamic effect sites on the slow tone. Departures from Su's
    # volunteer values follow surgical patients: propofol's resistance effect is
    # below Su's -0.778 (Fregolent 2025), so induction without opioid lowers
    # pressure less than with it (Billard 1994).
    ec50_prop_tpr: float = 3.21
    emax_prop_tpr: float = -0.50
    gamma_prop: float = 1.83
    ec50_prop_sv: float = 0.73
    emax_prop_sv_typ: float = -0.15
    # Kazama 1999 found similar propofol SBP sensitivity from 20 to 69 years
    # after equilibration; Su's 0.033 overstates the older SV effect.
    age_emax_sv: float = 0.0102
    ec50_remi_tpr: float = 4.59
    # Garraza-Obaldia 2024 and Sjøen 2024 found modest direct opioid vasodilation
    # without paradoxical SVR elevation when combined with propofol.
    emax_remi_tpr: float = -0.07
    # Propofol pressure equilibration half-times (min) by age-group midpoint.
    # Young volunteers took 10-13 min (Jeleazcov 2015), longer than Kazama 1999's
    # estimates below 60; these values fit inductions without opioid (Ebert 1992,
    # 1995; Billard 1994) and Kazama's 60-69 group. At 70-85, Kazama's
    # patients equilibrated 1.8 times as slowly as at 20-39 and fell further (SBP
    # IC50 2.09 vs 3.96-4.61 mcg/mL); the potency multiplier is fitted to VitalDB
    # TIVA patients over 70 and Oh 2025. Propofol central autonomic/baroreflex
    # suppression equilibrates faster (calibrated 2.8 min half-time, faster than
    # arterial pressure equilibration) and depresses sympathetic outflow sharply
    # by 1-2 mcg/mL (Ebert 2005; Win 2005; Sato 2005).
    # Opioids equilibrate at remifentanil's rate and level off above the saturation
    # concentration, since Sjøen 2024 and Billard 1994 found equal falls at
    # 2-8 ng/mL remifentanil and 2-4 mcg/kg fentanyl.
    prop_cv_half_time_by_age: tuple[tuple[float, float], ...] = ((30.0, 13.17), (50.0, 12.57), (65.0, 12.57), (77.5, 23.70))
    prop_cv_potency_by_age: tuple[tuple[float, float], ...] = ((65.0, 1.0), (77.5, 1.44))
    prop_autonomic_half_time: float = 2.8
    prop_tachy_c50: float = 1.55  # mcg/mL cardiac baroreflex (Sato 2005: ~25% at 1.3, 65-73% at 5.0; Ebert and Muzi 1994: 42% at ~2.6, 63% at ~4.4)
    prop_tachy_gamma: float = 2.15
    prop_symp_c50: float = 0.55  # mcg/mL sympathetic MSNA / CO2 chemoreflex (Ebert 2005: -65% at ~1, -92% at ~2)
    prop_symp_gamma: float = 2.0
    # Direct propofol cardiac sympatholysis on sinus rate (analogous to sevo_emax_hr;
    # driven by fast autonomic Ce, Ebert 2005; Win 2005; Sato 2005), jointly calibrated
    # against the 10-study unpremedicated opioid-free propofol HR panel and VitalDB TIVA.
    prop_symp_hr_emax: float = -0.0545
    prop_symp_hr_c50: float = 1.2
    prop_symp_hr_gamma: float = 1.8
    opioid_cv_half_time: float = 2.85
    # Antimuscarinic-reversible central vagal/sympatholytic bradycardia: stronger
    # for remifentanil than equianalgesic fentanyl (Komatsu 2007; Vettorello 2008;
    # Billard 1994; Kazama 1997; Stanley and Webster 1978; Poterman 2017; Sjøen 2024).
    remi_vagal_hr: float = 0.14
    remi_vagal_c50: float = 3.8  # ng/mL remifentanil-equivalent
    slow_opioid_vagal_share: float = 0.45
    opioid_cv_saturation: float = 2.75  # ng/mL remifentanil equivalent
    # Direct opioid effects without propofol: no stroke-volume rise and
    # modest non-saturating HR component alongside central vagal bradycardia.
    sl_remi_hr: float = -0.015
    sl_remi_sv: float = 0.0
    # Opioid interactions on resistance, HR, and stroke volume. Sjøen 2024 showed
    # adding remifentanil (2-8 ng/mL) to propofol does not raise SVR; shared
    # sympatholysis ceiling (int_tpr = 0.54) preserves post-ROSC vasomotor tone while
    # keeping induction SVR monotonically flat-to-lower across remifentanil doses.
    int_tpr: float = 0.54
    int_hr: float = -0.0022
    ec50_int_hr: float = 2.0
    int_sv: float = -0.1123
    # Su 2023 uses its direct SV EC50 (0.44 mcg/mL) for the interaction; a higher
    # EC50 makes the stroke-volume interaction grow with propofol dose, as the
    # higher-dose trials fall further.
    ec50_int_sv: float = 4.0

    # Calibrated with Li 2024 PK in the Su circulation to de Keijzer 2026
    # infusion, Joachim 2024 and Kindermans 2023 boluses, Poterman 2015 /
    # Vallée 2017 / Maas 2013 / Sjøen 2026 comparisons, and VitalDB infusions,
    # with venous recruitment from Persichini 2012, Hamzaoui 2010, and Carelli
    # 2026. Steep alpha-1 Hill slope follows Joachim 2024 (gamma ~1.46).
    nore_c50: float = 24.0  # Beta-1 C50 (ng/mL)
    nore_c50_alpha: float = 6.2  # Higher alpha-1 arterial affinity than beta-1
    nore_gamma_alpha: float = 1.40
    nore_emax_svr: float = 0.88
    nore_emax_hr: float = 36.0
    nore_emax_sv: float = 1.00
    nore_anesthetic_alpha_gain: float = 0.55
    nore_anesthetic_sv_gain: float = 2.15
    nore_venous_recruitment_fraction: float = 0.70
    nore_venous_potency_ratio: float = 0.45
    # Preload-reserve window on unrecruited MCFP / base MCFP separating
    # preload-dependent (de Keijzer 2026, Maas 2013 A) from fluid-replete
    # (Poterman 2015, Vallée 2017, Kindermans 2023, Maas 2013 B) responses.
    nore_preload_reserve_hi: float = 0.80
    nore_preload_reserve_span: float = 0.20
    # Afterload SV opposition in non-HF hearts when preload reserve is exhausted
    # (Poterman 2015, Vallée 2017, Kindermans 2023), attenuated awake by intact
    # homeometric reserve, plus moderate alpha-1 arterial stiffening (Vallée 2017).
    nore_afterload_gain: float = 0.45
    nore_awake_afterload_share: float = 0.05
    nore_pulse_stiffening_gain: float = 0.48

    # Sevoflurane hemodynamic partition calibrated to volunteer studies (Malan 1995;
    # Ebert 1995; Thwaites 1997; Kirkbride 2001), head-to-head sevoflurane vs
    # propofol RCTs (Xu 2014; Beck 2001; van Limmen 2020), chronic hypertension
    # parity (Rooke 1996), and VitalDB CO/Sevo replays: stronger arteriolar
    # vasodilation and better SV/CO preservation than propofol, mild direct HR
    # slowing, and sub-additive central sympatholysis overlap during
    # propofol-to-sevoflurane induction handoff.
    ke0_sevo: float = 0.0767
    sevo_emax_tpr: float = -0.536
    sevo_ec50_tpr: float = 0.95
    sevo_gamma_tpr: float = 2.10
    sevo_emax_sv: float = -0.45
    sevo_ec50_sv: float = 0.62
    sevo_emax_hr: float = -0.115
    sevo_ec50_hr: float = 0.5
    prop_sevo_overlap_p: float = 1.65
    sevo_opioid_tpr_overlap: float = 0.35

    # Blood volume, preload, and fluid balance.
    unstressed_volume_fraction: float = 0.70
    # Non-recruitable anatomical unstressed vascular floor (heart chambers,
    # arteries, pulmonary bed, microcirculation) that neither endogenous
    # venoconstriction nor exogenous pressors can empty during hemorrhage.
    min_unstressed_volume_fraction: float = 0.48
    venous_compliance: float = 100.0  # mL/mmHg
    mcfp_floor: float = 1.0
    # Reflex venoconstriction returns this share of a blood-volume deficit to
    # stressed volume, about 8 mL/kg at a 40% loss. Calibrated so slow losses
    # follow the ATLS hemorrhage classes.
    venous_recruitment_fraction: float = 0.3
    # Extra recruitment for losses above 30%, calibrated to keep slow losses
    # near 45% compensated.
    severe_venous_recruitment_fraction: float = 0.6
    # de Wit 2016, Table 1: relative venous effects at Cp 3 to 6.5 mcg/mL.
    # Extrapolation below 3 is assumed; exposure is capped at 6.5.
    propofol_venous_pooling_slope: float = 0.0758
    propofol_venous_resistance_slope: float = 0.1007
    # Share of stressed volume pooled as propofol removes sympathetic venous
    # tone, without the fall in venous-return resistance, so induction lowers
    # output and filling pressure (mean systemic filling pressure -32%, Zucker
    # 2022; Sjøen 2024; delayed cardiac output decline in Fairfield 1991). It follows
    # plasma depth with this half-time (min); epinephrine's alpha tone reverses it.
    propofol_sympathetic_pooling: float = 0.342
    propofol_sympathetic_half_time: float = 5.0
    propofol_sympathetic_cp: float = 3.0  # Plasma mcg/mL for full depth
    # Sub-additive L_p overlap when neuraxial sympathetic block and propofol/adjunct
    # central sympatholysis share splanchnic and lower-body venous capacitance.
    neuraxial_venous_overlap_p: float = 1.6
    # Scales on midazolam's cardiovascular routes (venous pooling and arterial vascular sympatholysis).
    midazolam_venous_scale: float = 1.0
    midazolam_vascular_scale: float = 1.0
    # Midazolam cardiovascular PD: flat at low premedication (10-80 ng/mL, Frölich 2011;
    # Samuelson 1981), saturating by 250-600 ng/mL (Sunzel 1988; Lebowitz 1982;
    # Marty 1986a, 1986b). Arterial sympatholysis overlaps with propofol/sevoflurane;
    # opioid-potentiated collapse emerges at high cardiac-anesthesia fentanyl doses
    # (Heikkilä 1984).
    midazolam_cv_c50: float = 115.0  # ng/mL
    midazolam_cv_gamma: float = 1.5
    midazolam_symp_tpr: float = 0.20
    midazolam_direct_tpr: float = 0.02
    midazolam_venous_gain: float = 0.55
    midazolam_venous_overlap_p: float = 2.2
    midazolam_high_opioid_c50: float = 14.0  # ng/mL remifentanil equivalent
    midazolam_high_opioid_tpr: float = 0.14
    midazolam_high_opioid_pooling: float = 0.45
    midazolam_baro_brady_depth: float = 0.60
    midazolam_baro_tachy_depth: float = 0.45

    # Remimazolam cardiovascular PD (mcg/mL): milder arterial sympatholysis and venous
    # pooling than propofol with preserved cardiac output (Qiu 2022; Doi 2020; Fechner 2024;
    # Oh 2025; Min 2025), marked cardiac vagal withdrawal raising HR +12-18 bpm when unopposed
    # by opioids (Itaya 2026: HFRRI -98.7%, Gain-HF -90.1%, Gain-LF -56.3%; Kleiman 2020:
    # +15 bpm steady-state, QTc neutral), and moderate opioid-potentiated MAP reduction.
    remimazolam_cv_c50: float = 0.35  # mcg/mL
    remimazolam_cv_gamma: float = 1.4
    remimazolam_symp_tpr: float = 0.24
    remimazolam_direct_tpr: float = 0.04
    remimazolam_venous_gain: float = 0.50
    remimazolam_opioid_c50: float = 2.5  # ng/mL remifentanil equivalent
    remimazolam_opioid_tpr: float = 0.10
    remimazolam_opioid_venous: float = 0.20
    remimazolam_vagal_hr: float = 15.0  # bpm unopposed cardiac vagolytic HR rise (Itaya 2026; Kleiman 2020)
    remimazolam_baro_brady_depth: float = 0.75
    remimazolam_baro_tachy_depth: float = 0.30

    # Dexmedetomidine biphasic alpha-2A (central sympatholysis) and alpha-2B
    # (peripheral vasoconstriction) hemodynamics: Ebert 2000, Bloor 1992,
    # Talke 2003, Talke and Stapelfeldt 2006, Snapir 2006, Colin 2017b,
    # Kunisawa 2009, Lawrence and De Lange 1997.
    dex_symp_c50: float = 0.364  # ng/mL central alpha-2A sympatholysis (Colin 2017b EC50_Hypo)
    dex_symp_tpr: float = 0.58  # Awake central arterial sympatholysis (vanishes under GA)
    dex_symp_venous_gain: float = 0.55  # Sympatholytic venous pooling (overlaps GA venous tone)
    dex_symp_feedback_suppression: float = 0.85  # Central NE suppression of tonic hypotensive MAP feedback
    dex_symp_hr: float = 0.23  # Central sympatholytic resting HR slowing
    dex_vagal_hr: float = 0.04  # Antimuscarinic-reversible vagal HR slowing (Lawrence and De Lange 1997)
    dex_vagal_c50: float = 1.8  # ng/mL on fast chronotropic site (ce_hr)
    dex_baro_brady_boost: float = 0.60  # Pressor baroreflex R-R slope potentiation (Ebert 2000 Fig. 8: +52% at 1.3 ng/mL)
    dex_nore_depth: float = 0.55  # Endogenous NE withdrawal enhancing exogenous alpha-1 sensitivity
    dex_vasc_c50: float = 2.95  # ng/mL peripheral alpha-2B vasoconstriction (ce_vasc; Colin 2017b EC50_Hyper 2.66)
    dex_vasc_gamma: float = 1.80
    dex_vasc_svr_emax: float = 1.92  # Direct smooth-muscle SVR gain (Ebert 2000 +67%, Snapir 2006 +59%, Bloor 1992 +100% bolus)
    dex_vasc_venous_fraction: float = 0.48  # Alpha-2B venoconstriction (Ebert 2000 CVP +3.7, PCWP +5 mmHg)
    dex_vasc_pvr_emax: float = 1.75  # Pulmonary vasoconstriction (Ebert 2000 PVR +155%, MPAP +44%)
    # Etomidate cardiovascular PD: preserves baroreflex (Ebert 1992) and minimal
    # fall alone at 0.3 mg/kg (Gooding and Corssen 1977), with rapid direct arterial
    # relaxation on hypothermic CPB (Boer 1991) and slower-equilibrating MAP lag
    # (Kaneda 2011 Fig. 5, 6-7 min nadir) plus age- and opioid-dependent vasodilation
    # and CO reduction (Lindeburg 1982; Larsen 1988; Stockham 1988; Weiss-Bloom and
    # Reich 1992; Möller Petrun and Kamenik 2013; Hannam 2019).
    etomidate_cv_half_time: float = 3.5  # min (slower than EEG t1/2 1.6 min; Kaneda 2011)
    etomidate_cv_c50: float = 0.40  # mcg/mL whole blood
    etomidate_cv_gamma: float = 1.6
    etomidate_direct_tpr: float = 0.045
    etomidate_opioid_c50: float = 2.8  # ng/mL remifentanil equivalent
    etomidate_opioid_tpr: float = 0.11
    etomidate_opioid_venous: float = 0.24
    etomidate_opioid_sv_equiv: float = 0.85  # propofol-equivalent Ce weight for opioid SV interaction
    etomidate_high_dose_sv: float = 0.14
    etomidate_anesthetic_overlap_p: float = 4.0  # Strong sub-additive overlap with propofol/sevoflurane TPR and SV
    etomidate_age_sensitivity: float = 0.016  # fractional sensitivity gain per year above 45
    # Anesthetic sympatholytic resistance and venous pooling (propofol, sevoflurane,
    # midazolam, etomidate-opioid, and dexmedetomidine) scale with pre-induction
    # MAP around the reference (fractional gain per mmHg), since higher pressure
    # reflects more sympathetic tone. Calibrated to propofol in Morley 2010 (n=130;
    # maximum MAP fall rose 0.44 points per mmHg of baseline around their 97 mmHg
    # mean, ~0.33 after correcting for regression to the mean) and VitalDB TIVA cases.
    propofol_baseline_sensitivity: float = 0.018
    propofol_baseline_map_ref: float = 97.0
    propofol_baseline_gain_range: tuple[float, float] = (0.5, 1.5)
    # Fixed urine output (mL/min); overrides uop_ml_kg_hr when set.
    vol_clearance: float | None = None
    # Urine output (mL/kg/hr), scaled by MAP and renal function.
    uop_ml_kg_hr: float = 0.5
    # Hahn 2017 kinetics scaled to Reid 2003's 6 h urine after 2 L of Hartmann's;
    # gives ~8% 150-min intraoperative excretion (Ewaldsson and Hahn 2005: 7-11%).
    crystalloid_renal_scale: float = 0.29
    colloid_retention_fraction: float = 0.80
    donor_mchc_g_dl: float = 100.0 / 3.0  # Normal donor red cells; Hb = Hct / 0.03.
    # Interstitial fluid returns only while blood volume is below its 30% share.
    third_space_refill_tau_hr: float = 6.0
    interstitial_refill_fraction: float = 0.30
    # Anesthesia-induced vasodilatory transcapillary plasma refill (no-fluid GA in
    # Damén 2016, 2021; fluid-loaded GA/epidural in Ewaldsson and Hahn 2005, Hahn 1992,
    # and Kaneko 2020; review in Dull and Hahn 2021).
    # GA-induced sympatholysis lowers capillary hydrostatic pressure, recruiting
    # protein-free interstitial water reversibly in proportion to MAP below baseline;
    # recruited fluid occupies the expanded unstressed venous capacitance bed
    # (stressed_fraction = 0.0) so it does not oppose anesthetic venodilation
    # (de Wit 2016) or elevate LAP/EVLW during crystalloid loading (Ewaldsson and Hahn 2005).
    vasodil_refill_pv_per_mmhg: float = 0.0036
    vasodil_refill_max_pv_fraction: float = 0.15
    vasodil_refill_tau_in_s: float = 420.0
    vasodil_refill_tau_out_s: float = 720.0
    vasodil_refill_stressed_fraction: float = 0.0

    # LAP (mmHg) = A (exp(k x preload) - 1): 9 at baseline filling, 20 at double.
    lap_scale: float = 40.9
    lap_preload_gain: float = 0.2
    # Lung water filters above LAP 20 mmHg (mL/kg PBW/min per mmHg).
    lung_water_lap_threshold: float = 20.0
    lung_water_filtration: float = 0.02
    lung_water_clearance_tau_hr: float = 6.0

    # Intrathoracic pressure (mmHg) and preload.
    pit_0: float = -2.0
    alpha_peep: float = 0.04
    # About half of mean airway pressure reaches the pleura in normal lungs.
    # The share of inspiratory muscle pressure and its cap (cmH2O) are calibrated.
    paw_transmission: float = 0.54
    effort_transmission: float = 0.30
    effort_pressure_max: float = 20.0

    # Right heart and pulmonary circulation. Normal RAP 2-6 mmHg,
    # PVR 0.3-2.0 Wood units. Pulmonary transit median 6.8 s (Segeroth 2023).
    rap_baseline: float = 5.0
    pvr_wood_baseline: float = 1.2
    pulmonary_transit_time_s: float = 6.8
    # Hypoxic vasoconstriction raises PVR below PaO2 60 mmHg, up to 2x at 30.
    pvr_o2_threshold: float = 60.0
    pvr_o2_floor: float = 30.0
    pvr_o2_max_factor: float = 2.0
    # PVR rises 3% per cmH2O of PEEP above 5.
    pvr_peep_ref: float = 5.0
    pvr_peep_slope: float = 0.03
    pvr_flow_exponent: float = 0.7  # RV output sensitivity to PVR
    pvr_max_factor: float = 3.0

    # Chemoreflex set points (mmHg) and gains (Cullen and Eger 1974; Ebert and
    # Muzi 1994). Awake hypercapnia activates sympathoadrenal drive (HR, SV,
    # alpha constriction, and beta-2 skeletal-muscle dilation) alongside direct
    # arteriolar CO2 dilation (net MAP +9-10%, CO +32-39%, TPR -14 to -17% per
    # +10 mmHg PaCO2). Extending halothane 0.8% (36% of conscious sympathetic CO
    # response; isoflurane 1.2-1.8% kept 79-51% in Cullen and Eger 1974 Table 3)
    # to sevoflurane preserves ~35% of CO2 sympathetic drive at 1 MAC, whereas
    # deep propofol (200 mcg/kg/min, ~4.4 mcg/mL estimated) suppresses it further
    # so sustained hypercarbia (EtCO2 50-55 mmHg) lowers MAP an extra 6 +/- 2 mmHg
    # (Ebert and Muzi 1994, n=7 young healthy males).
    paco2_set: float = 40.0
    pao2_set: float = 85.0
    g_hr_co2: float = 42.0  # Max awake hypercapnic HR drive (bpm)
    g_hr_o2: float = 34.0  # Max awake hypoxic HR drive (bpm; Kontos 1967; Somers 1989)
    k_sv_o2: float = 0.24  # Max awake hypoxic sympathetic SV/inotropy gain (Kontos 1967)
    k_tpr_o2_vaso: float = 0.28  # Direct peripheral hypoxic arteriolar dilation (Kontos 1967)
    k_tpr_o2_symp: float = 0.14  # Awake hypoxic sympathetic vasoconstriction (Kontos 1967; Somers 1989)
    chemo_synergy_tpr: float = 0.22  # Hypoxic-hypercapnic pressor synergy (Somers 1989)
    chemo_synergy_hr: float = 10.0  # Hypoxic-hypercapnic HR synergy (bpm; Somers 1989)
    k_tpr_co2: float = 0.34  # Max direct peripheral CO2 vasodilation load
    k_tpr_co2_symp: float = 0.10  # Max awake chemoreflex alpha vasoconstriction
    k_tpr_co2_beta2: float = 0.22  # Max awake sympathoadrenal beta-2/metabolic dilation
    k_sv_co2: float = 0.27  # Max awake sympathetic CO2 inotropy gain
    paco2_symp_c50: float = 10.0  # mmHg PaCO2 above setpoint
    paco2_symp_gamma: float = 2.5
    paco2_beta2_c50: float = 10.5  # mmHg PaCO2 above setpoint for awake beta-2 CO2 dilation
    paco2_beta2_gamma: float = 3.0
    paco2_vaso_c50: float = 14.5  # mmHg PaCO2 above setpoint (EtCO2 50-55 -> PaCO2 ~56-58)
    paco2_vaso_gamma: float = 3.2
    co2_tpr_tau_s: float = 240.0  # Interstitial/vascular smooth muscle pH equilibration onset (s)
    co2_tpr_tau_off_s: float = 30.0  # Faster arteriolar washout when alveolar ventilation resumes (s)
    co2_sevo_depression: float = 0.65  # 1 MAC sevoflurane keeps 35% CO2 sympathetic drive (from halothane in Cullen and Eger 1974 Table 3)
    co2_prop_max_depression: float = 0.99  # Calibrated to hypercarbic MAP drop and flat HR under propofol (Ebert and Muzi 1994; Ebert 2005)
    co2_opioid_depression: float = 0.60  # Partial opioid chemoreflex blunting
    co2_etom_depression: float = 0.85  # Unconscious etomidate blunts central hypercapnic drive
    chemo_co2_anesthetic_depression: float = 0.98

    # Sepsis at full severity.
    # Inflammatory chronotropy follows severity directly, outside the slow
    # reflex feedback, so HR exceeds the SIRS 90 bpm threshold
    # under propofol-remifentanil. Calibrated.
    sepsis_hr_increase: float = 32.0  # bpm
    # Hyperdynamic septic shock SVR <= 600 dyn·s/cm^5 (Martin 1990).
    sepsis_svr_drop_wood: float = 6.0
    # Pressor response about halved (Bellissant and Annane 2000).
    sepsis_pressor_resistance: float = 0.50
    # Albumin transcapillary escape about 6.7%/h (Margarson and Soni 2002).
    sepsis_leak_fraction_per_hr: float = 0.067
    sepsis_pooling_fraction: float = 0.06  # Fraction of baseline volume made unstressed

    anaphylaxis_hr_increase: float = 24.0  # bpm; direct H2/endogenous sympathetic drive
    anaphylaxis_svr_drop_wood: float = 10.0
    # Rapid reversible venous capacitance pooling shifts stressed volume into
    # unstressed venous beds before peak plasma escape (Nicolas 1984; Fisher 1986;
    # Dewachter 2009); epinephrine alpha-1 venoconstriction partially recruits it.
    anaphylaxis_pooling_fraction: float = 0.032
    # Fisher 1986 inferred plasma escape up to ~35% of blood volume within 10-15 min,
    # bounded asymptotically by interstitial pressure and capillary equilibrium.
    anaphylaxis_leak_fraction_per_min: float = 0.038
    anaphylaxis_leak_cap_fraction: float = 0.40
    # Full anaphylaxis blunts catecholamine vascular/cardiac efficacy while
    # right-shifting non-epinephrine agonists (1 + 1.7 = 2.7-fold) without
    # shifting epinephrine rightward into low-dose beta-2 dominance.
    anaphylaxis_pressor_resistance: float = 0.45
    anaphylaxis_agonist_shift: float = 1.7

    # Epinephrine: exogenous arterial concentrations in ng/mL. Responses and
    # delays are calibrated to Freyschuss 1986, Stratton 1985, Ensinger 1992a, 1992b,
    # Marker 1998, and Leenen 2005 infusions, Guinard 1995 awake boluses,
    # and Takahashi 2002a anesthetized boluses (tests/test_catecholamines.py).
    epi_pulse_gain: float = 0.6
    # Venous recruitment uses a separate calibrated potency ratio.
    epi_venous_potency_ratio: float = 0.34
    epi_age_sv: float = 1.3164436381410376
    epi_age_beta2: float = 0.6165682771729425
    epi_age_alpha: float = 0.45
    epi_c50_hr: float = 7.210482964309253
    epi_gamma_hr: float = 1.0413425804848178
    epi_emax_hr: float = 133.64470160862055
    epi_c50_sv: float = 1.3
    epi_emax_sv: float = 0.77
    epi_c50_beta2: float = 1.17
    epi_emax_svr_beta: float = -0.68
    epi_c50_alpha: float = 4.0
    epi_gamma_alpha: float = 4.4
    # Primary arterial alpha acts below the high-concentration component.
    epi_emax_svr_alpha: float = 0.46
    # A gradual alpha response at higher concentrations also supports CPR and
    # crosses over net SVR above baseline around 0.35-0.5 mcg/kg/min.
    epi_c50_alpha_high: float = 13.0
    epi_gamma_alpha_high: float = 3.2
    epi_tau_alpha_high_s: float = 180.0
    epi_emax_svr_alpha_high: float = 1.15
    epi_tau_hr_s: float = 15.515422502151596
    epi_tau_beta2_s: float = 10.000898034308412
    epi_tau_pressor_s: float = 35.01803824066735
    # Volatiles also blunt direct chronotropy; propofol does not.
    epi_volatile_hr_depression: float = 0.4

    # Phenylephrine calibrated across awake graded infusions (Martinsson 1986),
    # anesthetized infusions (Ko 2020, Poterman 2015, Højlund 2024, VitalDB),
    # and boluses (Meng 2011, Rebet 2016, Vallée 2017, Kalmar 2018, Sjøen 2026),
    # with septic pressor resistance from Bellissant and Annane 2000. General
    # anesthesia removes competing baroreflex sympathetic withdrawal (Martinsson
    # 1986), increasing apparent arterial alpha-1 gain.
    phenyl_c50: float = 34.5
    phenyl_gamma: float = 1.34
    phenyl_emax_svr: float = 1.92
    phenyl_anesthetic_alpha_gain: float = 0.45
    phenyl_anesthetic_c50_shift: float = 0.65
    # Venous recruitment acts at lower concentrations than arterial resistance
    # and equilibrates/relaxes more slowly as splanchnic capacitance mobilizes
    # and refills (Rebet 2016; Kalmar 2018; Højlund 2024); arterial afterload
    # opposition and alpha-1 compliance loss (Vallée 2017; Martinsson 1986)
    # widen pulse pressure.
    phenyl_venous_recruitment_fraction: float = 0.78  # Share of baseline stressed volume
    phenyl_venous_potency_ratio: float = 0.34
    phenyl_tau_art_off_s: float = 200.0
    phenyl_tau_ven_on_s: float = 55.0
    phenyl_tau_ven_off_s: float = 600.0
    phenyl_afterload_gain: float = 0.65  # Saturating acute SV loss per relative arterial resistance gain
    phenyl_awake_afterload_share: float = 0.30
    phenyl_pulse_stiffening_gain: float = 0.82

    # Vasopressin (mU/L), from 0.01-0.07 U/min dosing and label PK.
    vaso_c50: float = 18.0
    vaso_gamma: float = 1.4
    vaso_emax_svr: float = 1.05
    vaso_emax_hr: float = -6.0
    # Shared receptor ceilings when multiple vasoactive infusions are stacked:
    # catecholamines share beta-1 inotropy/chronotropy saturation (additive at low-to-moderate
    # occupancy as in Hernández 2013 and saturating at high combined load as in Levy 1997),
    # NE and PE share splanchnic alpha-1 venous recruitment, and combined
    # alpha-1 + V1 vasoconstriction compresses smoothly only above the single-agent
    # range (leaving septic-shock vasopressin rescue uncompressed: Tsuneyoshi 2001; Patel 2002).
    catechol_beta1_sv_scale: float = 0.28
    catechol_beta1_hr_scale: float = 30.0
    alpha_venous_overlap_p: float = 2.0
    total_pressor_svr_knee: float = 3.10
    total_pressor_svr_cap: float = 4.30

    # Dobutamine (ng/mL): Magnani 1977 (2.5-10 mcg/kg/min), Daly 1997 (5-30 mcg/kg/min,
    # 27-403 ng/mL, HR 76->120 bpm), Hernández 2013 (5 mcg/kg/min septic shock).
    dobu_c50: float = 80.0
    dobu_gamma: float = 1.3
    dobu_c50_hr: float = 210.0
    dobu_gamma_hr: float = 2.0
    dobu_emax_hr: float = 68.0
    dobu_emax_sv: float = 0.35
    dobu_emax_svr: float = -0.25

    # Milrinone (ng/mL): Baim 1983 (SVR -35%, CI +53%, MAP -6% in HFrEF);
    # Feneck 1992 (post-CPB 50 mcg/kg load + maintenance: PVR -15% at 15 min, -35 to -40% at steady infusion);
    # rapid bolus causes vasodilatory hypotension in normal and HFpEF hearts.
    mil_c50: float = 150.0
    mil_gamma: float = 1.2
    mil_emax_hr: float = 10.0
    mil_emax_sv: float = 0.34
    mil_emax_svr: float = -0.52
    mil_emax_pvr: float = -0.45
    mil_venous_pooling_fraction: float = 0.34

    # Nitroglycerin (ng/mL): low-dose venoselective preload unloading (Imhof 1980;
    # Miller 1976; Armstrong 1983), higher-dose arteriolar dilation (Kaplan 1976;
    # Flaherty 1982; Packer 1987; Levy 2007), pulmonary vasodilation and
    # COPD-attenuated HPV inhibition (Anjou-Lindskog 1982, 1984; Casthely 1982),
    # and continuous-infusion tolerance over 4-24 h (Elkayam 1987; Packer 1987;
    # Zimrin 1988).
    ntg_venous_c50: float = 1.6
    ntg_venous_gamma: float = 1.4
    ntg_venous_pooling_fraction: float = 0.34
    ntg_art_c50: float = 10.0
    ntg_art_gamma: float = 1.6
    ntg_emax_svr: float = -0.52
    ntg_pvr_c50: float = 6.0
    ntg_pvr_gamma: float = 1.4
    ntg_emax_pvr: float = -0.35
    ntg_hpv_max_inhib: float = 0.65
    ntg_tol_drive_c50: float = 4.0
    ntg_tol_drive_gamma: float = 1.4
    ntg_tol_on_half_min: float = 540.0
    ntg_tol_off_half_min: float = 360.0
    ntg_tol_c50: float = 0.45
    ntg_tol_gamma: float = 2.2
    ntg_tol_max: float = 0.65

    # Nicardipine (ng/mL): pure arterial dihydropyridine vasodilator with preserved
    # venous tone (Cheung 1990, 1999; Bernard 1991, 1992; Wallin 1989; Halpern 1992),
    # raising HFrEF CO via afterload reduction with mild high-dose negative inotropy
    # (Aroney 1989; van Wezel 1989), pulmonary vasodilation and HPV inhibition
    # (Vincent 1997; Suard 2025), and neutral ICP and AV conduction.
    nicardipine_c50: float = 65.0
    nicardipine_gamma: float = 1.35
    nicardipine_emax_svr: float = -0.56
    nicardipine_sv_c50: float = 260.0
    nicardipine_sv_gamma: float = 2.0
    nicardipine_emax_sv: float = -0.14
    nicardipine_emax_pvr: float = -0.32
    nicardipine_hpv_max_inhib: float = 0.55

    # Clevidipine (ng/mL arterial): ultra-short-acting pure arterial dihydropyridine
    # vasodilator with zero venodilation and negligible clinical negative inotropy or
    # SA/AV block (Kieler-Jensen 2000; Bailey 2002; Powroznyk 2003), strong direct
    # HPV inhibition (Kieler-Jensen 2000 shunt 10.6 -> 19.8%), coronary vasodilation
    # without steal (Kieler-Jensen 2000 +38% CSF), and neutral adult CBFV/CO2
    # reactivity (Lemkuil 2016, modeled as ICP-neutral).
    clevidipine_c50: float = 24.0
    clevidipine_gamma: float = 1.15
    clevidipine_emax_svr: float = -0.48
    clevidipine_emax_pvr: float = -0.32
    clevidipine_hpv_max_inhib: float = 0.65

    # Furosemide: luminal urinary excretion rate (mcg/min) drives loop diuresis
    # (Hammarlund 1985; Brater 1981, 1986, 1998; Chawla 2013), while fast
    # extrarenal prostaglandin venodilation precedes diuresis (Dikshit 1973;
    # Pickkers 1997; Jhund 2000). Starling plasma-oncotic and congested-edema
    # transcapillary refill parameters are calibrated to euvolemic and congested
    # loop-diuretic/ultrafiltration partitioning (Baylis and De Beer 1981;
    # Schuster 1984; Marenzi 2001; Perhonen 2001; Zdolsek 2012; Ogawa 2013;
    # Miller and Mullan 2014; Miller 2021; Aronson 2022; Noddeland 2025).
    furosemide_er50_mcg_min: float = 95.0
    furosemide_er_gamma: float = 1.6
    furosemide_emax_uop_ml_min: float = 26.0
    furosemide_veno_c50: float = 1.2  # mcg/mL
    furosemide_venous_pooling_fraction: float = 0.14
    starling_refill_kf_ml_min_mmhg: float = 2.1
    starling_refill_cap_ml_min: float = 14.0
    starling_edema_kf_ml_min_mmhg: float = 2.5
    starling_sigma: float = 0.90
    starling_glycocalyx_margin_mmhg: float = 1.2
    starling_alb_threshold_g_l: float = 43.2

    # Adenosine (mcg/mL at AV-node effect site): transient A1 AV-nodal block and
    # pause (DiMarco 1983, 1985, 1990; Rankin 1989; Belardinelli 1989) plus brief
    # A2A systemic, coronary, and selective pulmonary vasodilation (Sollevi 1984;
    # Biaggioni 1987; Wilson 1990; Fullerton 1996).
    adenosine_av_c50: float = 0.112
    adenosine_av_gamma: float = 2.2
    adenosine_pause_threshold: float = 0.72
    adenosine_vasc_c50: float = 0.14
    adenosine_emax_svr: float = -0.25
    adenosine_emax_pvr: float = -0.35

    # Adrenoceptor blockade. Competitive antagonists divide the agonist
    # concentration by the dose ratio 1 + sum(C / Kb), so higher agonist doses
    # overcome the block. Milrinone and vasopressin act on other receptors.
    # Occupancy (1 - 1 / dose ratio) reduces resting sympathetic tone and the
    # reflex, hemorrhage, and stimulation responses.
    # Esmolol (mcg/mL): effect-site competitive beta-1 potency paired
    # with de Bruijn 1987 Vc/t1/2_alpha and Flaherty 1989 CL/t1/2_beta (Wiest
    # 1995 Table I), calibrated across Gold 1989, Miller 1991, and Oxorn 1990,
    # with partial beta-2 spillover at high bolus peaks (Hiatt 1985)
    # so co-administered epinephrine does not collapse MAP into pure beta-2 dilation.
    esmolol_kb: float = 0.44
    esmolol_beta2_selectivity: float = 0.08
    # Labetalol (ng/mL) is about 7 times more potent at beta than alpha
    # receptors after IV dosing (Richards 1977: DR_beta 26.2, DR_alpha 3.8).
    # 50 mg lowered HR for 3 h but BP for under 30 min (Abernethy 1987).
    labetalol_kb_beta: float = 40.0
    labetalol_kb_alpha: float = 276.0
    # Beta-1 HR reduction at full block (Hiatt 1985; Abernethy 1987; Daneshmend and Roberts 1982;
    # Menigaux 2002; Reilly 1985; Gold 1989; Gray 1987). Below the 78 bpm resting cutoff
    # (age-invariant basal HR noted in Jose and Collison 1970), anesthesia attenuates resting tone;
    # excess tachycardia above 78 bpm stays beta-1-responsive awake and under GA.
    beta_block_hr: float = 0.24  # Resting HR fraction <= beta_block_hr_ref
    beta_block_hr_excess: float = 0.60  # Excess sympathetic HR fraction > beta_block_hr_ref
    beta_block_hr_ref: float = 78.0  # bpm; calibrated resting-vs-excess HR cutoff
    beta_block_sv: float = 0.10
    beta_block_reflex: float = 0.8  # Reflex and stimulation tachycardia
    alpha_block_tpr: float = 0.22
    sympathetic_anesthetic_depression: float = 0.5
    # Slower AV conduction lowers the AF ventricular rate.
    beta_block_af_rate: float = 0.3
    amiodarone_af_rate: float = 0.32

    # Glycopyrrolate (ng/mL): 4 mcg/kg (~11.8 ng/mL plasma, ~8.6 ng/mL Ce at 5 min)
    # prevented the oculocardiac reflex in 19 of 20 patients while 1 mcg/kg
    # (3.1 ng/mL) was insufficient (Ali-Melkkilä 1993). Direct cardioacceleration
    # requires higher concentrations (Mirakhur 1977; Ali-Melkkilä 1993) and rises
    # across 5, 10, and 15 mcg/kg (+8, +17, +24 bpm; Mirakhur 1981). Vagal block
    # reduces resting vagal tone and baroreflex, opioid, and neostigmine
    # bradycardia, and raises the sinus bradycardia rate.
    glyco_c50: float = 2.5
    glyco_gamma: float = 2.0
    glyco_hr_c50: float = 17.5
    glyco_hr_gamma: float = 1.45
    glyco_emax_hr: float = 29.0
    glyco_brady_relief: float = 30.0  # bpm added to the 50 bpm sinus bradycardia rate

    # Neostigmine cardiac muscarinic bradycardia (ng/mL; Mirakhur 1977; Blobner 2010):
    # unopposed neostigmine slows HR strongly; co-administered glycopyrrolate
    # (0.2 mg per 1 mg neostigmine) or atropine competitively blocks M2 slowing
    # while saturable AChE inhibition shifts antimuscarinic C50 via accumulated ACh.
    neostigmine_hr_c50: float = 28.0
    neostigmine_hr_gamma: float = 1.5
    neostigmine_emax_hr: float = 34.0
    neostigmine_m2_shift_max: float = 6.1  # Maximal saturable ACh competitive shift at cardiac M2
    neostigmine_vagal_block_fraction: float = 0.95  # Max M2 antagonism of neostigmine slowing

    # Fast cardiac M2 bolus equilibration (Mirakhur 1981; Ostheimer 1977) with
    # potency and ceiling fitted to awake and propofol dose-response (Horiguchi
    # and Nishikawa 2002; Hinderling 1985 II); halothane, enflurane, and opioid
    # anesthesia leave the response largely intact (Yamaguchi 1988). Propofol
    # (mcg/mL) limits the HR rise (Horiguchi and Nishikawa 2002) without reducing
    # modeled vagal block. During unstimulated vagolytic tachycardia, central
    # venous blood briefly supports filling before unloading over several minutes,
    # whereas preload depletion removes that reserve (Weissler 1957; Berry 1959)
    # and adrenergic drive restores stroke volume at fixed rate (Ross 1965).
    atropine_c50: float = 2.32  # ng/mL
    atropine_gamma: float = 2.2
    atropine_emax_hr: float = 58.0
    atropine_propofol_cp50: float = 1.6
    # Sevoflurane preserves cardiac vagal HF HRV across surgical depth (Kanaya 2003:
    # intact through BIS 40, with a small non-significant dip near BIS 30) and keeps
    # antimuscarinic HR rises larger than under propofol (isoflurane vs propofol in
    # Kimura 2002 extended to sevoflurane; Yamaguchi 1988). Hill-2 with MAC50 = 2.6
    # preserves vagal tone at 0.5-1.0 MAC and retains 75% at 1.5 MAC.
    atropine_sevo_mac50: float = 2.6
    unstim_sv_reservoir: float = 0.28
    unstim_sv_unload: float = 0.18
    unstim_sv_tau_s: float = 150.0

    # Ephedrine PK/PD (Kanaya 2002; Meng 2011; Michelsen 1998; Rådström 1995; Sjøen 2026).
    # Multiplicative partial tolerance (t1/2 20 min, IC50 75 ng/mL, max 0.60; adapted from
    # Persky 2004) blunts repeat doses while preserving monotonic single boluses (Ngan Kee 2000; Dings 2026).
    ephedrine_c50: float = 85.0
    ephedrine_gamma: float = 1.45
    ephedrine_emax_svr: float = 0.21
    ephedrine_propofol_svr_gain: float = 0.90  # Kanaya 2002 propofol pressor potentiation
    ephedrine_sevo_svr_depression: float = 0.10  # Direct volatile vascular blunting
    ephedrine_sevo_hr_depression: float = 0.15  # Volatile chronotropic attenuation
    ephedrine_emax_sv: float = 0.23
    ephedrine_hr_slope: float = 0.00050
    ephedrine_emax_hr: float = 0.30
    ephedrine_tolerance_half_min: float = 20.0
    ephedrine_tolerance_c50: float = 75.0
    ephedrine_tolerance_gamma: float = 1.8
    ephedrine_tolerance_max: float = 0.60

    # Ketamine (mcg/mL) raises central sympathetic outflow and depresses
    # baroreflex gain at anesthetic doses (rat data in Akine 2001). Without
    # atropine, 2 mg/kg raised HR 33%, cardiac index 29%, and aortic pressure
    # 28%, with SV and SVR near baseline; during atrial pacing, SV, SVR, and
    # pressure still rose (Tweed 1972). Calibrated through the Kamp PK,
    # including an upward fast-baroreflex shift fitted to the pressor rises
    # after atropine and during pacing (Bovill and Dundee 1972; Tweed 1972).
    # Adrenoceptor block reduces it (Bovill and Dundee 1972; Bålfors 1983).
    # Co-induction with propofol retains partial cardiostimulation to offset
    # propofol hypotension (Guit 1991; Hui 1995), whereas established volatile,
    # TIVA, or opioid general anesthesia blocks central sympathetic stimulation
    # and unmasks mild direct myocardial depression (halothane/enflurane in Bidwai 1975,
    # extended to sevoflurane; Stanley 1973; Waxman 1980). HR rises by a fixed bpm: Bovill and Dundee 1972 found
    # similar 17-18 bpm rises with or without atropine despite different
    # pre-ketamine HR.
    ketamine_c50: float = 2.0
    ketamine_gamma: float = 3.0
    ketamine_emax_hr: float = 24.0  # bpm; calibrated
    ketamine_emax_sv: float = 0.21
    ketamine_emax_svr: float = 0.085
    ketamine_baro_shift: float = 20.0  # mmHg; calibrated
    ketamine_sevo_c50: float = 0.48  # Calibrated MAC for 50% blunting of central stimulation (Bidwai 1975 halothane/enflurane extended)
    ketamine_sevo_gamma: float = 2.2
    ketamine_prop_c50: float = 1.9  # mcg/mL equilibrated CV Ce (Guit 1991; Hui 1995)
    ketamine_prop_gamma: float = 1.8
    ketamine_opioid_c50: float = 2.2  # ng/mL remifentanil-equivalent CV Ce (Stanley 1973)
    ketamine_opioid_gamma: float = 1.6
    ketamine_ga_sv_loss: float = 0.20  # Unmasked direct negative inotropy under deep GA/sympatholysis


DEFAULT_HEMO_CONFIG = HemodynamicConfig()
