"""Coronary supply-demand balance, ischemia, and ischemic electrical failure."""

import math

from anasim.core.constants import TEMP_METABOLIC_COEFFICIENT
from anasim.core.utils import clamp, clamp01, clamp_finite

from .resuscitation import COMPRESSION_DUTY

# Calibrated reperfusion time constants: brief-VF recovery takes seconds (Park 1994),
# whereas prolonged arrest-level depletion recovers over about a minute (Weisfeldt and Becker 2002).
REPERFUSION_FAST_TAU_S = 3.5
REPERFUSION_SLOW_TAU_S = 60.0
# Countershocks transiently depress stroke volume by ~10-15%, developing over
# seconds and resolving over a few minutes of coronary perfusion (calibrated
# from 27-34 J ICD shocks in Tokano 1998: 20 +/- 11 s nadir, resolved by 4 min).
SHOCK_STUN_PER_200J = 0.12
SHOCK_STUN_MAX = 0.25
SHOCK_STUN_ON_TAU_S = 3.5
SHOCK_STUN_BASE_TAU_S = 90.0
SHOCK_STUN_ISCHEMIC_TAU_S = 300.0
# Reversible post-ischemic myocardial stunning persists after ST/coronary-flow
# normalization following brief severe ischemia without infarction (canine 5- and
# 15-min coronary occlusion in Heyndrickx 1975: ST resolves <1 min, global LVEDP
# 15-30 min, regional contractility 2-6+ h; intraoperative teaching calibration).
ISCHEMIC_STUN_MAX = 0.22
ISCHEMIC_STUN_ON_TAU_S = 240.0
ISCHEMIC_STUN_OFF_TAU_S = 900.0
# Session-permanent ischemic injury builds up over about 7 minutes once the
# energy reserve is exhausted (calibration; reversible post-arrest stunning in Laurent 2002).
INJURY_TIME_S = 420.0


class CoronaryModel:
    """Flow reserve limits supply; rate-pressure product estimates demand.

    Reserve follows Wilson 1987 and demand Gobel 1978; Arthurs 2016 is the basis
    for tracking oxygen imbalance. Pressure/time scaling, response times,
    contractile depression, and the illustrative ST signal are calibrations.
    """

    def __init__(
        self,
        reserve: float,
        hr: float,
        map_mmhg: float,
        lap: float,
        *,
        sbp_mmhg: float | None = None,
        dbp_mmhg: float | None = None,
        baseline_hb: float = 13.5,
        aortic_stenosis: bool = False,
    ):
        # Normalize reserve against the patient's resting SBP (plus LV systolic
        # pressure gradient in severe AS), diastolic perfusion pressure (DBP - back
        # pressure), diastolic time, and Hb 13.5 g/dL.
        self._aortic_stenosis = bool(aortic_stenosis)
        raw_reserve = clamp(float(reserve), 0.1, 10.0) if math.isfinite(reserve) else 3.5
        # Marcus 1982 / Rajappan 2002: severe AS reduces subendocardial CFR (~1.8-2.1).
        reserve_val = min(raw_reserve, 2.05) if self._aortic_stenosis else raw_reserve
        hr_val = clamp(float(hr), 1.0, 250.0) if math.isfinite(hr) else 70.0
        map_val = clamp(float(map_mmhg), 10.0, 250.0) if math.isfinite(map_mmhg) else 85.0
        lap_val = clamp(float(lap), 0.0, 60.0) if math.isfinite(lap) else 8.0
        hb_val = clamp(float(baseline_hb), 0.0, 30.0) if math.isfinite(baseline_hb) else 13.5
        ref_sbp = (
            1.35 * map_val
            if sbp_mmhg is None or not math.isfinite(sbp_mmhg)
            else max(1.0, float(sbp_mmhg))
        )
        ref_dbp = (
            0.8 * map_val
            if dbp_mmhg is None or not math.isfinite(dbp_mmhg)
            else max(0.0, float(dbp_mmhg))
        )
        self._ref_lv_grad = 75.0 if self._aortic_stenosis else 0.0
        self._reference_rpp = hr_val * (ref_sbp + self._ref_lv_grad)
        self._reference_hr = hr_val
        self._reserve = reserve_val
        # Preserve epicardial CAD reserve separately from severe-AS subendocardial CFR
        # reduction so clean-coronary AS does not receive phantom CAD nitroglycerin dilation
        # or adenosine coronary steal.
        self._epicardial_reserve = raw_reserve
        self._ref_dbp = ref_dbp
        self._last_sbp = ref_sbp
        self._last_dbp = ref_dbp
        # Coronary zero-flow pressure exceeds venous pressure (Nanto 2001).
        ref_back = self._zero_flow_pressure(ref_sbp, lap_val)
        reference_cpp = max(10.0, ref_dbp - ref_back)
        self._supply_scale = reserve_val / (reference_cpp * self._diastolic_fraction(hr_val) * 13.5)
        self.supply_demand_ratio = reserve_val * (hb_val / 13.5)
        self.ischemia = clamp01(1.0 - self.supply_demand_ratio)
        self.ischemic_stunning = 0.0
        self.shock_stunning = 0.0
        self._shock_stun_load = 0.0
        self._shock_stun_tau_s = SHOCK_STUN_BASE_TAU_S
        self.energy_reserve = 1.0
        self.energy_failure = 0.0
        self.injury = 0.0

    def reset_injury_state(self) -> None:
        """Clear transient ischemic and shock-stunning accumulators after hidden settle."""
        self.ischemia = 0.0
        self.ischemic_stunning = 0.0
        self.shock_stunning = 0.0
        self._shock_stun_load = 0.0
        self._shock_stun_tau_s = SHOCK_STUN_BASE_TAU_S
        self.injury = 0.0
        self.energy_reserve = 1.0
        self.energy_failure = 0.0

    def apply_shock(self, energy_j: float = 200.0) -> None:
        """Queue transient contractile stunning from a countershock (Tokano 1998)."""
        if not math.isfinite(energy_j) or energy_j <= 0.0:
            return
        scale = clamp(energy_j / 200.0, 0.0, 2.0)
        if scale <= 0.0:
            return
        tau = SHOCK_STUN_BASE_TAU_S + (SHOCK_STUN_ISCHEMIC_TAU_S - SHOCK_STUN_BASE_TAU_S) * self.ischemia
        prev_eff = min(SHOCK_STUN_MAX, self.shock_stunning + self._shock_stun_load)
        new_eff = min(SHOCK_STUN_MAX, 1.0 - (1.0 - prev_eff) * (1.0 - SHOCK_STUN_PER_200J * scale))
        delta_load = max(0.0, new_eff - prev_eff)
        if delta_load > 0.0:
            prev_mass = self.shock_stunning + self._shock_stun_load
            self._shock_stun_tau_s = (prev_mass * self._shock_stun_tau_s + delta_load * tau) / (prev_mass + delta_load)
            self._shock_stun_load += delta_load

    @staticmethod
    def _zero_flow_pressure(sbp_mmhg: float, lap: float, venous_pressure: float = 0.0) -> float:
        """Coronary zero-flow back-pressure: ~19-20 mmHg at normal filling,
        rising smoothly with LV diastolic wall tension (LAP 8-25 mmHg) and
        falling toward zero in extreme shock (canine data in Jeremy 1986;
        Nanto 2001). Above 25 mmHg LAP, a model calibration moderates further
        whole-wall back-pressure rises to reflect preserved subepicardial
        perfusion, while right-atrial venous_pressure remains an absolute
        coronary-sinus outflow floor.
        """
        eff_lap = 25.0 + 0.60 * (lap - 25.0) if lap > 25.0 else lap
        tissue_zf = (
            min(19.5, 0.195 * sbp_mmhg + 5.8 * clamp01((sbp_mmhg - 45.0) / 30.0))
            + 0.28 * max(0.0, eff_lap - 8.0)
        )
        return max(
            venous_pressure,
            eff_lap,
            tissue_zf,
        )

    def _diastolic_fraction(self, hr: float) -> float:
        if self._aortic_stenosis:
            # Rajappan 2002 / Lumley 2016: prolonged LVET in severe AS shortens diastolic
            # perfusion time more steeply as HR climbs (DTF ~0.60 at rest -> ~0.40 at HR 135).
            return clamp(1.0 - 0.36 * (max(1.0, hr) / 60.0) ** 0.68, 0.15, 0.82)
        return clamp(1.0 - 0.30 * (max(1.0, hr) / 60.0) ** 0.65, 0.15, 0.85)

    @staticmethod
    def _nonneg_pressure(value: float, fallback: float = 0.0) -> float:
        return clamp_finite(float(value), 0.0, 1e6, fallback)

    def step(self, dt: float, hr: float, sbp: float, dbp: float, lap: float,
             hb: float, saturation: float, hypoxia: float = 0.0, *,
             fibrillating: bool = False, compressions: bool = False,
             cpr_weight: float | None = None,
             venous_pressure: float = 13.0,
             intrinsic_sbp: float | None = None,
             nonpulsatile_perfusion: bool = False,
             nonpulsatile_weight: float | None = None,
             aortic_cross_clamp: bool = False,
             cardioplegia_arrest: bool = False,
             cardioplegia_protection: float = 1.0,
             cardioplegia_infusing: bool = False,
             temp_c: float = 37.0,
             po2: float | None = None,
             epicardial_dilation: float = 0.0,
             microvascular_dilation: float = 0.0,
             adenosine_hyperemia: float = 0.0,
             lv_pressure_add_mmhg: float = 0.0) -> None:
        """Advance ischemia toward the supply shortfall; saturation is in percent.

        hypoxia is the hemodynamic model's hypoxemic myocardial depression, 0-1.
        During compressions, dbp is the relaxation pressure between them, while
        active wall-stress demand follows intrinsic_sbp rather than passive chest recoil.
        During unclamped VA ECMO or CPB (nonpulsatile_weight > 0), retrograde aortic root
        pressure perfuses the coronaries continuously in proportion to mechanical flow.
        During ECPR (compressions + nonpulsatile support with 0 < cpr_weight < 1),
        back-pressure and diastolic duty fraction blend continuously across the handoff.
        During CPB aortic cross-clamp (aortic_cross_clamp=True), coronary inflow ceases
        while cardioplegia_arrest + hypothermia markedly lower metabolic demand.
        """
        if not math.isfinite(dt) or dt < 0.0:
            return
        if dt > 86400.0:
            dt = 86400.0
        if not (
            0.0 <= hr <= 400.0
            and 0.0 <= lap <= 100.0
            and 0.0 <= hb <= 30.0
            and 0.0 <= saturation <= 100.0
            and 0.0 <= venous_pressure <= 100.0
            and 0.0 <= cardioplegia_protection <= 1.0
            and 15.0 <= temp_c <= 42.0
        ):
            if math.isfinite(hr + lap + hb + saturation + venous_pressure + cardioplegia_protection + temp_c):
                hr = clamp(hr, 0.0, 400.0)
                lap = clamp(lap, 0.0, 100.0)
                hb = clamp(hb, 0.0, 30.0)
                saturation = clamp(saturation, 0.0, 100.0)
                venous_pressure = clamp(venous_pressure, 0.0, 100.0)
                cardioplegia_protection = clamp01(cardioplegia_protection)
                temp_c = clamp(temp_c, 15.0, 42.0)
            else:
                hr = clamp_finite(hr, 0.0, 400.0, 0.0)
                lap = clamp_finite(lap, 0.0, 100.0, 8.0)
                hb = clamp_finite(hb, 0.0, 30.0, 14.0)
                saturation = clamp_finite(saturation, 0.0, 100.0, 98.0)
                venous_pressure = clamp_finite(venous_pressure, 0.0, 100.0, 13.0)
                cardioplegia_protection = clamp_finite(cardioplegia_protection, 0.0, 1.0, 0.0)
                temp_c = clamp_finite(temp_c, 15.0, 42.0, 37.0)
        if hypoxia != 0.0:
            hypoxia = clamp01(hypoxia)
        sbp_val = float(sbp) if 0.0 <= sbp <= 1e6 else self._nonneg_pressure(sbp, self._last_sbp)
        dbp_val = float(dbp) if 0.0 <= dbp <= 1e6 else self._nonneg_pressure(dbp, self._last_dbp)
        self._last_sbp = sbp_val
        self._last_dbp = dbp_val
        if intrinsic_sbp is None or intrinsic_sbp == sbp:
            active_sbp = sbp_val
        elif 0.0 <= intrinsic_sbp <= 1e6:
            active_sbp = float(intrinsic_sbp)
        else:
            active_sbp = self._nonneg_pressure(intrinsic_sbp, sbp_val)
        # Chitwood 1979 (canine K+-arrested LV): MVO2 falls down to 15 °C (reported Q10 = 2.1).
        temp_q10 = clamp(TEMP_METABOLIC_COEFFICIENT ** (37.0 - temp_c), 0.17, 1.50) if temp_c != 37.0 else 1.0
        if compressions:
            ecpr_w = (
                clamp_finite(float(cpr_weight), 0.0, 1.0, 0.0)
                if (cpr_weight is not None and not math.isnan(cpr_weight))
                else None
            )
            cpr_eff = (ecpr_w > 0.0) if ecpr_w is not None else True
            cpr_w = ecpr_w if ecpr_w is not None else 1.0
        else:
            ecpr_w = None
            cpr_eff = False
            cpr_w = 0.0
        if cardioplegia_arrest:
            # Cold diastolic cardioplegic arrest lowers basal myocardial VO2 >85-90%
            # and extends safe cross-clamp tolerance well past 60-90 min (Nissinen 2009; Al-Sarraf 2011).
            demand = 0.12 * temp_q10
        elif fibrillating:
            # Fibrillating myocardium uses most of the beating heart's resting
            # oxygen, less as its energy fails; hypothermia slows metabolic demand.
            demand = (0.25 + 0.5 * (1.0 - self.energy_failure)) * temp_q10
        else:
            # Basal and activation metabolism persist when mechanical work falls (isolated canine heart data in Harasawa 1992).
            lv_add = (
                (float(lv_pressure_add_mmhg) if lv_pressure_add_mmhg <= 220.0 else clamp_finite(float(lv_pressure_add_mmhg), 0.0, 220.0, 0.0))
                if lv_pressure_add_mmhg > 0.0
                else 0.0
            )
            work = hr * (active_sbp + lv_add) / self._reference_rpp
            activation_hr = hr / self._reference_hr
            if cpr_eff and activation_hr > 1.5:
                activation_hr += clamp01((35.0 - active_sbp) / 15.0) * (1.5 - activation_hr)
            fever_work_scale = 0.75 + 0.25 * (temp_q10 if temp_q10 > 1.0 else 1.0)
            basal_demand = (0.35 + 0.30 * activation_hr) * temp_q10
            work_demand = work * fever_work_scale
            demand = work_demand if work_demand > basal_demand else basal_demand
        if nonpulsatile_weight is None:
            np_w = 1.0 if nonpulsatile_perfusion else 0.0
        elif nonpulsatile_weight == 0.0:
            np_w = 0.0
        elif 0.0 <= nonpulsatile_weight <= 1.0:
            np_w = float(nonpulsatile_weight)
        else:
            np_w = clamp_finite(float(nonpulsatile_weight), 0.0, 1.0, 0.0)
        if aortic_cross_clamp:
            pressure = 0.0
            diastolic_fraction = 1.0
        elif cpr_w >= 1.0:
            # Coronary flow occurs between compressions, against right-atrial/LA
            # back-pressure plus myocardial wall closing margin (~12.8 mmHg above resting CVP).
            back_pressure = max(lap, venous_pressure + 12.8, 20.0)
            diastolic_fraction = 1.0 - COMPRESSION_DUTY
            pressure = max(0.0, dbp_val - back_pressure)
        else:
            base_bp = self._zero_flow_pressure(sbp_val, lap, venous_pressure)
            # Only intrinsic cardiac pulsation reduces zero-flow closing pressure; compression
            # waves transmitted during VF, asystole, or PEA do not represent a beating heart.
            intrinsic_pp = (
                0.0
                if (fibrillating or hr <= 0.0 or (intrinsic_sbp is not None and active_sbp <= dbp_val))
                else max(0.0, active_sbp - dbp_val)
            )
            pulseless_blend = clamp01((4.95 - intrinsic_pp) / 1.65)
            native_bp = base_bp + pulseless_blend * max(0.0, dbp_val - base_bp)
            native_df = self._diastolic_fraction(hr)
            native_p = max(0.0, dbp_val - native_bp)
            if np_w > 0.0:
                # Nonpulsatile mechanical coronary supply (VA-ECMO / CPB):
                # Spontaneous VF imposes continuous intramyocardial compressive resistance so vented
                # canine myocardium develops subendocardial ischemia at MAP <= 50 mmHg at both 37 °C
                # and 28 °C while tolerating 80-100 mmHg, and LV distension (LAP 25 mmHg) exhausts
                # vasodilator reserve (Buckberg and Hottenrott 1975; Hottenrott 1974; porcine ECPR
                # low-flow ischemia in Bělohlávek 2012). Flaccid asystole retains diastolic conductance
                # but still requires aortic pressure above zero-flow closing pressure.
                if fibrillating:
                    np_bp = max(lap, venous_pressure + 12.8, 20.0 + 0.55 * max(0.0, lap - 6.0))
                    np_df = 0.265
                else:
                    # Zero-flow closing pressure exceeds venous/RA pressure across flaccid
                    # diastole and pulseless PEA (canine long-diastole data in Bellamy 1978
                    # and Klocke 1981), tapering back to beating back-pressure as pulsatility returns.
                    pulseless_bp = max(lap, venous_pressure + 12.8, 20.0)
                    beating_bp = max(lap, base_bp)
                    np_bp = beating_bp + pulseless_blend * max(0.0, pulseless_bp - beating_bp)
                    np_df = native_df
                np_p = max(0.0, dbp_val - np_bp)
                non_cpr_df = native_df + np_w * (np_df - native_df)
                non_cpr_drive = native_p * native_df + np_w * (np_p * np_df - native_p * native_df)
            else:
                non_cpr_df = native_df
                non_cpr_drive = native_p * native_df
            if cpr_w > 0.0:
                # Smooth ECPR handoff between chest-compression back-pressure/duty and
                # blended mechanical/native aortic-root perfusion.
                cpr_bp = max(lap, venous_pressure + 12.8, 20.0)
                cpr_df = 1.0 - COMPRESSION_DUTY
                cpr_p = max(0.0, dbp_val - cpr_bp)
                diastolic_fraction = non_cpr_df + cpr_w * (cpr_df - non_cpr_df)
                pressure = (non_cpr_drive + cpr_w * (cpr_p * cpr_df - non_cpr_drive)) / max(1e-6, diastolic_fraction)
            elif np_w > 0.0:
                diastolic_fraction = non_cpr_df
                pressure = non_cpr_drive / max(1e-6, diastolic_fraction)
            else:
                diastolic_fraction = native_df
                pressure = native_p
        stenosis_weight = 1.0 - cpr_w
        epi_dil = 0.0 if epicardial_dilation == 0.0 else (clamp01(epicardial_dilation) if math.isfinite(epicardial_dilation) else 0.0)
        micro_dil = 0.0 if microvascular_dilation == 0.0 else (clamp01(microvascular_dilation) if math.isfinite(microvascular_dilation) else 0.0)
        adeno_dil = 0.0 if adenosine_hyperemia == 0.0 else (clamp01(adenosine_hyperemia) if math.isfinite(adenosine_hyperemia) else 0.0)
        stenosis = clamp01((2.5 - self._reserve) / 1.5) if self._reserve < 2.5 else 0.0
        epi_cad = clamp01((2.5 - self._epicardial_reserve) / 1.5) if self._epicardial_reserve < 2.5 else 0.0
        dbp_knee = min(60.0, 0.85 * self._ref_dbp)
        if stenosis_weight > 0.0 and not aortic_cross_clamp and stenosis > 0.0:
            # Fixed epicardial stenosis exhausts distal autoregulatory dilation, so
            # flow falls steeply as aortic diastolic pressure drops below ~58-60 mmHg.
            # Nitroglycerin dilates dynamic/eccentric epicardial CAD stenoses (Brown 1981;
            # Kaplan 1976), easing only the epicardial CAD component without relieving
            # non-CAD severe-AS subendocardial vulnerability.
            if dbp_val < dbp_knee:
                dbp_deficit = clamp01((dbp_knee - dbp_val) / 25.0)
                cad_relief = min(stenosis, epi_cad) * 0.55 * epi_dil
                stenosis_eff = max(0.0, stenosis - cad_relief)
                pressure *= 1.0 - 0.55 * stenosis_eff * stenosis_weight * (dbp_deficit ** 1.3)
        if not aortic_cross_clamp and (epi_dil > 0.0 or micro_dil > 0.0 or adeno_dil > 0.0):
            # Nicardipine (micro_dil) provides modest dynamic conduit/relaxation
            # conductance in non-critical CAD when DBP stays above the stenotic knee
            # (Lambert 1985, 1987; Thomassen 1987; Rousseau 1984; van Wezel 1989),
            # tapering to zero in critical stenosis and strictly capped by fixed
            # epicardial stenosis CFR (Aarnoudse 2004; Wilson 1987).
            if micro_dil > 0.0 and self._epicardial_reserve < 3.5 and pressure > 0.0 and diastolic_fraction > 0.0:
                cad_band = clamp01((3.5 - self._epicardial_reserve) / 1.5) * (1.0 - epi_cad)
                dbp_margin = clamp01((dbp_val - dbp_knee) / 15.0)
                nic_gain = 0.28 * cad_band * dbp_margin * micro_dil
                if nic_gain > 0.0:
                    cfr_pressure_cap = self._reserve / max(1e-9, self._supply_scale * diastolic_fraction * 13.5)
                    pressure = min(pressure * (1.0 + nic_gain), max(pressure, cfr_pressure_cap))
            # Nitroglycerin (epi_dil) preferentially relieves epicardial stenosis and
            # collateral resistance in CAD (CFR < 3.5, Wilson 1987; Brown 1981: -25 to
            # -38% stenosis resistance; Mann 1978; Chiariello 1976).
            if epi_dil > 0.0 and self._epicardial_reserve < 3.5:
                epi_stenosis = clamp01((3.5 - self._epicardial_reserve) / 2.5)
                pressure *= 1.0 + 0.46 * epi_stenosis * epi_dil
            # Adenosine (adeno_dil) cannot dilate fixed epicardial stenoses or lower
            # minimal microvascular resistance below IMR (Aarnoudse 2004; Wilson 1990;
            # Ogilby 1992) and provokes coronary steal at high hyperemia in severe CAD
            # (Ogilby 1992; Takeishi 1994).
            if adeno_dil > 0.0 and epi_cad > 0.0 and stenosis_weight > 0.0:
                pressure *= 1.0 - 0.22 * (epi_cad ** 1.3) * stenosis_weight * adeno_dil
        if po2 is None:
            po2_val = None
        elif 0.0 <= po2 <= 760.0:
            po2_val = float(po2)
        else:
            po2_val = None if math.isnan(po2) else clamp_finite(float(po2), 0.0, 760.0, 0.0)
        dissolved_excess_hb_eq = (
            0.0031 * max(0.0, po2_val - 110.0) / 1.34
            if po2_val is not None
            else 0.0
        )
        oxygen = hb * clamp(saturation / 98.0, 0.0, 1.05) + dissolved_excess_hb_eq
        n_sub = min(10000, max(1, math.ceil(dt / 0.25))) if dt > 0.25 else 1
        sub_dt = dt / n_sub
        for _ in range(n_sub):
            if fibrillating and not cardioplegia_arrest:
                demand = (0.25 + 0.5 * (1.0 - self.energy_failure)) * temp_q10
            cpg_hypoxia = 0.0
            cpg_unclamped_blend = 0.0
            if aortic_cross_clamp and cardioplegia_infusing:
                # Active blood cardioplegia perfuses the arrested coronary bed in proportion to
                # extractable Hb-bound plus dissolved O2; hypoxic or acellular perfusate limits O2 delivery.
                dissolved_hb_eq = (
                    0.0031 * max(0.0, po2_val - 20.0) / 1.34
                    if po2_val is not None
                    else 0.0
                )
                extractable_o2 = hb * clamp((saturation - 20.0) / 78.0, 0.0, 1.05) + dissolved_hb_eq
                sat_hypoxia = clamp01((55.0 - saturation) / 35.0)
                if po2_val is not None:
                    po2_hypoxia = clamp01((50.0 - po2_val) / 30.0)
                    cpg_hypoxia = min(sat_hypoxia, po2_hypoxia)
                else:
                    cpg_hypoxia = sat_hypoxia
                self.supply_demand_ratio = (extractable_o2 / 13.5) / max(0.05, demand)
                target = clamp01(1.0 - self.supply_demand_ratio)
            elif cardioplegia_arrest:
                # Cold diastolic cardioplegic arrest suppresses metabolic demand (including
                # unclamped zero-flow DHCA); ischemia stays bounded by arrest protection
                # and decreases monotonically as unclamped aortic-root supply returns.
                unprotected = 1.0 - cardioplegia_protection
                exhaustion = clamp01((0.75 - self.energy_reserve) / 0.75)
                arrest_target = clamp01(0.10 + 0.55 * unprotected + 0.55 * exhaustion)
                if aortic_cross_clamp:
                    self.supply_demand_ratio = 0.0
                    target = arrest_target
                else:
                    self.supply_demand_ratio = self._supply_scale * pressure * diastolic_fraction * oxygen / demand
                    cpg_unclamped_blend = clamp01(self.supply_demand_ratio / 0.15)
                    perf_target = clamp01(1.0 - self.supply_demand_ratio)
                    target = min(arrest_target, perf_target)
            else:
                self.supply_demand_ratio = self._supply_scale * pressure * diastolic_fraction * oxygen / demand
                target = clamp01(1.0 - self.supply_demand_ratio)
            if sub_dt <= 0.0:
                break
            if target != self.ischemia:
                if fibrillating or cpr_eff:
                    tau_off = REPERFUSION_SLOW_TAU_S
                else:
                    tau_off = REPERFUSION_FAST_TAU_S + (REPERFUSION_SLOW_TAU_S - REPERFUSION_FAST_TAU_S) * (
                        1.0 - self.energy_reserve
                    )
                tau = 15.0 if target > self.ischemia else tau_off
                self.ischemia += (target - self.ischemia) * -math.expm1(-sub_dt / tau)
            if self.shock_stunning > 0.0 or self._shock_stun_load > 0.0:
                reperfusion = clamp01(self.supply_demand_ratio)
                k_on = 1.0 / SHOCK_STUN_ON_TAU_S
                k_off = reperfusion / self._shock_stun_tau_s
                exp_on = math.exp(-k_on * sub_dt)
                exp_off = math.exp(-k_off * sub_dt)
                load = self._shock_stun_load
                if load > 0.0:
                    if abs(k_on - k_off) < 1e-6:
                        transfer = k_on * load * sub_dt * exp_on
                    else:
                        transfer = load * (k_on / (k_on - k_off)) * (exp_off - exp_on)
                    self._shock_stun_load = load * exp_on
                    if self._shock_stun_load < 1e-5:
                        self._shock_stun_load = 0.0
                else:
                    transfer = 0.0
                self.shock_stunning = min(SHOCK_STUN_MAX, self.shock_stunning * exp_off + transfer)
                if self.shock_stunning < 1e-4 and self._shock_stun_load <= 0.0:
                    self.shock_stunning = 0.0
                    self._shock_stun_tau_s = SHOCK_STUN_BASE_TAU_S
            # Severe oxygen limitation from either cause first depletes an energy
            # reserve, so a perfusing rhythm can return within about 4 minutes of
            # no flow, as in the electrical phase of arrest (Weisfeldt and Becker 2002).
            # Excitation then fails and injury accumulates. The timing is a teaching calibration.
            if aortic_cross_clamp and cardioplegia_infusing:
                severity = clamp01((max(target, cpg_hypoxia) - 0.5) / 0.5)
            elif cardioplegia_arrest:
                perf_severity = clamp01((max(self.ischemia, hypoxia) - 0.5) / 0.5)
                severity = 1.0 if aortic_cross_clamp else (1.0 - cpg_unclamped_blend * (1.0 - perf_severity))
            else:
                severity = clamp01((max(self.ischemia, hypoxia) - 0.5) / 0.5)
            # Cold cardioplegic protection sustains ~90-120 min cross-clamp tolerance at 28 °C
            # (LCOS rises above 90 min in Al-Sarraf 2011; mortality jumps past 150 min in Nissinen 2009),
            # while incomplete coverage (e.g., antegrade delivery behind severe CAD) leaves residual depletion.
            if cardioplegia_arrest:
                prot_scale = 1.0 + 2.2 * (1.0 - cardioplegia_protection)
                depletion_scale = clamp(0.064 * temp_q10 * prot_scale, 0.015, 0.40)
            else:
                depletion_scale = temp_q10
            prev_reserve = self.energy_reserve
            dt_exhaust = 0.0
            if severity > 0.0 or prev_reserve < 1.0:
                # Quadratic aerobic-recovery attenuation lets sustained severe demand ischemia
                # (ischemia > 0.75, severity > 0.50) deplete ATP and cause Type 2 MI while
                # preserving post-ROSC stunning recovery and exact 240 s zero-flow arrest depletion.
                k_rec = ((1.0 - severity) ** 2) / 120.0
                k_dep = severity * depletion_scale / 240.0
                if k_rec > 1e-12:
                    r_eq = (k_rec - k_dep) / k_rec
                    r_next = r_eq + (prev_reserve - r_eq) * math.exp(-k_rec * sub_dt)
                    if r_next <= 0.0:
                        if prev_reserve <= 0.0:
                            dt_exhaust = sub_dt
                        elif prev_reserve > r_eq and r_eq < 0.0:
                            t_cross = -math.log((-r_eq) / (prev_reserve - r_eq)) / k_rec
                            dt_exhaust = clamp(sub_dt - t_cross, 0.0, sub_dt)
                    self.energy_reserve = clamp01(r_next)
                else:
                    r_next = prev_reserve - k_dep * sub_dt
                    if r_next <= 0.0:
                        if prev_reserve <= 0.0:
                            dt_exhaust = sub_dt
                        elif k_dep > 0.0:
                            dt_exhaust = clamp(sub_dt - prev_reserve / k_dep, 0.0, sub_dt)
                    self.energy_reserve = clamp01(r_next)
            if dt_exhaust > 0.0:
                self.injury = min(1.0, self.injury + dt_exhaust * severity * depletion_scale / INJURY_TIME_S)
            # Post-ischemic stunning builds in viable (non-infarcted) myocardium during
            # severe ischemia (>0.25) in proportion to metabolic rate and resolves slowly
            # upon aerobic reperfusion after rapid ST recovery (canine Heyndrickx 1975).
            # Multiplicative cap keeps (1 - ischemic_stunning) * (1 - injury) monotonic
            # as reversible stunning converts into permanent infarction.
            stun_drive = clamp01((self.ischemia - 0.25) / 0.55)
            stun_cap = (
                (ISCHEMIC_STUN_MAX - self.injury) / max(1e-6, 1.0 - self.injury)
                if self.injury < ISCHEMIC_STUN_MAX
                else 0.0
            )
            stun_target = min(stun_cap, ISCHEMIC_STUN_MAX * stun_drive)
            if stun_target > self.ischemic_stunning:
                stun_on_tau = ISCHEMIC_STUN_ON_TAU_S / max(0.05, depletion_scale)
                self.ischemic_stunning += (stun_target - self.ischemic_stunning) * -math.expm1(
                    -sub_dt / stun_on_tau
                )
            elif self.ischemic_stunning > stun_cap:
                self.ischemic_stunning = stun_cap
            elif self.ischemic_stunning > 0.0 and self.supply_demand_ratio > 0.80:
                reperf_gate = clamp01((self.supply_demand_ratio - 0.80) / 0.20)
                self.ischemic_stunning *= math.exp(-sub_dt * reperf_gate / ISCHEMIC_STUN_OFF_TAU_S)
                if self.ischemic_stunning < 1e-4:
                    self.ischemic_stunning = 0.0
            if dt_exhaust > 0.0 and dt_exhaust < sub_dt:
                dt_pre = sub_dt - dt_exhaust
                if self.energy_failure != 0.0:
                    self.energy_failure *= math.exp(-dt_pre / 60.0)
                if severity != self.energy_failure:
                    failure_tau = 90.0 / max(0.20, temp_q10) if severity > self.energy_failure else 60.0
                    self.energy_failure += (severity - self.energy_failure) * -math.expm1(-dt_exhaust / failure_tau)
            else:
                failure_target = severity if dt_exhaust > 0.0 else 0.0
                if failure_target != self.energy_failure:
                    failure_tau = 90.0 / max(0.20, temp_q10) if failure_target > self.energy_failure else 60.0
                    self.energy_failure += (failure_target - self.energy_failure) * -math.expm1(-sub_dt / failure_tau)

    @property
    def irreversible(self) -> bool:
        """Injury leaves no contraction to recover."""
        return self.injury >= 0.99

    @property
    def electrically_silent(self) -> bool:
        # Without a heartbeat, only chest compressions can restore coronary flow.
        return self.energy_failure >= 0.99

    @property
    def electrical_factor(self) -> float:
        return 0.0 if self.electrically_silent else 1.0 - self.energy_failure

    @property
    def st_depression_mv(self) -> float:
        return 0.30 * self.ischemia
