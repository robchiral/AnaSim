"""Cerebral oxygen failure, postanoxic impairment, and reversible CO2 narcosis.

Pressure below the autoregulatory range and low arterial oxygen content reduce
supply. Electrical function ramps down from 60% to complete failure at 35% of
normal supply. Severe injury accumulates below 20% supply (primate focal-ischemia
thresholds in Astrup 1981; slower when more supply remains in Jones 1981), with
slow penumbral injury modeled between 20% and 42%. Oxygen stores delay failure:
after circulatory arrest, it starts at about 4 s and the EEG is flat at about
11 s (de Vries 1998, ~11 s to isoelectric EEG). Brief arrest allows rapid
electrical recovery, whereas prolonged anoxia causes graded postanoxic cortical
and brainstem impairment across 4-10 equivalent anoxic minutes with slowed acute
post-ROSC cortical recovery while partial recovery remains possible beyond 5 min
(Astrup 1981; Jørgensen and Malchow-Møller 1981; Hofmeijer 2015; O'Keefe 2025).
"""

import math

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.physiology.blood_gas_math import temperature_pco2_scale


class CerebralModel:
    # Postanoxic cortical and brainstem impairment thresholds (equivalent normothermic
    # anoxic seconds; supply of 10-42% counts partially).
    CORTICAL_INJURY_ONSET_S = 245.0
    CORTICAL_INJURY_SPAN_S = 355.0  # Reaches saturation at 600 equivalent anoxic s (~10 min)
    CORTICAL_INJURY_CURVE = 1.6  # Concave onset so cortex impairs faster than brainstem early
    BRAINSTEM_INJURY_ONSET_S = 300.0
    BRAINSTEM_INJURY_SPAN_S = 300.0
    # Acute post-ischemic stunning recovery time constants (simulator calibration):
    # brief arrest recovers over ~30 s, whereas >4 min anoxia slows early cortical
    # awakening over minutes to ~30 min while brainstem drive returns earlier
    # (Jørgensen and Malchow-Møller 1981; Hofmeijer 2015).
    DYSFUNCTION_RECOVERY_BASE_TAU_S = 30.0
    DYSFUNCTION_RECOVERY_MAX_TAU_S = 1800.0
    DYSFUNCTION_STUNNING_SPAN_S = 150.0
    TISSUE_OXYGEN_TAU_S = 6.0
    # CSF bicarbonate adapts over 4-12 h of sustained PaCO2 change (Brian 1998);
    # tau = 6 h is a model time constant.
    CSF_ADAPTATION_TAU_S = 6.0 * 3600.0
    # The PaCO2 and pH ramps follow Westlake 1955 (Table III) and Sieker and
    # Hickam 1956, where coma lasting over an hour lags blood-gas correction
    # (p. 397); the 30 s onset and up to 30 min recovery time constants are
    # teaching calibrations.
    CO2_RESPONSE_TAU_S = 30.0
    PROLONGED_NARCOSIS_ONSET_S = 1800.0
    PROLONGED_NARCOSIS_SPAN_S = 5400.0
    CO2_RECOVERY_MAX_TAU_S = 1800.0

    def __init__(self, baseline_hb: float, baseline_paco2: float = 40.0, baseline_map: float = 90.0):
        for name, val in (
            ("baseline_hb", baseline_hb),
            ("baseline_paco2", baseline_paco2),
            ("baseline_map", baseline_map),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        baseline_hb = float(baseline_hb)
        baseline_paco2 = float(baseline_paco2)
        baseline_map = float(baseline_map)
        self.baseline_hb = baseline_hb
        self.baseline_map = baseline_map
        htn_excess = max(0.0, baseline_map - 90.0)
        self._ccp_shift = 0.25 * htn_excess
        self._cpp_span = max(1.0, (40.0 + 0.85 * htn_excess) - self._ccp_shift)
        self._upper_cpp = 140.0 + 0.85 * htn_excess
        reference_hb = max(baseline_hb, 13.0 - 0.35 * max(0.0, 13.0 - baseline_hb))
        self._inv_ref_o2 = 1.0 / (reference_hb * 98.0)
        self.csf_paco2 = max(15.0, baseline_paco2)
        self.icp_mmhg = 10.0
        self.tissue_oxygen = 1.0  # Share of normal
        self._electrical_oxygen = 1.0  # Lagged cortical electrical O2 (cannot drop faster than zero-flow arrest)
        self.dysfunction = 0.0
        self.anoxic_s = 0.0
        self.ischemic_stunning_s = 0.0
        self.cortical_injury = 0.0
        self.brainstem_injury = 0.0
        self.co2_narcosis = 0.0
        self.co2_respiratory_depression = 0.0
        self.hypercapnic_coma_s = 0.0
        self.hypoglycemic_dysfunction = 0.0
        self._trend_congestion = 0.0
        self.last_cbf_ratio = 1.0

    def reset_injury_state(self) -> None:
        """Clear anoxic, hypercapnic, and hypoglycemic accumulators after hidden settle."""
        self.anoxic_s = 0.0
        self.ischemic_stunning_s = 0.0
        self.cortical_injury = 0.0
        self.brainstem_injury = 0.0
        self.dysfunction = 0.0
        self.tissue_oxygen = 1.0
        self._electrical_oxygen = 1.0
        self.hypercapnic_coma_s = 0.0
        self.hypoglycemic_dysfunction = 0.0
        self._trend_congestion = 0.0

    def seed_steady_state(
        self,
        map_mmhg: float,
        hb: float,
        saturation: float,
        pa_co2: float,
        ph: float,
        *,
        venous_pressure: float = 10.0,
        temp_c: float = 37.0,
        anesthetic_depth: float = 0.0,
        volatile_luxury: float = 0.0,
        glucose_mg_dl: float = 90.0,
        trendelenburg_level: float = 0.0,
        reverse_trend_level: float = 0.0,
        prone_level: float = 0.0,
        sitting_level: float = 0.0,
        head_hydrostatic_offset_mmhg: float | None = None,
    ) -> None:
        """Seed baseline CBF ratio and adapted CSF PaCO2 without advancing anoxic timers."""
        pa_co2 = clamp_finite(float(pa_co2), 15.0, 200.0, self.csf_paco2)
        map_mmhg = clamp_finite(float(map_mmhg), 0.0, 300.0, self.baseline_map)
        venous_pressure = clamp_finite(float(venous_pressure), -5.0, 100.0, 10.0)
        hb = clamp_finite(float(hb), 0.0, 30.0, self.baseline_hb)
        saturation = clamp_finite(float(saturation), 0.0, 100.0, 98.0)
        ph = clamp_finite(float(ph), 6.2, 8.0, 7.4)
        temp_c = clamp_finite(float(temp_c), 15.0, 42.0, 37.0)
        glucose_mg_dl = clamp_finite(float(glucose_mg_dl), 0.0, 2000.0, 90.0)

        self.csf_paco2 = pa_co2
        self._trend_congestion = 0.0
        trend_l = clamp01(float(trendelenburg_level)) if math.isfinite(trendelenburg_level) else 0.0
        rt_l = clamp01(float(reverse_trend_level)) if math.isfinite(reverse_trend_level) else 0.0
        prone_l = clamp01(float(prone_level)) if math.isfinite(prone_level) else 0.0
        sit_l = clamp01(float(sitting_level)) if math.isfinite(sitting_level) else 0.0
        venous_trend_icp = 0.55 * max(0.0, venous_pressure - 9.0) * trend_l if trend_l > 0.0 else 0.0
        trend_icp = (
            (4.5 * trend_l + venous_trend_icp) * (1.0 + 0.8 * clamp01(self.cortical_injury))
            if trend_l > 0.0
            else 0.0
        )
        # Prone raises ICP ~3-6 mmHg (Roth 2014; Nekludov 2006); reverse Trendelenburg
        # and sitting lower ICP ~4.5-5.5 mmHg (Tankisi and Cold 2007; Feldman 1992; Ramos 2024).
        prone_icp = (
            (4.5 * prone_l + 0.35 * max(0.0, venous_pressure - 9.0) * prone_l)
            * (1.0 + 0.7 * clamp01(self.cortical_injury))
            if prone_l > 0.0
            else 0.0
        )
        head_up_icp = -4.8 * rt_l - 5.5 * sit_l
        icp_floor = 4.0 if (rt_l > 0.0 or sit_l > 0.0) else 6.0
        self.icp_mmhg = clamp(
            10.0 + 14.0 * clamp01(self.cortical_injury) + trend_icp + prone_icp + head_up_icp,
            icp_floor,
            45.0,
        )
        outflow_pressure = max(self.icp_mmhg, venous_pressure)
        # Hydrostatic arterial column: head-below-heart Trendelenburg raises brain arterial
        # pressure alongside ICP (Kalmar 2010), while head-above-heart sitting/reverse-T
        # subtracts the hydrostatic column without a venous-siphon offset because the IJV
        # collapses as a Starling resistor (Valdueza 2000; Gisolf 2004; Drummond 2019).
        hydro_offset = (
            (-4.5 * trend_l + 8.5 * rt_l + 21.8 * sit_l)
            if head_hydrostatic_offset_mmhg is None
            else clamp_finite(float(head_hydrostatic_offset_mmhg), -20.0, 45.0, 0.0)
        )
        cpp = max(0.0, map_mmhg - hydro_offset) - outflow_pressure
        pressure = clamp01((cpp - self._ccp_shift) / self._cpp_span)
        upper_breakthrough = 1.0 + 0.55 * clamp01((cpp - self._upper_cpp) / 40.0)
        oxygen = max(0.0, hb * saturation) * self._inv_ref_o2
        temp_q10 = 2.3 ** ((clamp(temp_c, 15.0, 42.0) - 37.0) / 10.0) if temp_c != 37.0 else 1.0
        cmro2 = max(0.15, max(0.15, temp_q10) * (1.0 - 0.35 * clamp01(anesthetic_depth)))
        resting_cbf = min(2.0, cmro2 * (1.0 + 0.18 * clamp01(volatile_luxury)))
        dilator_reserve = clamp01((pressure - 0.60) / 0.40)
        hypoxic_cbf = min(2.0, resting_cbf * min(1.5, 1.0 + 1.5 * max(0.0, 1.0 - oxygen) * dilator_reserve))
        base_cbf = max(resting_cbf, hypoxic_cbf)
        cbf = min(2.0, base_cbf)
        cbf_actual = pressure * cbf * upper_breakthrough
        if temp_c < 36.0:
            hypo_blend = clamp01((36.0 - temp_c) / 6.0)
            pco2_excess = clamp01((max(10.0, pa_co2) - 46.0) / 14.0)
            luxury_drive = hypo_blend * pco2_excess
            if luxury_drive > 0.0:
                dilated_cbf = cbf * (1.0 + 1.15 * luxury_drive)
                passive_pressure = clamp(cpp / 65.0, 0.0, 1.5)
                eff_pressure = pressure + luxury_drive * (passive_pressure - pressure)
                cbf_actual = max(cbf_actual, eff_pressure * dilated_cbf)
        self.last_cbf_ratio = cbf_actual
        self.co2_narcosis, self.co2_respiratory_depression = self._co2_narcosis_targets(pa_co2, ph, temp_c)
        self.hypoglycemic_dysfunction = clamp01((42.0 - glucose_mg_dl) / 22.0) if glucose_mg_dl < 42.0 else 0.0

    @staticmethod
    def _co2_narcosis_targets(pa_co2: float, ph: float, temp_c: float) -> tuple[float, float]:
        """Return (narcosis_target, medullary_resp_depression_target) from in-vivo PaCO2 and pH."""
        # temperature_pco2_scale(temp_c) < 1 for temp_c < 37 C, so pa_co2 <= 60 never triggers narcosis.
        if pa_co2 <= 60.0:
            return 0.0, 0.0
        if temp_c < 37.0:
            narcosis_paco2 = pa_co2 * temperature_pco2_scale(temp_c)
            narcosis_ph = ph + 0.0147 * (37.0 - temp_c)
        else:
            narcosis_paco2 = pa_co2
            narcosis_ph = ph
        if narcosis_paco2 > 60.0:
            hypercapnia = clamp01((narcosis_paco2 - 60.0) / 40.0)
            acidemia = clamp01((7.3 - narcosis_ph) / 0.2)
            target_co2 = max(clamp01((narcosis_paco2 - 100.0) / 40.0), hypercapnia * acidemia)
        else:
            target_co2 = 0.0
        if narcosis_paco2 > 90.0:
            medullary_co2 = max(
                clamp01((narcosis_paco2 - 110.0) / 35.0),
                clamp01((narcosis_paco2 - 90.0) / 40.0) * clamp01((7.22 - narcosis_ph) / 0.14),
            )
            target_resp_dep = 0.95 * medullary_co2 * medullary_co2
        else:
            target_resp_dep = 0.0
        return target_co2, target_resp_dep

    def step(
        self,
        dt: float,
        map_mmhg: float,
        hb: float,
        saturation: float,
        pa_co2: float,
        ph: float,
        *,
        venous_pressure: float = 10.0,
        flow_ceiling: float | None = None,
        temp_c: float = 37.0,
        anesthetic_depth: float = 0.0,
        metabolic_stress: float = 0.0,
        volatile_luxury: float = 0.0,
        glucose_mg_dl: float = 90.0,
        vasodilator_icp_add: float = 0.0,
        trendelenburg_level: float = 0.0,
        reverse_trend_level: float = 0.0,
        prone_level: float = 0.0,
        sitting_level: float = 0.0,
        head_hydrostatic_offset_mmhg: float | None = None,
    ) -> None:
        if not math.isfinite(dt) or dt <= 0.0:
            return
        dt = min(dt, 86400.0)
        if math.isfinite(pa_co2 + map_mmhg + venous_pressure + hb + saturation + ph + temp_c + glucose_mg_dl):
            pa_co2 = 15.0 if pa_co2 < 15.0 else (200.0 if pa_co2 > 200.0 else float(pa_co2))
            map_mmhg = 0.0 if map_mmhg < 0.0 else (300.0 if map_mmhg > 300.0 else float(map_mmhg))
            venous_pressure = -5.0 if venous_pressure < -5.0 else (100.0 if venous_pressure > 100.0 else float(venous_pressure))
            hb = 0.0 if hb < 0.0 else (30.0 if hb > 30.0 else float(hb))
            saturation = 0.0 if saturation < 0.0 else (100.0 if saturation > 100.0 else float(saturation))
            ph = 6.2 if ph < 6.2 else (8.0 if ph > 8.0 else float(ph))
            temp_c = 15.0 if temp_c < 15.0 else (42.0 if temp_c > 42.0 else float(temp_c))
            glucose_mg_dl = 0.0 if glucose_mg_dl < 0.0 else (2000.0 if glucose_mg_dl > 2000.0 else float(glucose_mg_dl))
        else:
            pa_co2 = clamp_finite(float(pa_co2), 15.0, 200.0, self.csf_paco2)
            map_mmhg = clamp_finite(float(map_mmhg), 0.0, 300.0, 0.0)
            venous_pressure = clamp_finite(float(venous_pressure), -5.0, 100.0, 10.0)
            hb = clamp_finite(float(hb), 0.0, 30.0, 0.0)
            saturation = clamp_finite(float(saturation), 0.0, 100.0, 0.0)
            ph = clamp_finite(float(ph), 6.2, 8.0, 7.4)
            temp_c = clamp_finite(float(temp_c), 15.0, 42.0, 37.0)
            glucose_mg_dl = clamp_finite(float(glucose_mg_dl), 0.0, 2000.0, 90.0)
        target_csf = clamp(pa_co2, 15.0, 200.0)
        if target_csf != self.csf_paco2:
            self.csf_paco2 += (target_csf - self.csf_paco2) * -math.expm1(-dt / self.CSF_ADAPTATION_TAU_S)
        # Dynamic ICP (mmHg): baseline 10 mmHg, rising with acute (non-CSF-adapted)
        # hypercapnic cerebral blood volume and postanoxic cytotoxic edema.
        effective_paco2_icp = 40.0 + (pa_co2 - self.csf_paco2)
        co2_icp = 6.0 * clamp01((max(10.0, effective_paco2_icp) - 45.0) / 45.0)
        edema_icp = 14.0 * clamp01(self.cortical_injury)
        # Cerebral venodilation (nitroglycerin; Cottrell 1980; Ghani 1983) raises ICP,
        # amplified when intracranial compliance is already reduced by injury.
        vaso_icp = (
            clamp_finite(float(vasodilator_icp_add), 0.0, 25.0, 0.0)
            * (1.0 + 1.4 * clamp01(self.cortical_injury))
            if vasodilator_icp_add > 0.0
            else 0.0
        )
        # Head-down Trendelenburg raises ICP directly (+4.5 mmHg isolated; Mavrocordatos 2000;
        # Robba 2016) and gradually adds venous congestion / autoregulatory drift over >2-3 h
        # (Schramm 2014).
        trend_l = clamp01(float(trendelenburg_level)) if math.isfinite(trendelenburg_level) else 0.0
        rt_l = clamp01(float(reverse_trend_level)) if math.isfinite(reverse_trend_level) else 0.0
        prone_l = clamp01(float(prone_level)) if math.isfinite(prone_level) else 0.0
        sit_l = clamp01(float(sitting_level)) if math.isfinite(sitting_level) else 0.0
        if trend_l > 0.0 or self._trend_congestion > 0.0:
            cong_tau = 3.0 * 3600.0 if trend_l > self._trend_congestion else 1800.0
            self._trend_congestion += (trend_l - self._trend_congestion) * -math.expm1(-dt / cong_tau)
            if trend_l == 0.0 and self._trend_congestion < 1e-5:
                self._trend_congestion = 0.0
        venous_trend_icp = 0.55 * max(0.0, venous_pressure - 9.0) * trend_l if trend_l > 0.0 else 0.0
        trend_icp = (
            (4.5 * trend_l + venous_trend_icp + 3.5 * self._trend_congestion)
            * (1.0 + 0.8 * clamp01(self.cortical_injury))
            if (trend_l > 0.0 or self._trend_congestion > 0.0)
            else 0.0
        )
        prone_icp = (
            (4.5 * prone_l + 0.35 * max(0.0, venous_pressure - 9.0) * prone_l)
            * (1.0 + 0.7 * clamp01(self.cortical_injury))
            if prone_l > 0.0
            else 0.0
        )
        head_up_icp = -4.8 * rt_l - 5.5 * sit_l
        icp_floor = 4.0 if (rt_l > 0.0 or sit_l > 0.0) else 6.0
        target_icp = clamp(10.0 + co2_icp + edema_icp + vaso_icp + trend_icp + prone_icp + head_up_icp, icp_floor, 45.0)
        if target_icp != self.icp_mmhg:
            icp_tau = 45.0 if target_icp > self.icp_mmhg else 120.0
            self.icp_mmhg += (target_icp - self.icp_mmhg) * -math.expm1(-dt / icp_tau)
        outflow_pressure = max(self.icp_mmhg, venous_pressure)
        # Starling-resistor cerebral perfusion (Drummond 2019; Valdueza 2000; Gisolf 2004):
        # head-up sitting/reverse-T subtracts the arterial hydrostatic column while collapsed
        # IJVs prevent a matching negative venous siphon, whereas head-down Trendelenburg
        # raises arterial and passive venous/ICP pressures together (Kalmar 2010, 2012).
        hydro_offset = (
            (-4.5 * trend_l + 8.5 * rt_l + 21.8 * sit_l)
            if head_hydrostatic_offset_mmhg is None
            else clamp_finite(float(head_hydrostatic_offset_mmhg), -20.0, 45.0, 0.0)
        )
        cpp = max(0.0, map_mmhg - hydro_offset) - outflow_pressure
        eff_ccp_shift = self._ccp_shift + 5.0 * self._trend_congestion
        # Normal supply holds above CPP 40 mmHg (MAP 50 at ICP 10 mmHg), shifted
        # rightward in chronic hypertension.
        pressure = clamp01((cpp - eff_ccp_shift) / self._cpp_span)
        # Upper autoregulatory limit breakthrough (hypertensive encephalopathy / luxury hyperemia).
        upper_breakthrough = 1.0 + 0.55 * clamp01((cpp - self._upper_cpp) / 40.0)
        cpr_cap = (
            clamp_finite(float(flow_ceiling), 0.0, 2.0, 0.0)
            if (flow_ceiling is not None and not math.isnan(flow_ceiling))
            else None
        )
        oxygen = max(0.0, hb * saturation) * self._inv_ref_o2
        # CMRO2 scales with temperature Q10 = 2.3 down to deep hypothermic circulatory arrest
        # at 15 °C (McCullough 1999: human cerebral Q10 2.3, 95% CI 2.08-2.53; ~16% CMRO2
        # and ~31 min safe arrest at 15 °C), plus anesthetic suppression and seizure stress.
        # Normothermic anesthesia preserves ~11 s arrest EEG flattening (de Vries 1998) and
        # does not shift the cellular ischemic threshold (barbiturate data in Astrup 1981).
        temp_q10 = 2.3 ** ((clamp(temp_c, 15.0, 42.0) - 37.0) / 10.0) if temp_c != 37.0 else 1.0
        ischemic_rate = max(0.15, temp_q10 * (1.0 + 0.80 * clamp01(metabolic_stress)))
        cmro2 = max(
            0.15,
            ischemic_rate * (1.0 - 0.35 * clamp01(anesthetic_depth)),
        )
        # Kaisti 2003: propofol preserves CBF-CMRO2 coupling (constant OEF),
        # whereas sevoflurane adds modest luxury perfusion (~15-18% higher CBF/CMRO2).
        # Normocapnic hypoxia dilates up to 1.5x resting CBF (calibration), hypercapnia
        # augments hypoxic vasodilation up to 2x (Battisti-Charbonney 2011; Willie 2015),
        # and hypocapnia lowers the flow ceiling until pressure limits perfusion (Brian 1998).
        # Below the lower limit of autoregulation, arterioles approach maximal myogenic
        # dilation so hypoxic and hypercapnic vasodilatory reserve tapers away.
        resting_cbf = min(2.0, cmro2 * (1.0 + 0.18 * clamp01(volatile_luxury)))
        dilator_reserve = clamp01((pressure - 0.60) / 0.40)
        effective_paco2 = max(10.0, pa_co2) * 40.0 / self.csf_paco2
        hypoxic_cbf = min(2.0, resting_cbf * min(1.5, 1.0 + 1.5 * max(0.0, 1.0 - oxygen) * dilator_reserve))
        base_cbf = max(resting_cbf, hypoxic_cbf)
        if effective_paco2 >= 40.0:
            cbf = min(2.0, base_cbf + 0.5 * resting_cbf * clamp01((effective_paco2 - 40.0) / 30.0) * dilator_reserve)
            supply = pressure * min(resting_cbf, cbf * oxygen)
            cbf_actual = pressure * cbf * upper_breakthrough
        else:
            hypocapnia = clamp01((40.0 - effective_paco2) / 20.0)
            cbf = base_cbf * (1.0 - 0.38 * hypocapnia)
            supply = min(pressure * min(resting_cbf, base_cbf * oxygen), cbf * oxygen)
            cbf_actual = min(pressure * base_cbf, cbf) * upper_breakthrough
        if temp_c < 36.0:
            # Murkin 1987: hypothermic CO2 addition (pH-stat chemistry, raising 37 °C PaCO2
            # above alpha-stat normocapnia) uncouples CBF from CMRO2 (~1.5-2.2x higher CBF)
            # and makes CBF pressure-passive, driven strictly by actual PaCO2/pH chemistry.
            hypo_blend = clamp01((36.0 - temp_c) / 6.0)
            pco2_excess = clamp01((max(10.0, pa_co2) - 46.0) / 14.0)
            luxury_drive = hypo_blend * pco2_excess
            if luxury_drive > 0.0:
                base_supply = supply
                dilated_cbf = cbf * (1.0 + 1.15 * luxury_drive)
                passive_pressure = clamp(cpp / 65.0, 0.0, 1.5)
                eff_pressure = pressure + luxury_drive * (passive_pressure - pressure)
                cbf_actual = max(cbf_actual, eff_pressure * dilated_cbf)
                luxury_supply = min(cbf_actual * oxygen, 2.5)
                supply = base_supply + luxury_drive * (luxury_supply - base_supply)
        self.last_cbf_ratio = cbf_actual
        if cpr_cap is not None:
            # Passive CPR flow ceiling is referenced to normothermic awake resting CBF
            # (1.0), so hypothermic CMRO2 reduction still protects oxygen balance.
            supply = min(supply, cpr_cap * oxygen)
            self.last_cbf_ratio = min(self.last_cbf_ratio, cpr_cap)

        supply_ratio = min(1.0, supply / cmro2) if supply > 0.0 else 0.0
        # During passive CPR, hypothermia/anesthesia reduce CMRO2 and protect against
        # anoxic injury without restoring cortical wakefulness or spontaneous tidal breathing.
        # Lag the electrical ceiling with the same tissue O2 store tau so immediate CPR never
        # collapses cortical function, LOC, or BIS faster than untreated zero-flow arrest.
        elec_target = min(supply_ratio, cpr_cap * oxygen) if cpr_cap is not None else supply_ratio
        n_sub = (
            min(10000, max(1, math.ceil(dt / 0.25)))
            if (
                dt > 0.25
                and (
                    supply_ratio < 0.42
                    or self.tissue_oxygen < 0.42
                    or elec_target < 0.60
                    or self._electrical_oxygen < 0.60
                    or abs(supply_ratio - self.tissue_oxygen) > 0.05
                )
            )
            else 1
        )
        sub_dt = dt / n_sub
        if supply_ratio != self.tissue_oxygen or elec_target != self._electrical_oxygen:
            o2_tau = self.TISSUE_OXYGEN_TAU_S / max(0.16, temp_q10)
            o2_alpha = -math.expm1(-sub_dt / o2_tau)
        else:
            o2_alpha = 0.0
        for _ in range(n_sub):
            if supply_ratio != self.tissue_oxygen:
                self.tissue_oxygen += (supply_ratio - self.tissue_oxygen) * o2_alpha
            if elec_target != self._electrical_oxygen:
                self._electrical_oxygen += (elec_target - self._electrical_oxygen) * o2_alpha
            electrical_o2 = min(self.tissue_oxygen, self._electrical_oxygen)
            target = clamp01((0.6 - electrical_o2) / 0.25)
            if self.tissue_oxygen < 0.42:
                severe_anoxia = clamp01(2.0 - self.tissue_oxygen / 0.10)
                # Prolonged low-flow CPR (20-42% supply) slowly accumulates penumbral injury
                # while still permitting short resuscitation without permanent deficit.
                penumbra_anoxia = 0.18 * (clamp01((0.42 - self.tissue_oxygen) / 0.22) ** 1.5)
                anoxic_inc = sub_dt * ischemic_rate * max(severe_anoxia, penumbra_anoxia)
                self.anoxic_s += anoxic_inc
                self.ischemic_stunning_s = min(
                    self.CORTICAL_INJURY_ONSET_S + self.DYSFUNCTION_STUNNING_SPAN_S,
                    self.ischemic_stunning_s + anoxic_inc,
                )
                # Cortical impairment starts beyond ~4 min (Weisfeldt and Becker 2002
                # electrical-to-circulatory boundary) ahead of caudal brainstem failure.
                cort_frac = clamp01((self.anoxic_s - self.CORTICAL_INJURY_ONSET_S) / self.CORTICAL_INJURY_SPAN_S)
                self.cortical_injury = max(
                    self.cortical_injury,
                    1.0 - (1.0 - cort_frac) ** self.CORTICAL_INJURY_CURVE,
                )
                self.brainstem_injury = max(
                    self.brainstem_injury,
                    clamp01((self.anoxic_s - self.BRAINSTEM_INJURY_ONSET_S) / self.BRAINSTEM_INJURY_SPAN_S),
                )
            if target != self.dysfunction:
                if target > self.dysfunction:
                    tau = 3.0
                else:
                    stunning = clamp01(
                        (self.ischemic_stunning_s - self.CORTICAL_INJURY_ONSET_S) / self.DYSFUNCTION_STUNNING_SPAN_S
                    )
                    tau = (
                        self.DYSFUNCTION_RECOVERY_BASE_TAU_S
                        + (self.DYSFUNCTION_RECOVERY_MAX_TAU_S - self.DYSFUNCTION_RECOVERY_BASE_TAU_S) * stunning
                    )
                self.dysfunction += (target - self.dysfunction) * -math.expm1(-sub_dt / tau)
            if self.tissue_oxygen >= 0.42 and target < 0.5 and self.ischemic_stunning_s > 0.0:
                # Decay acute post-ischemic stunning once cortical electrical function recovers
                # so a brief later hypotensive dip does not inherit an old arrest's coma lag.
                decay_weight = (1.0 - self.dysfunction) ** 2
                if decay_weight > 0.0:
                    self.ischemic_stunning_s *= math.exp(-sub_dt * decay_weight / 900.0)
                    if self.ischemic_stunning_s < 1e-6:
                        self.ischemic_stunning_s = 0.0
        # Acute hypercapnia impairs response more with acidemia; compensated
        # retention does so only above 100 mmHg. Gating pH by PaCO2 keeps
        # metabolic acidosis from causing narcosis. Evaluate on in-vivo PaCO2/pH
        # during hypothermia so pH-stat CO2 addition does not falsely trigger narcosis.
        target_co2, target_resp_dep = self._co2_narcosis_targets(pa_co2, ph, temp_c)
        if (
            target_co2 != self.co2_narcosis
            or target_resp_dep != self.co2_respiratory_depression
            or self.co2_narcosis >= 0.5
            or self.hypercapnic_coma_s > 0.0
        ):
            n_co2 = min(10000, max(1, math.ceil(dt / 0.25))) if dt > 0.25 else 1
            co2_sub_dt = dt / n_co2
            for _ in range(n_co2):
                prolonged = (
                    clamp01((self.hypercapnic_coma_s - self.PROLONGED_NARCOSIS_ONSET_S) / self.PROLONGED_NARCOSIS_SPAN_S)
                    if self.hypercapnic_coma_s > self.PROLONGED_NARCOSIS_ONSET_S
                    else 0.0
                )
                recovery_tau = self.CO2_RESPONSE_TAU_S + (self.CO2_RECOVERY_MAX_TAU_S - self.CO2_RESPONSE_TAU_S) * prolonged
                if target_co2 != self.co2_narcosis:
                    co2_tau = self.CO2_RESPONSE_TAU_S if target_co2 >= self.co2_narcosis else recovery_tau
                    self.co2_narcosis += (target_co2 - self.co2_narcosis) * -math.expm1(-co2_sub_dt / co2_tau)
                if self.co2_narcosis >= 0.5 and target_co2 >= 0.5:
                    self.hypercapnic_coma_s = min(
                        self.PROLONGED_NARCOSIS_ONSET_S + self.PROLONGED_NARCOSIS_SPAN_S,
                        self.hypercapnic_coma_s + co2_sub_dt * clamp01((self.co2_narcosis - 0.5) / 0.3),
                    )
                elif target_co2 < 0.5 and self.hypercapnic_coma_s > 0.0:
                    self.hypercapnic_coma_s *= math.exp(-co2_sub_dt / (2.0 * self.CO2_RECOVERY_MAX_TAU_S))
                # Deeper hypercapnic coma depresses medullary breathing toward shallow
                # hypoventilation (Westlake 1955; Sieker and Hickam 1956).
                if target_resp_dep != self.co2_respiratory_depression:
                    resp_tau = self.CO2_RESPONSE_TAU_S if target_resp_dep >= self.co2_respiratory_depression else recovery_tau
                    self.co2_respiratory_depression += (
                        (target_resp_dep - self.co2_respiratory_depression) * -math.expm1(-co2_sub_dt / resp_tau)
                    )
        # Reversible neuroglycopenic cortical slowing and coma below a calibrated 42 mg/dL
        # threshold (awake T1DM EEG slowing at median 36 mg/dL, nadir 25 mg/dL in Pramming 1988;
        # cognitive dysfunction near 43-49 mg/dL in Mitrakou 1991; 120 s / 300 s onset/recovery
        # time constants calibrated to 8 min prehospital recovery in Moore and Woollard 2005).
        target_hypo = clamp01((42.0 - glucose_mg_dl) / 22.0) if glucose_mg_dl < 42.0 else 0.0
        if target_hypo != self.hypoglycemic_dysfunction:
            hypo_tau = 120.0 if target_hypo > self.hypoglycemic_dysfunction else 300.0
            self.hypoglycemic_dysfunction += (
                (target_hypo - self.hypoglycemic_dysfunction) * -math.expm1(-dt / hypo_tau)
            )
            if self.hypoglycemic_dysfunction < 1e-6 and target_hypo == 0.0:
                self.hypoglycemic_dysfunction = 0.0

    @property
    def cortical_function(self) -> float:
        """Cortical electrical function for BIS; CO2 narcosis leaves it unchanged (Turnbull 2008)."""
        return (
            (1.0 - self.dysfunction)
            * (1.0 - self.cortical_injury)
            * self.brainstem_viability
            * (1.0 - 0.85 * self.hypoglycemic_dysfunction)
        )

    @property
    def respiratory_drive(self) -> float:
        """Medullary drive remaining after severe hypoxia/ischemia, brainstem injury, CO2 narcosis, or severe hypoglycemia."""
        return (
            (1.0 - self.dysfunction ** 8)
            * (1.0 - self.brainstem_injury)
            * (1.0 - self.co2_respiratory_depression)
            * (1.0 - 0.35 * (self.hypoglycemic_dysfunction ** 4))
        )

    @property
    def brainstem_viability(self) -> float:
        """Caudal medullary autonomic viability (1 = intact, 0 = brain death).

        Medullary vasomotor and cardioinhibitory nuclei resist moderate hypoxic
        injury and fail steeply as caudal brainstem destruction approaches completion.
        """
        if self.brainstem_injury <= 0.0:
            return 1.0
        return clamp01(1.0 - self.brainstem_injury ** 4)

    @property
    def unresponsiveness(self) -> float:
        """Loss of response from oxygen failure, postanoxic impairment, brainstem failure, CO2 narcosis, or severe hypoglycemia."""
        return 1.0 - (
            (1.0 - self.dysfunction)
            * (1.0 - self.cortical_injury)
            * self.brainstem_viability
            * (1.0 - self.co2_narcosis)
            * (1.0 - self.hypoglycemic_dysfunction)
        )
