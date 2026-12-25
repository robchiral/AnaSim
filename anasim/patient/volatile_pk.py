import math
from dataclasses import dataclass
from typing import NamedTuple

from anasim.core.utils import clamp, clamp01, clamp_finite

from .patient import Patient
from .pk_models import janmahasatian_ffm

# Anatomical upper-body (aortic arch) shares of each mass-bearing tissue bed for
# peripheral VA-ECMO watershed partitioning; total resting upper-body flow share
# (~28.0%) matches the 28.7% arch-branch share in Stevens 2017 Table 1.
_UPPER_VRG_SHARE = 0.33
_UPPER_MUS_SHARE = 0.13
_UPPER_FAT_SHARE = 0.13

# Resting cerebral perfusion per unit total brain volume (0.536 min^-1 = 53.6 mL/min/100 mL):
# Davis and Mapleson 1981 Tables I and III list 741 mL/min across 1300 mL net parenchyma
# plus 105 mL local cerebral blood (52.7 mL/min/100 mL total, 55 mL/min/100 g net tissue),
# yielding sevoflurane brain equilibration t1/2 ~= 2.2 min before cortical EEG lag.
_BRAIN_PERFUSION_PER_MIN = 0.536


class _IntegrationResult(NamedTuple):
    p_alv: float
    p_vrg: float
    p_brain: float
    p_mus: float
    p_fat: float
    p_ven: float
    p_art: float
    v_frc: float
    net_btps_l: float
    blood_uptake_btps_l: float
    exhaust_fraction: float = 0.0
    p_art_upper: float = 0.0
    p_art_lower: float = 0.0
    p_pa: float | None = None
    metabolized_btps_l: float = 0.0
    p_ds: float = 0.0
    p_et: float = 0.0
    p_pvf: float = 0.0


@dataclass(slots=True)
class VolatileState:
    """Partial pressures as fractions of an atmosphere (0.02 is 2%).

    At equilibrium every compartment has the arterial partial pressure.
    """

    p_alv: float = 0.0
    p_ds: float = 0.0  # Unperfused alveolar dead-space partial pressure
    p_et: float = 0.0  # End-tidal partial pressure mixing perfused alveoli and alveolar dead space
    p_art: float = 0.0
    p_art_upper: float = 0.0  # Upper-body / aortic-arch arterial partial pressure (regional on peripheral VA ECMO)
    p_art_lower: float = 0.0  # Lower-body / descending-aorta arterial partial pressure
    p_ven: float = 0.0  # Mixed venous
    p_vrg: float = 0.0  # Vessel-rich group, including brain
    p_brain: float = 0.0  # Autoregulated brain compartment for MAC effect site
    p_mus: float = 0.0
    p_fat: float = 0.0
    p_pvf: float = 0.0  # Perivisceral fat coupled to VRG by intertissue diffusion
    mac: float = 0.0  # Brain MAC: cerebral partial pressure over age-, pregnancy-, and temperature-adjusted MAC


class VolatilePK:
    """Physiologic inhaled-agent model with lung, VRG, muscle, bulk fat, and
    perivisceral intertissue-diffusion fat compartments (Davis and Mapleson 1981;
    Yasuda 1991; Eger and Saidman 2005)."""

    def __init__(
        self,
        patient: Patient,
        name: str,
        lambda_b_g: float,
        lambda_t_b_vrg: float = 1.6,
        mac_40: float = 2.0,
        lambda_t_b_mus: float | None = None,
        lambda_t_b_fat: float | None = None,
        hepatic_clearance_l_min: float = 0.0,
    ):
        self.patient = patient
        self.name = name
        self.lambda_b_g = lambda_b_g
        self.lambda_t_b_vrg = lambda_t_b_vrg
        self.lambda_t_b_mus = 2.5 if lambda_t_b_mus is None else lambda_t_b_mus
        self.lambda_t_b_fat = 50.0 if lambda_t_b_fat is None else lambda_t_b_fat

        # Age- and pregnancy-adjusted MAC (Mapleson 1996; Gin and Chan 1994, extended across volatiles through term).
        # Monitor gas analyzers display age-adjusted EtMAC without pregnancy scaling.
        self.mac_40 = mac_40
        self.mac_age_monitor = self.mac_40 * (10 ** (-0.00269 * (self.patient.age - 40)))
        self.mac_age = self.mac_age_monitor * self.patient.pregnancy.mac_factor
        # Temperature dependence of blood:gas solubility (Lockwood 1997: -4.5%/°C sevoflurane).
        self._lambda_temp_slope = 0.045 if name.lower().startswith("sevo") else 0.020

        # Tissue volumes (L) and shares of cardiac output: lean organs scale with
        # fat-free mass (Davis and Mapleson 1981; Eger and Saidman 2005 Table 3),
        # excess body mass expands the adipose depot, and perivisceral fat is split
        # from total fat to receive VRG intertissue diffusion (Yasuda 1991 Table 5;
        # Eger and Saidman 2005).
        male = self.patient.sex == "male"
        ffm_scale = (
            janmahasatian_ffm(self.patient.weight, self.patient.height, male)
            / janmahasatian_ffm(70.0, 170.0, True)
        )
        self._base_co = 5.0 * ffm_scale
        self.v_vrg = 6.0 * ffm_scale
        self.v_mus = 33.0 * ffm_scale
        v_fat_ref = 14.0 * ffm_scale
        v_fat_total = max(3.0, v_fat_ref + 0.8 * max(0.0, self.patient.weight - 70.0 * ffm_scale))
        visceral_scale = clamp(self.patient.bmi / 24.0, 0.70, 2.50) ** 0.75
        self.v_pvf = min(0.30 * v_fat_total, 2.5 * ffm_scale * visceral_scale)
        self.v_fat = max(1.5, v_fat_total - self.v_pvf)
        # Blood-equivalent VRG-to-perivisceral-fat diffusive conductance (L/min):
        # 10 mL/min per 100 mL perivisceral fat (Yasuda 1991 Table 5: 15 ± 9 mL/100 mL/min,
        # 2.5 ± 0.6 L; Eger and Saidman 2005 Table 3: 12.6 mL/100 mL/min, 2.9 L).
        self.d_pvf = 0.10 * self.v_pvf
        # Resting bulk adipose blood flow: 2.4 mL/min per 100 mL at lean reference
        # (Davis and Mapleson 1981 Table I; Yasuda 1991 Table 5), growing sublinearly
        # as bulk fat expands (Summers 1996; Frayn and Karpe 2014).
        q_fat_ref = 0.024 * v_fat_ref
        q_fat_nom = q_fat_ref * ((self.v_fat / max(1.0, v_fat_ref)) ** 0.50)
        self.f_fat_frac = clamp(
            q_fat_nom / (self._base_co + max(0.0, q_fat_nom - q_fat_ref)),
            0.025,
            0.16,
        )
        self.f_mus_frac = 0.19
        self.f_vrg_frac = 1.0 - self.f_mus_frac - self.f_fat_frac
        # Intrinsic hepatic blood clearance (L/min, well-stirred liver within VRG; Shiraishi and Ikeda 1990).
        self._hepatic_clearance_int = (
            max(0.0, float(hepatic_clearance_l_min)) * ffm_scale * self.patient.hepatic_function
        )

        self.state = VolatileState()
        self.frc = patient.functional_residual_capacity()
        self._temp_c = float(patient.baseline_temp)
        self.last_blood_uptake_l_min = 0.0
        self.last_metabolism_l_min = 0.0
        self.cumulative_metabolized_l = 0.0
        self.last_exhaust_fraction = 0.0
        self._last_p_pa: float | None = None
        self._recorded_fi_agent: float | None = None
        self._mac_temp_cache_key: tuple[float, float] | None = None
        self._mac_temp_cache_val = self.mac_age
        self._lbg_temp_cache_key: tuple[float, float] | None = None
        self._lbg_temp_cache_val = self.lambda_b_g

    def reset(self) -> None:
        """Clear volatile anesthetic compartments and exchange history."""
        self.state = VolatileState()
        self._temp_c = float(self.patient.baseline_temp)
        self.last_blood_uptake_l_min = 0.0
        self.last_metabolism_l_min = 0.0
        self.cumulative_metabolized_l = 0.0
        self.last_exhaust_fraction = 0.0
        self._last_p_pa = None
        self._recorded_fi_agent = None
        self._mac_temp_cache_key = None
        self._mac_temp_cache_val = self.mac_age
        self._lbg_temp_cache_key = None
        self._lbg_temp_cache_val = self.lambda_b_g

    def flow_fractions(self, cardiac_output_l: float) -> tuple[float, float, float]:
        """Organ CO shares; low-CO shock shifts flow from muscle and fat toward VRG.

        Routine volatile anesthesia reduces CO by 15-30% while preserving skeletal
        muscle flow share (rat skeletal-muscle data in Conzen 1992 Tables 1-3), so
        peripheral vasoconstriction begins below 70% of resting CO rather than
        immediately below 100%.
        """
        co_ratio = clamp01(cardiac_output_l / max(0.5, self._base_co))
        shift = 0.70 * clamp01((0.70 - co_ratio) / 0.40)
        f_mus = self.f_mus_frac * (1.0 - shift)
        f_fat = self.f_fat_frac * (1.0 - shift)
        return 1.0 - f_mus - f_fat, f_mus, f_fat

    def brain_equilibration_rate_min(self, cardiac_output_l: float | None = None) -> float:
        """Cerebral volatile equilibration rate constant k_brain (1/min).

        Decoupled from lumped VRG volume because renal and splanchnic perfusion
        exceed brain perfusion (Davis and Mapleson 1981 Table I). Cerebral
        autoregulation preserves brain equilibration rate during moderate low-CO
        shock so faster alveolar wash-in accelerates brain MAC.
        """
        q_co = self._base_co if cardiac_output_l is None else max(0.0, cardiac_output_l)
        if q_co <= 0.0:
            return 0.0
        base_co = max(0.5, self._base_co)
        co_ratio = q_co / base_co
        if co_ratio >= 1.0:
            perfusion_per_min = _BRAIN_PERFUSION_PER_MIN * co_ratio
        else:
            f_vrg, _, _ = self.flow_fractions(q_co)
            autoreg = min(1.0, (co_ratio / 0.35) ** 0.75)
            vrg_scaled = _BRAIN_PERFUSION_PER_MIN * co_ratio * (f_vrg / max(1e-6, self.f_vrg_frac))
            perfusion_per_min = max(vrg_scaled, _BRAIN_PERFUSION_PER_MIN * autoreg)
        return perfusion_per_min / self.lambda_t_b_vrg

    def mac_at_temp(self, temp_c: float = 37.0) -> float:
        """Age-, pregnancy-, and temperature-adjusted MAC (% atm).

        Falls exponentially with cooling (~6%/°C, calibrated to rat halothane/isoflurane
        MAC data in Vitez 1974), remaining strictly monotonic with blood:gas solubility
        down to deep hypothermic CPB (18 °C).
        """
        mac_age = self.mac_age
        if temp_c == 37.0:
            return mac_age
        key = (temp_c, mac_age)
        if self._mac_temp_cache_key == key:
            return self._mac_temp_cache_val
        clamped_t = clamp_finite(temp_c, 18.0, 42.0, 37.0)
        val = mac_age * math.exp(-0.060 * (37.0 - clamped_t))
        if math.isfinite(temp_c):
            self._mac_temp_cache_key = key
            self._mac_temp_cache_val = val
        return val

    def lambda_b_g_at_temp(self, temp_c: float = 37.0) -> float:
        """Blood:gas partition coefficient at core temperature (Lockwood 1997)."""
        lbg = self.lambda_b_g
        if temp_c == 37.0:
            return lbg
        key = (temp_c, lbg)
        if self._lbg_temp_cache_key == key:
            return self._lbg_temp_cache_val
        t_c = clamp_finite(temp_c, 10.0, 50.0, 37.0)
        val = lbg if t_c == 37.0 else lbg * math.exp(-self._lambda_temp_slope * (t_c - 37.0))
        if math.isfinite(temp_c):
            self._lbg_temp_cache_key = key
            self._lbg_temp_cache_val = val
        return val

    @staticmethod
    def _art_equilibration_rate_min(flow_l_min: float) -> float:
        """Smooth arterial-pool equilibration rate (1/min) across trickle to normal flows.

        Equals 0 at zero flow, matches Q / 0.5 L at low CPR/trickle flows, and ramps
        smoothly to fast equilibration (~0.1 s) by 0.5 L/min.
        """
        if not math.isfinite(flow_l_min) or flow_l_min <= 0.0:
            return 0.0
        ramp = clamp01((flow_l_min - 0.10) / 0.40)
        return flow_l_min / 0.5 + 600.0 * (ramp * ramp * ramp)

    def alveolar_uptake_l_min(
        self,
        cardiac_output_l: float,
        shunt_fraction: float = 0.0,
        temp_c: float = 37.0,
        *,
        pulmonary_flow_l: float | None = None,
        p_pa: float | None = None,
    ) -> float:
        """Instantaneous pulmonary capillary uptake from alveoli (positive into blood, L/min)."""
        p_in = p_pa if (p_pa is not None and math.isfinite(p_pa)) else (
            self._last_p_pa if self._last_p_pa is not None else self.state.p_ven
        )
        diff = self.state.p_alv - p_in
        if diff == 0.0:
            return 0.0
        q_raw = cardiac_output_l if pulmonary_flow_l is None else pulmonary_flow_l
        if not math.isfinite(q_raw) or q_raw <= 0.0:
            return 0.0
        shunt = clamp01(shunt_fraction)
        return q_raw * (1.0 - shunt) * self.lambda_b_g_at_temp(temp_c) * diff

    def _integrate(
        self,
        dt: float,
        fi_agent: float,
        alveolar_vent_l: float,
        cardiac_output_l: float,
        lung_volume_l: float | None,
        shunt_fraction: float,
        companion_uptake_l_min: float,
        passive_inflow_l_min: float,
        exhaled_volume_change_l: float | None,
        circuit_share: float = 1.0,
        circuit_fi_agent: float | None = None,
        temp_c: float = 37.0,
        pulmonary_flow_l: float | None = None,
        ecmo_blood_flow_l: float = 0.0,
        ecmo_sweep_l: float = 0.0,
        ecmo_fi_agent: float = 0.0,
        ecmo_permeability: float = 0.0,
        ecmo_conductance_l_min: float | None = None,
        ecmo_is_arterial: bool = False,
        ecmo_upper_share: float | None = None,
        alveolar_deadspace: float = 0.0,
        _preclamped: bool = False,
    ) -> _IntegrationResult:
        dt_min = dt / 60.0
        if not _preclamped:
            fi_agent = clamp_finite(fi_agent, 0.0, 1.0, 0.0)
            ecmo_fi_agent = clamp_finite(ecmo_fi_agent, 0.0, 1.0, 0.0)
        if math.isfinite(
            temp_c
            + shunt_fraction
            + alveolar_deadspace
            + circuit_share
            + cardiac_output_l
            + alveolar_vent_l
            + companion_uptake_l_min
            + passive_inflow_l_min
            + ecmo_blood_flow_l
            + ecmo_sweep_l
        ):
            temp_c = 10.0 if temp_c < 10.0 else (50.0 if temp_c > 50.0 else temp_c)
            shunt_fraction = 0.0 if shunt_fraction <= 0.0 else (1.0 if shunt_fraction >= 1.0 else shunt_fraction)
            alv_ds = 0.0 if alveolar_deadspace < 0.0 else (0.95 if alveolar_deadspace > 0.95 else alveolar_deadspace)
            circuit_share = 1e-9 if circuit_share < 1e-9 else (1.0 if circuit_share > 1.0 else circuit_share)
            q_co = 0.0 if cardiac_output_l < 0.0 else (1e4 if cardiac_output_l > 1e4 else cardiac_output_l)
            alveolar_vent = 0.0 if alveolar_vent_l < 0.0 else (1e4 if alveolar_vent_l > 1e4 else alveolar_vent_l)
            comp_uptake = (
                -1e4
                if companion_uptake_l_min < -1e4
                else (1e4 if companion_uptake_l_min > 1e4 else companion_uptake_l_min)
            )
            passive_inflow = 0.0 if passive_inflow_l_min < 0.0 else (1e4 if passive_inflow_l_min > 1e4 else passive_inflow_l_min)
            q_ecmo = 0.0 if ecmo_blood_flow_l < 0.0 else (1e4 if ecmo_blood_flow_l > 1e4 else ecmo_blood_flow_l)
            q_sweep = 0.0 if ecmo_sweep_l < 0.0 else (1e4 if ecmo_sweep_l > 1e4 else ecmo_sweep_l)
        else:
            temp_c = clamp_finite(temp_c, 10.0, 50.0, self._temp_c)
            shunt_fraction = clamp01(shunt_fraction)
            alv_ds = clamp_finite(alveolar_deadspace, 0.0, 0.95, 0.0)
            circuit_share = clamp_finite(circuit_share, 1e-9, 1.0, 1.0)
            q_co = clamp_finite(cardiac_output_l, 0.0, 1e4, 0.0)
            alveolar_vent = clamp_finite(alveolar_vent_l, 0.0, 1e4, 0.0)
            comp_uptake = clamp_finite(companion_uptake_l_min, -1e4, 1e4, 0.0)
            passive_inflow = clamp_finite(passive_inflow_l_min, 0.0, 1e4, 0.0)
            q_ecmo = clamp_finite(ecmo_blood_flow_l, 0.0, 1e4, 0.0)
            q_sweep = clamp_finite(ecmo_sweep_l, 0.0, 1e4, 0.0)
        q_pulm = (
            q_co
            if pulmonary_flow_l is None
            else min(q_co, clamp_finite(pulmonary_flow_l, 0.0, 1e4, q_co))
        )
        f_vrg, f_mus, f_fat = self.flow_fractions(q_co)
        q_vrg = q_co * f_vrg
        q_mus = q_co * f_mus
        q_fat = q_co * f_fat
        if circuit_fi_agent is None:
            branch_fi = min(1.0, fi_agent / circuit_share)
        elif _preclamped:
            branch_fi = circuit_fi_agent
        else:
            branch_fi = clamp_finite(circuit_fi_agent, 0.0, 1.0, 0.0)
        concentrating_inflow = (
            (max(0.0, comp_uptake) + passive_inflow) if fi_agent > 0.0 else 0.0
        )
        washout_outflow = max(0.0, -comp_uptake)
        p_alv = self.state.p_alv
        p_ds = self.state.p_ds
        p_art = self.state.p_art
        if self.state.p_art_upper == 0.0 and self.state.p_art_lower == 0.0 and p_art > 0.0:
            p_art_upper = p_art
            p_art_lower = p_art
        else:
            p_art_upper = self.state.p_art_upper
            p_art_lower = self.state.p_art_lower
        p_vrg = self.state.p_vrg
        p_brain = self.state.p_brain
        p_mus = self.state.p_mus
        p_fat = self.state.p_fat
        p_pvf = self.state.p_pvf
        # Conserve dissolved body volatile mass when temperature alters solubility.
        # Lipid (fat) solubility varies roughly half as steeply with temperature as blood.
        lambda_bg_now = self.lambda_b_g_at_temp(temp_c)
        if temp_c != self._temp_c and lambda_bg_now > 0.0:
            sol_scale = self.lambda_b_g_at_temp(self._temp_c) / lambda_bg_now
            sqrt_sol_scale = math.sqrt(sol_scale)
            p_art = clamp01(p_art * sol_scale)
            p_art_upper = clamp01(p_art_upper * sol_scale)
            p_art_lower = clamp01(p_art_lower * sol_scale)
            p_vrg = clamp01(p_vrg * sol_scale)
            p_brain = clamp01(p_brain * sol_scale)
            p_mus = clamp01(p_mus * sol_scale)
            p_fat = clamp01(p_fat * sqrt_sol_scale)
            p_pvf = clamp01(p_pvf * sqrt_sol_scale)
        v_frc = self.frc
        net_btps_l = 0.0
        blood_uptake_btps_l = 0.0
        if lung_volume_l is not None and math.isfinite(lung_volume_l) and lung_volume_l >= 0.0:
            target_frc = min(lung_volume_l, 20.0)
            airway_change = (
                target_frc - v_frc
                if exhaled_volume_change_l is None or not math.isfinite(exhaled_volume_change_l)
                else clamp(exhaled_volume_change_l, -v_frc, 20.0)
            )
            if airway_change > 0.0:
                net_btps_l += circuit_share * airway_change * branch_fi
                agent_vol = v_frc * p_alv + airway_change * fi_agent
                ds_vol = v_frc * p_ds + airway_change * fi_agent
            elif airway_change < 0.0:
                net_btps_l += circuit_share * airway_change * p_alv
                agent_vol = max(0.0, (v_frc + airway_change) * p_alv)
                ds_vol = max(0.0, (v_frc + airway_change) * p_ds)
            else:
                agent_vol = v_frc * p_alv
                ds_vol = v_frc * p_ds
            v_frc = target_frc
            p_alv = clamp01(agent_vol / v_frc) if v_frc > 0.0 else 0.0
            p_ds = clamp01(ds_vol / v_frc) if v_frc > 0.0 else 0.0
        one_minus_shunt = 1.0 - shunt_fraction
        lambda_q = q_pulm * one_minus_shunt * lambda_bg_now
        # Effective oxygenator blood flow cannot exceed systemic arterial delivery (VA/CPB)
        # or systemic venous return (VV), keeping membrane gas uptake matched to arterial mixing.
        q_ecmo_eff = (
            min(q_ecmo, max(0.0, q_co - q_pulm))
            if ecmo_is_arterial
            else min(q_ecmo, max(0.0, q_co))
        )
        if q_ecmo_eff > 1e-6 and q_sweep > 1e-6 and lambda_bg_now > 0.0:
            d_mem = (
                clamp_finite(float(ecmo_conductance_l_min), 0.0, 1e4, 0.0)
                if ecmo_conductance_l_min is not None
                else clamp_finite(float(ecmo_permeability), 0.0, 1e4, 0.0) * 18.0
            )
            ecmo_active = d_mem > 1e-6
        else:
            d_mem = 0.0
            ecmo_active = False
        ecmo_equil = 0.0
        exhaust_gain = 0.0
        if ecmo_active:
            # Single-pass NTU-effectiveness membrane transfer (isoflurane CPB in Wiesenack 2002;
            # sevoflurane CPB in Prasser 2008, Nitzschke 2013; ex vivo PMP in Morales Castro 2026):
            # area-scaled diffusing capacity D_mem gives blood/sweep-limited transfer in PPL and partial diffusion in PMP.
            c_b = q_ecmo_eff * lambda_bg_now
            if c_b > 1e-12:
                k_ideal = (c_b * q_sweep) / (c_b + q_sweep)
                k_vol = k_ideal * -math.expm1(-d_mem / k_ideal) if k_ideal > 1e-12 else 0.0
                ecmo_equil = clamp01(k_vol / c_b)
                exhaust_gain = clamp01(k_vol / q_sweep)
        # Peripheral VA-ECMO regional aortic watershed weights (flow-mixing CFD in Stevens 2017;
        # isoflurane VA-ECMO sedation in Scherer 2020, extended to volatile gas transport),
        # bounded to the physical feasibility box so flow-weighted tissue inflow equals p_art identically.
        s_ecmo = clamp01(q_ecmo_eff / q_co) if (ecmo_is_arterial and q_co > 0.0) else 0.0
        s_pulm = clamp01(min(q_pulm, q_co) / q_co) if (ecmo_is_arterial and q_co > 0.0) else 0.0
        s_ven = max(0.0, 1.0 - s_ecmo - s_pulm) if ecmo_is_arterial else 0.0
        non_ecmo_pulm_share = (
            s_pulm / (1.0 - s_ecmo)
            if (ecmo_is_arterial and s_ven > 1e-12 and s_ecmo < 1.0 - 1e-12)
            else 1.0
        )
        if ecmo_is_arterial and ecmo_upper_share is not None and math.isfinite(ecmo_upper_share) and q_co > 0.0:
            phi_up = f_vrg * _UPPER_VRG_SHARE + f_mus * _UPPER_MUS_SHARE + f_fat * _UPPER_FAT_SHARE
            phi_lo = 1.0 - phi_up
            w_up = clamp(
                float(ecmo_upper_share),
                max(0.0, (s_ecmo - phi_lo) / phi_up),
                min(1.0, s_ecmo / phi_up),
            )
            w_lo = (s_ecmo - phi_up * w_up) / phi_lo
            regional_va = abs(w_up - w_lo) > 1e-9
        else:
            w_up = w_lo = s_ecmo
            regional_va = False
        # Tissue rate constant k = (flow / volume) / lambda (1/min). A high
        # partition coefficient slows equilibration: VRG in minutes, fat in hours.
        # Fat solubility scales with sqrt(lambda_b_g), so fat:blood partition scales
        # inversely with sqrt(lambda_b_g) to conserve dissolved mass across temperature.
        fat_tb_scale = math.sqrt(self.lambda_b_g / lambda_bg_now) if lambda_bg_now > 0.0 else 1.0
        fat_tb_now = self.lambda_t_b_fat * fat_tb_scale
        k_vrg = (q_vrg / self.v_vrg) / self.lambda_t_b_vrg
        k_mus = (q_mus / self.v_mus) / self.lambda_t_b_mus
        k_fat = (q_fat / self.v_fat) / fat_tb_now
        if self.d_pvf > 0.0 and self.v_pvf > 0.0:
            k_vrg_pvf = self.d_pvf / (self.v_vrg * self.lambda_t_b_vrg)
            k_pvf_vrg = self.d_pvf / (self.v_pvf * fat_tb_now)
        else:
            k_vrg_pvf = 0.0
            k_pvf_vrg = 0.0
        # Hepatic biotransformation (well-stirred liver ~36% of VRG flow; Shiraishi and Ikeda 1990).
        if self._hepatic_clearance_int > 0.0 and q_vrg > 0.0:
            q_hep = 0.36 * q_vrg
            temp_met = math.exp(0.06931471805599453 * (clamp(temp_c, 18.0, 42.0) - 37.0)) if temp_c != 37.0 else 1.0
            cl_int = self._hepatic_clearance_int * temp_met
            cl_hep = (q_hep * cl_int) / (q_hep + cl_int)
            k_met = cl_hep / (self.v_vrg * self.lambda_t_b_vrg)
        else:
            cl_hep = 0.0
            k_met = 0.0
        k_brain = self.brain_equilibration_rate_min(q_co)
        # Update all compartments from the same pressures so agent is conserved;
        # substep to keep Euler weights <= 0.05 (capped at 100,000, switching to
        # exact exponential alveolar stepping if alv_x > 0.20).
        alveolar_rate = (
            (alveolar_vent + concentrating_inflow + washout_outflow + lambda_q) / v_frc
            if v_frc > 0.0
            else 0.0
        )
        standard_path = not ecmo_active and pulmonary_flow_l is None
        art_flow = (
            (q_pulm if v_frc > 0.0 else q_co)
            if standard_path
            else q_co
        )
        k_art = self._art_equilibration_rate_min(art_flow)
        art_rate_cap = min(k_art, 20.0) * clamp01((0.55 - art_flow) / 0.10) if art_flow > 0.0 else 0.0
        fastest_rate = max(
            alveolar_rate,
            k_vrg + k_met + k_vrg_pvf,
            k_brain,
            k_mus,
            k_fat,
            k_pvf_vrg,
            art_rate_cap,
        )
        substeps = max(1, min(100000, math.ceil(dt_min * fastest_rate / 0.05)))
        interval = dt_min / substeps
        k_vrg_dt = k_vrg * interval
        k_met_dt = k_met * interval
        k_vrg_pvf_dt = k_vrg_pvf * interval
        k_pvf_vrg_dt = k_pvf_vrg * interval
        cl_hep_lambda_dt = cl_hep * lambda_bg_now * interval
        k_brain_dt = k_brain * interval
        k_mus_dt = k_mus * interval
        k_fat_dt = k_fat * interval
        lambda_q_dt = lambda_q * interval
        inv_frc_dt = interval / v_frc if v_frc > 0.0 else 0.0
        full_circuit = circuit_share >= 1.0 - 1e-9
        circuit_share_dt = circuit_share * interval
        art_lag = -math.expm1(-interval * k_art) if k_art > 0.0 else 0.0
        exhaust_frac = 0.0
        metabolized_btps_l = 0.0
        f_ecmo = clamp01(q_ecmo / q_co) if (ecmo_active and not ecmo_is_arterial and q_co > 1e-6) else 0.0
        one_minus_f_ecmo = 1.0 - f_ecmo
        non_art_pulm_share = (
            clamp01(q_pulm / q_co) if (not standard_path and not ecmo_is_arterial and q_co > 0.0) else 1.0
        )
        in_flux_const = (alveolar_vent + concentrating_inflow) * fi_agent
        out_rate = alveolar_vent + washout_outflow
        total_alv_rate = out_rate + lambda_q
        alv_x = total_alv_rate * inv_frc_dt
        use_exp_alv = v_frc > 0.0 and alv_x > 0.20 and total_alv_rate > 0.0
        if use_exp_alv:
            alv_alpha = -math.expm1(-alv_x)
            alv_avg_w = 1.0 - alv_alpha / alv_x
        else:
            alv_alpha = 0.0
            alv_avg_w = 0.0
        branch_in_const = (alveolar_vent + concentrating_inflow) * branch_fi
        # FRC dPalv/dt = VA (Fi - Palv) + U_companion Fi + (1-s) Q lambda_bg (Pven - Palv).
        # Arterial blood mixes end-capillary and shunted venous blood.
        for _ in range(substeps):
            p_ven = f_vrg * p_vrg + f_mus * p_mus + f_fat * p_fat
            if standard_path:
                p_pa = p_ven
            else:
                p_post_oxy = (p_ven + ecmo_equil * (ecmo_fi_agent - p_ven)) if ecmo_active else p_ven
                p_pa = p_ven if ecmo_is_arterial else (one_minus_f_ecmo * p_ven + f_ecmo * p_post_oxy)
            if v_frc > 0.0:
                if use_exp_alv:
                    p_eq = (in_flux_const + lambda_q * p_pa) / total_alv_rate
                    cand_alv = p_alv + (p_eq - p_alv) * alv_alpha
                    if cand_alv >= 1.0:
                        next_p_alv = 1.0
                        if p_alv >= 1.0 or p_eq <= 1.0:
                            p_alv_avg = 1.0
                        else:
                            hit_frac = min(1.0, math.log((p_eq - p_alv) / (p_eq - 1.0)) / alv_x)
                            raw_avg = 1.0 + (p_eq - 1.0) * hit_frac - (1.0 - p_alv) / alv_x
                            p_alv_avg = 0.0 if raw_avg <= 0.0 else (1.0 if raw_avg >= 1.0 else raw_avg)
                    elif cand_alv <= 0.0:
                        next_p_alv = 0.0
                        p_alv_avg = 0.0
                    else:
                        next_p_alv = cand_alv
                        raw_avg = p_alv + (p_eq - p_alv) * alv_avg_w
                        p_alv_avg = 0.0 if raw_avg <= 0.0 else (1.0 if raw_avg >= 1.0 else raw_avg)
                    p_lv = one_minus_shunt * p_alv_avg + shunt_fraction * p_pa
                    step_blood = lambda_q_dt * (p_alv_avg - p_pa)
                    blood_uptake_btps_l += step_blood
                    if full_circuit:
                        net_btps_l += (next_p_alv - p_alv) * v_frc + step_blood
                    else:
                        net_btps_l += circuit_share_dt * (branch_in_const - out_rate * p_alv_avg)
                    p_alv = next_p_alv
                else:
                    p_lv = one_minus_shunt * p_alv + shunt_fraction * p_pa
                    airway_flux = in_flux_const - out_rate * p_alv
                    step_blood = lambda_q_dt * (p_alv - p_pa)
                    blood_uptake_btps_l += step_blood
                    cand_alv = p_alv + (airway_flux + lambda_q * (p_pa - p_alv)) * inv_frc_dt
                    next_p_alv = 0.0 if cand_alv <= 0.0 else (1.0 if cand_alv >= 1.0 else cand_alv)
                    if full_circuit:
                        net_btps_l += (next_p_alv - p_alv) * v_frc + step_blood
                    else:
                        net_btps_l += circuit_share_dt * (branch_in_const - out_rate * p_alv)
                    p_alv = next_p_alv
            else:
                p_lv = p_pa
            if standard_path:
                if art_lag > 0.0:
                    same_regional = p_art_upper == p_art and p_art_lower == p_art
                    p_art += (p_lv - p_art) * art_lag
                    if same_regional:
                        p_art_upper = p_art_lower = p_art
                    else:
                        p_art_upper += (p_lv - p_art_upper) * art_lag
                        p_art_lower += (p_lv - p_art_lower) * art_lag
            else:
                if ecmo_is_arterial:
                    if art_lag > 0.0:
                        p_non_ecmo = (
                            non_ecmo_pulm_share * p_lv + (1.0 - non_ecmo_pulm_share) * p_ven
                            if non_ecmo_pulm_share < 1.0
                            else p_lv
                        )
                        p_art_target = (1.0 - s_ecmo) * p_non_ecmo + s_ecmo * p_post_oxy
                        p_art += (p_art_target - p_art) * art_lag
                        p_up_target = (1.0 - w_up) * p_non_ecmo + w_up * p_post_oxy
                        p_lo_target = (1.0 - w_lo) * p_non_ecmo + w_lo * p_post_oxy
                        p_art_upper += (p_up_target - p_art_upper) * art_lag
                        p_art_lower += (p_lo_target - p_art_lower) * art_lag
                else:
                    if art_lag > 0.0:
                        p_art_target = (
                            non_art_pulm_share * p_lv + (1.0 - non_art_pulm_share) * p_pa
                            if non_art_pulm_share < 1.0
                            else p_lv
                        )
                        p_art += (p_art_target - p_art) * art_lag
                        p_art_upper += (p_art_target - p_art_upper) * art_lag
                        p_art_lower += (p_art_target - p_art_lower) * art_lag
            if regional_va or abs(p_art_upper - p_art_lower) > 1e-9:
                p_art_vrg = _UPPER_VRG_SHARE * p_art_upper + (1.0 - _UPPER_VRG_SHARE) * p_art_lower
                p_art_mus = _UPPER_MUS_SHARE * p_art_upper + (1.0 - _UPPER_MUS_SHARE) * p_art_lower
                p_art_fat = _UPPER_FAT_SHARE * p_art_upper + (1.0 - _UPPER_FAT_SHARE) * p_art_lower
                diff_vrg_pvf = p_vrg - p_pvf
                if k_met_dt > 0.0:
                    metabolized_btps_l += cl_hep_lambda_dt * p_vrg
                    p_vrg = max(
                        0.0,
                        p_vrg + k_vrg_dt * (p_art_vrg - p_vrg) - k_met_dt * p_vrg - k_vrg_pvf_dt * diff_vrg_pvf,
                    )
                else:
                    p_vrg = max(0.0, p_vrg + k_vrg_dt * (p_art_vrg - p_vrg) - k_vrg_pvf_dt * diff_vrg_pvf)
                p_brain += k_brain_dt * (p_art_upper - p_brain)
                p_mus += k_mus_dt * (p_art_mus - p_mus)
                p_fat += k_fat_dt * (p_art_fat - p_fat)
                if k_pvf_vrg_dt > 0.0:
                    p_pvf = max(0.0, p_pvf + k_pvf_vrg_dt * diff_vrg_pvf)
            else:
                diff_vrg_pvf = p_vrg - p_pvf
                if k_met_dt > 0.0:
                    metabolized_btps_l += cl_hep_lambda_dt * p_vrg
                    p_vrg = max(
                        0.0,
                        p_vrg + k_vrg_dt * (p_art - p_vrg) - k_met_dt * p_vrg - k_vrg_pvf_dt * diff_vrg_pvf,
                    )
                else:
                    p_vrg = max(0.0, p_vrg + k_vrg_dt * (p_art - p_vrg) - k_vrg_pvf_dt * diff_vrg_pvf)
                p_brain += k_brain_dt * (p_art - p_brain)
                p_mus += k_mus_dt * (p_art - p_mus)
                p_fat += k_fat_dt * (p_art - p_fat)
                if k_pvf_vrg_dt > 0.0:
                    p_pvf = max(0.0, p_pvf + k_pvf_vrg_dt * diff_vrg_pvf)
        p_ven = f_vrg * p_vrg + f_mus * p_mus + f_fat * p_fat
        if v_frc > 0.0 and alveolar_vent > 0.0:
            va_ds_total = alveolar_vent / max(0.05, 1.0 - alv_ds)
            p_ds = clamp01(p_ds + (fi_agent - p_ds) * (-math.expm1(-dt_min * va_ds_total / v_frc)))
        p_et = clamp01((1.0 - alv_ds) * p_alv + alv_ds * p_ds)
        p_pa_out: float | None = None
        if not standard_path:
            p_post_oxy = (p_ven + ecmo_equil * (ecmo_fi_agent - p_ven)) if ecmo_active else p_ven
            exhaust_frac = (
                clamp01(ecmo_fi_agent + exhaust_gain * (p_ven - ecmo_fi_agent))
                if q_sweep > 1e-6
                else 0.0
            )
            if not ecmo_is_arterial and ecmo_active:
                f_ecmo = clamp01(q_ecmo / q_co) if q_co > 1e-6 else 0.0
                p_pa_out = (1.0 - f_ecmo) * p_ven + f_ecmo * p_post_oxy
        elif q_sweep > 1e-6:
            exhaust_frac = clamp01(ecmo_fi_agent)
        return _IntegrationResult(
            p_alv, p_vrg, p_brain, p_mus, p_fat, p_ven, p_art, v_frc, net_btps_l, blood_uptake_btps_l,
            exhaust_frac, p_art_upper, p_art_lower, p_pa_out, metabolized_btps_l, p_ds, p_et, p_pvf,
        )

    def _is_empty(self) -> bool:
        s = self.state
        return (
            s.p_alv == 0.0
            and s.p_ds == 0.0
            and s.p_vrg == 0.0
            and s.p_brain == 0.0
            and s.p_mus == 0.0
            and s.p_fat == 0.0
            and s.p_pvf == 0.0
            and s.p_art == 0.0
            and s.p_art_upper == 0.0
            and s.p_art_lower == 0.0
            and s.p_ven == 0.0
        )

    def _zero_step(self, lung_volume_l: float | None = None, temp_c: float | None = None) -> None:
        if lung_volume_l is not None and math.isfinite(lung_volume_l) and lung_volume_l >= 0.0:
            self.frc = min(lung_volume_l, 20.0)
        if temp_c is not None:
            self._temp_c = clamp_finite(temp_c, 10.0, 50.0, self._temp_c)
        state = self.state
        state.p_ds = state.p_et = state.p_ven = state.p_art = state.p_art_upper = state.p_art_lower = state.mac = 0.0
        self.last_blood_uptake_l_min = 0.0
        self.last_metabolism_l_min = 0.0
        self.last_exhaust_fraction = 0.0
        self._last_p_pa = None

    def preview_exchange(
        self,
        dt: float,
        fi_agent: float,
        alveolar_vent_l: float,
        cardiac_output_l: float,
        lung_volume_l: float | None = None,
        shunt_fraction: float = 0.0,
        companion_uptake_l_min: float = 0.0,
        passive_inflow_l_min: float = 0.0,
        circuit_share: float = 1.0,
        circuit_fi_agent: float | None = None,
        exhaled_volume_change_l: float | None = None,
        temp_c: float = 37.0,
        *,
        pulmonary_flow_l: float | None = None,
        ecmo_blood_flow_l: float = 0.0,
        ecmo_sweep_l: float = 0.0,
        ecmo_fi_agent: float = 0.0,
        ecmo_permeability: float = 0.0,
        ecmo_conductance_l_min: float | None = None,
        ecmo_is_arterial: bool = False,
        ecmo_upper_share: float | None = None,
        alveolar_deadspace: float = 0.0,
    ) -> tuple[float, _IntegrationResult | None]:
        """Return (circuit uptake BTPS L/min, integration result) without mutating state."""
        if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(circuit_share) or circuit_share <= 0.0:
            return 0.0, None
        if dt > 3600.0:
            raise ValueError("dt must be at most 3600 seconds")
        fi_safe = clamp_finite(fi_agent, 0.0, 1.0, 0.0)
        ecmo_fi_safe = clamp_finite(ecmo_fi_agent, 0.0, 1.0, 0.0)
        circ_fi_safe = 0.0 if circuit_fi_agent is None else clamp_finite(circuit_fi_agent, 0.0, 1.0, 0.0)
        if (
            fi_safe <= 0.0
            and ecmo_fi_safe <= 0.0
            and circ_fi_safe <= 0.0
            and self._is_empty()
        ):
            return 0.0, None
        result = self._integrate(
            dt,
            fi_safe,
            alveolar_vent_l,
            cardiac_output_l,
            lung_volume_l,
            shunt_fraction,
            companion_uptake_l_min,
            passive_inflow_l_min,
            exhaled_volume_change_l,
            circuit_share,
            None if circuit_fi_agent is None else circ_fi_safe,
            temp_c=temp_c,
            pulmonary_flow_l=pulmonary_flow_l,
            ecmo_blood_flow_l=ecmo_blood_flow_l,
            ecmo_sweep_l=ecmo_sweep_l,
            ecmo_fi_agent=ecmo_fi_safe,
            ecmo_permeability=ecmo_permeability,
            ecmo_conductance_l_min=ecmo_conductance_l_min,
            ecmo_is_arterial=ecmo_is_arterial,
            ecmo_upper_share=ecmo_upper_share,
            alveolar_deadspace=alveolar_deadspace,
            _preclamped=True,
        )
        dt_min = dt / 60.0
        uptake_rate = result.net_btps_l / dt_min if dt_min > 0.0 else 0.0
        return (uptake_rate if math.isfinite(uptake_rate) else 0.0), result

    def commit_integration(self, result: _IntegrationResult, dt: float, temp_c: float = 37.0) -> None:
        """Apply a previously previewed integration result to state."""
        state = self.state
        state.p_alv = result.p_alv
        state.p_ds = result.p_ds
        state.p_et = result.p_et
        state.p_vrg = result.p_vrg
        state.p_brain = result.p_brain
        state.p_mus = result.p_mus
        state.p_fat = result.p_fat
        state.p_pvf = result.p_pvf
        state.p_ven = result.p_ven
        state.p_art = result.p_art
        state.p_art_upper = result.p_art_upper
        state.p_art_lower = result.p_art_lower
        self.frc = result.v_frc
        safe_temp = clamp_finite(temp_c, 10.0, 50.0, self._temp_c)
        self._temp_c = safe_temp
        dt_min = dt / 60.0
        blood_rate = result.blood_uptake_btps_l / dt_min if dt_min > 0.0 else 0.0
        self.last_blood_uptake_l_min = blood_rate if math.isfinite(blood_rate) else 0.0
        met_rate = result.metabolized_btps_l / dt_min if dt_min > 0.0 else 0.0
        self.last_metabolism_l_min = met_rate if math.isfinite(met_rate) else 0.0
        if math.isfinite(result.metabolized_btps_l):
            self.cumulative_metabolized_l += result.metabolized_btps_l
        self.last_exhaust_fraction = result.exhaust_fraction
        self._last_p_pa = result.p_pa
        state.mac = (state.p_brain * 100.0) / self.mac_at_temp(safe_temp)

    def step(self, dt: float, fi_agent: float, alveolar_vent_l: float, cardiac_output_l: float,
             temp_c: float = 37.0, lung_volume_l: float | None = None, shunt_fraction: float = 0.0,
             companion_uptake_l_min: float = 0.0, passive_inflow_l_min: float = 0.0,
             exhaled_volume_change_l: float | None = None,
             *,
             pulmonary_flow_l: float | None = None,
             ecmo_blood_flow_l: float = 0.0,
             ecmo_sweep_l: float = 0.0,
             ecmo_fi_agent: float = 0.0,
             ecmo_permeability: float = 0.0,
             ecmo_conductance_l_min: float | None = None,
             ecmo_is_arterial: bool = False,
             ecmo_upper_share: float | None = None,
             alveolar_deadspace: float = 0.0):
        """Advance with inspired fraction, ventilation/output in L/min, and temperature in °C.

        lung_volume_l is end-expiratory gas volume; shunt_fraction is the
        fraction of cardiac output bypassing ventilated alveoli. Positive
        companion_uptake_l_min (e.g. N2O wash-in) and passive_inflow_l_min
        draw additional inspired gas into FRC. alveolar_deadspace is the
        fraction of alveolar ventilation reaching unperfused alveoli, whose
        partial pressure p_ds equilibrates with fi_agent and mixes into p_et.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            return
        if dt > 3600.0:
            raise ValueError("dt must be at most 3600 seconds")
        fi_safe = clamp_finite(fi_agent, 0.0, 1.0, 0.0)
        ecmo_fi_safe = clamp_finite(ecmo_fi_agent, 0.0, 1.0, 0.0)
        if fi_safe <= 0.0 and ecmo_fi_safe <= 0.0 and self._is_empty():
            self._zero_step(lung_volume_l, temp_c=temp_c)
            return
        result = self._integrate(
            dt,
            fi_safe,
            alveolar_vent_l,
            cardiac_output_l,
            lung_volume_l,
            shunt_fraction,
            companion_uptake_l_min,
            passive_inflow_l_min,
            exhaled_volume_change_l,
            temp_c=temp_c,
            pulmonary_flow_l=pulmonary_flow_l,
            ecmo_blood_flow_l=ecmo_blood_flow_l,
            ecmo_sweep_l=ecmo_sweep_l,
            ecmo_fi_agent=ecmo_fi_safe,
            ecmo_permeability=ecmo_permeability,
            ecmo_conductance_l_min=ecmo_conductance_l_min,
            ecmo_is_arterial=ecmo_is_arterial,
            ecmo_upper_share=ecmo_upper_share,
            alveolar_deadspace=alveolar_deadspace,
            _preclamped=True,
        )
        self.commit_integration(result, dt, temp_c=temp_c)
