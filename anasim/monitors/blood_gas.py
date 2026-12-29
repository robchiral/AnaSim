"""Blood gas samples reported by a point-of-care analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from anasim.core.action_log import ACTION_BLOOD_GAS
from anasim.core.utils import clamp01
from anasim.extracorporeal.types import BloodGasManagement, CannulationType

if TYPE_CHECKING:
    from anasim.core.engine import SimulationEngine

ANALYSIS_TIME_S = 120.0


@dataclass(frozen=True, slots=True)
class BloodGasResult:
    """Blood gas values at the time of the draw (alpha-stat at 37 °C or pH-stat at patient temperature)."""

    drawn_at: float
    ph: float
    pa_co2: float  # mmHg
    pao2: float  # mmHg
    hco3: float  # Plasma bicarbonate, mmol/L.
    base_excess: float  # Standard base excess, mmol/L.
    lactate: float  # mmol/L
    sodium: float  # mmol/L
    potassium: float  # mmol/L
    chloride: float  # mmol/L
    ionized_calcium: float  # mmol/L
    sao2: float  # %
    hb: float  # g/dL
    fio2: float  # Inspired O2 fraction at the draw.
    site: str = "arterial"  # Sample site: arterial/right_radial, femoral, pre_oxy, post_oxy.
    glucose: float = 90.0  # Blood glucose, mg/dL.
    magnesium: float = 0.8  # Serum magnesium, mmol/L.
    methb_pct: float = 0.0  # Co-oximetry methemoglobin percentage, %.
    report_temp_c: float = 37.0  # Reporting temperature (°C; 37 °C alpha-stat, patient temp for pH-stat).

    @property
    def ready_at(self) -> float:
        return self.drawn_at + ANALYSIS_TIME_S


def draw_blood_gas(engine: SimulationEngine, site: str = "arterial") -> BloodGasResult:
    """Draw a blood gas sample; its result is ready after the analysis time.

    Supported sites: 'arterial' (right radial / upper body on peripheral VA ECMO),
    'right_radial', 'femoral' (lower body), 'pre_oxy' (venous inlet), 'post_oxy' (outlet).
    """
    from anasim.core import projection as projection_core
    from anasim.physiology.blood_chemistry import (
        plasma_bicarbonate,
        standard_base_excess,
    )
    from anasim.physiology.blood_gas_math import (
        O2_SOLUBILITY,
        acid_base_p50,
        oxygen_content,
        po2_and_sat_from_content,
        temperature_o2_solubility,
        temperature_pco2_scale,
    )

    if not isinstance(site, str):
        raise ValueError(f"Unknown blood gas site: {site!r}")
    site_norm = site.strip().lower()
    if site_norm not in ("arterial", "right_radial", "femoral", "pre_oxy", "post_oxy"):
        raise ValueError(f"Unknown blood gas site: {site!r}")
    state = engine.state
    fluids = engine.hemo.fluids
    ecmo = engine.extracorporeal
    if site_norm in ("pre_oxy", "post_oxy") and not ecmo.is_active:
        raise ValueError("Pre- and post-oxygenator blood gases require active extracorporeal support")
    st = ecmo.state
    abg_ph = float(engine.resp.state.ph_37)
    abg_paco2 = float(engine.resp.state.pa_co2_37)
    abg_hco3 = float(state.hco3)
    abg_be = float(state.base_excess)
    eff_sweep_fio2 = min(float(st.sweep_fio2), max(0.0, 1.0 - float(st.sweep_fco2)))
    sweep_w = clamp01(float(st.sweep_gas_l_min) / 0.25)
    oxy_fio2 = (1.0 - sweep_w) * float(state.fio2) + sweep_w * eff_sweep_fio2
    q_art = max(0.0, float(st.blood_flow_l_min)) if ecmo.is_arterial_support else 0.0
    phys_vent = (
        engine.resp.state.va > 0.1
        and engine.airway_status.patency > 0.05
        and not projection_core.is_esophageal_intubation(engine)
    )
    peripheral_va = ecmo.is_active and ecmo.is_arterial_support and st.cannulation is CannulationType.PERIPHERAL_FEM
    pump_w = clamp01(q_art / 0.5) if q_art > 0.0 else 0.0
    f_upper = 0.0
    f_lower = 0.0
    if peripheral_va and q_art > 0.0:
        from anasim.extracorporeal.system import watershed_ecmo_fractions

        f_upper, _, f_lower = watershed_ecmo_fractions(
            q_art, max(0.0, float(engine.hemo.state.pulmonary_flow)), st.cannulation,
        )
        w_upper = f_upper * pump_w * sweep_w
        abg_fio2 = (1.0 - w_upper) * float(state.fio2) + w_upper * eff_sweep_fio2
    elif q_art > 0.0:
        if st.aortic_cross_clamp or not phys_vent:
            ecmo_share = 1.0
        else:
            pulm_q = max(0.0, float(engine.hemo.state.pulmonary_flow))
            ecmo_share = q_art / (q_art + pulm_q)
        ecmo_fio2_w = ecmo_share * pump_w * sweep_w
        abg_fio2 = (1.0 - ecmo_fio2_w) * float(state.fio2) + ecmo_fio2_w * eff_sweep_fio2
    else:
        abg_fio2 = float(state.fio2)
    is_venous_site = site_norm in ("pre_oxy", "post_oxy")
    art_bed = "lower" if site_norm == "femoral" else "upper"
    art_blood = None if is_venous_site else projection_core.regional_arterial_blood(engine, art_bed)
    if is_venous_site:
        hb_sample = float(engine.hemo.hb_conc)
        methb_sample = float(engine.methemoglobin.methb_fraction)
    else:
        assert art_blood is not None
        hb_sample = art_blood.hb_g_dl
        methb_sample = art_blood.methb_fraction
    temp_c = float(state.temp_c)
    ph_stat_report = (
        ecmo.is_cpb
        and st.blood_gas_strategy is BloodGasManagement.PH_STAT
        and abs(temp_c - 37.0) > 1e-3
    )
    report_temp_c = temp_c if ph_stat_report else 37.0

    def _warm_po2_and_sat_to_37(
        po2_invivo: float, ph_37: float, pco2_37: float,
    ) -> tuple[float, float]:
        hb_o2 = hb_sample * (1.0 - methb_sample)
        p50_invivo = acid_base_p50(
            ph_37, pco2_37, temp_c, methb_fraction=methb_sample,
        )
        sol_invivo = temperature_o2_solubility(temp_c)
        o2_c, _ = oxygen_content(max(0.0, po2_invivo), hb_o2, p50_invivo, sol_invivo)
        p50_37 = acid_base_p50(
            ph_37, pco2_37, 37.0, at_37=True, methb_fraction=methb_sample,
        )
        po2_37, sat_37 = po2_and_sat_from_content(
            o2_c, hb_o2, p50_37, max(1.0, po2_invivo), solubility=O2_SOLUBILITY,
        )
        return float(po2_37), float(sat_37 * 100.0 * (1.0 - methb_sample))

    invivo_po2_override = float(engine.resp.state.p_arterial_o2)
    invivo_sat_override = float(engine.resp.state.sao2)
    has_regional = engine.resp.has_regional_arterial_pools
    site_values: tuple[float, float, float, float, float] | None = None
    if ecmo.is_active or has_regional:
        last_pass = ecmo._last_pass
        if site_norm in ("arterial", "right_radial") and (peripheral_va or has_regional):
            assert art_blood is not None
            site_values = (
                art_blood.ph_37,
                art_blood.paco2_37,
                art_blood.pao2_invivo,
                art_blood.sao2_pct,
                abg_fio2,
            )
        elif site_norm == "femoral" and (peripheral_va or has_regional):
            assert art_blood is not None
            if peripheral_va:
                w_lower = f_lower * pump_w * sweep_w
                fem_fio2 = (1.0 - w_lower) * float(state.fio2) + w_lower * eff_sweep_fio2
            else:
                fem_fio2 = abg_fio2
            site_values = (
                art_blood.ph_37,
                art_blood.paco2_37,
                art_blood.pao2_invivo,
                art_blood.sao2_pct,
                fem_fio2,
            )
        elif ecmo.is_active and site_norm == "pre_oxy":
            if last_pass is not None:
                site_values = (
                    last_pass.pre_ph_37,
                    last_pass.pre_pco2_37,
                    st.pre_oxy_po2,
                    st.pre_oxy_so2,
                    oxy_fio2,
                )
            else:
                site_values = (
                    engine.resp._blood_ph[2],
                    engine.resp._blood_pressures[2],
                    st.pre_oxy_po2,
                    st.pre_oxy_so2,
                    oxy_fio2,
                )
        elif ecmo.is_active and site_norm == "post_oxy":
            if last_pass is not None:
                site_values = (
                    last_pass.ph_out_37,
                    last_pass.pco2_out_37,
                    st.post_oxy_po2,
                    st.post_oxy_so2,
                    oxy_fio2,
                )
            else:
                seeded_post = (
                    abs(st.post_oxy_po2 - st.pre_oxy_po2) > 1e-6
                    or abs(st.post_oxy_so2 - st.pre_oxy_so2) > 1e-6
                )
                fallback_idx = 1 if seeded_post else 2
                site_values = (
                    engine.resp._blood_ph[fallback_idx],
                    engine.resp._blood_pressures[fallback_idx],
                    st.post_oxy_po2,
                    st.post_oxy_so2,
                    oxy_fio2,
                )
        if site_values is not None:
            ph_37, pco2_37, po2_invivo, sat_invivo, abg_fio2 = site_values
            abg_ph, abg_paco2 = float(ph_37), float(pco2_37)
            invivo_po2_override, invivo_sat_override = float(po2_invivo), float(sat_invivo)
            if ph_stat_report:
                abg_pao2, abg_sao2 = invivo_po2_override, invivo_sat_override
            else:
                abg_pao2, abg_sao2 = _warm_po2_and_sat_to_37(po2_invivo, abg_ph, abg_paco2)
            abg_hco3 = float(plasma_bicarbonate(abg_ph, abg_paco2))
            abg_be = float(standard_base_excess(abg_ph, abg_hco3))
    if site_values is None:
        if ph_stat_report:
            abg_pao2, abg_sao2 = invivo_po2_override, invivo_sat_override
        else:
            abg_pao2, abg_sao2 = engine.resp.arterial_po2_and_sat_at_37()

    abg_ph_37 = abg_ph
    if ph_stat_report:
        # pH-stat temperature correction reports pH, PaCO2, and PaO2 at patient core temp
        # while preserving temperature-independent standard base excess and HCO3.
        abg_ph = float(abg_ph_37 + 0.0147 * (37.0 - temp_c))
        abg_paco2 = float(abg_paco2 * temperature_pco2_scale(temp_c))
        abg_pao2 = float(invivo_po2_override)
        abg_sao2 = float(invivo_sat_override)

    sample_lactate = float(
        engine.lactate.concentration if is_venous_site else engine.lactate.arterial_concentration
    )
    sample_na = float(fluids.concentration("sodium") if is_venous_site else fluids.arterial_sodium)
    sample_k = float(fluids.concentration("potassium") if is_venous_site else fluids.arterial_potassium)
    sample_cl = float(fluids.concentration("chloride") if is_venous_site else fluids.arterial_chloride)
    sample_ica = float(
        fluids.ionized_calcium(abg_ph_37) if is_venous_site else fluids.arterial_ionized_calcium(abg_ph_37)
    )
    sample_glucose = float(
        engine.glucose.live_glucose_mg_dl if is_venous_site else engine.glucose.arterial_glucose_mg_dl
    )
    sample_mg = float(fluids.serum_magnesium() if is_venous_site else fluids.arterial_magnesium)
    result = BloodGasResult(
        drawn_at=state.time, ph=abg_ph, pa_co2=abg_paco2, pao2=abg_pao2,
        hco3=abg_hco3, base_excess=abg_be,
        lactate=sample_lactate,
        sodium=sample_na,
        potassium=sample_k,
        chloride=sample_cl,
        ionized_calcium=sample_ica,
        sao2=abg_sao2,
        hb=hb_sample,
        fio2=abg_fio2,
        site=site_norm,
        glucose=sample_glucose,
        magnesium=sample_mg,
        methb_pct=float(100.0 * methb_sample),
        report_temp_c=float(report_temp_c),
    )
    engine.blood_gases.append(result)
    engine.actions.record(state.time, ACTION_BLOOD_GAS, label=site_norm)
    return result
