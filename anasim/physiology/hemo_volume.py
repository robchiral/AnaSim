"""Intravascular volume, crystalloid shifts, capillary leak, and lung water accounting."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from anasim.core.constants import BLOOD_VOLUME_MIN
from anasim.core.utils import clamp01, hill_function
from anasim.patient.domain import bounded_number, finite_number

from .fluid_balance import FLUID_COMPOSITIONS

if TYPE_CHECKING:
    from .hemodynamics import HemodynamicModel

MAX_HEMATOCRIT = 0.7


def add_volume(
    model: HemodynamicModel,
    amount_ml: float,
    hematocrit: float = 0.0,
    retention_fraction: float | None = None,
    label: str = "crystalloid",
    *,
    suppress_tde: bool = False,
) -> None:
    """Add fluid or blood (positive) or remove blood (negative).

    Retained volume above baseline also gives a transient Frank-Starling SV rise
    via tde_sv (unless suppress_tde is set or the patient has HFrEF).
    """
    cfg = model.config
    amount_ml = finite_number("amount_ml", amount_ml)
    hematocrit = bounded_number("hematocrit", hematocrit, 0.0, MAX_HEMATOCRIT)
    if amount_ml == 0:
        return
    if amount_ml > 0:
        if not isinstance(label, str) or label not in FLUID_COMPOSITIONS:
            raise ValueError(f"Unknown fluid label: {label!r}")
        if hematocrit == 0.0 and label == "blood":
            raise ValueError("Blood administration requires hematocrit > 0")
    prev_co = model._prev_co
    if abs(amount_ml) > 10.0:
        model._prev_co = None

    gain = 0.02 * (model.base_sv / 80.0)
    retained_ml = 0.0
    if amount_ml < 0:
        loss_ml = -amount_ml
        min_bv = BLOOD_VOLUME_MIN + max(0.0, model.extracorporeal_volume_ml)
        available = max(0.0, model.blood_volume - min_bv)
        actual_loss = min(loss_ml, available)
        if actual_loss > 0:
            bv = max(1e-6, model.blood_volume)
            rbc = max(0.0, model.red_cell_volume_ml)
            loss_frac = min(1.0, actual_loss / bv)
            model.fluids.bleed(actual_loss, rbc / bv)
            model.crystalloid.central_ml *= (1.0 - loss_frac)
            model.red_cell_volume_ml = rbc * (1.0 - loss_frac)
            model.blood_volume -= actual_loss
            model.total_blood_out_ml += actual_loss
            hb_loss = model.hb_conc * actual_loss / 100.0
            model.hb_mass = max(0.0, model.hb_mass - hb_loss)
            if not suppress_tde:
                model.tde_sv = max(0.0, model.tde_sv - actual_loss * gain)
    else:
        if hematocrit > 0:
            model.total_blood_in_ml += amount_ml
            blood_ret = cfg.blood_retention_fraction if retention_fraction is None else clamp01(retention_fraction)
            donor_red_cells_ml = amount_ml * hematocrit
            supernatant_ml = max(0.0, amount_ml - donor_red_cells_ml) * blood_ret
            retained_ml = donor_red_cells_ml + supernatant_ml
            model.total_third_space_ml += max(0.0, amount_ml - retained_ml)
            model.red_cell_volume_ml += donor_red_cells_ml
            # Donor MCHC is independent of the recipient's Hb/Hct ratio.
            model.hb_mass += donor_red_cells_ml * cfg.donor_mchc_g_dl / 100.0
            # Route protein-free SAGM supernatant through crystalloid kinetics while
            # keeping donor red cells 100% intravascular.
            if supernatant_ml > 0.0:
                model.crystalloid.infuse(supernatant_ml, saline=False)
        else:
            is_colloid = label in ("colloid", "lipid", "ffp", "platelets", "cryoprecipitate")
            if is_colloid:
                if label in ("ffp", "platelets", "cryoprecipitate"):
                    model.total_blood_in_ml += amount_ml
                else:
                    model.total_colloid_in_ml += amount_ml
                retention = 0.25 if label == "lipid" else cfg.colloid_retention_fraction
            else:
                model.total_crystalloid_in_ml += amount_ml
                retention = 1.0
            if retention_fraction is not None:
                retention = retention_fraction
            retention = clamp01(retention)
            retained_ml = amount_ml * retention
            if label == "lipid":
                total_water_l = model.fluids.ecf_l + model.fluids.icf_l
                ecf_share = model.fluids.ecf_l / total_water_l if total_water_l > 0.0 else 1.0 / 3.0
                ecf_input_ml = amount_ml * ecf_share
            else:
                ecf_input_ml = amount_ml
            third_space_gain_ml = max(0.0, ecf_input_ml - retained_ml)
            model.total_third_space_ml += third_space_gain_ml
            if label in ("colloid", "ffp", "platelets", "cryoprecipitate"):
                model._protein_third_space_ml += third_space_gain_ml
            if not is_colloid:
                model.crystalloid.infuse(
                    retained_ml,
                    saline=label in ("saline", "bicarbonate"),
                    dextrose=label in ("d5w", "d10w", "d50w"),
                )

        bv_before = model.blood_volume
        model.blood_volume += retained_ml
        model.fluids.infuse(amount_ml, retained_ml, hematocrit, label)
        if label == "bicarbonate" and amount_ml > 0.0:
            # 8.4% NaHCO3 (2000 mOsm/L) causes brief rate-dependent hyperosmolar
            # arteriolar vasodilation when pushed rapidly (canine Huseby and Gumprecht 1981;
            # transient 1-min dip in porcine Zaballos 2019).
            delta_load = amount_ml / max(1000.0, model.blood_volume_0)
            circ = model.circulation_fraction(prev_co)
            model._hyperosmolar_load += delta_load * circ
            model._pending_hyperosmolar_load += delta_load * (1.0 - circ)

        # Only net volume expansion above baseline blood volume drives transient
        # hypervolemic tde_sv; deficit replacement already restores preload via
        # Guyton venous return without double-counting stroke volume.
        excess_ml = max(0.0, model.blood_volume - max(bv_before, model.blood_volume_0))
        if excess_ml > 0.0 and not suppress_tde and model.patient.heart_failure != "hfref":
            reserve = 0.35 if model.patient.heart_failure == "hfpef" else 1.0
            model.tde_sv += excess_ml * gain * reserve

    model.blood_volume = max(BLOOD_VOLUME_MIN, model.blood_volume)
    model._update_hb_conc()
    cached = model._cached_state
    if cached is not None and (
        abs(model.tde_sv - cached.tde_sv) > 1e-4
        or abs(model.blood_volume - model._cached_state_bv) >= 1.0
    ):
        model._cached_state = None


def step_intravascular_volume(
    model: HemodynamicModel,
    sub_dt: float,
    dt_min: float,
    map_prev: float,
    co_prev: float,
    circulation: float,
    sepsis_sev: float,
    anaph_sev: float,
    leak_rate_per_s: float,
    base_co: float,
    *,
    anaph_leak_rate_per_s: float = 0.0,
    pulmonary_flow_prev: float | None = None,
    osmotic_diuresis_ml_min: float = 0.0,
    furosemide_er_mcg_min: float = 0.0,
    toxic_lung_water_ml_min: float = 0.0,
) -> None:
    """Advance crystalloid kinetics, urine, capillary leak, refill, and lung water."""
    cfg = model.config
    model.renal_perfusion = model._compute_renal_perfusion(map_prev, co_prev, sepsis_sev)
    renal_cl = model._renal_clearance_factor
    renal_factor = model.renal_perfusion * renal_cl
    # Keep plasma losses within the hematocrit represented by the chemistry model.
    ext_vol = max(0.0, model.extracorporeal_volume_ml)
    rbc_ml = max(0.0, model.red_cell_volume_ml)
    minimum_blood_volume = max(BLOOD_VOLUME_MIN + ext_vol, rbc_ml / MAX_HEMATOCRIT)
    if model.crystalloid.central_ml > 0.0 or model.crystalloid.interstitial_ml > 0.0:
        cryst_elim_scale = (
            renal_cl
            * cfg.crystalloid_renal_scale
            * model._crystalloid_elimination_factor(co_prev, sepsis_sev)
        )
        fluid_change, fluid_urine, fluid_sequestration = model.crystalloid.step(
            sub_dt,
            map_prev,
            model.patient.age,
            cryst_elim_scale,
            max(0.0, model.blood_volume - minimum_blood_volume),
            urinary_elimination=cfg.vol_clearance is None,
            circulation=circulation,
            mcfp_mmHg=model._last_mcfp,
            baseline_map_mmHg=model.patient.baseline_map,
        )
    else:
        fluid_change = fluid_urine = fluid_sequestration = 0.0
    model.blood_volume += fluid_change
    fluid_shift = fluid_change + fluid_urine
    if fluid_shift != 0.0:
        model.fluids.shift_water(fluid_shift)
    if fluid_sequestration != 0.0:
        model.total_third_space_ml += fluid_sequestration
    # On open-reservoir CPB, drained blood in the venous reservoir remains part of
    # the active systemic pool rather than hemorrhagic loss, while fixed circuit
    # tubing prime sits outside patient circulating volume.
    circ_ext_vol = (
        max(0.0, ext_vol - model._cpb_reservoir_ml) if model._cpb_open_drainage else ext_vol
    )
    if cfg.vol_clearance is not None:
        urine_ml_min = max(0.0, float(cfg.vol_clearance))
    else:
        vol_excess_r = max(0.0, (model.blood_volume - circ_ext_vol - model.blood_volume_0) / max(1.0, model.blood_volume_0))
        hypervol_diuresis = 1.0 + 1.8 * clamp01((vol_excess_r - 0.12) / 0.25)
        urine_ml_min = cfg.uop_ml_kg_hr * model.fluids.lean_mass_kg / 60.0 * hypervol_diuresis
    osmotic_ml_min = (
        max(0.0, osmotic_diuresis_ml_min) * clamp01(circulation / 0.05)
        if (cfg.vol_clearance is None and circulation > 0.0)
        else 0.0
    )
    urine_out_ml = min(
        (urine_ml_min * renal_factor + osmotic_ml_min) * dt_min,
        max(0.0, model.blood_volume - minimum_blood_volume),
    )
    blood_volume = model.blood_volume - urine_out_ml
    total_urine_step = fluid_urine + urine_out_ml
    if total_urine_step > 0.0:
        model.fluids.lose_urine(total_urine_step)
        model.total_urine_out_ml += total_urine_step
    if urine_out_ml > 0.0:
        plasma_volume = max(1e-6, model.blood_volume - rbc_ml)
        model.crystalloid.central_ml *= max(0.0, 1.0 - urine_out_ml / plasma_volume)
    # Loop diuresis driven by lagged luminal furosemide excretion rate (Hammarlund 1985;
    # Brater 1981, 1986, 1998; Chawla 2013), attenuated by CKD nephron loss, heart failure,
    # and acute hypovolemic tolerance.
    loop_ml_min = 0.0
    loop_out_ml = 0.0
    if furosemide_er_mcg_min > 0.0 and cfg.vol_clearance is None and circulation > 0.0:
        er_hill = hill_function(
            furosemide_er_mcg_min, cfg.furosemide_er50_mcg_min, cfg.furosemide_er_gamma,
        )
        nephron_cap = clamp01(renal_cl) * clamp01(model.renal_perfusion / 0.25)
        hf_scale = (
            0.55
            if model.patient.heart_failure == "hfref"
            else (0.72 if model.patient.heart_failure == "hfpef" else 1.0)
        )
        vol_def = model._volume_deficit_fraction
        vol_ex = max(
            0.0,
            (blood_volume - circ_ext_vol - model.blood_volume_0) / max(1.0, model.blood_volume_0),
        )
        vol_mod = (1.0 - 0.62 * clamp01((vol_def - 0.05) / 0.18)) * (
            1.0 + 0.30 * clamp01(vol_ex / 0.15)
        )
        loop_ml_min = (
            cfg.furosemide_emax_uop_ml_min
            * (model.fluids.lean_mass_kg / 70.0)
            * er_hill
            * nephron_cap
            * hf_scale
            * vol_mod
            * clamp01(circulation / 0.05)
        )
        loop_out_ml = min(loop_ml_min * dt_min, max(0.0, blood_volume - minimum_blood_volume))
        if loop_out_ml > 0.0:
            model.fluids.lose_loop_diuretic_urine(loop_out_ml)
            plasma_volume = max(1e-6, blood_volume - rbc_ml)
            model.crystalloid.central_ml *= max(0.0, 1.0 - loop_out_ml / plasma_volume)
            blood_volume -= loop_out_ml
            model.total_urine_out_ml += loop_out_ml
    # Meyfroidt 2019: brain death causes central diabetes insipidus (hypotonic polyuria
    # >2.5-3 mL/kg/h raising serum Na+) reversible with exogenous vasopressin/DDAVP.
    if model._brainstem_viability < 0.25 and cfg.vol_clearance is None and circulation > 0.0:
        cdi_drive = clamp01((0.25 - model._brainstem_viability) / 0.25)
        vaso_adh_keep = 1.0 - hill_function(model._last_ce_vaso, 12.0, 1.5)
        cdi_ml_min = (
            (3.2 * model.fluids.lean_mass_kg / 60.0)
            * cdi_drive
            * vaso_adh_keep
            * renal_factor
        )
        cdi_out_ml = min(cdi_ml_min * dt_min, max(0.0, blood_volume - minimum_blood_volume))
        if cdi_out_ml > 0.0:
            model.fluids.lose_free_water_urine(cdi_out_ml, solute_fraction=0.20)
            plasma_volume = max(1e-6, blood_volume - rbc_ml)
            model.crystalloid.central_ml *= max(0.0, 1.0 - cdi_out_ml / plasma_volume)
            blood_volume -= cdi_out_ml
            model.total_urine_out_ml += cdi_out_ml
    if anaph_sev <= 0.0 and model._anaphylaxis_leak_ml > 0.0:
        model._anaphylaxis_leak_ml = 0.0
    if (leak_rate_per_s > 0.0 or anaph_leak_rate_per_s > 0.0) and circulation > 0.0:
        # Capillary leak occurs across perfused patient microvasculature, not circuit tubing/reservoir.
        patient_bv = max(0.0, blood_volume - ext_vol)
        sepsis_leak_ml = (
            patient_bv * -math.expm1(-leak_rate_per_s * circulation * sub_dt)
            if leak_rate_per_s > 0.0
            else 0.0
        )
        anaph_leak_ml = 0.0
        if anaph_leak_rate_per_s > 0.0 and anaph_sev > 0.0:
            # Fisher 1986 inferred ~35% BV plasma escape within 10-15 min; taper
            # toward an asymptotic cap (40% BV0) as interstitial pressure rises.
            anaph_cap_ml = cfg.anaphylaxis_leak_cap_fraction * model.blood_volume_0
            anaph_headroom = max(0.0, anaph_cap_ml - model._anaphylaxis_leak_ml)
            if anaph_headroom > 0.0:
                cap_taper = clamp01(anaph_headroom / max(1.0, 0.12 * model.blood_volume_0))
                eff_anaph_rate = anaph_leak_rate_per_s * cap_taper
                anaph_leak_ml = min(
                    anaph_headroom,
                    patient_bv * -math.expm1(-eff_anaph_rate * circulation * sub_dt),
                )
        leak_ml = sepsis_leak_ml + anaph_leak_ml
        available = max(0.0, blood_volume - minimum_blood_volume)
        actual_leak = min(leak_ml, available)
        if actual_leak > 0:
            if leak_ml > 0.0 and anaph_leak_ml > 0.0:
                model._anaphylaxis_leak_ml += actual_leak * (anaph_leak_ml / leak_ml)
            model.fluids.shift_water(-actual_leak, protein_fraction=1.0)
            active_plasma = max(1e-6, blood_volume - rbc_ml)
            model.crystalloid.central_ml *= max(0.0, 1.0 - actual_leak / active_plasma)
            blood_volume -= actual_leak
            model.total_third_space_ml += actual_leak
            model._protein_third_space_ml += actual_leak
            model.capillary_protein_leak_ml += actual_leak
    if model.total_third_space_ml > 0 and cfg.third_space_refill_tau_hr > 0 and circulation > 0.0:
        intravascular_excess = (blood_volume - circ_ext_vol) - model.blood_volume_0
        shortfall = cfg.interstitial_refill_fraction * (
            intravascular_excess + model.total_third_space_ml
        ) - intravascular_excess
        frac = -math.expm1(-sub_dt * circulation / (cfg.third_space_refill_tau_hr * 3600.0))
        refill_ml = min(model.total_third_space_ml, shortfall * frac)
        if refill_ml > 0:
            prot_frac = clamp01(model._protein_third_space_ml / model.total_third_space_ml)
            prot_refill = refill_ml * prot_frac
            if model.capillary_protein_leak_ml > 0.0 and model._protein_third_space_ml > 1e-6:
                leak_refill = prot_refill * clamp01(
                    model.capillary_protein_leak_ml / model._protein_third_space_ml
                )
                model.capillary_protein_leak_ml = max(0.0, model.capillary_protein_leak_ml - leak_refill)
            model.fluids.shift_water(refill_ml, protein_fraction=prot_frac)
            model._protein_third_space_ml = max(0.0, model._protein_third_space_ml - prot_refill)
            model.total_third_space_ml -= refill_ml
            blood_volume += refill_ml

    vol_deficit_ml = model.blood_volume_0 - (blood_volume - circ_ext_vol)
    inflam_leak_keep = clamp01(1.0 - max(sepsis_sev, anaph_sev) / 0.15)
    if cfg.vol_clearance is None and inflam_leak_keep > 0.0 and vol_deficit_ml > 50.0 and circulation > 0.0:
        # Falling capillary hydrostatic pressure recruits protein-free interstitial
        # water (Starling transcapillary refill, ~200-270 mL/h peak) while perfusing;
        # expanded interstitium (e.g. during osmotic diuresis) equilibrates across
        # capillaries faster via raised interstitial pressure and plasma oncotic rise.
        interstitial_avail_ml = max(0.0, (model.fluids.interstitial_l - 6.0) * 1000.0)
        refill_drive = (
            clamp01((vol_deficit_ml - 50.0) / 950.0)
            * (0.45 + 0.55 * clamp01((85.0 - map_prev) / 35.0))
            * circulation
        )
        initial_isf_l = model.fluids.initial_ecf_l - model.fluids.initial_plasma_l
        isf_excess_ml = max(0.0, (model.fluids.interstitial_l - initial_isf_l) * 1000.0)
        excess_rate_ml_min = 0.015 * isf_excess_ml * circulation
        autotransfusion_ml = min(
            interstitial_avail_ml,
            vol_deficit_ml * 0.65,
            (4.5 * refill_drive + excess_rate_ml_min) * inflam_leak_keep * dt_min,
        )
        if autotransfusion_ml > 0.0:
            model.fluids.shift_water(autotransfusion_ml)
            blood_volume += autotransfusion_ml

    # Lung water filters from blood above the Starling/oncotic LAP threshold and
    # returns over hours; hypoalbuminemia (<34 g/L) lowers colloid osmotic pressure
    # and inflammatory states (sepsis/anaphylaxis) increase alveolar-capillary permeability.
    eff_lap = model._effective_lap_tm()
    plasma_alb_g_l = (
        model.fluids.plasma_albumin_g_l if model.fluids.active_plasma_l > 0.0 else 42.0
    )
    oncotic_drop = min(8.0, 0.28 * max(0.0, 34.0 - plasma_alb_g_l)) if plasma_alb_g_l < 34.0 else 0.0
    inflam = max(sepsis_sev, 0.7 * anaph_sev)
    eff_threshold = max(8.0, model._lung_water_threshold - oncotic_drop - 5.0 * inflam)
    if eff_lap > eff_threshold or inflam > 0.0 or toxic_lung_water_ml_min > 0.0:
        lap_excess = max(0.0, eff_lap - eff_threshold)
        eff_lap_excess = lap_excess + 0.14 * max(0.0, lap_excess - 6.0) ** 2
        pulm_flow = co_prev if pulmonary_flow_prev is None else pulmonary_flow_prev
        pulm_flow_gate = clamp01(pulm_flow / max(0.3, 0.20 * base_co))
        perm_filtration_rate = 0.004 * model._pbw * inflam * max(0.0, eff_lap - 8.0) * pulm_flow_gate
        toxic_filtration_rate = max(0.0, toxic_lung_water_ml_min) * pulm_flow_gate
        max_lung_water_ml = 28.0 * model._pbw
        filtration_ml = min(
            (
                cfg.lung_water_filtration * model._pbw * eff_lap_excess * pulm_flow_gate
                + perm_filtration_rate
                + toxic_filtration_rate
            )
            * dt_min,
            max(0.0, blood_volume - minimum_blood_volume),
            max(0.0, max_lung_water_ml - model.lung_water_ml),
        )
    else:
        filtration_ml = 0.0
    evlw_clearance_speedup = 1.0
    if loop_out_ml > 0.0 and model.lung_water_ml > 0.0:
        # Furosemide lowers hydrostatic LAP below the Starling threshold and concentrates
        # plasma oncotic pressure, accelerating EVLW clearance (Biddle and Yu 1979;
        # Schuster 1984; Wickerts 1991).
        lap_unload_drive = clamp01((eff_threshold - eff_lap) / 10.0)
        diuresis_drive = clamp01(loop_ml_min / 6.0)
        oncotic_boost = 1.0 + 0.45 * clamp01((plasma_alb_g_l - 40.0) / 8.0)
        evlw_clearance_speedup = 1.0 + 5.5 * diuresis_drive * (0.35 + 0.65 * lap_unload_drive) * oncotic_boost
    lung_clearance_ml = (
        model.lung_water_ml * -math.expm1(
            -sub_dt * circulation * evlw_clearance_speedup / (cfg.lung_water_clearance_tau_hr * 3600.0)
        )
        if model.lung_water_ml > 0.0 and circulation > 0.0
        else 0.0
    )
    if filtration_ml > 0.0 or lung_clearance_ml > 0.0:
        model.lung_water_ml += filtration_ml - lung_clearance_ml
        model.fluids.shift_water(lung_clearance_ml - filtration_ml)
        if filtration_ml > 0.0:
            active_plasma = max(1e-6, blood_volume - rbc_ml)
            model.crystalloid.central_ml *= max(0.0, 1.0 - filtration_ml / active_plasma)
        blood_volume += lung_clearance_ml - filtration_ml
    model.blood_volume = max(BLOOD_VOLUME_MIN, blood_volume)
    model._update_hb_conc(commit_arterial=False)
