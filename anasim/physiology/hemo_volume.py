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


def _cop_mmhg(albumin_g_l: float) -> float:
    """Landis-Pappenheimer colloid osmotic pressure (mmHg) from albumin concentration (g/L)."""
    c = max(0.0, albumin_g_l) / 6.0  # g/dL total protein equivalent (albumin ~60% of TP)
    return 2.1 * c + 0.16 * c * c + 0.009 * c * c * c


_COP_P0_MMHG = _cop_mmhg(42.0)
_COP_I0_MMHG = _cop_mmhg(14.0)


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
            blood_ret = 1.0 if retention_fraction is None else clamp01(retention_fraction)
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

        # Only net volume expansion above baseline blood volume (plus unstressed
        # vasodilatory refill occupying expanded venous capacitance) drives transient
        # hypervolemic tde_sv; deficit replacement already restores preload via
        # Guyton venous return without double-counting stroke volume.
        vasodil_unstressed = model._vasodil_unstressed_ml
        excess_ml = max(0.0, model.blood_volume - max(bv_before, model.blood_volume_0 + vasodil_unstressed))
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


def vasodil_refill_target_ml(
    model: HemodynamicModel,
    map_mmhg: float,
    ga_gate: float,
    plasma_alb_g_l: float,
    vol_deficit_ml: float,
) -> tuple[float, float]:
    """Return (pressure_target_ml, inward_target_ml) for reversible GA vasodilatory plasma refill."""
    cfg = model.config
    hypovol_keep = clamp01(1.0 - max(0.0, vol_deficit_ml) / 350.0)
    venous_keep = clamp01(1.0 - max(0.0, model._last_rap - (cfg.rap_baseline + 5.0)) / 5.0)
    oncotic_keep = clamp01((plasma_alb_g_l - 18.0) / 8.0)
    map_drop = max(0.0, model.patient.baseline_map - map_mmhg)
    pv0_ml = model.fluids.initial_plasma_l * 1000.0
    refill_frac = max(
        0.0,
        min(
            cfg.vasodil_refill_max_pv_fraction,
            cfg.vasodil_refill_pv_per_mmhg * map_drop,
        ),
    )
    pressure_target_ml = ga_gate * pv0_ml * refill_frac * venous_keep * oncotic_keep
    return pressure_target_ml, pressure_target_ml * hypovol_keep


def _deduct_urine(
    model: HemodynamicModel,
    blood_volume: float,
    rbc_ml: float,
    out_ml: float,
    lose_fn,
) -> float:
    lose_fn(out_ml)
    plasma_vol = max(1e-6, blood_volume - rbc_ml)
    model.crystalloid.central_ml *= max(0.0, 1.0 - out_ml / plasma_vol)
    model.total_urine_out_ml += out_ml
    return blood_volume - out_ml


def _deduct_free_water_urine(
    model: HemodynamicModel,
    blood_volume: float,
    rbc_ml: float,
    out_ml: float,
    solute_fraction: float,
) -> float:
    model.fluids.lose_free_water_urine(out_ml, solute_fraction=solute_fraction)
    plasma_vol = max(1e-6, blood_volume - rbc_ml)
    model.crystalloid.central_ml *= max(0.0, 1.0 - out_ml / plasma_vol)
    model.total_urine_out_ml += out_ml
    return blood_volume - out_ml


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
    furo_venous_eff: float = 0.0,
    toxic_lung_water_ml_min: float = 0.0,
    cv_symp_depth: float = 0.0,
) -> None:
    """Advance crystalloid kinetics, urine, capillary leak, refill, and lung water."""
    cfg = model.config
    fluids = model.fluids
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
        fluids.shift_water(fluid_shift)
    if fluid_sequestration != 0.0:
        model.total_third_space_ml += fluid_sequestration
    # On open-reservoir CPB, drained blood in the venous reservoir remains part of
    # the active systemic pool rather than hemorrhagic loss, while fixed circuit
    # tubing prime sits outside patient circulating volume.
    circ_ext_vol = (
        max(0.0, ext_vol - model._cpb_reservoir_ml) if model._cpb_open_drainage else ext_vol
    )
    bv0_safe = max(1.0, model.blood_volume_0)
    vasodil_unstressed_ml = model._vasodil_unstressed_ml
    ref_bv = model.blood_volume_0 + vasodil_unstressed_ml
    initial_isf_l = max(1.0, fluids.initial_ecf_l - fluids.initial_plasma_l)
    if cfg.vol_clearance is not None:
        urine_ml_min = max(0.0, float(cfg.vol_clearance))
    else:
        vol_excess_r = max(0.0, (model.blood_volume - circ_ext_vol - ref_bv) / bv0_safe)
        hypervol_diuresis = 1.0 + 1.8 * clamp01((vol_excess_r - 0.12) / 0.25)
        urine_ml_min = cfg.uop_ml_kg_hr * fluids.lean_mass_kg / 60.0 * hypervol_diuresis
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
        fluids.lose_urine(total_urine_step)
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
        vol_ex = max(0.0, (blood_volume - circ_ext_vol - ref_bv) / bv0_safe)
        ecf_def = max(
            0.0,
            (fluids.initial_ecf_l - fluids.ecf_l) / max(1.0, fluids.initial_ecf_l),
        )
        alb_now = model.effective_protein_albumin_g_l if fluids.active_plasma_l > 0.0 else 42.0
        eff_depl = max(vol_def, ecf_def)
        onc_brake = 1.0 - 0.25 * clamp01((alb_now - 43.0) / 8.0)
        sys_isf_l = model.systemic_interstitial_l
        isf_ex_frac = max(0.0, (sys_isf_l - initial_isf_l) / initial_isf_l)
        vol_mod = (
            (1.0 - 0.65 * clamp01((eff_depl - 0.025) / 0.115))
            * onc_brake
            * (1.0 + 0.30 * clamp01(max(vol_ex, isf_ex_frac) / 0.15))
        )
        loop_ml_min = (
            cfg.furosemide_emax_uop_ml_min
            * (fluids.lean_mass_kg / 70.0)
            * er_hill
            * nephron_cap
            * hf_scale
            * vol_mod
            * clamp01(circulation / 0.05)
        )
        loop_out_ml = min(loop_ml_min * dt_min, max(0.0, blood_volume - minimum_blood_volume))
        if loop_out_ml > 0.0:
            blood_volume = _deduct_urine(model, blood_volume, rbc_ml, loop_out_ml, fluids.lose_loop_diuretic_urine)
    vaso_adh_keep: float | None = None
    # Meyfroidt 2019: brain death causes central diabetes insipidus (hypotonic polyuria
    # >2.5-3 mL/kg/h raising serum Na+) reversible with exogenous vasopressin/DDAVP.
    if model._brainstem_viability < 0.25 and cfg.vol_clearance is None and circulation > 0.0:
        cdi_drive = clamp01((0.25 - model._brainstem_viability) / 0.25)
        vaso_adh_keep = 1.0 - hill_function(model._last_ce_vaso, 12.0, 1.5)
        cdi_ml_min = (
            (3.2 * fluids.lean_mass_kg / 60.0)
            * cdi_drive
            * vaso_adh_keep
            * renal_factor
        )
        cdi_out_ml = min(cdi_ml_min * dt_min, max(0.0, blood_volume - minimum_blood_volume))
        if cdi_out_ml > 0.0:
            blood_volume = _deduct_free_water_urine(model, blood_volume, rbc_ml, cdi_out_ml, 0.20)
    # Concentration-dependent alpha-2 aquaresis via AVP suppression (human CABG RCTs:
    # Jalonen 1997 +46% intraop UOP; Leino 2011 +74% 0-4 h UOP at 0.6 ng/mL with mild Na+
    # rise; Balkanay 2015 no UOP effect at low ICU doses; canine AVP drop in Villela 2005).
    if (
        model._last_ce_dex_cv > 0.0
        and model._brainstem_viability > 0.0
        and cfg.vol_clearance is None
        and circulation > 0.0
    ):
        if vaso_adh_keep is None:
            vaso_adh_keep = 1.0 - hill_function(model._last_ce_vaso, 12.0, 1.5)
        dex_vol_keep = clamp01(1.0 - model._volume_deficit_fraction / 0.15)
        dex_uop_ml_min = (
            1.05
            * (fluids.lean_mass_kg / 70.0)
            * hill_function(model._last_ce_dex_cv, 0.55, 1.8)
            * vaso_adh_keep
            * renal_factor
            * dex_vol_keep
            * clamp01(model._brainstem_viability)
            * clamp01(circulation / 0.05)
        )
        dex_out_ml = min(dex_uop_ml_min * dt_min, max(0.0, blood_volume - minimum_blood_volume))
        if dex_out_ml > 0.0:
            blood_volume = _deduct_free_water_urine(model, blood_volume, rbc_ml, dex_out_ml, 0.35)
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
            fluids.shift_water(-actual_leak, protein_fraction=1.0)
            active_plasma = max(1e-6, blood_volume - rbc_ml)
            plasma_keep = max(0.0, 1.0 - actual_leak / active_plasma)
            model.crystalloid.central_ml *= plasma_keep
            blood_volume -= actual_leak
            model.total_third_space_ml += actual_leak
            model._protein_third_space_ml += actual_leak
            model.capillary_protein_leak_ml += actual_leak
    if model.total_third_space_ml > 0 and cfg.third_space_refill_tau_hr > 0 and circulation > 0.0:
        intravascular_excess = (blood_volume - circ_ext_vol) - ref_bv
        shortfall = cfg.interstitial_refill_fraction * (
            intravascular_excess + model.total_third_space_ml
        ) - intravascular_excess
        frac = -math.expm1(-sub_dt * circulation / (cfg.third_space_refill_tau_hr * 3600.0))
        isf_avail_ml = max(0.0, (fluids.interstitial_l - 1e-3) * 1000.0)
        refill_ml = min(model.total_third_space_ml, shortfall * frac, isf_avail_ml)
        if refill_ml > 0:
            prot_frac = clamp01(model._protein_third_space_ml / model.total_third_space_ml)
            prot_refill = refill_ml * prot_frac
            if model.capillary_protein_leak_ml > 0.0 and model._protein_third_space_ml > 1e-6:
                leak_refill = prot_refill * clamp01(
                    model.capillary_protein_leak_ml / model._protein_third_space_ml
                )
                model.capillary_protein_leak_ml = max(0.0, model.capillary_protein_leak_ml - leak_refill)
            fluids.shift_water(refill_ml, protein_fraction=prot_frac)
            model._protein_third_space_ml = max(0.0, model._protein_third_space_ml - prot_refill)
            model.total_third_space_ml -= refill_ml
            blood_volume += refill_ml

    vol_deficit_ml = ref_bv - (blood_volume - circ_ext_vol)
    inflam_leak_keep = clamp01(1.0 - max(sepsis_sev, anaph_sev) / 0.15)
    furo_veno = clamp01(furo_venous_eff) if math.isfinite(furo_venous_eff) else 0.0
    delivered_loop_ml_min = (loop_out_ml / dt_min) if (loop_out_ml > 0.0 and dt_min > 0.0) else 0.0
    furo_active = clamp01(max(furo_veno, delivered_loop_ml_min / 6.0))
    active_pl = fluids.active_plasma_l
    plasma_alb_g_l = fluids.plasma_albumin_g_l if active_pl > 0.0 else 42.0
    if (
        cfg.vol_clearance is None
        and inflam_leak_keep > 0.0
        and circulation > 0.0
        and (vol_deficit_ml > 50.0 or furo_active > 0.0)
    ):
        sys_isf_l = model.systemic_interstitial_l
        interstitial_avail_ml = max(0.0, (sys_isf_l - 6.0) * 1000.0)
        isf_excess_ml = max(0.0, (sys_isf_l - initial_isf_l) * 1000.0)
        isf_frac = (sys_isf_l - initial_isf_l) / initial_isf_l
        size_scale = fluids.lean_mass_kg / 70.0
        hemo_rate_ml_min = 0.0
        starling_rate_2a = 0.0
        excess_isf_rate = 0.0
        if vol_deficit_ml > 50.0:
            alb_p = model.effective_protein_albumin_g_l if active_pl > 0.0 else 42.0
            # Falling capillary hydrostatic pressure recruits protein-free interstitial
            # water (Starling transcapillary refill, ~200-270 mL/h peak) while perfusing;
            # expanded interstitium equilibrates back continuously above the 50 mL threshold.
            refill_drive = (
                clamp01((vol_deficit_ml - 50.0) / 950.0)
                * (0.45 + 0.55 * clamp01((85.0 - map_prev) / 35.0))
                * circulation
            )
            hemo_rate_ml_min = 4.5 * refill_drive
            excess_isf_rate = (
                0.015 * isf_excess_ml * circulation * clamp01((vol_deficit_ml - 50.0) / 50.0)
            )
            if alb_p > cfg.starling_alb_threshold_g_l:
                # Protein-free hemoconcentration raises plasma colloid osmotic pressure
                # against steep non-linear interstitial compliance (Baylis and De Beer 1981;
                # Perhonen 2001; Zdolsek 2012; Ogawa 2013; Aronson 2022; Noddeland 2025).
                alb_i = fluids.interstitial_albumin_g / max(1e-6, sys_isf_l)
                d_cop_p = _cop_mmhg(alb_p) - _COP_P0_MMHG
                d_cop_i = _cop_mmhg(alb_i) - _COP_I0_MMHG
                d_pi = (
                    26.0 * isf_frac
                    if isf_frac < 0.0
                    else 5.5 * (1.0 - math.exp(-isf_frac / 0.12))
                )
                pv_def_frac = max(
                    0.0,
                    (
                        fluids.initial_plasma_l
                        - (active_pl - vasodil_unstressed_ml / 1000.0)
                    )
                    / max(1e-6, fluids.initial_plasma_l),
                )
                d_pc = -(10.0 * pv_def_frac + 1.5 * furo_veno)
                net_starling = max(
                    0.0,
                    cfg.starling_sigma * (d_cop_p - d_cop_i)
                    - d_pc
                    + d_pi
                    - cfg.starling_glycocalyx_margin_mmhg,
                )
                alb_gate = clamp01((alb_p - cfg.starling_alb_threshold_g_l) / 0.5)
                def_gate = clamp01((vol_deficit_ml - 50.0) / 25.0)
                starling_rate_2a = (
                    min(
                        cfg.starling_refill_cap_ml_min * size_scale,
                        cfg.starling_refill_kf_ml_min_mmhg * size_scale * net_starling,
                    )
                    * alb_gate
                    * def_gate
                    * circulation
                )
        edema_rate_ml_min = 0.0
        if furo_active > 0.0 and isf_excess_ml > 20.0:
            # Venodilation and diuretic unloading mobilize congested interstitial edema
            # even before plasma falls below BV0 (Schuster 1984; Marenzi 2001; Miller and Mullan 2014; Miller 2021).
            d_pi_edema = 4.5 * (1.0 - math.exp(-max(0.0, isf_frac) / 0.12))
            rap_excess = max(0.0, model._last_rap - cfg.rap_baseline)
            lap_excess_tm = max(0.0, model._effective_lap_tm() - model._lung_water_threshold)
            bv_ex_frac = (blood_volume - circ_ext_vol - ref_bv) / bv0_safe
            d_pc_edema = (
                1.0 * rap_excess
                + 0.35 * lap_excess_tm
                + 95.0 * max(0.0, bv_ex_frac)
                - 12.0 * max(0.0, -bv_ex_frac)
                - 2.4 * furo_active
            )
            edema_mmhg = max(0.0, d_pi_edema - d_pc_edema - cfg.starling_glycocalyx_margin_mmhg)
            edema_gate = clamp01((isf_excess_ml - 20.0) / 40.0)
            edema_rate_ml_min = (
                min(
                    cfg.starling_refill_cap_ml_min * size_scale,
                    cfg.starling_edema_kf_ml_min_mmhg * size_scale * edema_mmhg,
                )
                * furo_active
                * edema_gate
                * circulation
            )
        deficit_cap_ml = max(0.0, vol_deficit_ml) * 0.65
        hemo_base_ml = min(
            interstitial_avail_ml,
            deficit_cap_ml,
            hemo_rate_ml_min * inflam_leak_keep * dt_min,
        )
        deficit_starling_ml = min(
            interstitial_avail_ml,
            deficit_cap_ml,
            (hemo_rate_ml_min + starling_rate_2a + excess_isf_rate) * inflam_leak_keep * dt_min,
        )
        edema_refill_ml = min(
            interstitial_avail_ml,
            isf_excess_ml,
            edema_rate_ml_min * inflam_leak_keep * dt_min,
        )
        autotransfusion_ml = min(
            interstitial_avail_ml,
            max(deficit_starling_ml, min(interstitial_avail_ml, hemo_base_ml + edema_refill_ml)),
        )
        if autotransfusion_ml > 0.0:
            fluids.shift_water(autotransfusion_ml)
            blood_volume += autotransfusion_ml
            active_pl = fluids.active_plasma_l
            plasma_alb_g_l = fluids.plasma_albumin_g_l if active_pl > 0.0 else 42.0
            if isf_excess_ml > 0.0:
                cryst_i = max(0.0, model.crystalloid.interstitial_ml)
                non_prot_third = max(0.0, model.total_third_space_ml - model._protein_third_space_ml)
                tracked_isf = cryst_i + non_prot_third
                if tracked_isf > 1e-9:
                    from_tracked = min(autotransfusion_ml, isf_excess_ml, tracked_isf)
                    cryst_share = cryst_i / tracked_isf
                    model.crystalloid.interstitial_ml = max(0.0, cryst_i - from_tracked * cryst_share)
                    model.total_third_space_ml = max(
                        model._protein_third_space_ml,
                        model.total_third_space_ml - from_tracked * (1.0 - cryst_share),
                    )

    # Reversible GA-gated vasodilatory transcapillary plasma refill: when general
    # anesthesia lowers arterial pressure below awake baseline, falling capillary
    # hydrostatic pressure recruits protein-free interstitial water reversibly into
    # the expanded venous capacitance bed. Preserves strict mass-tag accounting:
    # `_vasodil_refill_ml` is held invariant during bleed/capillary-leak so venous
    # capacitance expansion does not shrink into phantom stressed preload during
    # matched hemorrhage/transfusion, is only decremented by actual `water_out`
    # under GA (or decayed smoothly toward `excess_above_bv0` during emergence),
    # is frozen during inflammatory leak, open CPB drainage, and CPR, and caps
    # outward water export to intravascular excess above BV0 so pressor rescue or
    # emergence during hemorrhage never dumps plasma out of a hypovolemic patient.
    ga_gate_now = clamp01(cv_symp_depth / 0.25)
    model._vasodil_ga_gate = ga_gate_now
    inflam_active = anaph_sev > 0.0 or sepsis_sev > 0.0
    vasodil_water_shift_ml = 0.0
    if (
        cfg.vol_clearance is None
        and cfg.vasodil_refill_pv_per_mmhg > 0.0
        and circulation > 0.0
        and sub_dt > 0.0
        and not inflam_active
        and not model._cpb_open_drainage
        and not model._compressions
        and (cv_symp_depth > 0.0 or model._vasodil_refill_ml > 0.0)
    ):
        pressure_target_ml, inward_target_ml = vasodil_refill_target_ml(
            model, map_prev, ga_gate_now, plasma_alb_g_l, vol_deficit_ml,
        )
        interstitial_avail_ml = max(0.0, (model.systemic_interstitial_l - 6.0) * 1000.0)
        if inward_target_ml > model._vasodil_refill_ml:
            alpha_in = -math.expm1(
                -sub_dt * circulation / max(1.0, cfg.vasodil_refill_tau_in_s)
            )
            delta_in = min(
                (inward_target_ml - model._vasodil_refill_ml) * alpha_in,
                interstitial_avail_ml,
            )
            if delta_in > 0.0:
                model._vasodil_refill_ml += delta_in
                blood_volume += delta_in
                vasodil_water_shift_ml = delta_in
        elif pressure_target_ml < model._vasodil_refill_ml:
            alpha_out = -math.expm1(
                -sub_dt * circulation / max(1.0, cfg.vasodil_refill_tau_out_s)
            )
            raw_out = min(
                model._vasodil_refill_ml,
                (model._vasodil_refill_ml - pressure_target_ml) * alpha_out,
            )
            excess_above_bv0 = max(0.0, (blood_volume - circ_ext_vol) - model.blood_volume_0)
            water_out = min(
                raw_out,
                excess_above_bv0,
                max(0.0, blood_volume - minimum_blood_volume),
            )
            if water_out > 0.0:
                model._vasodil_refill_ml = max(0.0, model._vasodil_refill_ml - water_out)
                blood_volume -= water_out
                vasodil_water_shift_ml = -water_out
            # During emergence (ga_gate < 1), any remaining refill tag above actual
            # intravascular excess reflects volume already consumed by urine/fluid loss
            # rather than excess vasodilatory plasma; decay the tag smoothly toward
            # excess_above_bv0 without exporting water below BV0 (zero under GA where ga_gate == 1).
            if ga_gate_now < 1.0 and model._vasodil_refill_ml > excess_above_bv0:
                tag_decay = (model._vasodil_refill_ml - excess_above_bv0) * alpha_out * (1.0 - ga_gate_now)
                model._vasodil_refill_ml = max(excess_above_bv0, model._vasodil_refill_ml - tag_decay)

    # Lung water filters from blood above the Starling/oncotic LAP threshold and
    # returns over hours; hypoalbuminemia (<34 g/L) lowers colloid osmotic pressure
    # and inflammatory states (sepsis/anaphylaxis) increase alveolar-capillary permeability.
    if vasodil_water_shift_ml != 0.0:
        # Defer shift_water so consecutive protein_fraction==0.0 shifts (vasodil refill + lung water)
        # combine into one call when no unmixed pools or boundary clamps apply.
        can_defer_vasodil = (
            not fluids._has_strong_ion_unmixed()
            and fluids.calcium_unmixed_mmol <= 0.0
            and fluids.plasma_l > 0.1
            and fluids.ecf_l - fluids.plasma_l > 0.1
        )
        if can_defer_vasodil:
            est_pl = fluids.plasma_l + vasodil_water_shift_ml / 1000.0
            plasma_alb_g_l = fluids.active_plasma_albumin_g / (est_pl if est_pl > 1e-3 else 1e-3)
        else:
            fluids.shift_water(vasodil_water_shift_ml, protein_fraction=0.0)
            vasodil_water_shift_ml = 0.0
            plasma_alb_g_l = fluids.plasma_albumin_g_l if fluids.active_plasma_l > 0.0 else 42.0
    eff_lap = model._effective_lap_tm()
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
    if (delivered_loop_ml_min > 0.0 or furo_veno > 0.0) and model.lung_water_ml > 0.0:
        # Furosemide lowers hydrostatic LAP below the Starling threshold and concentrates
        # plasma oncotic pressure, accelerating EVLW clearance even when diuresis is
        # blunted in CKD (Biddle and Yu 1979; Schuster 1984; canine edema in Wickerts 1991).
        lap_unload_drive = clamp01((eff_threshold - eff_lap) / 10.0)
        diuresis_drive = clamp01(max(delivered_loop_ml_min / 6.0, 0.45 * furo_veno))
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
        lung_shift_ml = lung_clearance_ml - filtration_ml
        combined_shift_ml = vasodil_water_shift_ml + lung_shift_ml
        if combined_shift_ml != 0.0:
            fluids.shift_water(combined_shift_ml, protein_fraction=0.0)
        if filtration_ml > 0.0:
            active_plasma = max(1e-6, blood_volume - rbc_ml)
            model.crystalloid.central_ml *= max(0.0, 1.0 - filtration_ml / active_plasma)
        blood_volume += lung_shift_ml
    elif vasodil_water_shift_ml != 0.0:
        fluids.shift_water(vasodil_water_shift_ml, protein_fraction=0.0)
    model.blood_volume = max(BLOOD_VOLUME_MIN, blood_volume)
    model._update_hb_conc(commit_arterial=False)
