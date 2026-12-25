"""Gas transport among pulmonary, arterial, and venous blood and two tissue groups.

Blood flow carries CO2, O2, and buffer base and conserves each. The tissue
groups hold calibrated effective CO2 capacities reduced from Magor-Elliott 2021
and exchange with blood along the local CO2 dissociation slope.
"""

import math
from typing import NamedTuple

from anasim.patient.domain import finite_number

from .blood_chemistry import (
    MOLAR_GAS_VOLUME_STPD_L_MMOL,
    BloodChemistry,
    extracellular_contents,
)
from .plasma_buffers import PlasmaBuffers

CO2_L_PER_MMOL = MOLAR_GAS_VOLUME_STPD_L_MMOL


class TransportPlan(NamedTuple):
    """End-of-step concentrations as affine functions of pulmonary blood content."""

    arterial_base: float
    arterial_gain: float
    venous_base: float
    venous_gain: float
    tissue_bases: tuple[float, ...] = ()
    tissue_gains: tuple[float, ...] = ()
    partition_volumes: tuple[float, ...] = ()
    tissue_offsets: tuple[float, ...] = ()

    def blood(self, pulmonary: float) -> tuple[float, float]:
        return self.arterial_base + self.arterial_gain * pulmonary, self.venous_base + self.venous_gain * pulmonary


class GasTransport:
    """Blood concentrations, tissue amounts, and extracellular buffer stores."""

    PERFUSION = (0.68, 0.32)
    METABOLISM = (0.65, 0.35)
    EFFECTIVE_STORE_FRACTION = 0.5

    def __init__(self, weight: float, blood_volume_l: float, *,
                 extracellular_volume_l: float | None = None,
                 extracellular_buffers: PlasmaBuffers | None = None):
        weight = finite_number("weight", weight)
        blood_volume_l = finite_number("blood_volume_l", blood_volume_l)
        if weight <= 0.0:
            raise ValueError("Blood gas transport requires a positive weight")
        if blood_volume_l <= 0.0:
            raise ValueError("Blood gas transport requires a positive blood volume")
        capillary_fraction = 0.070 * weight / 70.0 / blood_volume_l
        if not math.isfinite(capillary_fraction) or capillary_fraction >= 0.8:
            raise ValueError("Blood volume is too small for pulmonary and arterial pools")
        if extracellular_volume_l is None:
            ecv = 2.0 * blood_volume_l
            if not math.isfinite(ecv):
                raise ValueError("Blood gas transport requires a finite extracellular volume")
        else:
            ecv = finite_number("extracellular_volume_l", extracellular_volume_l)
            if ecv <= 0.0:
                raise ValueError("Blood gas transport requires a positive extracellular volume")
        self.capillary_fraction = capillary_fraction
        self._blood_volume = 0.0
        self.resize_blood(blood_volume_l)
        # Normal pulmonary capillary volume is about 60-75 mL. The arterial
        # share is a reduced-compartment assumption. Without a fluid balance, the
        # extracellular pool is plasma-equivalent fluid at twice the blood volume (Wooten 2003).
        self.extracellular_volume = ecv
        scale = weight / 70.0 * self.EFFECTIVE_STORE_FRACTION
        gross_capacities = (0.01748986 * scale, 0.10237336 * scale)
        total_gross = sum(gross_capacities)
        if total_gross <= 0.0 or not math.isfinite(total_gross):
            raise ValueError("Blood gas transport requires a positive tissue CO2 budget")
        carbon, _, base_ph, base_co2 = extracellular_contents(7.4, 40.0, extracellular_buffers)
        carbon_ph = math.log(10.0) * base_co2 * 40.0
        extracellular_capacity = self.extracellular_volume * CO2_L_PER_MMOL * (
            carbon / 40.0 - carbon_ph * base_co2 / base_ph)
        # The tissue budget already includes extracellular CO2, so subtract
        # the explicit pool's reference capacity.
        remaining = 1.0 - extracellular_capacity / total_gross
        if not math.isfinite(remaining) or remaining <= 0.0:
            raise ValueError("Extracellular CO2 capacity exceeds the effective tissue budget")
        self.capacities = tuple(capacity * remaining / CO2_L_PER_MMOL for capacity in gross_capacities)
        self.co2 = [0.0, 0.0, 0.0]  # mmol/L blood, pulmonary/arterial/venous.
        self.oxygen = [0.0, 0.0, 0.0]  # STPD L/L blood.
        self.base = [0.0, 0.0, 0.0]  # mEq/L blood.
        self.hb = [0.0, 0.0, 0.0]  # g/dL total hemoglobin per blood pool.
        self.tissue_co2 = [0.0, 0.0]  # mmol.
        self._tissue_ph = [7.36, 7.36]
        self._tissue_warm: list[tuple[float, float, float, float, float] | None] = [None, None]
        self.extracellular_co2 = 0.0  # mmol.
        self.extracellular_base = 0.0  # mEq.
        self.produced_l = self.exhaled_l = self.consumed_o2_l = self.oxygen_from_air_l = 0.0
        self.oxygen_from_ecmo_l = 0.0
        self.co2_removed_ecmo_l = 0.0

    def reset_counters(self, *, include_ecmo: bool = False) -> None:
        """Zero cumulative gas conservation counters after hidden equilibration or preroll."""
        self.produced_l = 0.0
        self.exhaled_l = 0.0
        self.consumed_o2_l = 0.0
        self.oxygen_from_air_l = 0.0
        if include_ecmo:
            self.oxygen_from_ecmo_l = 0.0
            self.co2_removed_ecmo_l = 0.0

    def resize_blood(self, volume: float) -> None:
        volume = finite_number("blood_volume_l", volume)
        if volume <= 0.0:
            raise ValueError("Blood gas transport requires a positive blood volume")
        pulmonary = self.capillary_fraction * volume
        arterial = 0.2 * volume
        venous = volume - pulmonary - arterial
        if not math.isfinite(venous) or venous <= 0.0:
            raise ValueError("Blood gas transport requires a positive blood volume")
        target = (pulmonary, arterial, venous)
        if volume == self._blood_volume and getattr(self, "volumes", None) == target:
            return
        self._blood_volume = volume
        self.volumes = target

    def set_volumes(self, pulmonary: float, arterial: float, venous: float) -> None:
        pulmonary = finite_number("pulmonary", pulmonary)
        arterial = finite_number("arterial", arterial)
        venous = finite_number("venous", venous)
        if pulmonary <= 0.0 or arterial <= 0.0 or venous <= 0.0:
            raise ValueError("Blood gas transport requires positive pool volumes")
        total = pulmonary + arterial + venous
        if not math.isfinite(total):
            raise ValueError("Blood gas transport requires finite total pool volume")
        self._blood_volume = total
        self.volumes = (pulmonary, arterial, venous)

    def blood_amount(self, concentrations: list[float]) -> float:
        """Amount in the three blood pools at the given concentrations per liter."""
        pulmonary, arterial, venous = self.volumes
        return pulmonary * concentrations[0] + arterial * concentrations[1] + venous * concentrations[2]

    @property
    def blood_volume(self) -> float:
        return self._blood_volume

    @property
    def tissue_co2_l(self) -> float:
        return sum(self.tissue_co2) * CO2_L_PER_MMOL

    @property
    def co2_l(self) -> float:
        return (self.blood_amount(self.co2) + sum(self.tissue_co2) + self.extracellular_co2) * CO2_L_PER_MMOL

    @property
    def oxygen_l(self) -> float:
        return self.blood_amount(self.oxygen)

    @property
    def base_meq(self) -> float:
        return self.blood_amount(self.base) + self.extracellular_base

    def seed_tissues(self, arterial_co2: float, cardiac_output: float, production_l_min: float,
                     chemistry: BloodChemistry, saturation: float) -> None:
        production = production_l_min / CO2_L_PER_MMOL
        base_cap = self.base[1]
        for index, (capacity, flow, metabolism) in enumerate(zip(
            self.capacities, self.PERFUSION, self.METABOLISM, strict=True,
        )):
            fluid = chemistry.solve_contents(
                arterial_co2 + production * metabolism / (cardiac_output * flow),
                base_cap, saturation, 46.0, 7.36,
            )
            self.tissue_co2[index] = capacity * fluid.pco2
            self._tissue_ph[index] = fluid.blood.ph
            inv_bph = 1.0 / fluid.blood.base_ph
            self._tissue_warm[index] = (
                fluid.blood.ph,
                fluid.pco2,
                base_cap,
                -fluid.blood.base_co2 * inv_bph,
                inv_bph,
            )

    def _plan(
        self,
        values: list[float],
        flow: float,
        shunt: float,
        source: float,
        relations: tuple[tuple[float, float], ...] = (),
        *,
        pulmonary_flow: float | None = None,
        arterial_source: float = 0.0,
    ) -> TransportPlan:
        _, va, vv = self.volumes
        cp, ca, cv = values
        pulm_total = flow if pulmonary_flow is None else min(flow, max(0.0, pulmonary_flow))
        pulmonary = pulm_total * (1.0 - shunt)
        # Parallel arterial pump flow bypasses the native lung alongside native shunt,
        # so pulmonary + bypass == flow identically and blood advection conserves mass.
        bypass = flow - pulmonary
        rhs_a = va * ca + pulmonary * (cp - ca) + bypass * (cv - ca) + arterial_source
        if not relations:
            if flow == 0.0 and source == 0.0 and arterial_source == 0.0:
                return TransportPlan(ca, 0.0, cv, 0.0)
            denom_v = vv + flow
            av = (vv * cv + flow * (ca - cv) + source) / denom_v
            bv = flow / denom_v
            denominator = va + flow - bypass * bv
            aa = (rhs_a + bypass * av) / denominator
            ba = pulmonary / denominator
            return TransportPlan(aa, ba, av + bv * aa, bv * ba)
        amount0, amount1 = self.tissue_co2
        cap0, cap1 = self.capacities
        (content0, slope0), (content1, slope1) = relations
        frac0, frac1 = self.PERFUSION
        met0, met1 = self.METABOLISM
        vol0 = cap0 / slope0
        off0 = content0 - slope0 * amount0 / cap0
        ex0 = flow * frac0
        inv_den0 = 1.0 / (vol0 + ex0)
        base0 = (amount0 + vol0 * off0 + ex0 * (ca - content0) + source * met0) * inv_den0
        gain0 = ex0 * inv_den0
        vol1 = cap1 / slope1
        off1 = content1 - slope1 * amount1 / cap1
        ex1 = flow * frac1
        inv_den1 = 1.0 / (vol1 + ex1)
        base1 = (amount1 + vol1 * off1 + ex1 * (ca - content1) + source * met1) * inv_den1
        gain1 = ex1 * inv_den1
        outgoing = frac0 * content0 + frac1 * content1
        venous_base = frac0 * base0 + frac1 * base1
        venous_gain = frac0 * gain0 + frac1 * gain1
        rhs_v = vv * cv + flow * (outgoing - cv)
        denom_v = vv + flow
        av = (rhs_v + flow * venous_base) / denom_v
        bv = flow * venous_gain / denom_v
        denominator = va + flow - bypass * bv
        aa = (rhs_a + bypass * av) / denominator
        ba = pulmonary / denominator
        return TransportPlan(
            aa, ba, av + bv * aa, bv * ba,
            (base0, base1), (gain0, gain1), (vol0, vol1), (off0, off1),
        )

    @staticmethod
    def _solve_tissue_blood(
        chemistry: BloodChemistry,
        pco2: float,
        saturation: float,
        base_val: float,
        ph_guess: float,
        warm: tuple[float, float, float, float, float] | None,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Solve tissue-capillary pH at fixed PCO2 and buffer base, clamped to [5.0, 10.0].

        Returns (total_co2, base_ph, base_co2, content_ph, content_co2, ph_ch, new_ph).
        """
        eval_fn = chemistry._evaluate_newton
        ph_cur = ph_guess
        if warm is not None and warm[0] == ph_cur:
            ph_pred = ph_cur + warm[3] * (pco2 - warm[1]) + warm[4] * (base_val - warm[2])
            ph_cur = 5.0 if ph_pred < 5.0 else (10.0 if ph_pred > 10.0 else ph_pred)
        total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, _ = eval_fn(ph_cur, pco2, saturation)
        ph_ch = (base_val - buffer_base) / base_ph
        if abs(ph_ch) > 1e-5:
            ph_cur = 5.0 if ph_cur + ph_ch < 5.0 else (10.0 if ph_cur + ph_ch > 10.0 else ph_cur + ph_ch)
            total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, _ = eval_fn(ph_cur, pco2, saturation)
            ph_ch = (base_val - buffer_base) / base_ph
            if abs(ph_ch) > 1e-5:
                if ph_ch > 0.0:
                    if ph_cur < 10.0:
                        hi = eval_fn(10.0, pco2, saturation)
                    else:
                        hi = (total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, 0.0)
                    if base_val >= hi[1]:
                        total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, _ = hi
                        ph_cur = 10.0
                    else:
                        next_ph = 5.0 if ph_cur + ph_ch < 5.0 else (10.0 if ph_cur + ph_ch > 10.0 else ph_cur + ph_ch)
                        blood = chemistry.solve(pco2, saturation, base_val, next_ph)
                        total_co2, base_ph, base_co2 = blood.total_co2, blood.base_ph, blood.base_co2
                        content_ph, content_co2, ph_cur = blood.content_ph, blood.content_co2, blood.ph
                else:
                    if ph_cur > 5.0:
                        lo = eval_fn(5.0, pco2, saturation)
                    else:
                        lo = (total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, 0.0)
                    if base_val <= lo[1]:
                        total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, _ = lo
                        ph_cur = 5.0
                    else:
                        next_ph = 5.0 if ph_cur + ph_ch < 5.0 else (10.0 if ph_cur + ph_ch > 10.0 else ph_cur + ph_ch)
                        blood = chemistry.solve(pco2, saturation, base_val, next_ph)
                        total_co2, base_ph, base_co2 = blood.total_co2, blood.base_ph, blood.base_co2
                        content_ph, content_co2, ph_cur = blood.content_ph, blood.content_co2, blood.ph
                ph_ch = 0.0
        new_ph = 5.0 if ph_cur + ph_ch < 5.0 else (10.0 if ph_cur + ph_ch > 10.0 else ph_cur + ph_ch)
        return total_co2, base_ph, base_co2, content_ph, content_co2, ph_ch, new_ph

    def prepare(
        self,
        seconds: float,
        cardiac_output: float,
        shunt: float,
        production_l_min: float,
        consumption_l_min: float,
        chemistry: BloodChemistry,
        saturation: float,
        *,
        pulmonary_co: float | None = None,
        art_co2_delta: float = 0.0,
        art_o2_delta: float = 0.0,
    ) -> tuple[TransportPlan, TransportPlan, float]:
        """Crank-Nicolson advection, coupled to the pulmonary gas equilibrium."""
        sec = seconds if (math.isfinite(seconds) and seconds > 0.0) else 0.0
        minutes = sec / 60.0
        co_safe = cardiac_output if (math.isfinite(cardiac_output) and cardiac_output > 0.0) else 0.0
        flow = co_safe * minutes * 0.5
        if pulmonary_co is None:
            pulm_half = None
        else:
            pco_safe = pulmonary_co if (math.isfinite(pulmonary_co) and pulmonary_co > 0.0) else 0.0
            pulm_half = min(flow, pco_safe * minutes * 0.5)
        shunt = 0.0 if (math.isnan(shunt) or shunt <= 0.0) else (0.99 if shunt >= 0.99 else shunt)
        saturation = 0.0 if (math.isnan(saturation) or saturation <= 0.0) else (1.0 if saturation >= 1.0 else saturation)
        if not math.isfinite(production_l_min):
            production_l_min = 0.0
        if not math.isfinite(consumption_l_min):
            consumption_l_min = 0.0
        if not math.isfinite(art_co2_delta):
            art_co2_delta = 0.0
        if not math.isfinite(art_o2_delta):
            art_o2_delta = 0.0
        # Blood perfusing systemic tissue capillaries enters with arterial buffer base;
        # downstream IV base enters the venous pool after capillary exchange.
        base_cap = self.base[1]
        t_co2 = self.tissue_co2
        caps = self.capacities
        t_ph = self._tissue_ph
        t_warm = self._tissue_warm

        pco2_0 = max(1e-4, t_co2[0] / caps[0])
        t_co2_0, bph_0, bco2_0, cph_0, cco2_0, ph_ch0, new_ph0 = self._solve_tissue_blood(
            chemistry, pco2_0, saturation, base_cap, t_ph[0], t_warm[0],
        )
        t_ph[0] = new_ph0
        inv_bph0 = 1.0 / bph_0
        t_warm[0] = (new_ph0, pco2_0, base_cap, -bco2_0 * inv_bph0, inv_bph0)
        rel0 = (
            t_co2_0 + cph_0 * ph_ch0,
            max(1e-6, cco2_0 - cph_0 * bco2_0 * inv_bph0),
        )

        pco2_1 = max(1e-4, t_co2[1] / caps[1])
        t_co2_1, bph_1, bco2_1, cph_1, cco2_1, ph_ch1, new_ph1 = self._solve_tissue_blood(
            chemistry, pco2_1, saturation, base_cap, t_ph[1], t_warm[1],
        )
        t_ph[1] = new_ph1
        inv_bph1 = 1.0 / bph_1
        t_warm[1] = (new_ph1, pco2_1, base_cap, -bco2_1 * inv_bph1, inv_bph1)
        rel1 = (
            t_co2_1 + cph_1 * ph_ch1,
            max(1e-6, cco2_1 - cph_1 * bco2_1 * inv_bph1),
        )

        carbon = self._plan(
            self.co2, flow, shunt, production_l_min * minutes / CO2_L_PER_MMOL, (rel0, rel1),
            pulmonary_flow=pulm_half, arterial_source=art_co2_delta,
        )
        vp, va, vv = self.volumes
        pulm_total = flow if pulm_half is None else pulm_half
        pulmonary = pulm_total * (1.0 - shunt)
        bypass = flow - pulmonary
        o2_source = -consumption_l_min * minutes
        op, oa, ov = self.oxygen
        if flow == 0.0 and o2_source == 0.0 and art_o2_delta == 0.0:
            oxygen = TransportPlan(oa, 0.0, ov, 0.0)
        else:
            inv_denom_v = 1.0 / (vv + flow)
            bv = flow * inv_denom_v
            inv_denom = 1.0 / (va + flow - bypass * bv)
            ba = pulmonary * inv_denom
            venous_gain = bv * ba
            rhs_oa = va * oa + pulmonary * (op - oa) + bypass * (ov - oa) + art_o2_delta
            av_o = (vv * ov + flow * (oa - ov) + o2_source) * inv_denom_v
            aa_o = (rhs_oa + bypass * av_o) * inv_denom
            oxygen = TransportPlan(aa_o, ba, av_o + bv * aa_o, venous_gain)
            if flow > 0.0:
                b = self.base
                bp, ba0, bv0 = b[0], b[1], b[2]
                advect_base = bp != ba0 or ba0 != bv0
                h = self.hb
                hp0, ha0, hv0 = h[0], h[1], h[2]
                advect_hb = (hp0 != ha0 or ha0 != hv0) and (hp0 > 0.0 or ha0 > 0.0 or hv0 > 0.0)
                if advect_base or advect_hb:
                    inv_cp_denom = 1.0 / (vp + pulmonary * (1.0 - venous_gain))
                    if advect_base:
                        rhs_ba = va * ba0 + pulmonary * (bp - ba0) + bypass * (bv0 - ba0)
                        av_b = (vv * bv0 + flow * (ba0 - bv0)) * inv_denom_v
                        aa_b = (rhs_ba + bypass * av_b) * inv_denom
                        vb_b = av_b + bv * aa_b
                        cp = (vp * bp + pulmonary * (bv0 - bp + vb_b)) * inv_cp_denom
                        b[0] = cp
                        b[1] = aa_b + ba * cp
                        b[2] = vb_b + venous_gain * cp
                    if advect_hb:
                        rhs_ha = va * ha0 + pulmonary * (hp0 - ha0) + bypass * (hv0 - ha0)
                        av_h = (vv * hv0 + flow * (ha0 - hv0)) * inv_denom_v
                        aa_h = (rhs_ha + bypass * av_h) * inv_denom
                        vb_h = av_h + bv * aa_h
                        hp = (vp * hp0 + pulmonary * (hv0 - hp0 + vb_h)) * inv_cp_denom
                        h[0] = hp
                        h[1] = aa_h + ba * hp
                        h[2] = vb_h + venous_gain * hp
        return carbon, oxygen, pulmonary

    def oxygen_blood(
        self,
        pulmonary_content: float,
        plan: TransportPlan,
        flow: float,
        shunt: float,
        *,
        pulmonary_flow: float | None = None,
        art_o2_delta: float = 0.0,
    ) -> tuple[float, float, float]:
        """Arterial/venous O2 and venous derivative, limited by available O2."""
        arterial, venous = plan.blood(pulmonary_content)
        if venous >= 0.0:
            return arterial, venous, plan.venous_gain
        _, va, _ = self.volumes
        cp, ca, cv = self.oxygen
        safe_flow = flow if (math.isfinite(flow) and flow > 0.0) else 0.0
        safe_shunt = 0.0 if (math.isnan(shunt) or shunt <= 0.0) else (0.99 if shunt >= 0.99 else float(shunt))
        pulm_total = safe_flow if pulmonary_flow is None else min(safe_flow, max(0.0, pulmonary_flow if math.isfinite(pulmonary_flow) else 0.0))
        pulmonary = pulm_total * (1.0 - safe_shunt)
        bypass = safe_flow - pulmonary
        rhs_a = va * ca + pulmonary * (cp - ca) + bypass * (cv - ca) + (art_o2_delta if math.isfinite(art_o2_delta) else 0.0)
        return max(0.0, (rhs_a + pulmonary * pulmonary_content) / (va + safe_flow)), 0.0, 0.0

    def finish(
        self,
        pulmonary_co2: float,
        pulmonary_o2: float,
        carbon: TransportPlan,
        oxygen: TransportPlan,
        seconds: float,
        cardiac_output: float,
        shunt: float,
        production_l_min: float,
        *,
        pulmonary_co: float | None = None,
        vv_pulm_co2_delta: float = 0.0,
        vv_pulm_o2_delta: float = 0.0,
        art_co2_delta: float = 0.0,
        art_o2_delta: float = 0.0,
    ) -> tuple[float, float]:
        """Commit amounts and return O2 uptake and CO2 delivery at the lung."""
        minutes = (seconds if (math.isfinite(seconds) and seconds > 0.0) else 0.0) / 60.0
        safe_co = cardiac_output if (math.isfinite(cardiac_output) and cardiac_output > 0.0) else 0.0
        safe_shunt = 0.0 if (math.isnan(shunt) or shunt <= 0.0) else (0.99 if shunt >= 0.99 else float(shunt))
        flow = safe_co * minutes / 2.0
        pulm_half = (
            None
            if pulmonary_co is None
            else min(flow, (pulmonary_co if (math.isfinite(pulmonary_co) and pulmonary_co > 0.0) else 0.0) * minutes / 2.0)
        )
        pulm_total = flow if pulm_half is None else pulm_half
        pulmonary = pulm_total * (1.0 - safe_shunt)
        vp, va, vv = self.volumes
        old_cp, _, old_cv = self.co2
        arterial_co2, venous_co2 = carbon.blood(pulmonary_co2)
        delivered_co2 = (
            pulmonary * (old_cv + venous_co2 - old_cp - pulmonary_co2)
            + vv_pulm_co2_delta
            - vp * (pulmonary_co2 - old_cp)
        ) * CO2_L_PER_MMOL
        old_cp, old_ca, old_cv = self.oxygen
        arterial_o2, venous_o2, _ = self.oxygen_blood(
            pulmonary_o2, oxygen, flow, shunt, pulmonary_flow=pulm_half, art_o2_delta=art_o2_delta,
        )
        uptake_o2 = (
            vp * (pulmonary_o2 - old_cp)
            - pulmonary * (old_cv + venous_o2 - old_cp - pulmonary_o2)
            - vv_pulm_o2_delta
        )
        ecmo_o2_total = vv_pulm_o2_delta + art_o2_delta
        ecmo_co2_removed_l = -(vv_pulm_co2_delta + art_co2_delta) * CO2_L_PER_MMOL
        used_o2 = (
            va * (old_ca - arterial_o2)
            + vv * (old_cv - venous_o2)
            + uptake_o2
            + ecmo_o2_total
            - vp * (pulmonary_o2 - old_cp)
        )
        c = self.co2
        c[0] = pulmonary_co2
        c[1] = arterial_co2
        c[2] = venous_co2
        o = self.oxygen
        o[0] = pulmonary_o2
        o[1] = arterial_o2
        o[2] = venous_o2
        pv0, pv1 = carbon.partition_volumes
        tb0, tb1 = carbon.tissue_bases
        tg0, tg1 = carbon.tissue_gains
        to0, to1 = carbon.tissue_offsets
        tc = self.tissue_co2
        caps = self.capacities
        t0 = pv0 * (tb0 + tg0 * arterial_co2 - to0)
        t0_min = 1e-3 * caps[0]
        tc[0] = t0 if t0 >= t0_min else t0_min
        t1 = pv1 * (tb1 + tg1 * arterial_co2 - to1)
        t1_min = 1e-3 * caps[1]
        tc[1] = t1 if t1 >= t1_min else t1_min
        self.produced_l += production_l_min * minutes
        self.consumed_o2_l += max(0.0, used_o2)
        self.oxygen_from_ecmo_l += ecmo_o2_total
        self.co2_removed_ecmo_l += ecmo_co2_removed_l
        return uptake_o2, delivered_co2
