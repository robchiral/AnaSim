from __future__ import annotations

import math

import numpy as np

from anasim.core.numerics import expm
from anasim.core.utils import (
    clamp,
    clamp01,
    clamp_finite,
    fill_response_rows,
    hill_function,
    saturate_nonneg,
)
from anasim.patient.patient import Patient
from anasim.patient.pk_models import (
    MammillaryPK,
    _pregnancy_v1,
    renal_capacity_scaling,
    rocuronium_adjusted_weight,
)

MW_ROCURONIUM = 609.7
MW_SUGAMMADEX = 2178.0

# Kleijn 2011 integrated rocuronium-sugammadex model (446 subjects).
# Complexation in plasma: Kd 0.0559 umol/L (in vitro), dissociation exp(-3.38) /min.
SUGAMMADEX_KD_UM = 0.0559
SUGAMMADEX_K2_PER_MIN = math.exp(-3.38)
SUGAMMADEX_K1_PER_UM_MIN = SUGAMMADEX_K2_PER_MIN / SUGAMMADEX_KD_UM
# Adductor pollicis TOF ratio and T1 twitch height (mg/L).
# Prejunctional TOF fade uses Kleijn 2011 equilibration (ke0 0.134/min), while
# postjunctional T1 twitch height equilibrates faster (ke0 0.22/min), reproducing
# onset-vs-recovery fade hysteresis and spontaneous recovery across Carroll 1998
# Tables 2-4, Lowry 1998 Table 3, Kim 2012 Table 2, Jeong 2003 Table 2, Şahin
# 2019 Table 2, Schmartz 2021, and Lee 2016 Table 4.
ROCURONIUM_TOF_EC50 = 0.93  # mg/L
ROCURONIUM_TOF_HILL = 6.6
ROCURONIUM_T1_EC50 = 1.08  # mg/L
ROCURONIUM_T1_HILL = 5.8
# Sub-paralyzing competitive nondepolarizing occupancy right-shifts Phase I
# succinylcholine EC50 with parallel Hill slope (Szalados 1990 measured a
# 1.81 ± 0.24 SEM ED50 shift after 0.05 mg/kg d-tubocurarine, extended to
# rocuronium; Kim 2014 measured progressive onset delay with priming).
SUX_ROCURONIUM_ANTAGONISM = 2.6
# Phase II succinylcholine fade-to-twitch coupling exponent.
TOF_FADE_EXPONENT = 1.5
# Neuromuscular-junction volatile equilibration half-times (min):
# Suzuki 2000 showed 30 min of 1.7% end-tidal sevoflurane is required for stable
# vecuronium potentiation (extended to rocuronium; ~82% equilibrated at t1/2 = 12 min;
# Lowry 1998; Lee 2016), whereas low-solubility N2O equilibrates rapidly (~0.5 min).
NMJ_SEVO_EQUIL_HALF_TIME_MIN = 12.0
NMJ_N2O_EQUIL_HALF_TIME_MIN = 0.5

# Competitive anticholinesterase reversal (neostigmine, ng/mL; cisatracurium data in
# Kirkegaard 2002 extended to rocuronium; Cronnelly 1979; Kaufhold 2016; Schaller 2010;
# Herbstreit 2010): saturable rightward shift of rocuronium EC50 creates a pharmacological
# ceiling at deep block, while unopposed neostigmine after full recovery mildly impairs
# genioglossus/pharyngeal dilator tone.
NEOSTIGMINE_REVERSAL_C50 = 26.0  # ng/mL at NMJ effect site
NEOSTIGMINE_REVERSAL_GAMMA = 1.6
NEOSTIGMINE_EC50_MAX_SHIFT = 0.85  # Up to 1.85x rightward shift of rocuronium EC50


def _hill_survive(x: float, ec50: float, gamma: float) -> float:
    """Overflow-safe 1 / (1 + (max(0, x) / ec50)^gamma) in [0, 1]."""
    if not math.isfinite(x):
        return 0.0 if x > 0.0 else 1.0
    if x <= 0.0:
        return 1.0
    return 1.0 - hill_function(x, ec50, gamma)


def succinylcholine_twitch_fraction(
    ce: float,
    *,
    central: bool = False,
    roc_ce: float = 0.0,
    roc_ec50: float = ROCURONIUM_T1_EC50,
) -> float:
    """Phase I twitch height, calibrated to Kopman 2003 Table 2 (mcg/mL).

    A twofold central EC50 calibrates earlier diaphragm/larynx recovery
    (Dhonneur 1999). Competitive nondepolarizing occupancy right-shifts
    succinylcholine EC50 with parallel Hill slope (Szalados 1990; Kim 2014).
    Phase I suppresses all four twitches without fade.
    """
    ec50 = 0.84 * (2.0 if central else 1.0)
    if roc_ce > 0.0 and roc_ec50 > 0.0 and math.isfinite(roc_ec50):
        if math.isinf(roc_ce):
            return 0.0 if (math.isinf(ce) and ce > 0.0) else 1.0
        ec50 *= 1.0 + SUX_ROCURONIUM_ANTAGONISM * (roc_ce / roc_ec50)
    return _hill_survive(ce, ec50, 4.0)


def succinylcholine_laryngeal_spasm_factor(
    ce_central: float,
    *,
    roc_ce: float = 0.0,
    roc_ec50: float = 1.6,
) -> float:
    """Residual laryngeal adductor spasm strength (0-1) under succinylcholine.

    Sub-intubating IV doses (0.1-0.3 mg/kg; Chung and Rowbottom 1993) relax glottic spasm
    without paralyzing the diaphragm; competitive nondepolarizing occupancy right-shifts
    succinylcholine EC50 consistently with succinylcholine_twitch_fraction().
    """
    ec50 = 0.55
    if roc_ce > 0.0 and roc_ec50 > 0.0 and math.isfinite(roc_ec50):
        if math.isinf(roc_ce):
            return 0.0 if (math.isinf(ce_central) and ce_central > 0.0) else 1.0
        ec50 *= 1.0 + SUX_ROCURONIUM_ANTAGONISM * (roc_ce / roc_ec50)
    return _hill_survive(ce_central, ec50, 2.2)


def succinylcholine_phase2_tof_fraction(phase2_exposure: float) -> float:
    """Phase II fade (TOF fraction 0-1) from cumulative succinylcholine exposure.

    Single intubating doses (<=1.5 mg/kg; exposure < 32 mcg*min/mL) remain pure
    Phase I (TOF 100%); cumulative 3-5 mg/kg produces Phase II fade with
    TOF <= 0.30 (Lee 1975).
    """
    if not math.isfinite(phase2_exposure):
        return 0.0 if phase2_exposure > 0.0 else 1.0
    excess = phase2_exposure - 32.0
    if excess <= 0.0:
        return 1.0
    return _hill_survive(excess, 20.0, 2.2)


def magnesium_muscle_strength(eff_magnesium_mmol_l: float) -> float:
    """Direct presynaptic neuromuscular strength (0-1) under hypermagnesemia (Lu and Nightingale 2000).

    Patellar reflexes disappear at 3.5-5.0 mmol/L and respiratory paralysis
    develops at 5.0-6.5 mmol/L; normal and therapeutic levels (<= 3.8 mmol/L)
    preserve full unassisted muscle strength.
    """
    if eff_magnesium_mmol_l <= 3.8:
        return 1.0
    frac = clamp01((eff_magnesium_mmol_l - 3.8) / 3.0)
    return 1.0 - frac * frac * (3.0 - 2.0 * frac)


def _sugammadex_pk(patient: Patient) -> MammillaryPK:
    """Kleijn 2011 sugammadex PK (umol, umol/L); the complex shares it.

    Clearance follows creatinine clearance; the effect site is unused.
    """
    w = patient.weight
    size = w / 70.0
    # Kleijn's linear covariate on weight/70 has a quadratic peak near 178.5 kg;
    # hold the peak above that weight so V1 does not shrink at high body mass.
    w_v1 = min(w, (1.0 + 0.00354 * 74.5) / (2.0 * 0.00354))
    crcl = patient.creatinine_clearance()
    _, renal_fraction = renal_capacity_scaling(patient, 0.95)
    return MammillaryPK(
        v1=_pregnancy_v1(patient, 4.42 * (w_v1 / 70.0) * (1.0 - 0.00354 * (w_v1 - 74.5))),
        cl1=0.093 * (2.0 * crcl / (crcl + 119.0)) ** 1.29 * (1.0 + 0.00378 * (w - 74.5)),
        v2=6.35 * size * math.exp(-0.00305 * (crcl - 119.0)),
        cl2=0.206 * size**0.75,
        ke0=1.0,
        renal_fraction=renal_fraction,
        cl1_co_exponent=0.0,
        distribution_co_exponent=0.0,
    )


class TOFModel:
    """Train-of-four response to rocuronium and sugammadex reversal (Kleijn 2011).

    Rocuronium PK holds free drug. Sugammadex binds it in plasma at finite
    rates; the complex shares sugammadex clearance. Free plasma sugammadex
    increases effect-site efflux and controls reversal speed. Kleijn's efflux
    rate is empirical; binding within the neuromuscular junction is unmodeled.
    """

    def __init__(self, patient: Patient):
        size = rocuronium_adjusted_weight(patient) / 70.0
        self.ke0 = 0.134 * size**-0.25  # /min
        self.ks = math.exp(-3.43) * size**-0.25  # /min per umol/L free sugammadex
        # Sevoflurane potentiates TOF fade more strongly (Kleijn 2011: -39.5% EC50)
        # than T1 twitch height (Lowry 1998 Table 2: -22.4% ED50 at ~0.85-0.95 MAC;
        # prolonged T1/PTC recovery in Jeong 2003 and Şahin 2019), while keeping
        # bolus onset and effect-site equilibration rate unchanged (Lowry 1998; Lee 2016).
        self.sevo_ec50_reduction = 0.395
        self.sevo_t1_ec50_reduction = 0.26
        # Calibrated nitrous oxide EC50 multiplier at 1 MAC (70% N2O = 0.67 MAC
        # lowered vecuronium ED50 13% in Fiset 1991).
        self.f_n2o = 0.81
        # Postjunctional T1 twitch receptors equilibrate faster (ke0 0.22/min)
        # than prejunctional TOF-fade receptors (Kleijn 2011: 0.134/min), producing
        # less fade during bolus onset than during recovery (Carroll 1998 Tables 2-3).
        self.t1_ke0_ratio = 0.22 / 0.134
        # Central muscle equilibration (applied to diaphragm and larynx) uses
        # Plaud 1995 laryngeal adductor vs adductor pollicis t1/2 ke0 (2.7 vs 4.4 min).
        self.central_ke0_ratio = 4.4 / 2.7
        self.patient = patient
        self.sugammadex = _sugammadex_pk(self.patient)
        self.complex = _sugammadex_pk(self.patient)
        self.reset()

    @property
    def ce(self) -> float:
        return self._ce

    @ce.setter
    def ce(self, value: float) -> None:
        val = float(value)
        self._ce = val
        self.ce_t1 = val

    def reset(self) -> None:
        self.sugammadex.reset()
        self.complex.reset()
        # Rocuronium (mg/L) at adductor pollicis prejunctional (TOF), postjunctional
        # (T1), and central effect sites, plus perijunctional buffer and continuous
        # rebound activation for sub-therapeutic sugammadex rebound (Eleveld 2007).
        self._ce = self.ce_t1 = self.ce_central = 0.0
        self._ce_peri = 0.0
        self._rebound_drive = 0.0
        self.neostigmine_ce = 0.0
        self.effective_magnesium_mmol_l = 0.8
        self._temp_c = self.patient.baseline_temp
        self.nmj_mac_sevo = 0.0
        self.nmj_mac_n2o = 0.0
        self._pot_cache_key: tuple[float, float, float, float, float] | None = None
        self._pot_cache_vals: tuple[float, float] = (1.0, 1.0)

    def seed_volatile_equilibration(self, mac_sevo: float = 0.0, mac_n2o: float = 0.0) -> None:
        """Initialize equilibrated NMJ volatile exposure (e.g., steady-state anesthesia)."""
        self.nmj_mac_sevo = saturate_nonneg(float(mac_sevo), 100.0)
        self.nmj_mac_n2o = saturate_nonneg(float(mac_n2o), 100.0)

    def step_volatile_equilibration(
        self,
        dt_sec: float,
        mac_sevo: float = 0.0,
        mac_n2o: float = 0.0,
        *,
        circulation: float = 1.0,
    ) -> None:
        """Advance first-order blood-to-NMJ volatile equilibration (vecuronium data in Suzuki 2000 extended to rocuronium; Lowry 1998)."""
        if mac_sevo == self.nmj_mac_sevo and mac_n2o == self.nmj_mac_n2o:
            return
        if not math.isfinite(dt_sec) or dt_sec <= 0.0:
            return
        circ = saturate_nonneg(float(circulation), 10.0)
        if circ <= 0.0:
            return
        sevo_in = saturate_nonneg(float(mac_sevo), 100.0)
        n2o_in = saturate_nonneg(float(mac_n2o), 100.0)
        if sevo_in == self.nmj_mac_sevo and n2o_in == self.nmj_mac_n2o:
            return
        dt_min = (dt_sec / 60.0) * circ
        if sevo_in != self.nmj_mac_sevo:
            self.nmj_mac_sevo = sevo_in + (self.nmj_mac_sevo - sevo_in) * math.exp(
                -(0.6931471805599453 / NMJ_SEVO_EQUIL_HALF_TIME_MIN) * dt_min
            )
        if n2o_in != self.nmj_mac_n2o:
            self.nmj_mac_n2o = n2o_in + (self.nmj_mac_n2o - n2o_in) * math.exp(
                -(0.6931471805599453 / NMJ_N2O_EQUIL_HALF_TIME_MIN) * dt_min
            )

    def update_hemodynamics(
        self, v_ratio: float, co_ratio: float, renal_perfusion: float,
        blood_volume_l: float | None = None, temp_c: float = 37.0,
    ) -> None:
        safe_temp = clamp_finite(float(temp_c), 18.0, 45.0, 37.0)
        self._temp_c = safe_temp
        sug, cplx = self.sugammadex, self.complex
        s_s, c_s = sug.state, cplx.state
        if not (s_s.c1 or s_s.ce or s_s.c2 or s_s.c3 or c_s.c1 or c_s.ce or c_s.c2 or c_s.c3):
            pending = sug._pending_hemo
            if (
                pending is not None
                and pending[0] == v_ratio
                and pending[1] == co_ratio
                and pending[2] == renal_perfusion
                and pending[3] == blood_volume_l
                and pending[4] == safe_temp
                and pending[5] is None
                and pending[6] is None
            ):
                cplx._pending_hemo = pending
            else:
                new_pending = (v_ratio, co_ratio, renal_perfusion, blood_volume_l, safe_temp, None, None)
                sug._pending_hemo = new_pending
                cplx._pending_hemo = new_pending
            return
        sug.update_hemodynamics(
            v_ratio, co_ratio, renal_perfusion, blood_volume_l=blood_volume_l, temp_c=safe_temp,
        )
        cplx.update_hemodynamics(
            v_ratio, co_ratio, renal_perfusion, blood_volume_l=blood_volume_l, temp_c=safe_temp,
        )

    def give_sugammadex(self, dose_mg: float) -> None:
        if not math.isfinite(dose_mg) or dose_mg <= 0.0:
            return
        self.sugammadex.state.c1 += dose_mg / MW_SUGAMMADEX * 1000.0 / self.sugammadex.v1

    def bound_rocuronium(self, roc_v1: float) -> float:
        """Plasma rocuronium held in the complex, mg/L on the rocuronium V1 basis."""
        c1 = self.complex.state.c1
        if c1 <= 0.0:
            return 0.0
        volume_scale = 1.0 if roc_v1 <= 0.0 else self.complex.v1 / roc_v1
        return c1 * volume_scale * MW_ROCURONIUM / 1000.0

    def _effective_ke0(self) -> float:
        # Extrapolated from vecuronium in Caldwell 2000 (34.0-38.0 °C): ke0 slows
        # ~10%/°C with core cooling (Q10 2.6) while neuromuscular C50 is unchanged.
        temp_ke0 = 2.6 ** ((clamp(self._temp_c, 18.0, 37.0) - 37.0) / 10.0) if self._temp_c < 37.0 else 1.0
        return self.ke0 * temp_ke0

    def simulate_decay(
        self, roc: MammillaryPK, *, max_seconds: int = 7200,
    ) -> float:
        """Minutes for adductor pollicis rocuronium to halve with infusions stopped.

        Hemodynamic covariates are held at their current values.
        """
        target = self.ce * 0.5
        if target <= 0.0:
            return 0.0
        if roc.circulation <= 0.0 or max_seconds <= 0:
            return max_seconds / 60.0
        ke0 = self._effective_ke0()
        delivery_time = roc.circulation / 60.0
        roc_n = 3 if roc.v3 > 0 else (2 if roc.v2 > 0 else 1)
        t_roc = expm(roc.get_ss_matrices()[0][:roc_n, :roc_n] / 60.0)
        x_roc = np.array([roc.state.c1, roc.state.c2, roc.state.c3][:roc_n], dtype=float)
        ce = self.ce

        sug, cplx = self.sugammadex, self.complex
        has_sug = (
            sug.state.c1 > 0.0
            or sug.state.c2 > 0.0
            or cplx.state.c1 > 0.0
            or cplx.state.c2 > 0.0
            or self._rebound_drive > 1e-6
        )
        if not has_sug:
            exp_ke0 = math.exp(-ke0 * delivery_time)
            transition = np.zeros((roc_n + 1, roc_n + 1))
            transition[:roc_n, :roc_n] = t_roc
            transition[-1, :roc_n] = (1.0 - exp_ke0) * t_roc[0]
            transition[-1, -1] = exp_ke0
            x = np.empty(roc_n + 1)
            x[:roc_n] = x_roc
            x[-1] = ce
            block = min(128, max_seconds)
            response = np.empty((block, roc_n + 1))
            fill_response_rows(response, transition, -1)
            advance = np.linalg.matrix_power(transition, block)
            for start in range(0, max_seconds, block):
                count = min(block, max_seconds - start)
                crossed = np.flatnonzero(response[:count] @ x <= target)
                if crossed.size:
                    return (start + int(crossed[0]) + 1) / 60.0
                x = advance @ x
            return max_seconds / 60.0

        prev_sug_circ, prev_cplx_circ = sug.circulation, cplx.circulation
        try:
            sug.circulation = roc.circulation
            cplx.circulation = roc.circulation
            t_sug = expm(sug.get_ss_matrices()[0][:2, :2] / 60.0)
            t_cplx = expm(cplx.get_ss_matrices()[0][:2, :2] / 60.0)
        finally:
            sug.circulation = prev_sug_circ
            cplx.circulation = prev_cplx_circ

        # Unpack small 2x2 / 3x3 transition matrices to scalar floats to avoid
        # per-second NumPy array allocations inside the binding loop.
        r1 = float(x_roc[0])
        r2 = float(x_roc[1]) if roc_n >= 2 else 0.0
        r3 = float(x_roc[2]) if roc_n == 3 else 0.0
        r00 = float(t_roc[0, 0])
        r01 = float(t_roc[0, 1]) if roc_n >= 2 else 0.0
        r02 = float(t_roc[0, 2]) if roc_n == 3 else 0.0
        r10 = float(t_roc[1, 0]) if roc_n >= 2 else 0.0
        r11 = float(t_roc[1, 1]) if roc_n >= 2 else 0.0
        r12 = float(t_roc[1, 2]) if roc_n == 3 else 0.0
        r20 = float(t_roc[2, 0]) if roc_n == 3 else 0.0
        r21 = float(t_roc[2, 1]) if roc_n == 3 else 0.0
        r22 = float(t_roc[2, 2]) if roc_n == 3 else 0.0

        s1, s2 = float(sug.state.c1), float(sug.state.c2)
        s00, s01 = float(t_sug[0, 0]), float(t_sug[0, 1])
        s10, s11 = float(t_sug[1, 0]), float(t_sug[1, 1])

        c1, c2 = float(cplx.state.c1), float(cplx.state.c2)
        c00, c01 = float(t_cplx[0, 0]), float(t_cplx[0, 1])
        c10, c11 = float(t_cplx[1, 0]), float(t_cplx[1, 1])

        v_roc, v_sug = roc.v1, sug.v1
        ce_peri = self._ce_peri
        rebound_drive = self._rebound_drive
        update_peri = roc_n >= 2
        for second in range(1, max_seconds + 1):
            if roc_n == 3:
                nr1 = r00 * r1 + r01 * r2 + r02 * r3
                nr2 = r10 * r1 + r11 * r2 + r12 * r3
                nr3 = r20 * r1 + r21 * r2 + r22 * r3
                r1, r2, r3 = nr1, nr2, nr3
            elif roc_n == 2:
                nr1 = r00 * r1 + r01 * r2
                nr2 = r10 * r1 + r11 * r2
                r1, r2 = nr1, nr2
            else:
                r1 = r00 * r1
            cp_before = r1
            if delivery_time > 0.0 and (s1 > 0.0 or c1 > 0.0):
                r1, s1, c1 = self._step_plasma_binding(
                    r1, s1, c1, v_roc, v_sug, delivery_time,
                )
            cp_after = r1
            if s1 > 0.0 or s2 > 0.0:
                s1, s2 = s00 * s1 + s01 * s2, s10 * s1 + s11 * s2
            if c1 > 0.0 or c2 > 0.0:
                c1, c2 = c00 * c1 + c01 * c2, c10 * c1 + c11 * c2
            removal = self._sugammadex_removal(s1)
            rebound_drive = self._step_rebound_drive(
                rebound_drive, cp_before, cp_after, removal, delivery_time,
            )
            ce_peri, back_flux, _ = self._step_peri_and_backflux(
                ce, ce_peri, r2, s1, delivery_time,
                rebound_drive=rebound_drive, update_peri=update_peri,
            )
            ce = self._effect_site(ce, r1, ke0, removal, delivery_time, back_flux=back_flux, peri_ce=ce_peri)
            if ce <= target:
                return second / 60.0
        return max_seconds / 60.0

    def _sugammadex_removal(self, s_c1: float) -> float:
        """Junctional rocuronium encapsulation rate (min^-1) for plasma sugammadex s_c1.

        Calibrated to Kleijn 2011 moderate/deep/immediate reversal, Pühringer 2008
        RSI dose-response (2-16 mg/kg at 3 min after 1.2 mg/kg rocuronium), and
        Eleveld 2007 sub-therapeutic rebound.
        """
        if not math.isfinite(s_c1) or s_c1 <= 0.0:
            return 0.0
        s = min(float(s_c1), 1e12)
        return (
            0.65 * self.ks * s * hill_function(s, 13.0, 2.0)
            + 0.10 * hill_function(s, 0.35, 1.0)
        )

    @staticmethod
    def _rebound_gate(s_c1: float) -> float:
        return _hill_survive(s_c1, 0.25, 2.0)

    @staticmethod
    def _unopposed_sux_mask(sux_ce: float) -> float:
        return 1.0 - clamp01((max(0.0, float(sux_ce)) - 0.01) / 0.09)

    @staticmethod
    def _step_rebound_drive(
        rebound_drive: float,
        cp_before: float,
        cp_after: float,
        removal: float,
        delivery_time: float,
    ) -> float:
        """Continuous sugammadex-clearance rebound activation (0-1); zero without active binding."""
        if delivery_time <= 0.0:
            return rebound_drive
        bind_imp = math.log(max(0.5, cp_before) / max(0.5, cp_after)) if cp_before > cp_after else 0.0
        clear_impulse = bind_imp + removal * delivery_time
        drive = min(1.0, rebound_drive * math.exp(-delivery_time / 12.0) + 1.5 * clear_impulse)
        return 0.0 if drive < 1e-9 else drive

    def _step_peri_and_backflux(
        self,
        ce: float,
        ce_peri: float,
        roc_c2: float,
        s_c1: float,
        delivery_time: float,
        *,
        rebound_drive: float,
        update_peri: bool = True,
    ) -> tuple[float, float, float]:
        """Advance the perijunctional rocuronium buffer and return (new_ce_peri, back_flux, gate)."""
        if update_peri and delivery_time > 0.0:
            if ce >= ce_peri:
                rate = 0.12 + 0.25 * self.ks * s_c1
                target = (0.12 * ce) / rate if rate > 0.0 else 0.0
                ce_peri = target + (ce_peri - target) * math.exp(-rate * delivery_time)
            else:
                spont_track = 0.10 * (1.0 - rebound_drive)
                decay_rate = 0.025 + spont_track + 0.25 * self.ks * s_c1
                target = (0.025 * min(ce, roc_c2) + spont_track * ce) / decay_rate
                ce_peri = target + (ce_peri - target) * math.exp(-decay_rate * delivery_time)
        gate = self._rebound_gate(s_c1)
        back_flux = 0.22 * rebound_drive * gate if (rebound_drive > 0.0 and ce_peri > ce) else 0.0
        return ce_peri, back_flux, gate

    def step_recovery(
        self,
        dt_sec: float,
        roc: MammillaryPK,
        mac_sevo: float = 0.0,
        mac_n2o: float = 0.0,
        *,
        neostigmine_ce: float | None = None,
    ) -> float:
        """Advance binding and the effect sites after the rocuronium PK step; return TOF %."""
        if neostigmine_ce is not None:
            neo_val = float(neostigmine_ce)
            if not math.isnan(neo_val):
                self.neostigmine_ce = saturate_nonneg(neo_val, 1e6)
        if not math.isfinite(dt_sec) or dt_sec <= 0.0:
            return self.compute_tof_from_ce(self.ce, mac_sevo, mac_n2o)
        sugammadex, complex_ = self.sugammadex, self.complex
        cp = roc.state.c1
        sug_active = sugammadex.state.c1 > 0.0 or sugammadex.state.c2 > 0.0
        cplx_active = complex_.state.c1 > 0.0 or complex_.state.c2 > 0.0
        if (
            cp == 0.0
            and self._ce == 0.0
            and self.ce_t1 == 0.0
            and self.ce_central == 0.0
            and self._rebound_drive == 0.0
            and not sug_active
            and not cplx_active
        ):
            if self.neostigmine_ce <= 1e-9:
                return 100.0
            return self.compute_tof_from_ce(0.0, mac_sevo, mac_n2o)
        dt_eff = min(dt_sec, 86400.0)
        dt_min = dt_eff / 60.0
        delivery_time = dt_min * roc.circulation
        cp_before = cp
        if delivery_time > 0.0 and (sugammadex.state.c1 > 0.0 or complex_.state.c1 > 0.0):
            self._bind_in_plasma(delivery_time, roc)
            cp = roc.state.c1
            sug_active = sug_active or sugammadex.state.c1 > 0.0
            cplx_active = cplx_active or complex_.state.c1 > 0.0
        cp_after = cp
        if sug_active:
            sugammadex.circulation = roc.circulation
            sugammadex.step(dt_eff, 0.0)
        if cplx_active:
            complex_.circulation = roc.circulation
            complex_.step(dt_eff, 0.0)

        ke0 = self._effective_ke0()
        s_c1 = sugammadex.state.c1
        # Rapid saturable junctional encapsulation plus sigmoidally gated Kleijn efflux
        # reproduces rapid partial reversal and redistribution rebound after
        # sub-therapeutic sugammadex doses (Eleveld 2007) while preserving
        # Kleijn 2011 2/4/16 mg/kg reversal times and dose-response monotonicity.
        removal = self._sugammadex_removal(s_c1)
        self._rebound_drive = self._step_rebound_drive(
            self._rebound_drive, cp_before, cp_after, removal, delivery_time,
        )
        self._ce_peri, back_flux, gate = self._step_peri_and_backflux(
            self._ce, self._ce_peri, roc.state.c2, s_c1, delivery_time,
            rebound_drive=self._rebound_drive,
        )
        self._ce = self._effect_site(
            self._ce, cp, ke0, removal, delivery_time, back_flux=back_flux, peri_ce=self._ce_peri,
        )
        t1_ratio = self.t1_ke0_ratio
        base_rebound = 0.22 * self._rebound_drive * gate
        t1_back = base_rebound * t1_ratio if (base_rebound > 0.0 and self._ce_peri > self.ce_t1) else 0.0
        self.ce_t1 = self._effect_site(
            self.ce_t1, cp, ke0 * t1_ratio, removal * t1_ratio, delivery_time,
            back_flux=t1_back, peri_ce=self._ce_peri,
        )
        ratio = self.central_ke0_ratio
        central_back = base_rebound * ratio if (base_rebound > 0.0 and self._ce_peri > self.ce_central) else 0.0
        self.ce_central = self._effect_site(
            self.ce_central, cp, ke0 * ratio, removal * ratio, delivery_time,
            back_flux=central_back, peri_ce=self._ce_peri,
        )
        return self.compute_tof_from_ce(self._ce, mac_sevo, mac_n2o)

    @staticmethod
    def _effect_site(
        ce: float, cp: float, ke0: float, removal: float, dt_min: float,
        *, back_flux: float = 0.0, peri_ce: float = 0.0,
    ) -> float:
        """Exact step of dCe/dt = ke0 (Cp - Ce) - removal Ce + back_flux (peri - Ce)."""
        rate = ke0 + removal + back_flux
        if rate <= 0.0:
            return ce
        target = (ke0 * cp + back_flux * peri_ce) / rate
        return target + (ce - target) * math.exp(-rate * dt_min)

    @staticmethod
    def _step_plasma_binding(
        r_c1: float, s_c1: float, c_c1: float, v_roc: float, v_sug: float, dt_min: float,
    ) -> tuple[float, float, float]:
        """Association k1 Croc Csug and dissociation k2 Ccplx in the sugammadex central volume."""
        to_um = 1000.0 / MW_ROCURONIUM
        fastest = SUGAMMADEX_K1_PER_UM_MIN * max(s_c1 * v_sug / v_roc, r_c1 * to_um) + SUGAMMADEX_K2_PER_MIN
        raw_steps = dt_min * fastest / 0.05
        if not math.isfinite(raw_steps) or raw_steps > 2000.0:
            # Reaction exceeds 100 relaxation time constants: solve exact mass-conserving 1:1 equilibrium.
            # Scale concentrations before multiplying by volume/molecular weight so huge finite c1 cannot overflow.
            c_scale = max(abs(r_c1), abs(s_c1), abs(c_c1), 1.0)
            r_tot_s = max(0.0, (r_c1 / c_scale) * to_um * v_roc) + max(0.0, (c_c1 / c_scale) * v_sug)
            s_tot_s = max(0.0, (s_c1 / c_scale) * v_sug) + max(0.0, (c_c1 / c_scale) * v_sug)
            if r_tot_s <= 0.0 or s_tot_s <= 0.0:
                return (r_tot_s / (v_roc * to_um)) * c_scale, (s_tot_s / v_sug) * c_scale, 0.0
            kd_v_s = (SUGAMMADEX_KD_UM * v_roc) / c_scale
            scale = max(r_tot_s, s_tot_s, kd_v_s)
            rs = r_tot_s / scale
            ss = s_tot_s / scale
            ks = kd_v_s / scale
            bs = rs + ss + ks
            diff = rs - ss
            sqrt_disc = math.sqrt(max(0.0, diff * diff + ks * (2.0 * (rs + ss) + ks)))
            c_eq_s = scale * ((2.0 * rs * ss) / (bs + sqrt_disc))
            c_eq_s = max(0.0, min(r_tot_s, s_tot_s, c_eq_s))
            return (
                ((r_tot_s - c_eq_s) / (v_roc * to_um)) * c_scale,
                ((s_tot_s - c_eq_s) / v_sug) * c_scale,
                (c_eq_s / v_sug) * c_scale,
            )
        substeps = max(1, math.ceil(raw_steps))
        h = dt_min / substeps
        for _ in range(substeps):
            free_roc_um = r_c1 * to_um
            rate = SUGAMMADEX_K1_PER_UM_MIN * free_roc_um * s_c1 - SUGAMMADEX_K2_PER_MIN * c_c1
            flux = rate * v_sug * h  # umol bound this substep
            flux = min(flux, free_roc_um * v_roc, s_c1 * v_sug)
            flux = max(flux, -c_c1 * v_sug)
            r_c1 -= flux / v_roc / to_um
            s_c1 -= flux / v_sug
            c_c1 += flux / v_sug
        return r_c1, s_c1, c_c1

    def _bind_in_plasma(self, dt_min: float, roc: MammillaryPK) -> None:
        sugammadex, complex_ = self.sugammadex, self.complex
        roc._flush_hemodynamics()
        sugammadex._flush_hemodynamics()
        complex_._flush_hemodynamics()
        roc.state.c1, sugammadex.state.c1, complex_.state.c1 = self._step_plasma_binding(
            roc.state.c1, sugammadex.state.c1, complex_.state.c1, roc.v1, sugammadex.v1, dt_min,
        )

    def _neostigmine_occupancy(self, neostigmine_ce: float | None = None) -> float:
        raw = self.neostigmine_ce if neostigmine_ce is None else neostigmine_ce
        ce = saturate_nonneg(float(raw), 1e6)
        if ce <= 1e-9:
            return 0.0
        return hill_function(ce, NEOSTIGMINE_REVERSAL_C50, NEOSTIGMINE_REVERSAL_GAMMA)

    def potentiation_factor(
        self,
        mac_sevo: float = 0.0,
        mac_n2o: float = 0.0,
        *,
        neostigmine_ce: float | None = None,
        twitch: bool = False,
    ) -> float:
        """Relative NMBA EC50 multiplier under volatile, N2O, hypothermia, hypermagnesemia, and neostigmine."""
        t = self._temp_c
        eff_mg = self.effective_magnesium_mmol_l
        eff_neo = self.neostigmine_ce if neostigmine_ce is None else neostigmine_ce
        cache_key = (mac_sevo, mac_n2o, t, eff_mg, eff_neo)
        if cache_key == self._pot_cache_key:
            return self._pot_cache_vals[1] if twitch else self._pot_cache_vals[0]
        # Extrapolated from vecuronium (Caldwell 2000, 34.0-38.0 °C): C50 is unchanged
        # in mild hypothermia (prolongation comes from slower clearance and ke0).
        # Below 32.5 °C, calibrated from 25-28 °C hypothermic CPB data (Smeulers 1995).
        temp_ec50 = 1.0 - 0.35 * clamp01((32.5 - t) / 5.5) if t < 32.5 else 1.0
        if not math.isfinite(mac_sevo):
            sevo_eff = (1.0 + 0.55 / 0.35) if mac_sevo > 0.0 else 0.0
        elif mac_sevo <= 0.0:
            sevo_eff = 0.0
        elif mac_sevo <= 1.0:
            sevo_eff = mac_sevo
        else:
            excess = mac_sevo - 1.0
            sevo_eff = 1.0 + 0.55 * excess / (1.0 + 0.35 * excess)
        # Hypermagnesemia inhibits presynaptic acetylcholine release and potentiates
        # nondepolarizing NMBAs (Fuchs-Buder 1995; Fuchs-Buder and Tassonyi 1996; Czarnetzki 2010; Lu and Nightingale 2000),
        # reversible by IV calcium via effective_magnesium_mmol_l.
        mg_val = clamp_finite(float(eff_mg), 0.0, 1e6, 0.8)
        mg_ex = max(0.0, mg_val - 1.05)
        mg_pot = (
            1.0 - 0.62 * hill_function(mg_ex, 0.78, 1.6)
            if mg_ex > 0.0
            else 1.0
        )
        n2o_eff = clamp01(mac_n2o) if math.isfinite(mac_n2o) else (1.0 if mac_n2o > 0.0 else 0.0)
        shared = (1.0 - (1.0 - self.f_n2o) * n2o_eff) * temp_ec50 * mg_pot
        base_tof = clamp(max(0.25, 1.0 - self.sevo_ec50_reduction * sevo_eff) * shared, 0.12, 1.0)
        base_t1 = clamp(max(0.25, 1.0 - self.sevo_t1_ec50_reduction * sevo_eff) * shared, 0.12, 1.0)
        neo_occ = self._neostigmine_occupancy(eff_neo)
        if neo_occ > 0.0:
            neo_shift = 1.0 + NEOSTIGMINE_EC50_MAX_SHIFT * neo_occ
            val_tof = base_tof * neo_shift
            val_t1 = base_t1 * neo_shift
        else:
            val_tof = base_tof
            val_t1 = base_t1
        self._pot_cache_key = cache_key
        self._pot_cache_vals = (val_tof, val_t1)
        return val_t1 if twitch else val_tof

    def _ec50(self, mac_sevo: float, mac_n2o: float, *, neostigmine_ce: float | None = None) -> float:
        return ROCURONIUM_TOF_EC50 * self.potentiation_factor(mac_sevo, mac_n2o, neostigmine_ce=neostigmine_ce)

    def _t1_ec50(self, mac_sevo: float, mac_n2o: float, *, neostigmine_ce: float | None = None) -> float:
        return ROCURONIUM_T1_EC50 * self.potentiation_factor(
            mac_sevo, mac_n2o, neostigmine_ce=neostigmine_ce, twitch=True,
        )

    def _base_ec50(self, mac_sevo: float, mac_n2o: float, *, twitch: bool = False) -> float:
        ec50 = ROCURONIUM_T1_EC50 if twitch else ROCURONIUM_TOF_EC50
        return ec50 * self.potentiation_factor(mac_sevo, mac_n2o, neostigmine_ce=0.0, twitch=twitch)

    def _unopposed_fraction(
        self, ce: float, mac_sevo: float, mac_n2o: float, *, twitch: bool = False,
    ) -> float:
        """Fraction of postsynaptic nAChRs free of rocuronium (vulnerable to excess ACh)."""
        if not math.isfinite(ce):
            return 0.0 if ce > 0.0 else 1.0
        if ce <= 1e-9:
            return 1.0
        ratio = ce / max(1e-9, self._base_ec50(mac_sevo, mac_n2o, twitch=twitch))
        return _hill_survive(ratio, 0.35, 4.0)

    def compute_tof_from_ce(
        self,
        ce: float,
        mac_sevo: float = 0.0,
        mac_n2o: float = 0.0,
        *,
        neostigmine_ce: float | None = None,
        sux_ce: float = 0.0,
    ) -> float:
        """TOF ratio (%) at the adductor pollicis."""
        sevo = mac_sevo if (math.isfinite(mac_sevo) or mac_sevo > 0.0) else 0.0
        n2o = mac_n2o if (math.isfinite(mac_n2o) or mac_n2o > 0.0) else 0.0
        sux = sux_ce if (math.isfinite(sux_ce) or sux_ce > 0.0) else 0.0
        neo_arg = None if neostigmine_ce is None else saturate_nonneg(float(neostigmine_ce), 1e6)
        neo_occ = self._neostigmine_occupancy(neo_arg)
        if not math.isfinite(ce):
            roc_tof = 0.0 if ce > 0.0 else 1.0
            eff_ce = 0.0
        elif ce <= 1e-9:
            roc_tof = 1.0
            eff_ce = 0.0
        else:
            eff_ce = ce
            base_pot = self.potentiation_factor(sevo, n2o, neostigmine_ce=0.0)
            ec50 = ROCURONIUM_TOF_EC50 * (
                base_pot * (1.0 + NEOSTIGMINE_EC50_MAX_SHIFT * neo_occ) if neo_occ > 0.0 else base_pot
            )
            roc_tof = _hill_survive(ce, ec50, ROCURONIUM_TOF_HILL)
        if neo_occ > 0.0 and roc_tof > 0.0:
            # Excess ACh without residual competitive NMBA occupancy produces mild
            # desensitizing weakness (Herbstreit 2010; Eikermann 2003); smoothly attenuate
            # while active Phase I succinylcholine occupies the junction.
            sux_mask = self._unopposed_sux_mask(sux)
            unopposed = self._unopposed_fraction(eff_ce, sevo, n2o) * sux_mask
            roc_tof *= 1.0 - 0.06 * neo_occ * unopposed
        return 100.0 * roc_tof

    def twitch_block(
        self,
        ce: float,
        mac_sevo: float = 0.0,
        mac_n2o: float = 0.0,
        *,
        neostigmine_ce: float | None = None,
        sux_ce: float = 0.0,
    ) -> float:
        """Fractional T1 depression at the adductor pollicis."""
        sevo = mac_sevo if (math.isfinite(mac_sevo) or mac_sevo > 0.0) else 0.0
        n2o = mac_n2o if (math.isfinite(mac_n2o) or mac_n2o > 0.0) else 0.0
        sux = sux_ce if (math.isfinite(sux_ce) or sux_ce > 0.0) else 0.0
        neo_arg = None if neostigmine_ce is None else saturate_nonneg(float(neostigmine_ce), 1e6)
        neo_occ = self._neostigmine_occupancy(neo_arg)
        if not math.isfinite(ce):
            roc_t1 = 0.0 if ce > 0.0 else 1.0
            eff_ce = 0.0
        elif ce <= 1e-9:
            roc_t1 = 1.0
            eff_ce = 0.0
        else:
            eff_ce = ce
            base_pot = self.potentiation_factor(sevo, n2o, neostigmine_ce=0.0, twitch=True)
            ec50 = ROCURONIUM_T1_EC50 * (
                base_pot * (1.0 + NEOSTIGMINE_EC50_MAX_SHIFT * neo_occ) if neo_occ > 0.0 else base_pot
            )
            roc_t1 = _hill_survive(ce, ec50, ROCURONIUM_T1_HILL)
        if neo_occ > 0.0 and roc_t1 > 0.0:
            sux_mask = self._unopposed_sux_mask(sux)
            unopposed = self._unopposed_fraction(eff_ce, sevo, n2o, twitch=True) * sux_mask
            roc_t1 *= 1.0 - 0.04 * neo_occ * unopposed
        return 1.0 - roc_t1

    def pharyngeal_tone_fraction(
        self, mac_sevo: float = 0.0, mac_n2o: float = 0.0, *, sux_ce: float = 0.0,
    ) -> float:
        """Closing-pressure reserve (Herbstreit 2009), using normalized TOF.

        Reserve loss was 54%, 37%, and 16% at normalized TOF 0.48, 0.79,
        and 0.98. Interpolation to baseline at TOF 1 and coupling to hypnotic
        collapse are calibrations. Separate recovery kinetics are unmodeled.
        Unopposed neostigmine after full recovery further reduces upper-airway
        dilator reserve (Herbstreit 2010), and hypermagnesemia above 3.8 mmol/L
        caps pharyngeal tone via `magnesium_muscle_strength`.
        """
        if (
            self._ce <= 1e-9
            and self.neostigmine_ce <= 1e-9
            and self.effective_magnesium_mmol_l <= 3.8
        ):
            return 1.0
        sevo = max(0.0, float(mac_sevo)) if (math.isfinite(mac_sevo) or mac_sevo > 0.0) else 0.0
        n2o = max(0.0, float(mac_n2o)) if (math.isfinite(mac_n2o) or mac_n2o > 0.0) else 0.0
        sux = max(0.0, float(sux_ce)) if (math.isfinite(sux_ce) or sux_ce > 0.0) else 0.0
        eff_ce = max(0.0, float(self.ce)) if (math.isfinite(self.ce) or self.ce > 0.0) else 0.0
        tof = self.compute_tof_from_ce(eff_ce, sevo, n2o, sux_ce=sux) / 100.0
        if tof >= 0.98:
            reduction = 0.16 * (1.0 - tof) / 0.02
        elif tof >= 0.79:
            reduction = 0.16 + 0.21 * (0.98 - tof) / 0.19
        else:
            reduction = 0.37 + 0.17 * clamp01((0.79 - tof) / 0.31)
        tone = 1.0 - reduction
        neo_occ = self._neostigmine_occupancy()
        if neo_occ > 0.0:
            sux_mask = self._unopposed_sux_mask(sux)
            unopposed = self._unopposed_fraction(eff_ce, sevo, n2o) * sux_mask
            tone *= 1.0 - 0.20 * neo_occ * unopposed
        mg_strength = magnesium_muscle_strength(self.effective_magnesium_mmol_l)
        if mg_strength < 1.0:
            tone = min(tone, 0.46 + 0.54 * mg_strength)
        return tone


__all__ = [
    "NMJ_N2O_EQUIL_HALF_TIME_MIN",
    "NMJ_SEVO_EQUIL_HALF_TIME_MIN",
    "ROCURONIUM_T1_EC50",
    "TOFModel",
    "magnesium_muscle_strength",
    "succinylcholine_laryngeal_spasm_factor",
    "succinylcholine_phase2_tof_fraction",
    "succinylcholine_twitch_fraction",
]
