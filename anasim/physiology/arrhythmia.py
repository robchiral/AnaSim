"""Ventricular rhythm transitions during ischemia and resuscitation.

VF often recurs within the first two minutes after a successful shock (Koster
2008; van Alem 2003), and shocks after prolonged arrest often leave transient
post-shock asystole before pacemaker escape or refibrillation (Pierce 2015).
Amiodarone converts sustained VT with a pulse more often than lidocaine
(Somberg 2002; dose-ranging IV amiodarone in Scheinman 1995), and neither drug
prevents rearrest (Salcido 2018). Spontaneous onset, VT degeneration, and
post-shock bradycardia recovery are calibrations.
"""

import math

import numpy as np

from anasim.core.enums import RhythmType
from anasim.core.utils import clamp01, clamp_finite

VENTRICULAR_RHYTHMS = frozenset({RhythmType.VTACH, RhythmType.VFIB})
# mcg/mL. Lidocaine's label gives 1.5-6 mcg/mL. Amiodarone's C50 is calibrated
# so 1000 mg/24 h converts VT faster than 125 mg/24 h (pooled trend 1.42 vs
# 3.11 h in Scheinman 1995; P = 0.15).
LIDOCAINE_C50 = 1.5
AMIODARONE_C50 = 0.4
LIDOCAINE_VT_CONVERSION_RATE = 1.0 / 8500.0
AMIODARONE_VT_CONVERSION_RATE = 1.0 / 3200.0
AMIODARONE_AF_CONVERSION_RATE = 1.0 / 3600.0
BETA_BLOCK_SVT_CONVERSION_RATE = 1.0 / 90.0
AMIODARONE_SVT_CONVERSION_RATE = 1.0 / 300.0
# Calibrated to DiMarco 1990 peripheral IV dose-response (~35% at 3 mg, ~62% at 6 mg, >90% at 12 mg).
ADENOSINE_SVT_CONVERSION_RATE = 0.25
ISCHEMIC_ONSET_RATE = 1.0 / 600.0
HYPERK_ONSET_RATE = 1.0 / 90.0
HYPOTHERMIC_ONSET_RATE = 1.0 / 120.0
VF_ONSET_SHARE = 0.15
VT_DEGENERATION_RATE = 1.0 / 45.0
REFIBRILLATION_RATE = 1.0 / 75.0
REFIBRILLATION_TAU_S = 150.0
POST_SHOCK_ASYSTOLE_TAU_S = 32.0
POST_SHOCK_BRADY_S = 30.0


def antiarrhythmic_effects(
    lidocaine: float, amiodarone: float, *, last_block: float = 0.0,
) -> tuple[float, float]:
    """Antiarrhythmic effects, 0-1.

    Lidocaine loses benefit between 6 and 15 mcg/mL and provides no antiarrhythmic
    benefit during bupivacaine/ropivacaine Na+-channel toxicity (ASRA LAST guidance).
    """
    lido = max(0.0, float(lidocaine)) if math.isfinite(lidocaine) else (1e9 if lidocaine > 0.0 else 0.0)
    amio = max(0.0, float(amiodarone)) if math.isfinite(amiodarone) else (1e9 if amiodarone > 0.0 else 0.0)
    lb = clamp01(last_block) if math.isfinite(last_block) else (1.0 if last_block > 0.0 else 0.0)
    last_suppress = 1.0 - clamp01((lb - 0.05) / 0.15)
    therapeutic_lido = (
        lido / (lido + LIDOCAINE_C50) * (1.0 - clamp01((lido - 6.0) / 9.0)) * last_suppress
    )
    return therapeutic_lido, amio / (amio + AMIODARONE_C50)


class ArrhythmiaModel:
    """Integrates each transition hazard to an exponential threshold, independent of step size."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self._remaining: dict[str, float] = {}
        self.reset()

    @property
    def post_shock_asystole(self) -> bool:
        return self._post_shock_asystole and self._rhythm == RhythmType.ASYSTOLE

    def reset(self) -> None:
        """Clear transient shock effects when the instructor selects a rhythm."""
        self._remaining.clear()
        self._rhythm: RhythmType | None = None
        self._post_shock_s: float = math.inf
        self._brady_s: float = 0.0
        self._post_shock_stress: float = 0.0
        self._recovering_brady: bool = False
        self._post_shock_asystole: bool = False

    def after_shock(self, before: RhythmType, after: RhythmType, *,
                    ischemia: float, hypoxia: float, energy_failure: float,
                    energy_reserve: float = 0.0, perfusing: bool = True) -> RhythmType:
        """Return the rhythm after a terminating shock. The myocardial substrate persists."""
        if before not in VENTRICULAR_RHYTHMS or after in VENTRICULAR_RHYTHMS:
            return after
        # Brief VF before the energy reserve falls returns cleanly to sinus rhythm
        # (Park 1994), leaving little substrate for post-shock bradycardia or early refibrillation.
        depletion = clamp01((0.80 - energy_reserve) / 0.50)
        stress = clamp01(max(ischemia * depletion, hypoxia))
        new_stress = clamp01((stress - 0.25) / 0.75)
        decayed_stress = self._post_shock_stress * math.exp(-self._post_shock_s / REFIBRILLATION_TAU_S)
        if before == RhythmType.VFIB or not perfusing:
            self._post_shock_stress = max(decayed_stress, new_stress)
        else:
            self._post_shock_stress = decayed_stress
        self._post_shock_s = 0.0
        self._brady_s = 0.0
        self._remaining.clear()
        if after == RhythmType.ASYSTOLE:
            self._post_shock_asystole = True
            self._recovering_brady = False
            self._rhythm = RhythmType.ASYSTOLE
            return RhythmType.ASYSTOLE
        self._post_shock_asystole = False
        self._recovering_brady = after == RhythmType.SINUS and (stress > 0.5 or energy_failure > 0.1)
        result = RhythmType.SINUS_BRADY if self._recovering_brady else after
        self._rhythm = result
        return result

    def step(self, dt: float, rhythm: RhythmType, *, ischemia: float, hypoxia: float,
             energy_failure: float, electrically_silent: bool, perfusing: bool,
             lidocaine: float, amiodarone: float, hyperkalemia: float = 0.0,
             hypothermia: float = 0.0, energy_reserve: float = 1.0,
             compressions: bool = False, hr: float | None = None,
             beta_block: float = 0.0, toxic_stress: float = 0.0,
             last_block: float = 0.0,
             coronary_perfusion: float | None = None,
             magnesium_mmol_l: float = 0.85,
             potassium_mmol_l: float = 4.2,
             ionized_calcium_mmol_l: float = 1.2,
             adenosine_av_block: float = 0.0,
             ventricular_paced: bool = False) -> RhythmType:
        if not math.isfinite(dt) or dt <= 0.0:
            return rhythm
        if rhythm != self._rhythm:
            self._rhythm = rhythm
            self._remaining.clear()
            if rhythm != RhythmType.SINUS_BRADY:
                self._recovering_brady = False
            if rhythm != RhythmType.ASYSTOLE:
                self._post_shock_asystole = False
        self._post_shock_s += dt
        if electrically_silent:
            self._post_shock_asystole = False
            return rhythm
        stress = max(clamp01(ischemia), clamp01(hypoxia))
        if rhythm == RhythmType.SINUS_BRADY and self._recovering_brady:
            self._brady_s += dt
            rate_recovered = hr is not None and hr >= 65.0
            if rate_recovered or (
                self._brady_s + 1e-9 >= POST_SHOCK_BRADY_S and stress < 0.5 and energy_failure < 0.2
            ):
                self._recovering_brady = False
                rhythm = RhythmType.SINUS
                self._rhythm = rhythm
        if rhythm == RhythmType.VFIB or (
            rhythm == RhythmType.ASYSTOLE and not self._post_shock_asystole and not ventricular_paced
        ):
            return rhythm
        # Hypokalemia (<3.2 mmol/L; Nordrehaug 1985; Goyal 2012) and severe hypocalcemia
        # (<0.75 mmol/L calibrated threshold; citrate QTc prolongation in Laspina 2002)
        # prolong repolarization and raise VT/VF risk, potentiated by hypomagnesemia
        # and ischemia and stabilized by MgSO4.
        k_val = clamp_finite(float(potassium_mmol_l), 0.0, 20.0, 4.2)
        ica_val = clamp_finite(float(ionized_calcium_mmol_l), 0.0, 5.0, 1.2)
        hypok = clamp01((3.2 - k_val) / 1.2) if k_val < 3.2 else 0.0
        hypoca = clamp01((0.75 - ica_val) / 0.35) if ica_val < 0.75 else 0.0
        if (
            rhythm == RhythmType.SINUS
            and stress <= 0.6
            and hyperkalemia <= 0.0
            and hypothermia <= 0.0
            and hypok <= 0.0
            and hypoca <= 0.0
            and toxic_stress <= 0.75
            and self._post_shock_stress <= 0.0
        ):
            return rhythm

        # A nearly exhausted myocardium slows to asystole instead.
        viable = clamp01((0.8 - energy_failure) / 0.3)
        substrate = clamp01((stress - 0.6) / 0.4) * viable
        toxic_substrate = clamp01((toxic_stress - 0.75) / 0.25) * viable
        hyperk = clamp01(hyperkalemia)
        hypotherm = clamp01(hypothermia)
        lb = clamp01(last_block) if math.isfinite(last_block) else (1.0 if last_block > 0.0 else 0.0)
        mg_val = clamp_finite(float(magnesium_mmol_l), 0.0, 20.0, 0.85)
        mg_block = clamp01((mg_val - 5.5) / 7.1)
        hyperk_conv_keep = clamp01((0.25 - hyperk) / 0.10)
        events: tuple[tuple[str, float, RhythmType], ...]
        recurrence = (
            REFIBRILLATION_RATE * self._post_shock_stress * math.sqrt(stress) * viable
            * math.exp(-self._post_shock_s / REFIBRILLATION_TAU_S)
            if self._post_shock_stress > 0.0 and stress > 0.0 and viable > 0.0
            else 0.0
        )
        drug_delivery = clamp01(coronary_perfusion) if coronary_perfusion is not None else (1.0 if perfusing else 0.0)
        if rhythm == RhythmType.ASYSTOLE and self._post_shock_asystole:
            pacemaker = (
                clamp01(1.0 - 1.15 * energy_failure)
                * (1.0 - 0.90 * hypotherm)
                * (1.0 - 0.90 * hyperk)
                * (1.0 - 0.90 * lb)
                * (1.0 - 0.90 * mg_block)
            )
            if energy_reserve <= 0.0 and not compressions:
                exhausted_keep = clamp01((0.35 - energy_failure) / 0.35)
                perf_support = clamp01(drug_delivery / 0.25)
                pacemaker *= exhausted_keep + perf_support * (1.0 - exhausted_keep)
            escape_target = (
                RhythmType.SINUS_BRADY if (stress > 0.5 or energy_failure > 0.1) else RhythmType.SINUS
            )
            events = (("recurrence", recurrence, RhythmType.VFIB),
                      ("escape", pacemaker / POST_SHOCK_ASYSTOLE_TAU_S, escape_target))
        elif rhythm == RhythmType.VTACH:
            degeneration = VT_DEGENERATION_RATE * max(
                substrate,
                hyperk * viable,
                hypotherm * viable,
                0.75 * hypok * viable,
                0.65 * hypoca * viable,
                toxic_substrate,
            )
            # Drugs convert VT proportionally to coronary drug delivery, attenuated as potassium rises.
            if drug_delivery > 0.0 and hyperk_conv_keep > 0.0:
                lido, amio = antiarrhythmic_effects(lidocaine, amiodarone, last_block=last_block)
                conversion = (
                    max(lido * LIDOCAINE_VT_CONVERSION_RATE, amio * AMIODARONE_VT_CONVERSION_RATE)
                    * hyperk_conv_keep
                    * drug_delivery
                )
            else:
                conversion = 0.0
            events = (("degeneration", degeneration, RhythmType.VFIB),
                      ("conversion", conversion, RhythmType.SINUS))
        else:
            # Without coronary perfusion (PEA, arrest, or aortic cross-clamp), ischemia
            # progresses toward silence while severe hyperkalemia, hypothermia, or ATP-replete
            # local anesthetic toxicity can still precipitate VT/VF in viable myocardium.
            toxic_onset = (1.0 / 240.0) * toxic_substrate
            # Hypomagnesemia (<0.65 mmol/L) raises ventricular arrhythmia susceptibility;
            # therapeutic IV MgSO4 (1.5-2.5 mmol/L) stabilizes membrane excitability.
            hypomag_mult = 1.0 + 1.2 * clamp01((0.65 - mg_val) / 0.35)
            mg_stabilize = 1.0 - 0.35 * clamp01((mg_val - 1.2) / 1.2)
            electrolyte_thermal_onset = (
                HYPERK_ONSET_RATE * hyperk**2 + HYPOTHERMIC_ONSET_RATE * hypotherm**2
            ) * viable
            hypok_hypoca_onset = (
                ((1.0 / 900.0) * (hypok ** 2) + (1.0 / 1200.0) * (hypoca ** 2))
                * (1.0 + 1.5 * clamp01(ischemia / 0.5))
                * hypomag_mult
                * mg_stabilize
                * viable
            )
            onset = (
                max(ISCHEMIC_ONSET_RATE * substrate * drug_delivery, toxic_onset) * hypomag_mult * mg_stabilize
                + electrolyte_thermal_onset
                + hypok_hypoca_onset
            )
            amio = (
                antiarrhythmic_effects(0.0, amiodarone, last_block=last_block)[1]
                if rhythm in (RhythmType.AFIB, RhythmType.SVT) and drug_delivery > 0.0 and hyperk_conv_keep > 0.0
                else 0.0
            )
            af_conversion = (
                amio * AMIODARONE_AF_CONVERSION_RATE * hyperk_conv_keep * drug_delivery
                if rhythm == RhythmType.AFIB and drug_delivery > 0.0 and hyperk_conv_keep > 0.0 else 0.0
            )
            adeno_blk = clamp01(adenosine_av_block) if math.isfinite(adenosine_av_block) else 0.0
            base_svt = (
                max(clamp01(beta_block) * BETA_BLOCK_SVT_CONVERSION_RATE, amio * AMIODARONE_SVT_CONVERSION_RATE)
                * hyperk_conv_keep
                * drug_delivery
                if rhythm == RhythmType.SVT and drug_delivery > 0.0 and hyperk_conv_keep > 0.0
                else 0.0
            )
            # Adenosine acts directly at the AV node (independent of transient zero-flow pause)
            # to break AV-nodal reentrant SVT without converting AF or VT (DiMarco 1990; Rankin 1989).
            adeno_svt = (
                ADENOSINE_SVT_CONVERSION_RATE * adeno_blk * adeno_blk * hyperk_conv_keep
                if rhythm == RhythmType.SVT and adeno_blk > 0.0 and hyperk_conv_keep > 0.0
                else 0.0
            )
            svt_conversion = base_svt + adeno_svt
            events = (
                ("recurrence", recurrence, RhythmType.VFIB),
                ("onset", onset, RhythmType.VTACH),
                ("af_conversion", af_conversion, RhythmType.SINUS),
                ("svt_conversion", svt_conversion, RhythmType.SINUS),
            )
        earliest = math.inf
        winner = ""
        following: RhythmType = rhythm
        for name, rate, target in events:
            if rate <= 0.0:
                continue
            if name not in self._remaining:
                self._remaining[name] = float(self.rng.exponential())
            time_to_event = self._remaining[name] / rate
            self._remaining[name] -= rate * dt
            if time_to_event <= dt and time_to_event < earliest:
                earliest, winner, following = time_to_event, name, target
        if winner == "onset" and self.rng.random() < VF_ONSET_SHARE:
            following = RhythmType.VFIB
        if winner == "escape":
            self._post_shock_asystole = False
            self._recovering_brady = following == RhythmType.SINUS_BRADY
            self._brady_s = dt - earliest if self._recovering_brady else 0.0
            self._remaining.pop("escape", None)
            for name, rate, _ in events:
                if name in self._remaining and rate > 0.0:
                    self._remaining[name] = max(1e-9, self._remaining[name] + rate * (dt - earliest))
            self._rhythm = following
        elif following != rhythm:
            self._post_shock_asystole = False
            self._recovering_brady = False
            self._remaining.clear()
            self._rhythm = following
        return following
