"""Laparoscopic CO2 pneumoperitoneum mechanics, gas absorption, and hemodynamics.

Calibrated to invasive human laparoscopy hemodynamics (Joris 1993, 14 mmHg CO2
pneumoperitoneum: MAP +35%, SVR +65%, PVR +90%, CI -20%, RAP +6 mmHg, plateau
Paw +6-7 cmH2O), volume-dependent abdominal Starling-resistor venous return
(canine data in Takata 1990 Zone II/III diaphragmatic IVC collapse; Kashtan 1981
hypovolemic CO -53%, normovolemic -17%, hypervolemic +50%), IAP-dependent renal
perfusion and oliguria (human/animal review in Demyttenaere 2007: ~60-64% UO drop at 12-15 mmHg, ~75-80% at
20 mmHg), PEEP-unloaded additive chest-wall elastance and airway resistance
(Fahy 1995; Sprung 2002; Valenza 2007; Loring 2014: +10.9 cmH2O/L Ecw at ZEEP
and +9.2 at PEEP 7 under 15 mmHg IAP without changing lung elastance;
Mazzinari 2020), intraperitoneal CO2 absorption kinetics (Tan 1992; Mullett 1993:
~30% reference VCO2 rise plateauing over 15-20 min with gradual washout after
desufflation), and paired VitalDB laparoscopic vs open supine cohorts.
"""

from __future__ import annotations

import math

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.patient.domain import finite_number

DEFAULT_IAP_MMHG = 14.0
MIN_IAP_MMHG = 4.0
MAX_IAP_MMHG = 25.0

INSUFFLATION_TAU_S = 45.0
DESUFFLATION_TAU_S = 12.0
HUMORAL_ON_TAU_S = 75.0
HUMORAL_OFF_TAU_S = 240.0
ADAPTATION_ON_TAU_S = 600.0
ADAPTATION_OFF_TAU_S = 300.0
CO2_ABSORB_ON_TAU_S = 240.0
CO2_ABSORB_OFF_TAU_S = 600.0
VAGAL_STRETCH_TAU_S = 25.0


class PneumoperitoneumModel:
    """Intra-abdominal CO2 insufflation state and coupled cardiopulmonary effects."""

    def __init__(self) -> None:
        self.active: bool = False
        self.target_iap_mmhg: float = 0.0
        self.iap_mmhg: float = 0.0
        self._humoral_tone: float = 0.0
        self._catechol_tone: float = 0.0
        self._adaptation: float = 0.0
        self._co2_load_fraction: float = 0.0
        self._vagal_stretch: float = 0.0

    @property
    def _iap_norm(self) -> float:
        return self.iap_mmhg / DEFAULT_IAP_MMHG

    @property
    def svr_factor(self) -> float:
        """Systemic vascular resistance multiplier from abdominal compression, vasopressin, and catecholamines.

        Joris 1998 (Study 2): clonidine sympatholysis abolished the norepinephrine surge
        and halved epinephrine while leaving vasopressin unchanged, reducing the 5-min
        pneumoperitoneum SVR rise from +745 to +394 dyn*s/cm^5 (-47%).
        """
        if self.iap_mmhg <= 0.0 and self._humoral_tone <= 0.0 and self._catechol_tone <= 0.0:
            return 1.0
        drive = 0.30 * self._iap_norm + 0.35 * self._humoral_tone + 0.35 * self._catechol_tone
        if drive <= 1e-6:
            return 1.0
        return 1.0 + 0.78 * drive * (1.0 - 0.18 * self._adaptation)

    @property
    def pvr_factor(self) -> float:
        """Pulmonary vascular resistance multiplier from diaphragmatic elevation and humoral tone."""
        if self.iap_mmhg <= 1e-6 and self._humoral_tone <= 1e-6:
            return 1.0
        return 1.0 + 0.75 * (0.65 * self._iap_norm + 0.35 * self._humoral_tone)

    @property
    def pit_add_mmhg(self) -> float:
        """Direct transdiaphragmatic intrathoracic pressure rise (mmHg)."""
        return 0.14 * self.iap_mmhg

    @property
    def intracavitary_pressure_add_mmhg(self) -> float:
        """Extracardiac thoracic pressure transmitted equally to measured RAP and PCWP/LAP (mmHg)."""
        return 0.32 * self.iap_mmhg

    def venous_return_effects(
        self,
        mcfp_mmhg: float,
        rap_tm_mmhg: float = 3.0,
    ) -> tuple[float, float]:
        """Volume-dependent Zone II/III venous return effects (canine Takata 1990, Kashtan 1981; human Odeberg 1994, Hirvonen 2000).

        Returns ``(mcfp_add_mmhg, rvr_factor)``. In Zone III (normovolemic filling
        at routine 11-15 mmHg IAP, including under propofol TIVA in Odeberg 1994
        and isoflurane in Hirvonen 2000), splanchnic compression shifts blood
        centrally and preserves venous return. In Zone II (hypovolemia or high
        IAP >16 mmHg; canine waterfall mechanism in Takata 1990), diaphragmatic
        IVC collapse eliminates preload augmentation and raises venous resistance.
        """
        if self.iap_mmhg <= 1e-6:
            return 0.0, 1.0
        mcfp = clamp_finite(float(mcfp_mmhg), 0.0, 100.0, 9.0)
        rap = clamp_finite(float(rap_tm_mmhg), 0.0, 100.0, 3.0)
        # Abdominal IVC collapse threshold relative to IAP: normovolemic propofol TIVA
        # (mcfp ~8.3 mmHg -> ivc_p ~7.1 mmHg) stays Zone III at 11-14 mmHg IAP (Odeberg 1994),
        # while hypovolemia or over-insufflation (>16 mmHg) enters Zone II (canine Takata 1990).
        ivc_p = 0.75 * mcfp + 0.25 * rap
        collapse_p = min(16.0, 2.0 * ivc_p)
        zone2 = clamp01((self.iap_mmhg - collapse_p) / 8.0)
        high_iap = max(0.0, self.iap_mmhg - 12.0) / 10.0
        mcfp_add = 0.24 * min(self.iap_mmhg, 16.0) * (1.0 - 0.95 * zone2)
        rvr_factor = (
            1.0
            + 0.06 * self._iap_norm
            + 0.35 * (high_iap ** 1.5)
            + 0.90 * zone2 * clamp01(self._iap_norm)
        )
        return mcfp_add, rvr_factor

    @property
    def renal_perfusion_factor(self) -> float:
        """IAP-driven renal perfusion and urine-output multiplier (Demyttenaere 2007 systematic review).

        Animal RBF and human/animal renal-function studies summarized by Demyttenaere 2007
        show minimal change at <=5 mmHg, ~45-64% drop at 10-15 mmHg, and ~75-80% drop at
        20 mmHg, reversing promptly upon desufflation.
        """
        if self.iap_mmhg <= 3.0:
            return 1.0
        return float(clamp(1.0 / (1.0 + ((self.iap_mmhg - 3.0) / 8.5) ** 2.1), 0.15, 1.0))

    @property
    def vagal_hr_delta_bpm(self) -> float:
        """Transient peritoneal-stretch vagal bradycardia during rapid initial insufflation (bpm)."""
        if self._vagal_stretch <= 1e-4:
            return 0.0
        return -12.0 * clamp01(self._vagal_stretch)

    def _peep_relief(self, peep_cmh2o: float) -> float:
        """Concave fraction of IAP counterbalanced by end-expiratory pressure (Loring 2014; Mazzinari 2020)."""
        peep = clamp_finite(float(peep_cmh2o), 0.0, 50.0, 0.0)
        iap_cmh2o = max(10.0, 1.35951 * self.iap_mmhg)
        return -math.expm1(-peep / (0.50 * iap_cmh2o))

    def chest_wall_elastance_add_for_peep(self, peep_cmh2o: float = 7.0) -> float:
        """PEEP-unloaded additive chest-wall elastance (cmH2O/L at 60 kg PBW).

        Anchored to +10.8 cmH2O/L at 15 mmHg IAP / ZEEP with ~17% unloading by PEEP 5
        (~22% by PEEP 7; Loring 2014; Valenza 2007; Mazzinari 2020; Fahy 1995; Sprung 2002).
        """
        if self.iap_mmhg <= 1e-6:
            return 0.0
        return 10.8 * (self.iap_mmhg / 15.0) * (1.0 - 0.45 * self._peep_relief(peep_cmh2o))

    def airway_resistance_add_for_peep(self, peep_cmh2o: float, bmi: float = 25.0) -> float:
        """IAP-induced ohmic airway resistance increase from cranial diaphragm shift (cmH2O/(L/s)).

        Flat across BMI (Fahy 1995; Valenza 2007); viscoelastic resistance scales separately
        with static elastance (Sprung 2002; Nguyen 2004).
        """
        del bmi
        if self.iap_mmhg <= 1e-6:
            return 0.0
        return 1.95 * (self.iap_mmhg / 15.0) * (1.0 - 0.50 * self._peep_relief(peep_cmh2o))

    @property
    def closing_pressure_add_cmh2o(self) -> float:
        """Cranial diaphragmatic shift raising dependent airway closing pressure (Andersson 2005)."""
        if self.iap_mmhg <= 1e-6:
            return 0.0
        return 3.0 * clamp01(self.iap_mmhg / DEFAULT_IAP_MMHG)

    @property
    def alveolar_deadspace(self) -> float:
        """Modest parallel alveolar dead-space fraction widening the PaCO2-EtCO2 gradient (Nguyen 2004; Kazama 1996)."""
        if self.iap_mmhg <= 0.0:
            return 0.0
        return 0.025 * clamp01(self._iap_norm)

    def co2_absorption_ml_min(self, baseline_vco2_ml_min: float) -> float:
        """Exogenous peritoneal CO2 load entering venous blood (mL/min STPD)."""
        vco2 = clamp_finite(float(baseline_vco2_ml_min), 0.0, 5000.0, 0.0)
        if self._co2_load_fraction <= 1e-6 or vco2 <= 0.0:
            return 0.0
        return 0.30 * vco2 * self._co2_load_fraction

    def co2_absorption_for_bsa_ml_min(self, bsa_m2: float) -> float:
        """Peritoneal CO2 absorption scaled as sqrt(BSA / 1.81) from 30% of reference 70 kg VCO2
        (201.6 mL/min; Tan 1992; Mullett 1993; Nguyen 2004) so morbid obesity does not over-scale diffusion."""
        if self._co2_load_fraction <= 1e-6:
            return 0.0
        bsa = clamp_finite(float(bsa_m2), 0.5, 4.0, 1.81)
        return self.co2_absorption_ml_min(201.6 * ((bsa / 1.81) ** 0.5))

    def start(self, iap_mmhg: float = DEFAULT_IAP_MMHG) -> None:
        """Begin or update laparoscopic CO2 insufflation at the target IAP (mmHg)."""
        iap = clamp(finite_number("pneumoperitoneum IAP", iap_mmhg), MIN_IAP_MMHG, MAX_IAP_MMHG)
        self.active = True
        self.target_iap_mmhg = iap

    def stop(self) -> None:
        """Desufflate the abdomen (target IAP -> 0; humoral tone and tissue CO2 wash out)."""
        self.active = False
        self.target_iap_mmhg = 0.0

    def reset(self) -> None:
        """Immediately clear pneumoperitoneum and all residual humoral/CO2 state."""
        self.active = False
        self.target_iap_mmhg = 0.0
        self.iap_mmhg = 0.0
        self._humoral_tone = 0.0
        self._catechol_tone = 0.0
        self._adaptation = 0.0
        self._co2_load_fraction = 0.0
        self._vagal_stretch = 0.0

    def step(
        self,
        dt: float,
        *,
        circulation: float = 1.0,
        brainstem_viability: float = 1.0,
        sympathetic_keep: float = 1.0,
    ) -> None:
        """Advance insufflation pressure, humoral SVR surge, and peritoneal CO2 absorption."""
        if (
            not self.active
            and self.iap_mmhg == 0.0
            and self._humoral_tone == 0.0
            and self._catechol_tone == 0.0
            and self._adaptation == 0.0
            and self._co2_load_fraction == 0.0
            and self._vagal_stretch == 0.0
        ):
            return
        if not math.isfinite(dt) or dt <= 0.0:
            return
        dt = min(dt, 3600.0)
        target = self.target_iap_mmhg if self.active else 0.0
        circ = clamp01(circulation)
        viability = clamp01(brainstem_viability)
        # Substep while IAP or vagal stretch is changing so d_iap_rate, humoral tone,
        # adaptation, and CO2 load stay dt-invariant across coarse steps.
        symp_keep = clamp01(sympathetic_keep)
        need_sub = abs(target - self.iap_mmhg) > 1e-4 or self._vagal_stretch > 1e-4
        substeps = max(1, math.ceil(dt / 0.5)) if (dt > 0.5 and need_sub) else 1
        h = dt / substeps
        for _ in range(substeps):
            prev_iap = self.iap_mmhg
            if target != self.iap_mmhg:
                tau = INSUFFLATION_TAU_S if target > self.iap_mmhg else DESUFFLATION_TAU_S
                self.iap_mmhg += (target - self.iap_mmhg) * -math.expm1(-h / tau)
                if not self.active and self.iap_mmhg < 1e-3:
                    self.iap_mmhg = 0.0
            d_iap_rate = max(0.0, (self.iap_mmhg - prev_iap) / h)
            stretch_drive = clamp01(d_iap_rate / 0.30) * viability * circ
            if stretch_drive != self._vagal_stretch:
                v_tau = 8.0 if stretch_drive > self._vagal_stretch else VAGAL_STRETCH_TAU_S
                self._vagal_stretch += (stretch_drive - self._vagal_stretch) * -math.expm1(-h / v_tau)
                if stretch_drive == 0.0 and self._vagal_stretch < 1e-4:
                    self._vagal_stretch = 0.0
            if circ > 0.0:
                iap_norm = self._iap_norm
                # Neurohumoral AVP and catecholamine release during pneumoperitoneum requires
                # intact hypothalamic/brainstem visceral-afferent pathways (Joris 1998; Melville 1985),
                # while opioids, deep volatile MAC-BAR, ketamine, and neuraxial block attenuate the
                # catecholamine limb without suppressing vasopressin (Joris 1998; Chen 2021).
                humoral_target = iap_norm * viability
                catechol_target = iap_norm * viability * symp_keep
                h_tau = HUMORAL_ON_TAU_S if humoral_target > self._humoral_tone else HUMORAL_OFF_TAU_S
                self._humoral_tone += (humoral_target - self._humoral_tone) * -math.expm1(-h * circ / h_tau)
                if humoral_target == 0.0 and self._humoral_tone < 1e-4:
                    self._humoral_tone = 0.0

                cat_tau = HUMORAL_ON_TAU_S if catechol_target > self._catechol_tone else HUMORAL_OFF_TAU_S
                self._catechol_tone += (catechol_target - self._catechol_tone) * -math.expm1(-h * circ / cat_tau)
                if catechol_target == 0.0 and self._catechol_tone < 1e-4:
                    self._catechol_tone = 0.0

                adapt_target = clamp01(iap_norm)
                a_tau = ADAPTATION_ON_TAU_S if adapt_target > self._adaptation else ADAPTATION_OFF_TAU_S
                self._adaptation += (adapt_target - self._adaptation) * -math.expm1(-h * circ / a_tau)
                if adapt_target == 0.0 and self._adaptation < 1e-4:
                    self._adaptation = 0.0

                co2_target = min(1.35, iap_norm ** 0.70) if iap_norm > 0.0 else 0.0
                c_tau = CO2_ABSORB_ON_TAU_S if co2_target > self._co2_load_fraction else CO2_ABSORB_OFF_TAU_S
                self._co2_load_fraction += (co2_target - self._co2_load_fraction) * -math.expm1(-h * circ / c_tau)
                if co2_target == 0.0 and self._co2_load_fraction < 1e-4:
                    self._co2_load_fraction = 0.0
