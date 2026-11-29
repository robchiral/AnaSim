"""Blood gas samples reported by a point-of-care analyzer."""

from dataclasses import dataclass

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
