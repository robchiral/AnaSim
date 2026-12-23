"""Zero-NumPy setup catalog for fast Pyodide startup before engine modules load."""

from __future__ import annotations

import json

from anasim import __version__
from anasim.patient import domain
from anasim.scenarios import SCENARIO_REGISTRY

_JSON_SEPARATORS = (",", ":")


def catalog_data() -> dict:
    """Return the choices the setup screen offers as a plain dict."""
    return {
        "version": __version__,
        "scenarios": [
            {
                "id": spec.id,
                "label": spec.label,
                "summary": spec.summary,
                "category": spec.category if spec.category is not None else ("crisis" if spec.surgery else "routine"),
                "start_mode": spec.start_mode,
                "maint_type": spec.maint_type,
                "arterial_line": spec.arterial_line,
                "central_line": spec.central_line,
            }
            for spec in SCENARIO_REGISTRY
        ],
        "ranges": {
            "age": domain.AGE_RANGE_YEARS,
            "weight": domain.WEIGHT_RANGE_KG,
            "height": domain.HEIGHT_RANGE_CM,
            "baseline_hb": domain.HEMOGLOBIN_RANGE_G_DL,
            "baseline_glucose": domain.BASELINE_GLUCOSE_RANGE_MG_DL,
            "creatinine_clearance_ml_min": domain.CREATININE_CLEARANCE_RANGE_ML_MIN,
            "gestational_age_weeks": domain.GESTATIONAL_AGE_RANGE_WEEKS,
        },
    }


def catalog() -> str:
    """Return the choices the setup screen offers, as JSON."""
    return json.dumps(catalog_data(), separators=_JSON_SEPARATORS)
