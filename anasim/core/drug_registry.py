"""Typed metadata registry for controllable intravenous drugs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from enum import Enum, StrEnum
from types import MappingProxyType

from anasim.patient.patient import Patient
from anasim.patient.pk_models import (
    AdenosinePK,
    AmiodaronePK,
    AtropinePK,
    BupivacainePK,
    ClevidipinePK,
    DantrolenePK,
    DexmedetomidinePK,
    DobutaminePK,
    EphedrinePK,
    EpinephrinePK,
    EsmololPK,
    EtomidatePK,
    FentanylPK,
    FlumazenilPK,
    FurosemidePK,
    GlycopyrrolatePK,
    HeparinPK,
    HydromorphonePK,
    InsulinPK,
    KetaminePK,
    LabetalolPK,
    LidocainePK,
    MammillaryPK,
    MethyleneBluePK,
    MidazolamPK,
    MilrinonePK,
    MorphinePK,
    NaloxonePK,
    NeostigminePK,
    NicardipinePK,
    NitroglycerinPK,
    NorepinephrinePK,
    PhenylephrinePK,
    PropofolPKEleveld,
    ProtaminePK,
    RemifentanilPKEleveld,
    RemimazolamPK,
    RocuroniumPK,
    RopivacainePK,
    SuccinylcholinePK,
    TranexamicAcidPK,
    VasopressinPK,
)

from .state import SimulationConfig, SimulationState

PKFactory = Callable[[Patient, SimulationConfig], MammillaryPK]


def _from_patient(model: Callable[[Patient], MammillaryPK]) -> PKFactory:
    return lambda patient, _config: model(patient)


def _propofol(patient: Patient, config: SimulationConfig) -> MammillaryPK:
    return PropofolPKEleveld(patient, concomitant_opioids=config.concomitant_opioids)


def _remimazolam(patient: Patient, config: SimulationConfig) -> MammillaryPK:
    return RemimazolamPK(patient, concomitant_opioids=config.concomitant_opioids)


class TCIMode(StrEnum):
    """Supported TCI target compartments."""

    PLASMA = "plasma"
    EFFECT_SITE = "effect_site"


class MaxRateBasis(Enum):
    """Units used to express a TCI pump rate limit."""

    PER_KG_HOUR = "per_kg_hour"
    ABSOLUTE_PER_MINUTE = "absolute_per_minute"


@dataclass(frozen=True, slots=True)
class MaxRatePolicy:
    """Convert a TCI rate limit to the PK model's per-second units."""

    basis: MaxRateBasis
    value: float

    def internal_rate(self, weight_kg: float) -> float:
        weight_kg = max(0.0, weight_kg)
        if self.basis is MaxRateBasis.PER_KG_HOUR:
            return weight_kg * self.value / 3600.0
        if self.basis is MaxRateBasis.ABSOLUTE_PER_MINUTE:
            return self.value / 60.0
        raise ValueError(f"Unsupported max-rate basis: {self.basis}")


@dataclass(frozen=True, slots=True)
class DrugSpec:
    """PK, bolus, infusion, TCI, and UI metadata for one drug.

    Infusion and TCI fields are None when those controls are unavailable.
    ce_field and cp_field name the SimulationState fields for effect-site
    and plasma concentrations.
    """

    key: str
    name: str
    generic_name: str
    pk_model: PKFactory
    bolus_unit: str
    default_bolus: float
    bolus_model_scale: float
    ce_field: str | None = None
    cp_field: str | None = None
    rate_unit: str | None = None
    internal_rate_unit: str | None = None
    max_display_rate: float | None = None
    tci_unit: str | None = None
    tci_range: tuple[float, float] | None = None
    max_rate: MaxRatePolicy | None = None
    bolus_per_kg: bool = False  # default_bolus is per kg of body weight
    default_bolus_max: float | None = None
    allow_bolus: bool = True
    max_bolus: float = 1000.0
    max_c1: float | None = None
    show_in_ui: bool = True

    def default_bolus_for(self, weight_kg: float) -> float:
        dose = round(self.default_bolus * weight_kg, 1) if self.bolus_per_kg else self.default_bolus
        if self.default_bolus_max is not None:
            return min(dose, self.default_bolus_max)
        return dose

    @property
    def has_infusion(self) -> bool:
        return self.rate_unit is not None

    @property
    def has_tci(self) -> bool:
        return self.tci_unit is not None


DRUG_REGISTRY = (
    DrugSpec(
        key="propofol",
        name="Propofol 10 mg/mL",
        rate_unit="mcg/kg/min",
        internal_rate_unit="mg/sec",
        max_display_rate=300.0,
        bolus_unit="mg",
        default_bolus=150.0,
        bolus_model_scale=1.0,
        pk_model=_propofol,
        ce_field="propofol_ce",
        cp_field="propofol_cp",
        generic_name="Propofol",
        tci_unit="mcg/mL",
        tci_range=(0.0, 10.0),
        # Syringe-pump limit: 1200 mL/h of 10 mg/mL.
        max_rate=MaxRatePolicy(MaxRateBasis.ABSOLUTE_PER_MINUTE, 200.0),
        max_bolus=500.0,
        max_c1=250.0,
    ),
    DrugSpec(
        key="remi",
        name="Remifentanil 50 mcg/mL",
        rate_unit="mcg/kg/min",
        internal_rate_unit="ug/sec",
        max_display_rate=2.0,
        bolus_unit="mcg",
        default_bolus=10.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(RemifentanilPKEleveld),
        ce_field="remi_ce",
        cp_field="remi_cp",
        generic_name="Remifentanil",
        tci_unit="ng/mL",
        tci_range=(0.0, 10.0),
        # Syringe-pump limit: 1200 mL/h of 50 mcg/mL.
        max_rate=MaxRatePolicy(MaxRateBasis.ABSOLUTE_PER_MINUTE, 1000.0),
        max_bolus=200.0,
        max_c1=150.0,
    ),
    DrugSpec(
        key="fentanyl",
        name="Fentanyl 50 mcg/mL",
        rate_unit="mcg/hr",
        internal_rate_unit="ug/sec",
        max_display_rate=1000.0,
        bolus_unit="mcg",
        default_bolus=50.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(FentanylPK),
        ce_field="fentanyl_ce",
        cp_field="fentanyl_cp",
        generic_name="Fentanyl",
        tci_unit="ng/mL",
        tci_range=(0.0, 10.0),
        # Syringe-pump limit: 1200 mL/h of 50 mcg/mL.
        max_rate=MaxRatePolicy(MaxRateBasis.ABSOLUTE_PER_MINUTE, 1000.0),
        max_c1=400.0,
    ),
    DrugSpec(
        key="morphine",
        name="Morphine 1 mg/mL",
        rate_unit="mg/hr",
        internal_rate_unit="ug/sec",
        max_display_rate=100.0,
        bolus_unit="mg",
        default_bolus=2.0,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(MorphinePK),
        ce_field="morphine_ce",
        cp_field="morphine_cp",
        generic_name="Morphine",
        max_bolus=50.0,
        max_c1=5000.0,
    ),
    DrugSpec(
        key="hydromorphone",
        name="Hydromorphone 0.2 mg/mL",
        rate_unit="mg/hr",
        internal_rate_unit="ug/sec",
        max_display_rate=20.0,
        bolus_unit="mg",
        default_bolus=0.4,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(HydromorphonePK),
        ce_field="hydromorphone_ce",
        cp_field="hydromorphone_cp",
        generic_name="Hydromorphone",
        max_bolus=10.0,
        max_c1=1500.0,
    ),
    DrugSpec(
        key="atropine",
        name="Atropine 0.1 mg/mL",
        bolus_unit="mg",
        default_bolus=0.5,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(AtropinePK),
        ce_field="atropine_ce",
        generic_name="Atropine",
        max_bolus=5.0,
        max_c1=500.0,
    ),
    DrugSpec(
        key="ephedrine",
        name="Ephedrine 5 mg/mL",
        bolus_unit="mg",
        default_bolus=5.0,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(EphedrinePK),
        ce_field="ephedrine_ce",
        generic_name="Ephedrine",
        max_bolus=100.0,
        max_c1=2500.0,
    ),
    DrugSpec(
        key="succinylcholine",
        name="Succinylcholine 20 mg/mL",
        bolus_unit="mg",
        default_bolus=100.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(SuccinylcholinePK),
        ce_field="succinylcholine_ce",
        generic_name="Succinylcholine",
        max_bolus=400.0,
        max_c1=1500.0,
    ),
    DrugSpec(
        key="midazolam",
        name="Midazolam 1 mg/mL",
        rate_unit="mg/hr",
        internal_rate_unit="ug/sec",
        max_display_rate=50.0,
        bolus_unit="mg",
        default_bolus=2.0,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(MidazolamPK),
        ce_field="midazolam_ce",
        generic_name="Midazolam",
        max_bolus=25.0,
        max_c1=8000.0,
    ),
    DrugSpec(
        key="remimazolam",
        name="Remimazolam 2.5 mg/mL",
        rate_unit="mg/kg/hr",
        internal_rate_unit="mg/sec",
        max_display_rate=12.0,
        bolus_unit="mg",
        default_bolus=5.0,
        bolus_model_scale=1.0,
        pk_model=_remimazolam,
        ce_field="remimazolam_ce",
        cp_field="remimazolam_cp",
        generic_name="Remimazolam",
        tci_unit="mcg/mL",
        tci_range=(0.0, 4.0),
        # Labeled maximum GA induction rate: 12 mg/kg/h (Doi 2020; Eleveld 2025).
        max_rate=MaxRatePolicy(MaxRateBasis.PER_KG_HOUR, 12.0),
        max_bolus=50.0,
        max_c1=40.0,
    ),
    DrugSpec(
        key="etomidate",
        name="Etomidate 2 mg/mL",
        bolus_unit="mg",
        default_bolus=20.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(EtomidatePK),
        ce_field="etomidate_ce",
        generic_name="Etomidate",
        max_bolus=100.0,
        max_c1=50.0,
    ),
    DrugSpec(
        key="ketamine",
        name="Ketamine 10 mg/mL",
        rate_unit="mg/kg/hr",
        internal_rate_unit="mg/sec",
        max_display_rate=25.0,
        bolus_unit="mg",
        default_bolus=50.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(KetaminePK),
        ce_field="ketamine_ce",
        generic_name="Ketamine",
        max_bolus=500.0,
        max_c1=60.0,
    ),
    DrugSpec(
        key="dexmedetomidine",
        name="Dexmedetomidine 4 mcg/mL",
        rate_unit="mcg/kg/hr",
        internal_rate_unit="ug/sec",
        max_display_rate=3.0,
        bolus_unit="mcg",
        default_bolus=0.5,
        bolus_per_kg=True,
        default_bolus_max=100.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(DexmedetomidinePK),
        ce_field="dexmedetomidine_ce",
        cp_field="dexmedetomidine_cp",
        generic_name="Dexmedetomidine",
        tci_unit="ng/mL",
        tci_range=(0.0, 4.0),
        # 6 mcg/kg/h TCI cap (steps 1-4 ng/mL in Hannivoort 2015 and Colin 2017a, 2017b) limits acute pressor spikes.
        max_rate=MaxRatePolicy(MaxRateBasis.PER_KG_HOUR, 6.0),
        max_bolus=100.0,
        max_c1=150.0,
    ),
    DrugSpec(
        key="lidocaine",
        name="Lidocaine 20 mg/mL",
        rate_unit="mg/kg/hr",
        internal_rate_unit="mg/sec",
        max_display_rate=25.0,
        bolus_unit="mg",
        default_bolus=100.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(LidocainePK),
        ce_field="lidocaine_ce",
        generic_name="Lidocaine",
        max_bolus=2000.0,
        max_c1=200.0,
    ),
    DrugSpec(
        key="bupivacaine",
        name="Bupivacaine 5 mg/mL",
        bolus_unit="mg",
        default_bolus=25.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(BupivacainePK),
        ce_field="bupivacaine_ce",
        generic_name="Bupivacaine",
        max_bolus=500.0,
        max_c1=200.0,
        show_in_ui=False,
    ),
    DrugSpec(
        key="ropivacaine",
        name="Ropivacaine 5 mg/mL",
        bolus_unit="mg",
        default_bolus=25.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(RopivacainePK),
        ce_field="ropivacaine_ce",
        generic_name="Ropivacaine",
        max_bolus=500.0,
        max_c1=200.0,
        show_in_ui=False,
    ),
    DrugSpec(
        key="amiodarone",
        name="Amiodarone 1.5 mg/mL",
        rate_unit="mg/min",
        internal_rate_unit="mg/sec",
        max_display_rate=50.0,
        bolus_unit="mg",
        default_bolus=150.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(AmiodaronePK),
        ce_field="amiodarone_ce",
        generic_name="Amiodarone",
        max_bolus=450.0,
        max_c1=80.0,
    ),
    DrugSpec(
        key="nore",
        name="Norepinephrine 16 mcg/mL",
        rate_unit="mcg/min",
        internal_rate_unit="ug/sec",
        max_display_rate=100.0,
        bolus_unit="mcg",
        default_bolus=10.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(NorepinephrinePK),
        ce_field="nore_ce",
        generic_name="Norepinephrine",
        max_bolus=200.0,
        max_c1=250.0,
    ),
    DrugSpec(
        key="vaso",
        name="Vasopressin 1 U/mL",
        rate_unit="U/min",
        internal_rate_unit="mU/sec",
        max_display_rate=0.2,
        bolus_unit="U",
        default_bolus=1.0,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(VasopressinPK),
        ce_field="vaso_ce",
        generic_name="Vasopressin",
        max_bolus=40.0,
        max_c1=10000.0,
    ),
    DrugSpec(
        key="phenyl",
        name="Phenylephrine 100 mcg/mL",
        rate_unit="mcg/min",
        internal_rate_unit="ug/sec",
        max_display_rate=500.0,
        bolus_unit="mcg",
        default_bolus=100.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(PhenylephrinePK),
        ce_field="phenyl_ce",
        generic_name="Phenylephrine",
        max_bolus=500.0,
        max_c1=300.0,
    ),
    DrugSpec(
        key="epi",
        name="Epinephrine 10 mcg/mL",
        rate_unit="mcg/min",
        internal_rate_unit="ug/sec",
        max_display_rate=100.0,
        bolus_unit="mcg",
        default_bolus=10.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(EpinephrinePK),
        ce_field="epi_ce",
        generic_name="Epinephrine",
        max_c1=5000.0,
    ),
    DrugSpec(
        key="dobu",
        name="Dobutamine 1 mg/mL",
        rate_unit="mcg/kg/min",
        internal_rate_unit="ug/sec",
        max_display_rate=40.0,
        bolus_unit="mcg",
        default_bolus=0.0,
        allow_bolus=False,
        bolus_model_scale=1.0,
        pk_model=_from_patient(DobutaminePK),
        ce_field="dobu_ce",
        generic_name="Dobutamine",
        max_bolus=10000.0,
        max_c1=1500.0,
    ),
    DrugSpec(
        key="milri",
        name="Milrinone 200 mcg/mL",
        rate_unit="mcg/kg/min",
        internal_rate_unit="ug/sec",
        max_display_rate=2.0,
        bolus_unit="mcg",
        default_bolus=0.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(MilrinonePK),
        ce_field="mil_ce",
        generic_name="Milrinone",
        max_bolus=10000.0,
        max_c1=2500.0,
    ),
    DrugSpec(
        key="nitroglycerin",
        name="Nitroglycerin 200 mcg/mL",
        rate_unit="mcg/min",
        internal_rate_unit="ug/sec",
        max_display_rate=500.0,
        bolus_unit="mcg",
        default_bolus=50.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(NitroglycerinPK),
        ce_field="nitroglycerin_ce",
        generic_name="Nitroglycerin",
        max_bolus=2000.0,
        max_c1=500.0,
    ),
    DrugSpec(
        key="nicardipine",
        name="Nicardipine 0.1 mg/mL",
        rate_unit="mg/hr",
        internal_rate_unit="ug/sec",
        max_display_rate=30.0,
        bolus_unit="mg",
        default_bolus=0.5,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(NicardipinePK),
        ce_field="nicardipine_ce",
        generic_name="Nicardipine",
        max_bolus=10.0,
        max_c1=2000.0,
    ),
    DrugSpec(
        key="clevidipine",
        name="Clevidipine 0.5 mg/mL",
        rate_unit="mg/hr",
        internal_rate_unit="ug/sec",
        max_display_rate=32.0,
        bolus_unit="mg",
        default_bolus=0.0,
        allow_bolus=False,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(ClevidipinePK),
        ce_field="clevidipine_ce",
        generic_name="Clevidipine",
        max_bolus=10.0,
        max_c1=1000.0,
    ),
    DrugSpec(
        key="furosemide",
        name="Furosemide 10 mg/mL",
        rate_unit="mg/hr",
        internal_rate_unit="mg/sec",
        max_display_rate=100.0,
        bolus_unit="mg",
        default_bolus=20.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(FurosemidePK),
        ce_field="furosemide_ce",
        generic_name="Furosemide",
        max_bolus=400.0,
        max_c1=200.0,
    ),
    DrugSpec(
        key="adenosine",
        name="Adenosine 3 mg/mL",
        bolus_unit="mg",
        default_bolus=6.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(AdenosinePK),
        ce_field="adenosine_ce",
        generic_name="Adenosine",
        max_bolus=24.0,
        max_c1=50.0,
    ),
    DrugSpec(
        key="esmolol",
        name="Esmolol 10 mg/mL",
        rate_unit="mcg/kg/min",
        internal_rate_unit="mg/sec",
        max_display_rate=500.0,
        bolus_unit="mg",
        default_bolus=30.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(EsmololPK),
        ce_field="esmolol_ce",
        generic_name="Esmolol",
        max_bolus=500.0,
        max_c1=60.0,
    ),
    DrugSpec(
        key="labetalol",
        name="Labetalol 5 mg/mL",
        bolus_unit="mg",
        default_bolus=10.0,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(LabetalolPK),
        ce_field="labetalol_ce",
        generic_name="Labetalol",
        max_bolus=300.0,
        max_c1=6000.0,
    ),
    DrugSpec(
        key="glyco",
        name="Glycopyrrolate 0.2 mg/mL",
        bolus_unit="mg",
        default_bolus=0.2,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(GlycopyrrolatePK),
        ce_field="glyco_ce",
        generic_name="Glycopyrrolate",
        max_bolus=2.0,
        max_c1=400.0,
    ),
    DrugSpec(
        key="neostigmine",
        name="Neostigmine 1 mg/mL",
        bolus_unit="mg",
        default_bolus=0.04,
        bolus_per_kg=True,
        default_bolus_max=5.0,
        bolus_model_scale=1000.0,
        pk_model=_from_patient(NeostigminePK),
        ce_field="neostigmine_ce",
        generic_name="Neostigmine",
        max_bolus=10.0,
        max_c1=800.0,
    ),
    DrugSpec(
        key="roc",
        name="Rocuronium 10 mg/mL",
        rate_unit="mcg/kg/min",
        internal_rate_unit="mg/sec",
        max_display_rate=50.0,
        bolus_unit="mg",
        default_bolus=50.0,
        bolus_model_scale=1.0,
        pk_model=_from_patient(RocuroniumPK),
        generic_name="Rocuronium",
        max_bolus=300.0,
        max_c1=150.0,
    ),
    DrugSpec(
        key="dantrolene",
        name="Dantrolene",
        generic_name="Dantrolene",
        pk_model=_from_patient(DantrolenePK),
        bolus_unit="mg",
        default_bolus=2.5,
        bolus_per_kg=True,
        bolus_model_scale=1.0,
        ce_field="dantrolene_ce",
        max_bolus=500.0,
        max_c1=120.0,
    ),
    DrugSpec(
        key="heparin",
        name="Heparin 1000 U/mL",
        generic_name="Heparin",
        pk_model=_from_patient(HeparinPK),
        rate_unit="U/hr",
        internal_rate_unit="u/sec",
        max_display_rate=10000.0,
        bolus_unit="U",
        default_bolus=80.0,
        bolus_per_kg=True,
        bolus_model_scale=1.0,
        max_bolus=100000.0,
        max_c1=40000.0,
    ),
    DrugSpec(
        key="protamine",
        name="Protamine 10 mg/mL",
        generic_name="Protamine",
        pk_model=_from_patient(ProtaminePK),
        rate_unit="mg/min",
        internal_rate_unit="mg/sec",
        max_display_rate=100.0,
        bolus_unit="mg",
        default_bolus=50.0,
        bolus_model_scale=1.0,
        max_bolus=500.0,
        max_c1=250.0,
    ),
    DrugSpec(
        key="insulin",
        name="Insulin (regular) 1 U/mL",
        generic_name="Insulin",
        pk_model=_from_patient(InsulinPK),
        rate_unit="U/hr",
        internal_rate_unit="mU/sec",
        max_display_rate=50.0,
        bolus_unit="U",
        default_bolus=5.0,
        bolus_model_scale=1000.0,
        max_bolus=100.0,
        max_c1=60000.0,
    ),
    DrugSpec(
        key="naloxone",
        name="Naloxone 0.4 mg/mL",
        generic_name="Naloxone",
        pk_model=_from_patient(NaloxonePK),
        rate_unit="mg/hr",
        internal_rate_unit="ug/sec",
        max_display_rate=5.0,
        bolus_unit="mg",
        default_bolus=0.04,
        bolus_model_scale=1000.0,
        ce_field="naloxone_ce",
        max_bolus=10.0,
        max_c1=2000.0,
    ),
    DrugSpec(
        key="flumazenil",
        name="Flumazenil 0.1 mg/mL",
        generic_name="Flumazenil",
        pk_model=_from_patient(FlumazenilPK),
        bolus_unit="mg",
        default_bolus=0.2,
        bolus_model_scale=1000.0,
        ce_field="flumazenil_ce",
        max_bolus=5.0,
        max_c1=500.0,
    ),
    DrugSpec(
        key="methylene_blue",
        name="Methylene blue 10 mg/mL",
        generic_name="Methylene blue",
        pk_model=_from_patient(MethyleneBluePK),
        bolus_unit="mg",
        default_bolus=1.5,
        bolus_per_kg=True,
        bolus_model_scale=1.0,
        ce_field="methylene_blue_ce",
        max_bolus=300.0,
    ),
    DrugSpec(
        key="txa",
        name="Tranexamic acid 100 mg/mL",
        generic_name="Tranexamic acid",
        pk_model=_from_patient(TranexamicAcidPK),
        rate_unit="mg/hr",
        internal_rate_unit="mg/sec",
        max_display_rate=2000.0,
        bolus_unit="mg",
        default_bolus=1000.0,
        bolus_model_scale=1.0,
        cp_field="txa_cp",
        max_bolus=2000.0,
    ),
)


def _ensure_unique_attribute(attribute: str) -> None:
    seen = set()
    for spec in DRUG_REGISTRY:
        value = getattr(spec, attribute)
        if value is None:
            continue
        if value in seen:
            raise ValueError(f"Drug registry contains duplicate {attribute}: {value!r}")
        seen.add(value)


def _bolus_index() -> dict[str, DrugSpec]:
    index: dict[str, DrugSpec] = {}
    for spec in DRUG_REGISTRY:
        for alias in (spec.key, spec.name, spec.generic_name):
            normalized = alias.strip().casefold()
            existing = index.get(normalized)
            if existing is not None and existing is not spec:
                raise ValueError(
                    f"Drug registry contains duplicate bolus alias: {alias!r}"
                )
            index[normalized] = spec
    return index


_STATE_FIELDS = {field.name for field in fields(SimulationState)}
for _attribute in ("key", "ce_field", "cp_field"):
    _ensure_unique_attribute(_attribute)
for _spec in DRUG_REGISTRY:
    if _spec.key != _spec.key.strip().casefold():
        raise ValueError(f"Drug key must be normalized: {_spec.key!r}")
    infusion_fields = (_spec.rate_unit, _spec.internal_rate_unit, _spec.max_display_rate)
    if any(field is None for field in infusion_fields) != all(field is None for field in infusion_fields):
        raise ValueError(f"Incomplete infusion metadata for {_spec.key}")
    if _spec.max_display_rate is not None and _spec.max_display_rate <= 0.0:
        raise ValueError(f"Invalid max_display_rate for {_spec.key}: {_spec.max_display_rate!r}")
    if _spec.has_tci:
        if not _spec.has_infusion or _spec.max_rate is None:
            raise ValueError(f"Incomplete TCI metadata for {_spec.key}")
        if _spec.tci_range is None or _spec.tci_range[0] < 0.0 or _spec.tci_range[0] >= _spec.tci_range[1]:
            raise ValueError(f"Invalid TCI range for {_spec.key}: {_spec.tci_range!r}")
    if _spec.default_bolus < 0.0 or _spec.bolus_model_scale <= 0.0:
        raise ValueError(f"Invalid bolus metadata for {_spec.key}")
    if _spec.default_bolus_max is not None and _spec.default_bolus_max <= 0.0:
        raise ValueError(f"Invalid default_bolus_max for {_spec.key}")
    for _field in (_spec.ce_field, _spec.cp_field):
        if _field is not None and _field not in _STATE_FIELDS:
            raise ValueError(f"{_spec.key} projects to unknown state field {_field!r}")

DRUGS_BY_KEY = MappingProxyType({spec.key: spec for spec in DRUG_REGISTRY})
DRUGS_BY_BOLUS_NAME = MappingProxyType(_bolus_index())


def get_drug_spec(key: str) -> DrugSpec:
    """Return the canonical spec for a controller key."""
    try:
        return DRUGS_BY_KEY[key.strip().casefold()]
    except (AttributeError, KeyError) as exc:
        raise ValueError(f"Unknown controllable drug: {key!r}") from exc


def resolve_bolus_drug(name: str) -> DrugSpec:
    """Resolve a canonical key, UI name, or clinical drug name for bolus delivery."""
    try:
        return DRUGS_BY_BOLUS_NAME[name.strip().casefold()]
    except (AttributeError, KeyError) as exc:
        raise ValueError(f"Unknown bolus drug: {name!r}") from exc
