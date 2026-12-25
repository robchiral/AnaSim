# AnaSim models

This guide explains how AnaSim models the patient, drugs, physiology,
anesthesia machine, monitors, and clinical cases, and which published studies
each model is based on. The [architecture guide](ARCHITECTURE.md) covers code
structure and step order, and [Model references](REFERENCES.md) lists the cited
studies.

AnaSim connects published models that were each developed in their own study
populations, using calibrations to join them and to represent patient
conditions. Exact equations, thresholds, and coefficients are documented in the
code.

## Supported patient domain

AnaSim models adults aged 18 to 85 years within the [input
limits](CLI_USAGE.md#fields) for body size, hemoglobin, organ function, and
coexisting conditions.

### Patient conditions

Coronary artery disease lowers coronary flow reserve, which makes myocardial
oxygen delivery fall steeply when diastolic blood pressure drops.

Heart failure alters resting cardiac output, filling pressure, and sensitivity
to preload and afterload (Schwartzenberg 2012; Westermann 2008). In heart
failure with reduced ejection fraction (HFrEF), stroke volume is sensitive to
afterload, does not rise with fluid loading, and falls less when induction
reduces preload, consistent with findings in low-output cardiac surgical
patients (Sherry 1995). Vasodilation raises stroke volume substantially in HFrEF
(Schwartzenberg 2012), capped in the model at 30% above baseline. In
heart failure with preserved ejection fraction (HFpEF), the stiffer ventricle
fills poorly during tachycardia, lowering stroke volume so atrial pacing raises
cardiac output only modestly at rest (Westermann 2008) and fails to increase
peak output during exercise (Reddy 2023), while arterial vasodilation adds
little stroke volume (Schwartzenberg 2012). In both forms of heart
failure, inotropes and inodilators unload high left atrial pressure (extended
from milrinone data in severe congestive heart failure in Baim 1983).
Beta-receptor downregulation blunts catecholamine inotropy while preserving
calcium responsiveness in failing myocardium (Fowler 1986). AnaSim attenuates
both inotropic and chronotropic catecholamine reserve in HFrEF (consistent with
modest post-bypass catecholamine responses in Steen 1978), attenuates only
inotropic reserve in HFpEF, and keeps milrinone and calcium effects intact. Chronic left atrial hypertension increases pulmonary
lymphatic drainage, so pulmonary edema begins at a higher filling pressure,
though the margin above resting pressure remains narrower than in a normal
heart.

COPD combines persistent airflow obstruction, hyperinflation, gas trapping,
increased parallel alveolar dead space, elevated baseline pulmonary vascular
resistance, and impaired gas exchange while keeping resting PaCO₂ normal.
Trapped gas in hyperinflated alveoli is modeled separately from the rapidly
exchangeable alveolar oxygen store, so severe COPD does not prolong apneic
oxygenation beyond that of a healthy lung. Acute bronchospasm adds on top of
baseline obstruction and dead space.

Obesity lowers supine functional residual capacity (FRC) and respiratory
compliance, raises airway resistance and atelectatic shunt, and increases the
airway pressures required to reopen alveoli and prevent absorption closure
(Pelosi 1998; Hedenstierna and Edmark 2015).

Type 2 diabetes adds hepatic and peripheral insulin resistance (Kolterman 1981),
higher maximal renal glucose reabsorption and splay (DeFronzo 2013), blunted
glucose-stimulated insulin secretion, and a default fasting blood glucose of
150 mg/dL.

Pregnancy alters maternal blood volume, plasma volume, cardiac output, and
renal filtration (Dallmann 2017), FRC and ventilatory drive (Contreras 1991),
and term static respiratory compliance through chest-wall stiffening with
preserved intrinsic lung compliance (Gee 1967; Marx 1970), along with heart rate,
metabolism, and resting PaCO₂ across gestational age. Late-pregnancy
interstitial water is calibrated against cesarean calcium dilution data (Ansari
2025). In late pregnancy, the supine position compresses venous return and the
left lateral position restores it (Humphries 2019). Pregnancy lowers the minimum
alveolar concentration (MAC) of inhaled anesthetics, scaled up to a 28%
reduction by 14 weeks from early-pregnancy (8 to 12 weeks) isoflurane data (Gin
and Chan 1994), lowers propofol effect-site EC₅₀ modestly across gestation
(extrapolated from early-pregnancy predicted Ce data in Mongardon 2009, kept
modest because Higuchi 2001 found no significant venous C₅₀ shift in early
pregnancy), and expands the central distribution volume of intravenous drugs in
proportion to maternal blood volume and extracellular water (Dallmann 2017;
Ansari 2025).
Other drug responses otherwise use the standard adult calibrations (drug-specific
pregnancy adjustments for local anesthetics, insulin, and neuraxial block are
noted in their sections).

### Patient variability

When `patient_variability` is off, every patient has the typical response for
their demographics and conditions. When it is on, each session draws a fixed
patient profile from the session seed across these sources of variability:

- propofol kinetics and bispectral index (BIS) sensitivity (Eleveld 2018), with
  standard deviations halved to match VitalDB inductions with total intravenous
  anesthesia (TIVA)
- remifentanil kinetics (Eleveld 2017) and fentanyl kinetics (Bae 2020)
- sevoflurane potency for awakening and noxious stimuli (Heyse 2012)
- the effects of propofol and opioids on vascular resistance (Su 2023), using
  the same spread for sevoflurane as for propofol
- resting sympathetic tone, which shifts baseline cardiac output and vascular
  resistance reciprocally while keeping resting MAP steady (Keir 2020;
  Charkoudian 2005, 2006), and preoperative functional volume status modeled as
  venous capacitance variability around the euvolemic baseline (Jacob 2008;
  Bundgaard-Nielsen 2010)
- the timing, sensitivity, and shape of the respiratory-rate response to
  morphine and hydromorphone (Olofsen 2026)

## Pharmacokinetics

Each intravenous drug uses a compartmental pharmacokinetic (PK) model with a
central compartment, up to two peripheral compartments, and effect sites for
its clinical actions.

| Drug | Model |
|------|-------|
| Propofol | Eleveld 2018 arterial model with its opioid covariate; cirrhosis enlarges distribution volumes (Servin 1990) |
| Remifentanil | Eleveld 2017, with deep peripheral volume capped toward lean mass in severe obesity (following Egan 1998) |
| Fentanyl | Bae 2020 up to 70 kg, scaled by pharmacokinetic mass at higher weights (Shibutani 2004); clearance scales with hepatic function |
| Morphine and hydromorphone | Meissner 2025, scaled with fat-free mass, age, and hepatic and renal function; renal impairment accumulates active morphine-6-glucuronide (Osborne 1993), and rapid morphine boluses trigger rate- and dose-dependent mast-cell histamine release (Rosow 1982; Philbin 1981) |
| Midazolam | Albrecht 1999, with age-dependent distribution and effect-site equilibration; clearance scales with hepatic function |
| Etomidate | Arden 1986, with age-dependent central volume and clearance; clearance scales with hepatic function (Van Hamme 1978) |
| Ketamine | Kamp 2020, with hepatic clearance scaling, a cardiac-output effect site (S-ketamine equilibration in Kamp 2021 applied to racemic ketamine), and a faster calibrated heart-rate effect site |
| Dexmedetomidine | Hannivoort 2015 arterial three-compartment model, applying lean-weight clearance and partial adipose volume scaling (Morse 2020) above AnaSim's BMI 27 threshold, cardiac-output clearance scaling (Dutta 2000), renal preservation (De Wolf 2001), hepatic impairment scaling (Weerink 2017), and separate effect sites for BIS, sedation, and chronotropy (Colin 2017a, 2017b) plus calibrated sympatholytic and vascular effect sites (time course informed by Bloor 1992 and Talke 2003) |
| Lidocaine, bupivacaine, and ropivacaine | Lidocaine uses Foong 2025 (cirrhosis enlarges volumes and lowers hepatic clearance; Thomson 1973). Bupivacaine and ropivacaine use the Olofsen 2008 arterial three-compartment model (levobupivacaine parameters applied to bupivacaine, consistent with Burm 1987, 1994, Lee 1989, and Emanuelsson 1997), with cirrhosis lowering clearance and expanding peripheral distribution volume (end-stage liver disease ropivacaine data in Jokinen 2007, extended to homologous bupivacaine); all three use biphasic epidural absorption pools slowed by co-administered epinephrine |
| Naloxone, flumazenil, and methylene blue | Naloxone uses the Yassen 2007b arterial two-compartment model (consistent with Ngai 1976 and Dowling 2008); flumazenil uses a two-compartment model anchored to Roncari 1986 and Klotz and Kanto 1988; methylene blue uses a calibrated two-compartment model for methemoglobin reduction, propofol sparing, and vasoplegia rescue |
| Amiodarone | Korth-Bradley 1996, with hepatic clearance scaling and separate effect sites for bolus vasodilation, contractility and rhythm conversion, and sinus slowing |
| Rocuronium | Kleijn 2011, scaled toward ideal body weight in obesity (Meyhoff 2009); cirrhosis enlarges early distribution volumes (Khuenl-Brady and Sparr 1996; Magorian 1995) and lowers clearance (van Miert 1997), scaled with hepatic function |

Models for succinylcholine, neostigmine, dantrolene, inhaled MDI albuterol
(airway-depot retention with pulmonary-perfusion-gated systemic spillover; Dhand
1996; Duarte 1996), cardiovascular drugs,
insulin, heparin, protamine, and tranexamic acid are covered in their own sections below. In obesity, central volumes and clearances for most
intravenous drugs scale with lean body mass, while deep lipophilic peripheral
compartments and succinylcholine (Ingrande and Lemmens 2010), as well as
dantrolene, keep total-body-weight scaling.

Inhaled anesthetics move among lung, blood, vessel-rich, muscle, bulk fat, and
perivisceral fat compartments. Lean tissue volumes scale with fat-free mass
(6 L VRG and 33 L muscle at the 70 kg male reference; Davis and Mapleson 1981;
Eger and Saidman 2005), while excess body mass expands total adipose volume.
A perivisceral fat subset (2.5 L at reference, scaling with lean mass and BMI)
exchanges volatile agent with the vessel-rich group by intertissue diffusion
(Yasuda 1991; Eger and Saidman 2005; consistent with 8-hour human volunteer
sevoflurane kinetics in Eger 1997). Resting bulk adipose blood flow is anchored
at 2.4 mL/min per 100 mL at the lean reference (Davis and Mapleson 1981; Yasuda
1991) and grows sublinearly with bulk fat volume so total fat perfusion rises
while per-100-mL perfusion declines in obesity (Summers 1996; Frayn and Karpe
2014). Sevoflurane uses measured human blood:gas solubility (0.686; Strum and
Eger 1987) and tissue:blood partition coefficients (brain 1.70, muscle 3.13,
fat 47.5; Yasuda 1989), together with well-stirred hepatic biotransformation
(~3.3% of 1-hour uptake in Shiraishi and Ikeda 1990, scaled in AnaSim by
fat-free mass, hepatic function, perfusion, and core temperature). Moderate cardiac output reductions during routine volatile anesthesia preserve
peripheral flow shares (rat skeletal-muscle microsphere data in Conzen 1992,
extended to adipose flow); below a calibrated 70% of resting cardiac output,
blood flow shifts away from muscle and fat toward the vessel-rich organs while
cerebral autoregulation maintains brain uptake, so hemorrhagic shock speeds up
the rise in brain MAC. The brain effect-site compartment equilibrates at resting cerebral
perfusion (~54 mL/min per 100 mL total brain volume, calibrated near the 53 mL/min
per 100 mL figure in Davis and Mapleson 1981),
decoupled from lumped VRG volume and perivisceral diffusion. Clinical effects
depend on brain partial pressure, expressed as
age-, pregnancy-, and temperature-adjusted MAC (Davis and Mapleson 1981; Yasuda
1991; Mapleson 1996; Nickalls and Mapleson 2003; Gin and Chan 1994). Core
hypothermia increases volatile blood-gas solubility while lowering MAC
continuously down to 18 °C (extrapolated from 29 to 39 °C blood solubility in
Lockwood 1997 and 27 to 37 °C rat halothane and isoflurane MAC data in Vitez
1974), conserving dissolved tissue anesthetic mass
as temperature changes and slowing both uptake and washout.
Arterial volatile partial pressure freezes during zero pulmonary or cardiac flow
and mixes smoothly at very low flow. Unperfused alveolar dead space tracks
inspired volatile gas at the alveolar ventilation-to-FRC rate and mixes into
displayed end-tidal sevoflurane, nitrous oxide, and MAC without altering
perfused alveolar uptake or brain partial pressure. Nitrous oxide uptake
concentrates other gases in the alveoli, and its washout dilutes them.

When blood volume changes, the vascular share of each drug's central volume
scales accordingly. Shed blood removes drug at the current plasma
concentration, so blood loss alone does not dilute or concentrate plasma drug,
whereas fluid shifts conserve drug mass.

Clearance responds to organ function, circulation, temperature, and drug
interactions:

- Non-renal clearances for flow-dependent drugs (including fentanyl, lidocaine,
  morphine, hydromorphone, etomidate, ketamine, dexmedetomidine, naloxone,
  flumazenil, and several vasoactive and local anesthetic agents) scale with
  cardiac output, with fentanyl and lidocaine anchored to anesthetized output
  (Bae 2020; Foong 2025) and dexmedetomidine following Dutta 2000. Low-extraction
  hepatic drugs (midazolam, dantrolene, and amiodarone) decline more gently as
  cardiac output falls.
- Renal perfusion scales only the fraction of renal clearance remaining after
  chronic renal impairment.
- Blood loss lowers propofol and remifentanil clearance based on swine
  hemorrhage studies (Johnson 2001, 2003); volume replacement restores propofol
  clearance (Johnson 2004), and AnaSim applies the same recovery to
  remifentanil. Severe low cardiac output without hypovolemia also reduces
  propofol clearance.
- Core hypothermia slows non-renal metabolic clearance and intercompartmental
  or effect-site transfer across intravenous drugs down to 18 °C (Q10
  extrapolated from 34 °C propofol data in Leslie 1995). Morphine and
  morphine-6-glucuronide clearance slow similarly (Q10 extrapolated to adults
  from hypothermic neonatal encephalopathy data in Favié 2019), rocuronium
  slowing is extrapolated from vecuronium (Caldwell 2000) and hypothermic
  cardiopulmonary bypass data (Smeulers 1995), and resting endogenous
  norepinephrine stays invariant across core temperature shifts.
- Midazolam and propofol slow each other's clearance within clinically studied
  concentrations (Vuyk 2009; Lichtenbelt 2010).

During severe low-flow states and cardiac arrest, drug delivery to organs,
peripheral compartments, and effect sites falls with cardiac output. A drug
given during arrest therefore waits for chest compressions to circulate it,
sugammadex binding waits for circulatory mixing, and endogenous norepinephrine
spillover stops without flow. Blood esterase metabolism of remifentanil,
succinylcholine, and esmolol continues without flow.

## Target-controlled infusion

Target-controlled infusion (TCI) varies infusion rates within pump limits to
reach a predicted plasma or effect-site target. Propofol, remifentanil,
fentanyl, and dexmedetomidine support plasma or effect-site targeting.

As in clinical pumps, TCI for propofol, remifentanil, fentanyl, and
dexmedetomidine uses only age, weight, height, and sex. The
pump prediction does not account for sampled patient variability, pregnancy,
measured creatinine clearance, organ impairment, blood loss, low cardiac output,
or midazolam interactions, so actual patient concentrations can drift
away from the pump target. After major blood loss, for instance, actual
propofol and remifentanil concentrations rise above the displayed target.

Population pump models ignore manual boluses, reset their drug history when
restarted after a manual infusion, and retain their own history across a stop.
Changing a target keeps the active plasma or effect-site mode, and setting a
manual rate turns off TCI for that drug. When a session starts in steady-state
maintenance, `tci_enabled` initializes either a 30-minute TCI pump history or
manual infusions.

## Anesthetic drug effects

Separate effect sites govern BIS, clinical responsiveness, and ventilatory
drive.

| Endpoint | Model |
|----------|-------|
| Baseline BIS | Eleveld 2018 propofol response with age-dependent potency and delay, combined with calibrated sigmoid-Emax curves for sevoflurane (Olofsen and Dahan 1999; Ellerkmann 2004; Soehle 2008; Kanazawa 2017; Purdon 2015; Ni 2019; Kreuzer 2020), etomidate (Kaneda 2011; Lallemand 2003; Arden 1986), midazolam (Glass 1997; Morse 2002), and dexmedetomidine with reversible stimulation arousal (Colin 2017a; Kasuya 2009; Kaskinoro 2011), a paradoxical ketamine shift during depressed background anesthesia or sedation, and a monitor calculation lag capped at 18 seconds (Pilge 2006) |
| Clinical responsiveness | Bouillon 2004a curves for shaking or shouting and for laryngoscopy, with the age effect from Schnider 1999, calibrated propofol scaling, and calibrated propofol clinical equilibration (`0.28/min` at 70 kg, scaled with Eleveld's BIS site; informed by BIS infusion-to-bolus ranges in Doufas 2004 and Struys 2007) |
| Ventilatory depression | Bouillon 2004b propofol response combined with opioid and CO₂ control from Olofsen 2010 |

Two probabilities track clinical depth: `loc` is the probability of no response
to shaking or shouting, and `tol` is the probability of no response to
laryngoscopy. Sevoflurane thresholds follow Kuizenga 2019 and Hannivoort 2016,
with propofol-remifentanil and sevoflurane-remifentanil synergy checked against
Mertens 2003 and Manyam 2006.
Propofol potency for loss of response is scaled so patients become unresponsive
at the BIS values reported in stepped inductions, which are higher in older
adults (Lysakowski 2009), and propofol tolerance of laryngoscopy also rises
gently with age.

For clinical responsiveness, other opioids convert to remifentanil equivalents,
and etomidate and midazolam convert to propofol equivalents, with potencies
adjusted for the patient and endpoint. For BIS, etomidate uses its own
age-invariant sigmoid-Emax curve (`EC₅₀` 0.475 µg/mL whole blood converted from
0.526 µg/mL plasma in Kaneda 2011 via Arden 1986, Hill slope 2.25, oscillatory
floor 27.3), with late
supratherapeutic burst suppression calibrated above Arden 1986's 1 mg/kg
infusion range so 0.2 to 0.4 mg/kg boluses bottom near 34 to 53 in AnaSim
without early burst suppression (bolus BIS data in Lallemand 2003; BIS-guided
etomidate infusion in Möller Petrun and Kamenik 2013). Midazolam
uses an age-scaled sigmoid-Emax BIS curve approaching an EEG plateau near 48
above burst suppression (Glass 1997; Morse 2002; Albrecht 1999), cannot abolish
movement to surgical incision alone, and preserves spontaneous breathing with a
modest rise in PaCO₂ (Marty 1986a). Co-administered with propofol, etomidate, or
sevoflurane, midazolam acts synergistically for hypnosis (Short 1992; Hendrickx
2008) and volatile MAC sparing (halothane data in Inagaki 1993, extended to
sevoflurane; Hendrickx 2008). AnaSim calibrates a smaller BIS synergy with
GABAergic hypnotics than hypnotic synergy (referencing the ~20% cumulative
propofol ED₅₀ reduction to EEG burst suppression after premedication in
Wilder-Smith 2001, whereas sub-hypnotic propofol plus midazolam can still drop
BIS into 40 to 60 despite preserved responsiveness in Vuyk 2004).
Nitrous oxide and ketamine also depress responsiveness. Ketamine adds to opioid
analgesia and blunts responses to noxious stimuli; alone it leaves awake BIS
unchanged (Suzuki 1998), whereas during depressed background anesthesia or
sedation (such as propofol, sevoflurane, etomidate, midazolam, dexmedetomidine,
or high-dose opioids) it shifts BIS upward through high-frequency cortical
activity that persists under neuromuscular block (solo S-ketamine gamma-band EEG
and spectral-entropy activity under rocuronium in Maksimow 2006). The shift is
calibrated to be small at 0.2 mg/kg (Faraoni 2009; Sengupta 2011), moderate at
0.4 to 0.5 mg/kg (Vereecke 2003; Hirota 1999; Hans 2005; Sengupta 2011;
propofol-ketamine induction titration in Sakai 1999), and near
+20 points at 1.0 mg/kg (Hayashi 2007), while tapering smoothly to zero at
awake baseline and deep electrocerebral silence so BIS stays monotonic in every
depressant hypnotic.

Dexmedetomidine lowers BIS along a sleep-like curve calibrated in AnaSim to
approach a plateau above burst suppression (anchored to Colin 2017a, Kasuya
2009, and Kaskinoro 2011) while patients remain rousable at sedative
concentrations (`loc` stays low in Colin 2017a and Weerink 2019, with
age-dependent sensitivity from Weerink 2019). Under sub-anesthetic background depth,
noxious stimulation transiently shifts dexmedetomidine's BIS `EC₅₀` rightward
before relaxing back toward unstimulated sleep (Colin 2017a). With
remifentanil, dexmedetomidine deepens BIS without shifting clinical stimulus
tolerance (applied to BIS from the Patient State Index interaction in Weerink
2019). Co-administered with propofol or sevoflurane, dexmedetomidine lowers
clinical propofol loss-of-responsiveness requirements (Dutta 2001; Peden 2001)
and reduces BIS-guided propofol and sevoflurane requirements symmetrically
(Ohtani 2008; Le Guen 2014) while lowering pure somatic sevoflurane MAC modestly
(Fragen and Fitzgerald 1999).

Lidocaine lowers anesthetic requirements (shown for nitrous oxide in humans and
halothane in dogs in Himes 1977, and for propofol during stimulation in Hans
2010), though lidocaine alone does not produce surgical unresponsiveness.
Opioids well above analgesic concentrations add direct sedation and EEG slowing,
and moderate-to-severe core hypothermia directly depresses consciousness (Brown
2012), descending smoothly into electrocerebral silence near 18 °C across
responsiveness, laryngoscopy tolerance, and BIS (nasopharyngeal electrocerebral
silence at 17.8 °C during deep hypothermic circulatory arrest in Stecker 2001,
extended to BIS).

## Stimulation

BIS arousal during noxious stimulation tracks subcortical nociceptive-sympathetic
attenuation rather than somatic movement tolerance (Guignard 2000; Ryu 2018;
Hao 2025), is blunted by beta-adrenergic blockade (Menigaux 2002) and deep
cortical burst suppression, and vanishes in anoxic brainstem failure. Heart rate
(HR) and mean arterial pressure (MAP) responses use separate, stronger stimulus
intensities (Albertin 2005). Laryngoscopy, supraglottic or oral airway insertion,
or extubation under light anesthesia can trigger laryngospasm whenever brainstem
respiratory drive is intact; upper-airway reflex suppression uses a separate
airway-reflex tolerance that excludes ketamine and caps etomidate well below
propofol (Erhan 2003; Uzun 2007). Laryngospasm does not happen during cardiac
arrest or anoxic brainstem failure, resolves slowly while the patient stays
lightly anesthetized without positive airway pressure, and can be broken rapidly
with succinylcholine, positive airway pressure, or an intravenous propofol bolus
acting at the fast clinical-response site (pediatric series in Afshan 2002;
three-patient report in Nawfal and Baraka 2002).

Propofol lowers baseline blood pressure without blunting the cardiovascular
response to laryngoscopy, whereas opioids blunt that response (Kazama 1997).
This interaction uses propofol at the slower BIS effect site because it was
calibrated at steady concentrations; during the first few minutes after an
induction bolus, the faster clinical-response site reaches roughly twice that
concentration. Etomidate and midazolam are excluded from cardiovascular
stimulus attenuation because neither blunts sympathetic pressor surges alone nor
reduces opioid or volatile MAC-BAR requirements (Samuelson 1981; Stockham 1988;
No 2015; Jiang 2023; Hao 2025), though both still contribute to sustained
hypnosis for intubation readiness.

Cardiovascular stimulus attenuation is evaluated separately from somatic
movement and EEG arousal across three monotonic pathways. First, mu-opioids
combine additively in remifentanil equivalents using isoflurane MAC reduction
(Lang 1996; McEwan 1993; morphine and hydromorphone also convert to
remifentanil equivalents) and blunt pressor and HR surges along separate curves
with saturable propofol potentiation. This unified pathway spans propofol-free
etomidate intubation (Jiang 2023; Hao 2025), clinical propofol-opioid
intubation and skin incision (Billard 1994; Kazama 1998b; Guignard 2000;
Albertin 2005; Sawano 2013), and deep propofol-fentanyl intubation (Kazama
1997), keeping routine bolus induction HR surges intact while reproducing deep
propofol HR suppression. Second, sevoflurane MAC-BAR (with additive nitrous
oxide; Daniel 1998) is shifted by unified mu-opioid exposure and ketamine under
a shared saturating ceiling (maximal opioid sparing near 92% for skin incision
in Katoh 1999a and 85% for laryngoscopy in Bi 2013, and 38 to 40% maximal
ketamine sparing alone for pneumoperitoneum in Chen 2021, extended across
surgical and airway stimuli), checked against remifentanil MAC-BAR at incision
(Albertin 2004). Its intensity scaling from skin incision to tracheal intubation
preserves realistic surges under moderate sevoflurane plus an opioid (Katoh
1999b; Albertin 2005; Takaki 2024). Third, ketamine adds bounded direct NMDA
antinociception (Satsumae 2001) alongside saturable intravenous lidocaine
attenuation capped at 25% (Qi 2013; Kindler 1996; Wilson 1991), therapeutic
intravenous magnesium sulfate blunts intubation pressor and heart-rate surges
through catecholamine suppression (James 1989), and dexmedetomidine lowers
sevoflurane MAC-BAR steeply (pneumoperitoneum MAC-BAR in Yuan 2025, extended
across stimuli) while adding spinal alpha-2 to mu-opioid intubation blunting
(Kunisawa 2009; Lawrence and De Lange 1997). Emergence through Stage II light anesthesia
with a tracheal tube in place and recovered neuromuscular transmission triggers
tracheal-tube bucking and coughing with active expiratory pressure surges that
spike airway pressure alongside transient pressor and heart-rate surges
that opioids, lidocaine, and dexmedetomidine attenuate (IV lidocaine versus
remifentanil in Lee 2011; topical laryngotracheal lidocaine in Minogue 2004;
remifentanil in Lee 2009a; dexmedetomidine in Güler 2005). Smooth tracheal extubation uses a lower
airway-reflex intensity than laryngoscopy (Inomata 1999; Lee 2009a), and
removing a tracheal tube during active circulation elicits a transient 5-minute
sympathoadrenal MAP and HR surge that opioids and esmolol attenuate (Lowrie
1992; Shajar 1999; Nishina 1995; Dyson 1990; Lee 2009a), paired with a modeled
BIS arousal surge. Removing
an SGA or FONA during Stage II light anesthesia opens the same airway-reflex
window (Asai 1998; Mathew and Mathew 2015; Ombaka 2019), and non-drug coma
(cerebral ischemia or CO₂ narcosis) suppresses airway-reflex reactivity
alongside anesthetic drugs.

Supraglottic airway (SGA) and oropharyngeal airway (OPA) placement elicit
smaller, shorter hemodynamic surges than tracheal intubation (Wilson 1992;
Hickey 1990) that are strongly attenuated under opioid-based anesthesia (Kazama
1998a). Placed in light anesthesia without neuromuscular block, SGA and OPA
insertion can also trigger BIS arousal and laryngospasm along device-specific
tolerance thresholds calibrated from LMA and cuffed oropharyngeal airway (COPA)
studies (Heyse 2012; Tanaka 1999; Casati 1999; Tagaito 1998), with a lower
partial-spasm ceiling for OPA than for hypopharyngeal SGA seating; aborted awake
attempts produce only a brief pressor bump without glottic spasm. Emergency
cricothyrotomy (eFONA) triggers a model-calibrated somatic cervical stimulus
matching the peak pressor, heart-rate, BIS arousal, and opioid-blunting scale of
tracheal intubation while bypassing glottic laryngospasm.

Peak HR and MAP surges at intubation follow Ebert 1992, 1995, with HR peaking
ahead of arterial pressure (modeled at 35 s and 45 s, calibrated from the
staggered peaks in Takahashi 2002b). Post-intubation blood pressure and HR recovery follow Billard 1994 and
Sawano 2013 (with the split between stroke volume and vascular resistance taken
from Sawano 2013), checked against Hayakawa-Fujii 2001. In routine clinical
inductions, HR and MAP stay above this isolated response for several minutes. A
clinical intubation response keeps the same staggered peak and calibrated
intubation blunting intensity (`1.64`, anchored to remifentanil intubation vs
incision Ce₅₀ values in Albertin 2005) while decaying three times more
slowly after 45 s; it was selected across five subject-grouped cross-validation
folds on cuff MAP and ECG HR in VitalDB TIVA and propofol-sevoflurane
inductions, remains constrained to return to baseline within 5 min after
etomidate, and is used for replays of recorded cases.

Ongoing surgery combines a drug-attenuated sympathetic response (raising HR and
vascular resistance under light anesthesia in Inada 1997, Katoh 1999a, and
Albertin 2005, plus a calibrated stroke-volume rise in AnaSim) with a persistent
rise in vascular resistance that anesthetics do not abolish. The acute
skin-incision sympathetic surge holds through the first 5 minutes and then
adapts partially over 5 to 15 minutes as the unblocked vasoconstrictor plateau
develops with a 5-minute time constant. Opioids suppress
the sustained HR surge (Jung 2012) while the unblocked vasoconstrictor plateau
is sized to the pre-incision to
intraoperative MAP rise in supine open VitalDB TIVA cases and matches MAP rises
near Katoh's MAC-BAR concentrations.
Additional hemodynamic and respiratory effects of insufflation are described
under [Laparoscopic pneumoperitoneum](#laparoscopic-pneumoperitoneum). Septic
shock removes this surgical increase.
Nociception resets slow MAP feedback just as it resets the baroreflex, so
pressor responses persist while surgical stimulation continues.

In the browser interface, maintenance sessions and intraoperative crisis cases
start during surgery, whereas emergence cases start after surgery ends.

## Neuromuscular block

The [neuromuscular model](../anasim/patient/pd/nmba.py) uses Kleijn 2011 for
rocuronium and sugammadex pharmacokinetics and prejunctional TOF equilibration,
coupled with a faster postjunctional first-twitch (T1) effect site and separate
T1 and TOF-fade Hill curves calibrated to onset-versus-recovery fade hysteresis
and spontaneous recovery data (Carroll 1998; Lowry 1998; Kim 2012; Jeong 2003;
Şahin 2019; Schmartz 2021; Lee 2016). Sevoflurane potentiates TOF fade more
strongly than T1 twitch depression (Kleijn 2011; Lowry 1998; prolonged T1 and
PTC recovery in Jeong 2003 and Şahin 2019) without slowing bolus onset or
effect-site equilibration (Lowry 1998; Lee 2016). Sevoflurane equilibrates at
the peripheral neuromuscular junction with a 12-minute half-time so
potentiation approaches steady state by 30 minutes of exposure (vecuronium
equilibration in Suzuki 2000; rocuronium potentiation in Lowry 1998) and
extends gently above 1 MAC. Nitrous oxide equilibrates faster
(0.5-minute half-time) and adds a smaller potentiation based on vecuronium data
(Fiset 1991). AnaSim applies equilibrated volatile exposure at peripheral
muscles and arterial MAC at high-perfusion central muscles. Hypothermia slows
rocuronium clearance and equilibration (extrapolated from vecuronium data in
Caldwell 2000) and increases sensitivity below 32.5 °C (calibrated from
hypothermic cardiopulmonary bypass data, mean 27.7 °C, in Smeulers 1995).
Hypermagnesemia lowers effective rocuronium EC₅₀, prolonging block duration and
allowing recurarization if intravenous magnesium sulfate is given during shallow
recovery (rocuronium data in Czarnetzki 2010 and Kussman 1997; vecuronium
potentiation and recurarization in Fuchs-Buder 1995 and Fuchs-Buder and
Tassonyi 1996, extended to rocuronium).
Sugammadex binds free rocuronium in plasma, accelerates saturable washout from
the effect site (calibrated across 2 to 16 mg/kg reversal in Kleijn 2011 and
Pühringer 2008), and clears the bound complex at the rate of sugammadex. Severe
renal impairment slows elimination of sugammadex and the bound complex sharply
while preserving rapid reversal (Staals 2010), and acute renal hypoperfusion
scales only the remaining renal share of clearance. A perijunctional rocuronium
buffer reproduces transient rebound
weakness when a sub-therapeutic sugammadex dose clears unbound plasma drug
before peripheral stores empty (Eleveld 2007). Both drugs use measured
creatinine clearance when provided, or estimate it from age and renal function;
when creatinine clearance is supplied with default renal function, it also
scales renal function for other renally cleared drugs.

Neostigmine uses two-compartment pharmacokinetics with 53% renal clearance
(Cronnelly 1979) and separate cardiac and neuromuscular junction equilibration
sites. At the neuromuscular junction, acetylcholinesterase inhibition raises the
effective rocuronium EC₅₀ through a saturable competitive ceiling. Moderate and
shallow blocks therefore recover to a TOF ratio of 0.90 over several minutes in
a dose-dependent manner (rocuronium data in Blobner 2010, Schaller 2010,
Kaufhold 2016, and Thilen 2023; cisatracurium data in Kirkegaard 2002), whereas
deep block cannot be rapidly reversed (Jones 2008). Giving neostigmine after neuromuscular transmission has largely recovered
produces unopposed cholinergic desensitization that modestly reduces upper-airway
dilator tone even when peripheral TOF remains near normal (Herbstreit 2010), and
giving neostigmine without adequate antimuscarinic protection triggers M3
muscarinic bronchospasm that is amplified in COPD and reactive airways (Pratt
1988; Hazizaj and Hatija 2006).

Train-of-four (TOF) reflects the adductor pollicis. The diaphragm and larynx are
more resistant to rocuronium and recover earlier than the adductor pollicis
(Cantineau 1994a; Plaud 1995; Dhonneur 1999), with faster laryngeal
equilibration modeled after Plaud 1995. Spontaneous breathing and vital capacity
therefore recover before full TOF recovery, while upper-airway inspiratory flow
remains impaired until TOF nears normal (Eikermann 2003). Residual neuromuscular block and severe hypermagnesemia lower pharyngeal dilator tone and raise upper-airway closing
pressure (Herbstreit 2009), making collapse more likely under hypnotics; as a
simulator calibration, severe weakness causes upper-airway collapse even when
awake. Depolarizing and nondepolarizing blocks share the same
passive pharyngeal floor so passive apneic oxygenation remains possible. Awake
muscle tone and positive airway pressure otherwise keep the airway open.

Succinylcholine uses the PK model of Roy 2002, with twitch onset and recovery
calibrated to Kopman 2003 and central muscle sensitivity to Dhonneur 1999. Its
faster central effect site relieves laryngospasm rapidly at sub-intubating doses
(Chung and Rowbottom 1993). Phase I block reduces single-twitch height without
TOF fade and releases potassium from skeletal muscle (Martyn and Richtsfeld
2006), while high cumulative exposure produces Phase II block with TOF fade and
central muscle weakness (Lee 1975). Sub-paralyzing competitive nondepolarizing
occupancy from rocuronium shifts Phase I succinylcholine EC₅₀ rightward with
parallel slope (calibrated from d-tubocurarine pretreatment ED₅₀ shift in
Szalados 1990), progressively delaying onset with pretreatment dose (Kim 2014)
and consequently shortening block duration in the model while full intubating
rocuronium still achieves complete block. Recent neostigmine inhibits plasma
butyrylcholinesterase and slows junctional Phase I washout, extending
succinylcholine duration two- to threefold without premature Phase II fade
(Sunew and Hicks 1978; vecuronium reversal in Fleming 1996), with longer prolongation when severe
renal impairment retains neostigmine (Bishop and Hornbein 1983) alongside a
mild chronic uremic reduction in baseline butyrylcholinesterase activity (Ryan
1977). Once Phase I block clears into established Phase II fade after high
cumulative succinylcholine exposure, neostigmine antagonizes the Phase II block
(Donati and Bevan 1985).

## Hemodynamics

The [hemodynamic model](../anasim/physiology/hemodynamics.py) builds on Su 2023
for the effects of propofol and remifentanil on vascular resistance, stroke
volume, and HR, coupled to blood volume, the pulmonary circulation, autonomic
reflexes, vasoactive drugs, and distributive shock.

Drugs act through hemodynamic effect sites on a slowly adapting vascular and
cardiac tone that uses the turnover rate from Su 2023 and also responds to MAP
feedback, chemoreflexes, blood loss, and temperature. Blood pressure therefore
falls within minutes of induction, while compensatory recovery is slow.

### Propofol

Propofol's arterial pressure effect equilibrates with a half-time of 10.5 to 11
minutes through age 65 (informed by Kazama 1999 and Jeleazcov 2015). Above age
65, equilibration slows toward 20 minutes and the pressure drop grows larger,
matching Kazama's data in patients aged 70 to 85 and large-cohort risk patterns
for older adults (Reich 2005; Schonberger 2022). Intraoperative hypotension in the
model reflects coupled drops in preload, stroke volume, HR, and vascular tone
(Kouz 2023).

Two adjustments distinguish this calibration from Su 2023:

- The direct drop in vascular resistance is smaller (consistent with Fregolent
  2025), so propofol alone lowers early post-induction blood pressure roughly
  half as much as propofol combined with an opioid (Ebert 1992, 1995; Billard
  1994).
- Sensitivity of stroke volume increases less steeply with age, reflecting
  similar responses across ages 20 to 69 in Kazama 1999.

Patients with higher pre-induction MAP show larger relative falls in arterial
pressure (Morley 2010), modeled through larger drops in vascular resistance and
venous tone.

Propofol also reduces stressed venous volume and resistance to venous return
(de Wit 2016). Loss of sympathetic venous tone shifts up to 30% of stressed
volume into unstressed capacitance over a few minutes, which explains why
induction lowers filling pressure and cardiac output more than systemic
vascular resistance (Zucker 2022; Sjøen 2024; delayed cardiac output decline in
Fairfield 1991). Acute blood loss draws on this pooled volume first, fluid
loading does not refill it, and alpha-adrenergic stimulation from epinephrine
reverses it directly (while phenylephrine and norepinephrine restore stressed
volume through sub-additive splanchnic venous recruitment).

### Opioids

Remifentanil equilibrates hemodynamically with a 2.0-minute half-time from
plasma, whereas slower opioids (fentanyl, morphine, and hydromorphone) enter
directly from their own effect sites as remifentanil equivalents without a
second cardiovascular lag.

Opioid hemodynamic effects plateau above 2.75 ng/mL remifentanil equivalent,
reflecting the similar drops in pressure and HR observed across 2, 4, and 8
ng/mL peak targets in Sjøen 2024. Given without a hypnotic, opioids have minimal
direct arterial pressure effect (Bolliger 2011) and cause modest central vagal
slowing (Garraza-Obaldia 2024), modeled as mild vasodilation alongside HR
slowing whose vagal component declines above age 65 alongside cardiovagal reserve
(Dauchot and Gravenstein 1971; Kardos 2001). Propofol drives the main arterial and stroke-volume opioid interaction,
midazolam contributes modestly to HR slowing and engages additional vasodilation
and venous pooling only at high cardiac-anesthesia opioid concentrations, and
etomidate contributes stroke-volume and HR interactions alongside
opioids. Rapid high-dose intravenous morphine boluses also release mast-cell
histamine in proportion to dose and injection rate, producing transient arterial
vasodilation and mild venous pooling without histamine release from fentanyl,
remifentanil, or hydromorphone (Rosow 1982; Philbin 1981).

Propofol-opioid interactions were fitted to routine inductions in VitalDB, as
summarized in the [validation guide](../validation/vitaldb/README.md#notes).
Opioid-propofol resistance overlap is bounded so adding remifentanil does not
raise systemic vascular resistance during induction (Sjøen 2024). Trials with
higher induction doses reported larger pressure drops (Sawano 2013; Sjøen 2023,
2024; Poterman 2017), and the model stays within two standard deviations of
those trials, with the stroke-volume interaction extending across a wider
propofol concentration range than in Su 2023.

### Sevoflurane and adjuncts

Sevoflurane lowers vascular resistance, stroke volume, and HR. Its hemodynamic
partition pairs substantial arteriolar vasodilation with gentler stroke-volume
depression than propofol, matching lower systemic vascular resistance and higher
cardiac index under sevoflurane than propofol (Xu 2014; greater vasopressor
requirement in van Limmen 2020; similar cardiac index in Beck 2001) as well
as unstimulated volunteer measurements across 1 to 2 MAC (Malan 1995; Ebert
1995). Because sevoflurane combines direct vascular smooth-muscle dilation with
central sympatholysis, its vasodilation depends less steeply on baseline blood
pressure than propofol (consistent with flatter chronic-hypertension BP
dependence under sevoflurane in Rooke 1996).

The sevoflurane hemodynamic effect equilibrates with an 11-minute half-time,
matching the gradual fall in MAP during mask sevoflurane after propofol in
Ebert 1995 and the gentler early pressure drop of inhalation sevoflurane versus
propofol induction in adults and older patients (Thwaites 1997; Kirkbride
2001). During propofol-to-sevoflurane handoff, propofol and sevoflurane combine
sub-additively on vascular resistance and stroke volume rather than stacking
full independent drops, while remaining exact for each drug alone.

Midazolam has a flat cardiovascular response at low premedication concentrations
(Frölich 2011) and saturates to a mild fall in vascular resistance, venous
return, and blood pressure at induction doses (Forster 1980; Lebowitz 1982;
Marty 1986a, 1986b; Sunzel 1988). Its arterial sympatholysis overlaps with
propofol (propofol co-induction in Tzabar 1996, Win 2007, and Koh 2017;
hemodynamic stability in Wilder-Smith 2001; extended to sevoflurane in AnaSim)
rather than stacking additively, and its venous pooling overlaps sub-additively
with propofol and sevoflurane. High opioid concentrations unmask deeper midazolam
vasodilation and venous pooling when sympathetic tone remains intact (high-dose
fentanyl in Heikkilä 1984; mild premedication stability in Samuelson 1981),
attenuating once established propofol or sevoflurane has already withdrawn
central sympathetic outflow.
Etomidate preserves baroreflex control (Ebert 1992) and lowers blood pressure
very little when given alone in healthy adults (Gooding and Corssen 1977; canine
comparison in Brüssel 1989). Combining etomidate with opioids and advancing age
adds a slower-equilibrating fall in vascular resistance, venous return, and
stroke volume (slower MAP equilibration lag in Kaneda 2011; opioid and age
hypotension in Lindeburg 1982, Larsen 1988, Stockham 1988, Weiss-Bloom and
Reich 1992, Möller Petrun and Kamenik 2013, Hannam 2019, and Hao 2025), while
still preserving blood pressure better than propofol (Reich 2005; Schonberger
2022). During established propofol or sevoflurane maintenance, etomidate's
arterial, stroke-volume, and venous effects overlap sub-additively with the
background anesthetic rather than stacking an independent drop. Nitrous oxide stimulates central sympathetic outflow and vascular resistance
(Ebert and Kampine 1989; Ebert 1990), preserving blood pressure when added to
sevoflurane anesthesia (Malan 1995), whereas high-dose opioids blunt this
sympathetic activation and unmask mild direct myocardial depression.

Dexmedetomidine produces a biphasic cardiovascular profile from separate central
alpha-2A and peripheral alpha-2B pathways (Bloor 1992; Ebert 2000; Snapir 2006;
Colin 2017b). Central alpha-2A sympatholysis lowers active arterial, venous, and
resting cardiac sympathetic tone at low steady awake concentrations (monophasic
low-concentration blood-pressure reduction in Frölich 2011) while preserving
stroke volume and enhancing pressor baroreflex R-R interval slowing without
depressing acute depressor tachycardia (Ebert 2000). A faster
antimuscarinic-reversible vagal component slows heart rate further; giving
atropine during active peripheral vasoconstriction reverses bradycardia and
unmasks a transient blood-pressure rebound (Lawrence and De Lange 1997). Direct
peripheral alpha-2B agonism raises systemic vascular resistance, pulmonary
vascular resistance, and venous filling pressure at high concentrations or
during rapid boluses (Bloor 1992; Ebert 2000; Snapir 2006). Because central
sympatholysis withdraws only existing sympathetic tone, general anesthesia
unmasks peripheral alpha-2B vasoconstriction (Talke 2003; with modest heart-rate
slowing at higher concentration in Talke and Stapelfeldt 2006), and high
neuraxial sympathetic block limits additional central sympatholytic hypotension
(spinal bupivacaine in Kaya 2010) while AnaSim preserves vagal bradycardia and
peripheral alpha-2B vasoconstriction; co-induction also reduces propofol-opioid
induction blood-pressure drops (Kunisawa 2009). Severe acidemia
blunts peripheral alpha-2B vasoconstriction (rat skeletal-muscle microvessel
B-HT 933 data at pH 7.1 in McGillivray-Anderson and Faber 1990) alongside
AnaSim's catecholamine attenuation.

### Reflexes

MAP feedback adjusts HR or vascular resistance depending on rhythm, anesthetic
depth, blood gases, and surgical stimulation. When muscarinic block or a fixed
rhythm prevents heart-rate slowing, high MAP lowers endogenous vascular
resistance instead, reflecting the drop in systemic resistance observed when
cardiac output rises at steady pressure under atropine or pacing (Weissler 1957;
Tweed 1972). That vascular compensation stops during pulseless rhythms,
electrical silence, chest compressions, and anoxic failure.

Anesthesia blunts the baroreflex and the tachycardia of blood loss (Ebert 1992;
Sellgren 1994). During mild-to-moderate blood loss up to 20% of estimated blood
volume under general anesthesia, heart rate stays nearly flat even as stroke
volume and arterial pressure fall (Kungys 2009; Pizov 2012), whereas severe
hemorrhage beyond 20% volume loss and severe hypotension partly break through
until terminal shock. Older adults have lower cardiovagal gain and weaker reflex
tachycardia while keeping baroreflex control of vascular resistance (Kardos
2001; Laitinen 2004; Monahan 2007). Compensatory tachycardia during hemorrhage
has both a fast cardiopulmonary component and a slower endocrine component;
awake blood loss raises heart rate modestly through 15 to 20% volume loss
(Johnson 2014) and rises further during severe central hypovolemia (awake LBNP
in Xiang 2018), though clinical hemorrhage frequently occurs without
tachycardia (Reisner 2018). Acute normovolemic anemia lowers blood viscosity
and triggers compensatory rises in stroke volume and HR, more strongly when
awake than under anesthesia (Ickx 2000). Severe hypoxia slows the heart,
depresses contractility, and blunts reflex tachycardia.

Under propofol, MAP has little effect on HR (Garraza-Obaldia 2024). Propofol
depresses central sympathetic outflow and baroreflex tachycardia over a
2.8-minute half-time (Ebert 2005; Sawano 2013), attenuates fast pressor
baroreflex slowing (Sato 2005) through a calibrated 3-second equilibration site,
and leaves slow pressure-induced HR slowing intact (Takahashi 2002a). Opioids also suppress reflex tachycardia without suppressing
reflex slowing and add a central bradycardia that is stronger for remifentanil
than fentanyl (higher intraoperative bradycardia risk with remifentanil than
other short-acting opioids in Komatsu 2007; sympatholytic slowing in Vettorello
2008; vagal bradycardia blocked by antimuscarinics in Poterman 2017, alongside
remifentanil bradycardia in Sjøen 2024 and fentanyl HR slowing in Stanley and
Webster 1978). Awake
hypercapnia activates central sympathetic drive (raising HR, stroke volume,
cardiac output, and MAP) while directly dilating peripheral resistance (Cullen
and Eger 1974), whereas anesthesia or severe CNS depression suppresses the
sympathetic limb so direct CO₂ vasodilation lowers pressure further (Ebert and
Muzi 1994). Awake hypoxemia activates chemoreflex sympathetic tachycardia, positive
inotropy, and peripheral vasoconstriction against direct local hypoxic
vasodilation, and concurrent hypoxemia and hypercapnia amplify sympathetic
pressor and heart-rate drive synergistically (Kontos 1967; Somers 1989; Rowell
1989). Extending anesthetic carotid-body chemoreflex depression (halothane
HVR in Knill and Gelb 1978; propofol HVR in Blouin 1993) to the cardiac limb,
AnaSim blunts mild hypoxic tachycardia and inotropy under anesthesia while
applying a calibrated breakthrough below `PaO₂` 55 mmHg so severe hypoxemia
still drives tachycardia. Arteriolar CO₂ vasodilation clears faster on return to normocapnia
than it develops, chronic COPD shifts the chemoreflex PaCO₂ setpoint upward,
and heart failure blunts the cardiac and vasodilator response. Septic
shock and moderate-to-severe anaphylaxis add direct tachycardia that persists
under anesthesia, and both blunt slow endogenous vascular and stroke-volume
feedback so untreated distributive shock does not rebound on its own.

### Preload and heart rate

Blood loss lowers filling pressure and preload. Reflex venoconstriction and
transcapillary refill from the interstitium compensate initially, though severe
hemorrhage exhausts venous recruitment and blunts adrenergic pressor
responsiveness (informed by porcine hemorrhage data in Meybohm 2007 and
preload-dependent venous return dynamics in Maas 2013). Exogenous alpha-1
agonists continue to recruit stressed venous volume above the anatomical floor
even under ganglionic or neuraxial sympathetic blockade (canine venous control
data in Appleton 1985). A non-recruitable
unstressed volume floor ensures that venoconstriction or vasopressors cannot
restore cardiac filling during exsanguination beyond about half of blood volume
without fluid or blood replacement. Venous compliance scales with baseline blood
volume so resting filling pressure stays consistent across body sizes. High
intrathoracic pressure from PEEP or a closed adjustable pressure-limiting (APL)
valve raises right atrial pressure and impedes venous return, stopping venous
return altogether if it exceeds mean systemic filling pressure. Positive pleural
pressure also transmits near 1:1 into intracavitary left atrial pressure (tidal
positive-pressure transmission slope 0.94 in Bellemare 2007; pulmonary artery
occlusion pressure tracking left ventricular end-diastolic pressure across PEEP
in severe ARDS in Teboul 1989), while transmural filling pressure governs
Starling preload and coronary diastolic backpressure.

In untreated atrial fibrillation, atrioventricular nodal conduction limits peak
ventricular rate and rapid rates further reduce stroke volume. Amiodarone and
beta-blockers slow the ventricular rate in atrial fibrillation and
supraventricular tachycardia, and can convert perfusing supraventricular
tachycardia back to sinus rhythm. In normal hearts, stroke volume falls when
arterial resistance rises faster than contractility, following
ventriculo-arterial coupling (Asanoi 1989; Chen 1998). High heart rates and
strong inotropic or vasoconstrictor stimulation are capped by venous return,
sinus rate follows an age-dependent ceiling, and extreme tachycardia further
reduces diastolic filling.

Severe left ventricular failure, whether chronic or acute, shifts blood into
the pulmonary circulation. Left atrial pressure, lung water, and right
ventricular afterload rise until left and right ventricular outputs match.
Without circulation, left atrial pressure equilibrates with mean systemic
filling pressure and pulmonary filtration and transcapillary refill stop; chest
compressions partially restore left ventricular emptying. Under acute severe
pulmonary vascular resistance elevation, transmural right atrial filling
pressure above 12 mmHg causes right ventricular overdistension and septal shift
that impairs left ventricular filling and stroke volume while conserving
transpulmonary inflow. Under acute afterload, norepinephrine supports systemic
perfusion and right ventricular output (canine acute PVR data in Ghignone
1984), and dobutamine lowers pulmonary vascular resistance while raising stroke
volume and cardiac index in massive pulmonary embolism (Jardin 1985b).

Pulmonary vascular resistance also responds dynamically to blood gases and
vasoactive agents: hypercapnia raises PVR across a saturating curve while
hypocapnia lowers it (Kiely 1996; Balanos 2003), nitrous oxide raises PVR
modestly in healthy lungs and more steeply in preexisting pulmonary
hypertension, COPD, or heart failure (Schulte-Sasse 1982), ketamine adds mild
pulmonary vasoconstriction (Spotoft 1979), and alpha-1 pressors raise PVR
whereas vasopressin spares the pulmonary circulation (Currigan 2014). Volatile
anesthetics and milrinone blunt hypoxic pulmonary vasoconstriction (Lumb and
Slinger 2015; Beck 2001; Kellow 1995), and healthy right ventricles preserve
stroke volume across modest acute hypercapnic or hypoxic PVR increases through
Anrep contractility reserve before failing under severe afterload.

### Acidemia, electrolytes, and temperature

Below a 37 °C alpha-stat pH of 7.2, myocardial contractility, effective
catecholamine activity, and endogenous sympathetic vasoconstriction decline
steeply, extrapolated from isolated failing human myocardium tested at pH 7.2
(Schotola 2012) and canine lactic acidosis down to pH 7.1 (Teplinsky 1990).
Profound acidemia also causes direct arteriolar vasodilation.

Hypocalcemia depresses contractility and vascular resistance; intravenous
calcium restores contractility without raising systemic vascular resistance
above baseline, informed by normocalcemic halothane volunteers (Denlinger 1975)
and dialysis studies varying ionized calcium (Lang 1988). Hyperkalemia slows
conduction, weakens contractility, and can trigger ventricular arrhythmias or
asystole. High ionized calcium raises the potassium threshold for toxicity,
evaluated at resting pH so acidemic calcium dissociation does not mask
hyperkalemic arrhythmia. Sustained electrical silence from hyperkalemia, hypermagnesemia, or local
anesthetic toxicity progresses to asystole.

Moderate-to-severe core hypothermia slows HR (reaching roughly half of baseline
near 28 °C; Brown 2012), blunts cold vasoconstriction and reflex tachycardia,
depresses contractility, and increases the risk of ventricular fibrillation.
Active shivering raises oxygen demand, HR, and cardiac output (Ralley 1988),
modeled through higher sympathetic drive, HR, contractility, and skeletal-muscle
blood flow. Hyperthermia above 37.3 °C adds tachycardia (+8.5 bpm/°C above 37 °C,
attenuated during sepsis to avoid double-counting septic tachycardia; febrile
axillary-temperature data in Karjalainen and Viitasalo 1986; preserved under
desflurane in Lenhardt 1999) alongside non-septic cutaneous thermal
vasodilation that keeps MAP near baseline as cardiac output rises (awake
passive heat stress in Rowell 1969 and Crandall and González-Alonso 2010).

## Cardiovascular drugs

Vasoactive drugs act on vascular resistance, venous capacitance, stroke volume,
and HR, with alpha-1 vasoconstrictors sharing a common smooth-muscle saturation
ceiling so stacked pressors cannot raise vascular resistance without bound.
Adrenergic and muscarinic antagonists modify both drug effects and autonomic
reflexes. Anaphylaxis lowers catecholamine vascular and cardiac efficacy
directly rather than shifting epinephrine into beta-2 dominance.

### Norepinephrine

The norepinephrine model includes endogenous secretion and a clearance that
falls as plasma propofol rises (Li 2024), with bolus effect-site timing
calibrated to Joachim 2024 and Kindermans 2023. Concentrations above the resting
endogenous equilibrium act with higher alpha-1 arterial affinity and a steeper
arterial concentration-response slope (Joachim 2024) than beta-1 cardiac
sensitivity, so low-dose infusions and induction boluses constrict arterioles
before strong direct chronotropy appears (Poterman 2015; Sjøen 2026; Vallée
2017). Arterial resistance and stroke-volume effects strengthen under general
anesthesia, with stroke-volume restoration scaled by pre-pressor preload reserve
and opposed by arterial afterload when preload reserve is exhausted.
Preload-depleted hypotensive patients therefore gain cardiac output (unpreloaded
volunteers in de Keijzer 2026; preload-dependent postoperative cardiac-surgery
patients in Maas 2013), whereas volume-replete patients show predominantly
pressor responses with baroreflex slowing, mild cardiac-output falls, and
alpha-1 arterial stiffening that widens pulse pressure (Poterman 2015; Vallée
2017; Kindermans 2023; Maas 2013; Sjøen 2026). Norepinephrine recruits
unstressed venous volume to raise filling pressure and preload (Persichini 2012;
Hamzaoui 2010), and it supports stroke volume in septic shock with reduced
ejection fraction (Hamzaoui 2010; Carelli 2026). Septic shock roughly halves
both vascular alpha-1 responsiveness (phenylephrine Emax in Bellissant and
Annane 2000) and cardiac beta-1 support (dobutamine in Hernández 2013).

### Epinephrine

Epinephrine uses arterial clearance (Ensinger 1992a), which decreases with age
(Esler 1995), paired with a calibrated mixing volume that governs initial bolus
peaks and decay. Cardiac and vascular responses are fitted to awake and
anesthetized bolus data and volunteer infusions (Guinard 1995; Takahashi 2002a;
Freyschuss 1986; Stratton 1985; Ensinger 1992a, 1992b; Marker 1998; Leenen
2005).

Older patients have lower cardiac sensitivity to epinephrine (Leenen 2005) and
reduced peripheral vascular adrenergic responsiveness (Pan 1986; Hogikyan and
Supiano 1994). During
infusions, higher plasma levels and weaker baroreflex buffering offset that
lower sensitivity, while boluses produce smaller HR spikes in older patients.

Under propofol, epinephrine recruits pooled venous blood at lower
concentrations than those needed for arterial constriction. A slower,
higher-concentration alpha-adrenergic component raises vascular resistance above
baseline during high-dose shock infusions and supports diastolic pressure during
CPR while keeping brief bolus MAP peaks bounded; it washes out faster during
normal circulation than during low-flow CPR. The concentration-response curve is
calibrated up to the highest volunteer infusion studied in Ensinger 1992b (0.22
mcg/kg/min).

### Phenylephrine and ephedrine

Phenylephrine uses a calibrated three-compartment arterial-mixing PK model
fitted to volunteer infusion decay and plasma concentration-response data
(Hengstmann and Goronzy 1982; Martinsson 1986), keeping systemic clearance in
line with the FDA clinical pharmacology review (US Food and Drug Administration
2012) while capturing higher arterial bolus peaks and five-minute washout
(Sjøen 2026). Arterial alpha-1 gain increases under general anesthesia where
competing baroreflex sympathetic withdrawal is absent, aligning awake graded
infusions (Martinsson 1986) with anesthetized infusions (Ko 2020; Poterman 2015),
boluses (Meng 2011; Vallée 2017; Sjøen 2026), and relative potency against
norepinephrine measured during spinal anesthesia (Ngan Kee 2017; Qian 2022).
During obstetric spinal anesthesia, graded phenylephrine restores systemic
vascular resistance with monotonic baroreflex heart-rate slowing and a
corresponding reduction in cardiac output as arterial pressure returns toward
baseline (Dyer 2009; Stewart 2010; Ngan Kee 2004).
Venous recruitment acts at lower concentrations than arterial constriction and
equilibrates and relaxes more slowly as splanchnic capacitance mobilizes and
refills, while arterial offset decays over minutes and saturating afterload
opposition plus alpha-1 arterial stiffening widen pulse pressure and make the
net cardiac-output response depend on preload reserve (Rebet 2016; Vallée 2017;
Kalmar 2018; Højlund 2024). Acidemia, anaphylaxis, and alpha-blockade attenuate
active arterial and venous phenylephrine effects immediately rather than
altering washout kinetics, and co-infused alpha-1 pressors share the saturated
SVR ceiling proportionally.

Ephedrine uses a calibrated two-compartment intravenous distribution model that
preserves the distribution volume, terminal half-life, renal elimination, and
tolerance behavior of oral ephedrine (Persky 2004) while matching intravenous
bolus onset and 60-minute pressor duration (Rådström 1995; 0.1 to 0.2 mg/kg in
Michelsen 1998). Propofol enhances its pressor response relative to awake and
sevoflurane states (Kanaya 2002), a moderate Hill slope keeps 5 to 10 mg boluses
and 0.1 to 0.2 mg/kg prophylactic doses from overshooting, and peak and early
post-induction responses are checked against Meng 2011 and Sjøen 2026. Alpha
and beta blockade shift its vascular and cardiac curves separately. Repeated doses build multiplicative partial presynaptic tachyphylaxis regardless
of receptor blockade (onset half-life and curve adapted from Persky 2004;
monotonic bolus ordering and repeat-dose decay checked against Ngan Kee 2000 and
Dings 2026), attenuating the indirect-release pressor and peak HR responses
while preserving a direct-agonist floor and a smaller saturating HR effect.

### Other vasoactive drugs

Vasopressin follows label PK (DailyMed 2025) and raises vascular resistance via
V1 receptors with mild reflex autonomic HR slowing (Ebert 1986), calibrated to
vasodilatory-shock infusions around 0.04 U/min. Because it bypasses
adrenoceptors, its pressor effect persists during adrenergic blockade,
anaphylaxis, septic shock, and brain death, whereas its reflex HR slowing
vanishes once brainstem autonomic control fails (brain-dead organ donors in
Pennefather 1995), and severe acidemia causes only mild pressor attenuation
(calibrated from reduced hemodynamic response odds across falling arterial pH
in septic shock in Bauer 2022) rather than catecholamine-level collapse.

Dobutamine (Kates and Leier 1978) and milrinone (calibrated two-compartment
kinetics matched to Baim 1983 and DailyMed 2026, largely renally cleared) raise
stroke volume and HR while lowering systemic vascular resistance (Magnani 1977;
Baim 1983). Dobutamine's heart-rate curve rises progressively across stress-dose infusions
(Daly 1997), and dobutamine lowers pulmonary vascular resistance while
supporting right ventricular output during acute massive pulmonary embolism
(Jardin 1985b). Milrinone adds stronger arterial, venous, and pulmonary
dilation (post-bypass pulmonary vascular resistance reductions in Feneck 1992)
that unloads high filling pressures. Because dobutamine, exogenous
norepinephrine, epinephrine, and ephedrine act through beta receptors, beta
blockade, heart-failure receptor downregulation (Fowler 1986), acidemia
(Schotola 2012), anaphylaxis, and septic shock (Hernández 2013) blunt their
cardiac responses, whereas milrinone keeps its effect in those states. Stacked
catecholamines saturate on their shared myocardial beta-1 pool (additive at
low-to-moderate occupancy as in Hernández 2013 and consistent with bounded
cardiac output at high combined load in Levy 1997) while norepinephrine's
preload-mediated anesthetic stroke-volume restoration acts separately. Alpha-1 vasoconstriction saturates
before dobutamine or low-dose epinephrine beta-2 vasodilation acts in parallel,
norepinephrine and phenylephrine share sub-additive splanchnic alpha-1 venous
recruitment, and combined alpha-1 plus V1 vasoconstriction compresses smoothly
only above single-agent pressor ceilings so septic-shock vasopressin rescue
remains uncompressed (Tsuneyoshi 2001; Patel 2002).

Esmolol uses two-compartment blood-esterase PK combining anesthetized central
distribution (de Bruijn 1987) with steady-state clearance and elimination
(Flaherty 1989; Wiest 1995), paired with predominantly selective beta-1 blockade
calibrated across intraoperative tachycardia and intubation trials (Sum 1983;
Gold 1989; Oxorn 1990; Miller 1991; Wiest and Haney 2012), modest partial beta-2
spillover at high bolus peaks (modeled after selective beta-1 blocker spillover
with atenolol in Hiatt 1985), and fast effect-site equilibration;
clearance is independent of cardiac output and organ function. Labetalol uses two-compartment PK with
age-dependent hepatic clearance (Abernethy 1987; organ-impairment kinetics
informed by PBPK simulations in Hafsa 2022) and intravenous bolus distribution
calibrated to plasma profiles (Daneshmend and Roberts 1982; McNeil and Louis
1984; Abernethy 1987). It blocks beta-1, beta-2, and alpha-1 receptors, with
roughly sevenfold higher intravenous potency at beta than alpha receptors and
alpha-mediated vasodilation calibrated to bolus responses (Richards 1977).
Competitive antagonists scale effective agonist concentrations according to
receptor occupancy, so higher agonist doses can overcome blockade. Antagonist
occupancy also lowers resting sympathetic tone, splitting heart-rate slowing
between a smaller resting-rate component at or below a calibrated 78 bpm
reference (age-invariant basal adult resting HR in Jose and Collison 1970,
scaled by age-dependent beta-1 chronotropy in Abernethy 1987) and a stronger
sympathetic-excess component above 78 bpm (checked across awake resting,
anesthetized, and tachycardic trials in Hiatt 1985, Abernethy 1987, Daneshmend
and Roberts 1982, Reilly 1985, Gray 1987, Gold 1989, and Menigaux 2002),
alongside reflex and stimulation attenuation and ventricular-rate control in
atrial fibrillation and supraventricular tachycardia. Labetalol's beta-2 blockade also blunts epinephrine-driven
hypokalemia and hyperlactatemia.

### Antimuscarinics

Atropine pairs a faster cardiac M2 equilibration site for bolus heart-rate onset
with peripheral-compartment persistence (Hinderling 1985; Mirakhur 1981;
Ostheimer 1977), scaling the renally excreted fraction with renal function. Its chronotropic gain
declines with age alongside the fall in intrinsic heart rate (Jose and Collison
1970; Dauchot and Gravenstein 1971). Atropine still raises HR during halothane,
enflurane, and opioid anesthesia (though with a smaller rise under enflurane in
Yamaguchi 1988), whereas propofol blunts its peak HR rise (Horiguchi and
Nishikawa 2002) and depresses cardiac vagal heart-rate variability far more
strongly than sevoflurane (Kanaya 2003; isoflurane versus propofol reversal
tachycardia in Kimura 2002). AnaSim applies strong propofol attenuation and
mild sevoflurane attenuation to both atropine and glycopyrrolate without
reducing vagal blockade. Glycopyrrolate uses three-compartment population PK (Du 2025) with predominantly
renal clearance (Ali-Melkkilä 1993). Reflex vagolytic potency follows Ali-Melkkilä 1993
(4 mcg/kg preventing oculocardiac bradycardia at ~11.8 ng/mL), while direct
cardioacceleration requires higher concentrations and rises gradedly across 5,
10, and 15 mcg/kg with a slower peak than atropine (Mirakhur 1981;
Ali-Melkkilä 1993).

Both drugs block resting vagal tone, baroreflex slowing, opioid
bradycardia, and neostigmine's cardiac M2 muscarinic bradycardia through
saturable competitive antagonism against accumulated synaptic acetylcholine at
the sinoatrial node. Because glycopyrrolate reaches the sinoatrial node faster than neostigmine's
indirect muscarinic slowing develops, co-administered 5:1 neostigmine and
glycopyrrolate produces a brief early heart-rate rise before settling near
baseline across 2.5 to 5 mg doses. This trajectory matches clinical time courses
(fixed 0.5 mg glycopyrrolate with 2.5 mg neostigmine in Ostheimer 1977;
weight-based dosing in Cozanitis 1980; flat early rate at fixed 0.5 mg
glycopyrrolate in Mirakhur 1977), in contrast to the steeper early spike
and mild late slowing with atropine after 2.5 mg neostigmine (Mirakhur 1977).
Both also treat sinus
bradycardia alongside beta-agonists and milrinone. During unstimulated vagolytic
tachycardia, venous unloading lowers stroke volume over several minutes, sooner
when preload is low (Weissler 1957; Berry 1959); adrenergic drive restores
stroke volume during pacing (Ross 1965).

### Ketamine

Ketamine raises HR, stroke volume, and vascular resistance through central
sympathetic stimulation (Tweed 1972). In the model, its HR rise begins earlier
than its vascular effect, and its tachycardia persists after atropine (Bovill
and Dundee 1972). Baroreflex gain falls at anesthetic concentrations, based on
rat data (Akine 2001), and a calibrated pressure offset reduces reflex slowing
and vasodilation to match pressure rises after atropine and during pacing. Beta
blockade leaves a pressor response, whereas alpha blockade reduces it, modeled
on droperidol pretreatment (Bovill and Dundee 1972; Bålfors 1983).

Established volatile, propofol, opioid, midazolam, or dexmedetomidine
anesthesia suppresses ketamine's central sympathetic outflow (halothane and
enflurane in Bidwai 1975; opioid-N₂O in Stanley 1973; dexmedetomidine in
Levänen 1995; extended to sevoflurane, propofol, and midazolam in AnaSim), and high neuraxial sympathectomy blocks its vascular and
cardioaccelerator efferent pathways (canine epidural data in Traber and Wilson
1969; C8 spinal-cord transection case report in Chodoff 1972); both unmask mild
direct negative inotropy. During early propofol co-induction, ketamine retains
offsetting sympathetic tone while propofol's slower cardiovascular effect site
equilibrates (bolus co-induction in Hui 1995; continuous TIVA stability in Guit
1991). In heart failure with reduced ejection fraction, myocardial
beta-1 downregulation blunts ketamine's positive inotropic and chronotropic
support and partially unmasks direct myocardial depression, reducing stroke
volume while cardiac output stays near baseline (valvular heart disease data in
Spotoft 1979). When sympathetic reserve is exhausted by
severe hemorrhage, septic shock, profound hypotension, severe acidemia, or
myocardial energy failure, ketamine loses its sympathetic drive and directly
depresses contractility and vascular resistance (Waxman 1980).

### Amiodarone

Rapid intravenous boluses of amiodarone briefly lower vascular resistance and
blood pressure, largely from the polysorbate 80 solvent (Munoz 1988), whereas
slower infusions are modeled to lower pressure much less. Contractility declines
over several minutes, lowering cardiac output in HFrEF (Kosinski 1984) and
producing a small delayed dip after vasodilation resolves in normal hearts
(Munoz 1988). Over 15 to 30 minutes, amiodarone slows sinus rate (Munoz 1988),
slows ventricular rate in atrial fibrillation and supraventricular tachycardia,
weakens sympathetic HR reflexes, and adds a modest rate of pharmacological
conversion to sinus rhythm.

### Nitroglycerin

Nitroglycerin uses a two-compartment vascular-clearance model (`NitroglycerinPK`,
ng/mL) with extrahepatic blood- and vessel-wall metabolism largely independent
of hepatic and renal capacity, paired with a slower peripheral compartment that
reflects active dinitrate hemodynamic offset (McNiff 1981; Noonan 1985;
Armstrong 1982, 1983). Low infusion rates act predominantly on systemic venous
capacitance to lower stressed volume, CVP, and LAP while leaving SVR nearly
unchanged, whereas higher concentrations progressively reduce arteriolar SVR
and MAP (Imhof 1980; Miller 1976; Kaplan 1976; Flaherty 1982; Levy 2007).
In coronary artery disease, nitroglycerin dilates epicardial stenoses and
unloads left ventricular filling pressure, improving subendocardial oxygen
supply-demand balance and reducing ST depression (Brown 1981; Kaplan 1976).
Nitroglycerin lowers pulmonary vascular resistance and inhibits hypoxic
pulmonary vasoconstriction, increasing intrapulmonary shunt and reducing PaO₂,
with an attenuated PaO₂ fall in COPD (Anjou-Lindskog 1982, 1984; Casthely 1982).
Cerebral venodilation raises ICP, with a steeper increase when intracranial
compliance is reduced by cortical injury (Cottrell 1980; Ghani 1983).
Continuous multi-hour infusions gradually build partial hemodynamic tolerance
that recovers during drug-free intervals (Elkayam 1987; Packer 1987;
Zimrin 1988).

### Nicardipine

Nicardipine uses a three-compartment intravenous model (`NicardipinePK`, ng/mL)
with predominantly hepatic elimination (90% hepatic, 10% renal) and a deep
lipophilic peripheral volume scaled with total body weight, reproducing rapid
1 to 2 minute bolus blood-pressure onset, slower elimination in hepatic
impairment, and prolonged offset after multi-hour infusions (Cook 1990;
Cheung 1990, 1999; Razak 1990; Ahmed 1991; Bernard 1991, 1992). Nicardipine is
a selective arterial dihydropyridine vasodilator that lowers SVR and MAP while
preserving venous capacitance and filling pressures (Wallin 1989; Halpern 1992;
Bernard 1991). In heart failure with reduced ejection fraction, afterload
unloading raises cardiac output through ventriculo-arterial coupling despite
mild high-concentration negative inotropy (Aroney 1989; van Wezel 1989;
Schwartzenberg 2012). Nicardipine dilates coronary microvessels, reduces
elevated pulmonary vascular resistance, and inhibits hypoxic pulmonary
vasoconstriction while remaining neutral on intracranial pressure and AV-nodal
conduction (Vincent 1997; Nishiyama 2000; Suard 2025).

### Adenosine

Adenosine uses a bolus-only whole-blood erythrocyte-uptake model (`AdenosinePK`,
mcg/mL, plasma half-life about 1.2 s) coupled to a six-stage circulation-gated
venous transit chain (Möser 1989; Klabunde 1983). Peripheral boluses reach the
AV node in roughly 10 to 15 seconds, whereas central venous boluses enter the
distal cardiac stages directly for roughly 5-second onset and approximately
twofold higher cardiac potency (McIntosh-Yellin 1993). A1-receptor activation
prolongs the PR interval and produces a single transient ventricular pause
displayed as `"AV block (pause)"` without triggering cardiac arrest; sinus
conversion occurs dose-dependently in `SVT` while `AFIB` shows transient
ventricular pauses with unmasked fibrillatory f-waves and no conversion, and
`VTACH` remains unaffected (DiMarco 1983, 1985, 1990; Rankin 1989;
Belardinelli 1989). Ventricular and dual-chamber pacing (`VVI`, `VOO`, `DDD`,
`DOO`) bypasses AV block and rescues pauses, whereas atrial-only pacing (`AAI`)
loses ventricular capture during AV block. Brief A2A-mediated systemic,
coronary, and selective pulmonary vasodilation accompanies cardiac arrival
(Sollevi 1984; Biaggioni 1987; Wilson 1990; Fullerton 1996). In COPD,
adenosine induces reversible bronchospasm responsive to inhaled albuterol while
sparing normal airways (Cushley 1983), and in awake patients it briefly
stimulates ventilation (Biaggioni 1987; Burki 2005).

## Heart and brain oxygen supply

Myocardial oxygen demand follows the rate-pressure product (Gobel 1978) plus a
basal demand that remains even when mechanical work stops (isolated canine heart
data in Harasawa 1992). Fibrillating myocardium still consumes most of a beating heart's resting
demand. Under nonpulsatile VA ECMO or CPB, continuous intramyocardial
compression raises effective coronary closing pressure and limits vasodilator
reserve. Subendocardial ischemia therefore develops at perfusion pressures of
50 mmHg or less at both 37 °C and 28 °C, and reserve is exhausted when the left
ventricle distends (canine VF data in Buckberg and Hottenrott 1975 and
Hottenrott 1974; porcine low-flow VA ECMO arrest ischemia in Bělohlávek 2012). Hypothermic cardioplegic arrest scales basal
demand and ischemic injury rate down with core temperature to 15 °C (canine
potassium-arrested myocardium in Chitwood 1979; adult cross-clamp limits in
Nissinen 2009 and Al-Sarraf 2011). Coronary supply depends on diastolic pressure above a
coronary zero-flow pressure that rises with left atrial pressure (Nanto 2001; canine data in Bellamy 1978, Klocke 1981, and Jeremy 1986),
tapering smoothly between beating diastolic and nonpulsatile flaccid closing pressures
across pulseless rhythms, along with diastolic
duration, coronary flow reserve, and arterial oxygen content including dissolved oxygen; above 25 mmHg left
atrial pressure, a model calibration moderates further rises in whole-wall
zero-flow pressure to reflect preserved subepicardial perfusion. When coronary
flow reserve is reduced, flow drops steeply below the autoregulatory pressure
threshold. Persistent mismatch between supply and demand causes reversible
contractile depression and ST depression, and sustained severe demand ischemia
gradually depletes myocardial energy reserves toward Type 2 myocardial injury.

Cerebral oxygen supply falls when cerebral perfusion pressure (MAP minus the
greater of dynamic intracranial pressure, which rises with acute hypercapnia and
postanoxic edema, and central venous pressure) drops below the lower
autoregulatory limit (about 40 mmHg in
normotensive adults, shifted higher in chronic hypertension) or when arterial oxygen
content drops; severe hypertension above the upper autoregulatory limit drives
breakthrough hyperemia.
Closed-chest CPR caps cerebral blood flow to a fraction of normal (canine CPR
data in Michael 1984), which slows ischemic injury without restoring wakefulness
or spontaneous breathing even when hypothermia lowers cerebral oxygen demand.
Hypoxia raises normocapnic cerebral blood flow as a model calibration, and acute
hypercapnia augments that vasodilation so oxygen delivery is better preserved
during hypercapnic hypoxemia (Battisti-Charbonney 2011; Willie 2015). Acute
hypocapnia constricts cerebral vessels and trims reserve during hypoxemia or
anemia without causing ischemia in a normoxic brain (Brian 1998). Cerebrospinal
fluid bicarbonate adapts over hours of sustained PaCO₂ change. During severe
hypotension, cerebral flow becomes pressure-limited, and restoring pressure
returns flow up to the current CO₂ ceiling (Brian 1998).

Cerebral oxygen demand changes with core temperature down to 15 °C (Q10 of 2.3
from adult deep hypothermic circulatory arrest measurements in McCullough 1999),
anesthetic depth, and seizure activity, with flow-metabolism coupling raising
blood flow when pressure and oxygen content allow. Propofol and dexmedetomidine keep cerebral blood flow coupled to metabolic
demand (Kaisti 2003; Drummond 2008), whereas sevoflurane adds modest luxury
perfusion for a similar drop in oxygen consumption (Kaisti 2003); anesthetic
suppression does not shift the cellular ischemic threshold itself (based on
barbiturate focal-ischemia data in Astrup 1981). Hypothermia slows both acute
oxygen depletion and ischemic injury. Brain oxygen stores buffer a sudden loss
of circulation for a few seconds before electrical activity fails (Astrup 1981),
causing loss of consciousness, airway tone, BIS (which also tracks cerebral
hypoperfusion during carotid occlusion in Nebout 2013), and finally respiratory
drive. At normothermia, EEG flattens in about 11 seconds after circulation stops
(de Vries 1998); AnaSim models recovery over roughly 2 minutes once perfusion
returns after brief (<4 min) arrest (brief defibrillation-testing pauses
recovered within about 20 seconds in de Vries 1998).

Prolonged severe hypoxia or sustained low-flow CPR accumulates ischemic neuronal
injury in proportion to metabolic demand (primate focal-ischemia thresholds in
Jones 1981). After roughly 4 minutes without perfusion (the
electrical-to-circulatory phase boundary in Weisfeldt and Becker 2002), cortical
injury rises progressively across 4 to 10 equivalent anoxic minutes (Astrup
1981) and suppresses postanoxic EEG (Hofmeijer 2015; Jørgensen and
Malchow-Møller 1981), mapped onto BIS in AnaSim even after circulation returns.
Acute post-ROSC cortical recovery slows as anoxic exposure exceeds 4 minutes
(teaching calibration), while graded partial recovery remains possible beyond
5 minutes (favorable neurological discharge after longer reported bystander-CPR
delays in O'Keefe 2025). Brainstem respiratory
drive recovers ahead of cortical activity and fails progressively with longer
anoxia. As anoxic brainstem injury approaches brain death, caudal medullary
autonomic control fails, producing neurogenic vasoplegia (a roughly 38% drop in
systemic vascular resistance), extinguishing vagal tone, atropine cardioacceleration
(Vaghadia 1986; Hüttemann 2000), arterial baroreflex gain (Conci 2001), and
vasopressin reflex bradycardia (Pennefather 1995), shifting heart rate toward the
age-dependent denervated intrinsic rate (Jose and Collison 1970), and triggering
central diabetes insipidus with hypotonic polyuria and hypernatremia that reverses
with vasopressin (Meyfroidt 2019). Central anesthetic
sympatholysis, chemoreflexes, thermoregulation, central thermal redistribution,
frontal EMG activity, pupillary light reflexes (fixed dilated pupils), and cranial
IX/X airway reflexes fail alongside it. Direct vascular
smooth-muscle effects and an attenuated spinal-mediated pressor and heart-rate
surge to somatic surgical incision remain intact (Wetzel 1985; Pennefather
1993).

CO₂ narcosis depresses responsiveness and airway tone without anoxic injury.
Its severity depends on both PaCO₂ and pH (Westlake 1955; Sieker and Hickam
1956), evaluated at in-vivo temperature during hypothermic pH-stat management:
acidemia causes narcosis at lower PaCO₂ than compensated hypercapnia,
and deep hypercapnic coma depresses medullary respiratory drive into shallow
hypoventilation. Recovery after prolonged hypercapnic coma lags blood-gas
correction (Sieker and Hickam 1956), using teaching calibrations for onset and
recovery times. Hypercapnia does not alter BIS directly under propofol
anesthesia (Turnbull 2008).

## Cardiac arrest and resuscitation

Cardiac arrest is confirmed after 15 seconds of ventricular fibrillation (VF),
pulseless ventricular tachycardia (VT), asystole, extreme bradycardia, or
pulseless electrical activity (PEA, defined by an organized ECG with vasoplegic
hypotension below 20 mmHg MAP at SVR below 10 Wood units, arterial pulse
pressure below 5 mmHg with intrinsic cardiac output at or below 0.3 L/min, or
pulse pressure below 2.5 mmHg with MAP below 10 mmHg and output at or below
0.5 L/min, consistent with human arrest aortic pulse pressures of 2 to 14 mmHg
in pseudo-EMD in Paradis 1992).
The simulation keeps running during arrest so learners can perform
resuscitation and treat the underlying cause.

### Course of arrest

Severe myocardial ischemia or hypoxemia first drains a myocardial energy
reserve lasting about 4 minutes without perfusion. Restoring a perfusing rhythm
within this electrical phase restores circulation promptly (Weisfeldt and Becker
2002).

Once the energy reserve is spent, an organized rhythm slows over several
minutes from junctional through idioventricular and agonal rhythms to
asystole, while untreated VF degrades to fine VF and then asystole. At the same
time, cumulative ischemic injury lowers post-resuscitation contractility
(reversible stunning is documented in cardiac arrest survivors in Laurent 2002;
AnaSim also tracks permanent injury that ends the session around 11 minutes
after circulation stops).

### Chest compressions

[Chest compressions](../anasim/physiology/resuscitation.py) default to guideline
quality (110/min, 5.5 cm depth, full chest recoil) and can be varied across rate
(60 to 160/min), depth (2 to 7 cm), and recoil (0 to 1). At guideline defaults,
compressions generate roughly a quarter of resting cardiac output when filling
and vascular tone are normal, about a fifth under anesthesia, and very little
after severe hemorrhage, with passive venous filling bypassing heart failure's
flat upper Starling limb. Forward flow and vascular resistance set diastolic
pressure between compressions, and each compression adds a pulse scaled by cardiac filling and compression depth. Once
intrinsic cardiac output overtakes compression output, hemodynamic compression
blending tapers smoothly to zero (informed by the pseudo-PEA to beating-heart
transition in porcine studies by Paradis 2012, Xu 2016, and Marill 2026, without
modeling compression phase synchronization or post-ROSC pressure penalties),
preserving native right-atrial and coronary perfusion while physical chest-wall
motion still drives ECG electrode artifact. Slow or excessively rapid rates reduce output (canine 60 vs 120/min data in
Feneley 1988; 100 to 120/min consensus range in Meaney 2013), shallow depth
lowers output and EtCO₂ (Sheak 2015), and incomplete chest-wall recoil (leaning)
leaves residual intrathoracic pressure, elevates right atrial diastolic
pressure, and reduces forward flow, arterial pressures, and coronary perfusion
pressure monotonically (porcine arrest data in Yannopoulos 2005 and Zuercher
2010). Positive ventilatory intrathoracic pressure, PEEP, and excessive ventilation
rates during CPR similarly impede decompression venous return and reduce
forward flow and perfusion pressure. These penalties reflect porcine
hyperventilation raising diastolic right atrial pressure and lowering coronary
perfusion pressure (paired with human out-of-hospital hyperventilation
observations in Aufderheide 2004), porcine ventilator auto-triggering lowering
aortic and coronary perfusion pressure without raising right atrial pressure
(Tan 2017), canine closed-chest PEEP lowering carotid blood flow in
normovolemic and hypovolemic dogs (Ido 1982), and high-pressure asynchronous
IPPV lowering MAP, cardiac output, and ROSC compared with CPAP in pigs
(Kleinsasser 2002). Pleural-to-right-atrial diastolic pressure transmission is
bounded so right atrial pressure never exceeds diastolic arterial pressure,
keeping PEEP right-atrial shifts modest (consistent with minimal decompression
right-atrial pressure elevation during porcine ACD+ITV CPR in Voelckel 2001).

Coronary perfusion happens between compressions against venous, left atrial,
and myocardial closing pressures. Myocardial energy recovers when arterial
diastolic pressure exceeds about 25 mmHg, matching the CPR diastolic target in
Meaney 2013 and exceeding the 15 mmHg coronary perfusion pressure threshold for
return of spontaneous circulation in Paradis 1990 once right atrial pressure is
subtracted. In an anesthetized adult, guideline compressions produce roughly
70/25 mmHg and EtCO₂ around 15 to 20 mmHg, keeping VF coarse or converting fine
VF back to coarse VF.

Epinephrine raises arterial diastolic pressure (Kim 2025) and coronary
perfusion pressure (canine CPR data in Michael 1984) during compressions, and
lowers EtCO₂ at fixed ventilation (Cantineau 1994b), modeled in AnaSim through
higher afterload reducing forward flow.

Although transient cardiac activity occasionally resumed without intervention
after withdrawal of life support, no patient regained consciousness or survived
(Dhanani 2021). As a teaching calibration, AnaSim requires sustained chest
compressions with adequate coronary perfusion, viable myocardium, and correction
of severe hypothermia, acidemia, hypoxia, hyperkalemia, or local anesthetic
conduction block before beats return from primary asystole. Most primary
asystole also requires a vasopressor on board, whereas reversible
conduction-block asystole from local anesthetic toxicity (extrapolated from rat
bupivacaine lipid resuscitation in Hiller 2009) or hyperkalemia or
hypermagnesemia (after calcium) can restart with compressions once the block
clears. Interrupting compressions
or losing perfusion resets the recovery interval.

### Defibrillation, cardioversion, and temporary pacing

Biphasic shock energy is selectable from 20 to 360 J (default 200 J), with
energy- and BMI/impedance-dependent termination curves normalized to 200 J at
normal BMI (Mittal 1999, 2000; Glover 2008; Stec 2011; Schmidt 2020). A first
200 J biphasic shock terminates VF roughly 9 times in 10 (Stiell 2007; Koster
2008), whereas lower energies drop steeply below 100 J for VF and across 70 to
200 J for atrial fibrillation, especially in obesity; calibrated penalties apply
in fine VF, pulseless VT, or hypoxic arrest. Severe hypothermia, severe hyperkalemia, and local anesthetic sodium-channel block
sharply lower shock success until treated. Each shock causes
energy-scaled contractile stunning that resolves over several minutes of
coronary perfusion, calibrated from internal defibrillator shocks (Tokano 1998).

After brief VF, successful defibrillation returns directly to sinus rhythm, and
arterial pressure recovers over 5 to 20 seconds (matching the post-VF pressure
recovery times in Park 1994, modeled here as arterial refilling). After
prolonged arrest, terminating shocks often produce transient post-shock
asystole before escape beats or refibrillation (Pierce 2015), recovering
post-shock bradycardia returns to sinus rhythm once heart rate improves, and
cardiac output remains limited by energy depletion, post-resuscitation stunning
(Laurent 2002), and cumulative injury. A late shock without CPR therefore
leaves PEA or asystole, and delayed resuscitation leaves persistent post-arrest
hypotension.

Synchronized shocks deliver energy on the next R wave (including captured
ventricular paced beats during paced asystole), automatically clear sync
mode after delivery or cancellation, and usually convert atrial fibrillation,
supraventricular tachycardia, and perfusing VT. They do not fire during VF,
uncaptured asystole, cardioplegic arrest, or compression artifact without an
organized R wave. An unsynchronized shock that lands near the T-wave peak of an
organized perfusing rhythm (or captured paced rhythm) can trigger VF, peaking
near 15% at low cardioversion energies
below 100 J biphasic and falling steeply above the transthoracic upper limit of
vulnerability at 200 J and higher (informed by monophasic external cardioversion
VF clustering below 200 J in Gallagher 2008).

Each shock requires a fresh energy-scaled charge (5 seconds at 200 J, within
the under-7-second specification) that expires after 60 seconds (ZOLL 2023).
Compressions can continue while charging, and disarming or changing energy
cancels a charge or pending synchronized shock.

[Temporary cardiac pacing](../anasim/physiology/pacing.py) supports
transcutaneous ventricular pacing (`VVI`, `VOO`; 0 to 200 mA) and epicardial
single- or dual-chamber pacing (`VVI`, `VOO`, `AAI`, `DDD`, `DOO`; 0 to 25 mA)
from 30 to 180 bpm (Zoll 1985; Hogue 1996). Electrical capture requires current above a threshold that rises with BMI for
transcutaneous pads and with myocardial ischemia, hypoxia, hyperkalemia, local
anesthetic sodium-channel block, hypermagnesemia, hypothermia, and metabolic
acid-base shifts (canine acid-base data in Hughes 1975; other modifiers are
simulator calibrations). Core hypothermia also lengthens myocardial effective
refractory period and lowers the maximal 1:1 pacing capture rate into 2:1 (or
higher) exit block while programmed pacing spikes still appear on the ECG
(extrapolated from porcine ventricular ERP in Kudlicka 2015 and isolated rabbit
heart action-potential duration in Dietrichs 2020). Pacing does not capture VF,
VT, SVT, cardioplegic arrest, or electrically silent arrest (from energy
depletion, severe hyperkalemia, local anesthetic sodium-channel block, or severe
hypermagnesemia). Epicardial `AAI` pacing also does not capture atrial
fibrillation, asystole, hyperkalemic atrial standstill, or severe atrioventricular
conduction block (including ischemic energy-failure AV block). Temporary `DDD`
pacing lacks automated mode switching and tracks atrial fibrillation up to an
upper tracking rate (Reade 2007; default 130 bpm in AnaSim). Asynchronous spikes
(`VOO`, `DOO`) during any organized intrinsic rhythm carry a rare competing-rhythm
arrhythmia risk (Crossley 2011) that AnaSim scales with a calibrated vulnerability
ramp driven by myocardial ischemia, hypoxia, or severe electrolyte disturbance,
except during 1:1-captured `DOO` overdrive well above a native sinus or
sinus-bradycardia rate.

Ventricular-only modes (`VVI`, `VOO`) sacrifice atrial kick and lower stroke
volume relative to atrioventricular-synchronous modes (`AAI`, `DDD`, `DOO`),
especially at normal or low filling pressures (Greenberg 1979), without
double-counting atrial-kick loss during atrial fibrillation, with narrow demand
sensing hysteresis (2 to 5 bpm) and smoothed stroke-volume transitions between
paced capture and intrinsic beats. Fixed-rate capture engages arterial
baroreflex vascular regulation, and without adrenergic stimulation paced cardiac
output flattens above roughly 100 to 120 bpm and declines at very high rates as
stroke volume falls with shorter diastolic filling (Ross 1965; Tweed 1972).
Unsedated transcutaneous pacing adds sympathetic discomfort stress, and ECG
traces render discrete pacing spikes with wide paced ventricular QRS complexes
and blanked automated ST analysis during ventricular capture.

### Ventricular arrhythmias

[Severe ischemia, hypoxia, hyperkalemia, hypokalemia, severe hypocalcemia,
hypomagnesemia, or deep hypothermia](../anasim/physiology/arrhythmia.py) in a
beating heart can trigger VT or VF (modeled below 3.2 mmol/L K⁺, grounded in
acute-MI hypokalemic VF data in Nordrehaug 1985 [<=3.5 mmol/L] and Goyal 2012
[<3.0 mEq/L]; and below a calibrated 0.75 mmol/L ionized Ca²⁺ threshold, with
hypocalcemic QTc prolongation documented during citrate apheresis in Laspina
2002), while therapeutic magnesium stabilizes ventricular excitability. After a successful shock for VF or pulseless VT, arrhythmia frequently
recurs within the first 2 minutes (Koster 2008; van Alem 2003), driven in
AnaSim by persistent myocardial ischemia or hypoxia.

Amiodarone and lidocaine can convert sustained perfusing
VT over tens of minutes when potassium is not severely elevated, with
amiodarone converting more reliably (Somberg 2002; refractory VT/VF amiodarone
dosing in Scheinman 1995). In VF, both drugs reduced subsequent shock
requirements and improved survival to hospital admission in Kudenchuk 2016,
modeled here as higher defibrillation success once CPR circulates them, though
neither prevents rearrest on its own (Salcido 2018).

## Local anesthetic toxicity and methemoglobinemia

In awake patients, [local anesthetic systemic toxicity](../anasim/physiology/toxicity.py)
progresses from prodromal CNS symptoms (tinnitus, metallic taste, perioral
numbness), sympathetic stimulation, and seizures to central nervous system
depression, apnea, myocardial depression, QRS widening, ventricular arrhythmias,
and cardiac arrest (Foldes 1960; Jorfeldt 1968; Gitman and Barrington 2018).
Acidemia, hypoalbuminemia, and low alpha-1-acid glycoprotein raise the unbound
active local anesthetic fraction in a drug- and concentration-dependent manner
through two-site human serum binding to high-affinity saturable alpha-1-acid
glycoprotein and low-affinity high-capacity serum albumin with
Henderson-Hasselbalch protonation shifts (McNamara 1981; Denson 1984; Coyle
1984; Mazoit 1996; Taheri 2003). Free bupivacaine and ropivacaine therefore rise
most steeply at low-to-moderate concentrations and taper as alpha-1-acid
glycoprotein saturates, while hyperkalemia and hypoxemia further intensify
cardiac sodium-channel toxicity. Comparative toxic potency separates the three agents. Bupivacaine has a narrow
cardiovascular-to-CNS margin with prominent ventricular arrhythmias and slow
diastolic cardiac sodium-channel recovery that intensifies block at faster heart
rates, whereas ropivacaine preserves a wider electrophysiologic and arrhythmia
margin. Relative potencies draw on volunteer data (Knudsen 1997), guinea-pig
papillary muscle (Clarkson and Hondeghem 1985), conscious dogs (Feldman 1989),
and porcine intracoronary S-ropivacaine, bupivacaine, and lidocaine
(Reiz 1989). Pregnancy applies a conservative, gestational-age-ramped
sensitivity increase for bupivacaine cardiotoxicity (ovine data in Morishima
1985; ASRA guidance in Neal 2018; gestational hormonal and alpha-1-acid
glycoprotein shifts in Dallmann 2017), extended conservatively to ropivacaine
and kept modest because the blinded ovine study of Santos 1995 found no
pregnancy shift.

Low cardiac output slows lidocaine distribution and hepatic clearance, while
renal failure leaves parent-drug disposition unchanged (Stenson 1971; Thomson
1973). A 2 g lidocaine infusion over an hour in HFrEF produces hypotension and
coma in sinus rhythm without arrest, matching the post-infusion concentration
reported in Armstrong 1988, though linear clearance eliminates the drug faster
than the prolonged decay observed in that case.

Midazolam, propofol, etomidate, sevoflurane, and nitrous oxide suppress local
anesthetic seizures and their sympathetic surge; flumazenil removes
benzodiazepine protection and unmasks seizures during active LAST (general
benzodiazepine-reversal seizure unmasking in Klotz and Kanto 1988, extended to
LAST). Neuromuscular blockers mask visible convulsions without
stopping cerebral seizure activity.

Intravenous 20% lipid emulsion rescue scales with local anesthetic lipophilicity:
strongest for bupivacaine, intermediate for ropivacaine, and smallest for
lidocaine, and also extracts co-administered lipophilic drugs (`amiodarone`,
`fentanyl`, and by model extrapolation `propofol` and `midazolam`) using an in
vitro human-serum log P and volume-of-distribution regression (French 2011). Partitioning draws on in vitro binding (Mazoit 2009), isolated rat
hearts (Zausig 2009), volunteer PK (Litonius 2012; Heinonen 2015; Dureau 2016),
and human PBPK shuttle analysis (Kuo and Akpa 2013). In whole human serum, acidemia reduces
both lipid-emulsion affinity (in vitro buffer data in Mazoit 2009) and
alpha-1-acid glycoprotein binding, so net 20% Intralipid extraction stays
nearly preserved at moderate bupivacaine concentrations (acidemic serum data in
Ruan 2012 and PBPK analysis in Kuo and Akpa 2013, extended to ropivacaine in
AnaSim) and shows only modest acidemic attenuation once
alpha-1-acid glycoprotein saturates at very high concentrations. Direct
cardiotonic recovery (rat bupivacaine data in Fettiplace 2014) strengthens
once myocardial sodium-channel block drops below complete paralysis (Neal 2018).
Cumulative 20% lipid doses above 12 mL/kg flag lipid overload and are blocked in
the session interface (Neal 2021).
Following ASRA guidance (Neal 2018, 2021), small rescue epinephrine boluses
(<=1 mcg/kg) are tolerated, whereas high-dose epinephrine (at or above
10 mcg/kg in rat resuscitation, Hiller 2009) and vasopressin (rat bupivacaine
arrest data showing hemorrhagic pulmonary edema, severe lactic acidosis, and
poor ROSC in Di Gregorio 2009) impair lipid rescue and cardiac recovery.
Intravenous sodium bicarbonate attenuates sodium-channel conduction block
(calibrated conservatively from porcine bupivacaine QRS recovery in Zaballos
2019) and arrhythmogenic stress through alkalinization and extracellular sodium
loading, without substituting for lipid emulsion in reversing myocardial
depression.

[Methemoglobinemia](../anasim/physiology/methemoglobin.py) models oxidative
ferric-heme formation from benzocaine, prilocaine, or lidocaine, including a
mucosal/tissue rebound depot (reported for mucosal benzocaine in Guay 2009 and
extended to prilocaine in AnaSim). Oxidized hemoglobin reduces functional oxygen-carrying capacity at constant
dissolved PO₂ rather than releasing dissolved oxygen into plasma and shifts the
remaining oxyhemoglobin dissociation curve leftward, impairing tissue oxygen
unloading while leaving PaO₂ normal on supplemental oxygen.
Two-wavelength pulse oximetry applies optical bias calibrated to canine
benzocaine/prilocaine data (Barker 1989) so SpO₂ plateaus near 85% at high
MetHb while fractional SaO₂ on arterial blood gas falls linearly. Intravenous
methylene blue (PK informed by whole-blood elimination in Peter 2000 and septic
shock plasma concentrations in Kirov 2001; 1 to 2 mg/kg methemoglobinemia
dosing in Guay 2009) causes a transient optical SpO₂ dip
routed through the peripheral circulatory transit delay that decays with a
100-second time constant and resolves over 4 to 5 minutes without changing true
arterial saturation (informed by clinical dips peaking near 30 to 45 seconds and
resolving over 4 to 5 minutes in Kessler 1986 and Rong 2019). It then
accelerates NADPH-methemoglobin reductase clearance, converting ferric MetHb
back to deoxyhemoglobin while conserving total blood oxygen content across
separate pulmonary, arterial, and venous pools until ventilation or
extracorporeal exchange reoxygenates it. Additional methylene blue boluses
exceeding the 7 mg/kg clinical ceiling (Guay 2009) or infusions started once
cumulative exposure reaches 7 mg/kg are blocked in the session interface, while
doses above 7 mg/kg trigger calibrated paradoxical oxidation in the engine. Methylene blue also
lowers propofol hypnotic EC₅₀ by up to 35% across 2 to 5 mg/kg (calibrated from
the ~50% lower propofol dose and ~31 to 33% lower predicted maintenance Ce at
5 mg/kg in Licker 2008) and restores vascular tone in catecholamine-refractory
septic and post-CPB vasoplegia (Kirov 2001; Leyh 2003; Levin 2004).

## Fluids

### Volume kinetics

Balanced crystalloids (lactated Ringer's and Plasma-Lyte) and 0.9% saline
distribute between plasma and the interstitium (Hahn 2017). Distribution slows during hypotension relative to the patient's resting MAP, so
crystalloid given after induction stays intravascular longer (Ewaldsson and Hahn
2001; Hahn 2021), while acute hypovolemia suppresses renal
crystalloid elimination (Drobin and Hahn 1999) and baseline urinary elimination
stays anchored to absolute arterial pressure (Hahn 2017). Normovolemic vasopressor-driven pressure increases preserve
MAP-driven crystalloid diuresis (ovine data in Vane 2004; human data in Li
2012), with only a mild baseline urine-output trim at high vascular resistance. High venous filling pressure during low-flow or arrest
states continues to drive fluid extravasation. Urine output depends on MAP, cardiac output, blood
volume, renal vasoconstriction, age, and renal function, with hypervolemic
diuresis at high blood volumes. Under anesthesia, roughly 11% of a 25 mL/kg
acetated Ringer's bolus is excreted over 150 minutes (median 11% under
isoflurane and 7% under propofol, with similar dilution and retention across
agents; Ewaldsson and Hahn 2005); AnaSim calibrates lactated Ringer's excretion
near 8% over 150 minutes. Normal saline is excreted more slowly than balanced
crystalloids (calibrated from 0.9% saline versus Hartmann's solution in Reid
2003).
Dextrose solutions (D5W, D10W, and D50W) shift free water into cells through
osmotic equilibration as glucose is metabolized, expanding plasma volume less
durably than balanced crystalloid, and also accelerate renal water clearance
(calibrated from awake 2.5% and 5% glucose studies in Sjöstrand 2001 and
intraoperative 2.5% glucose-electrolyte volume kinetics in Sjöstrand and Hahn
2004, and extended to D10W and D50W), while anesthesia-induced hypotension still blunts diuresis. A larger fraction of 5% albumin stays
intravascular initially, and a quarter of infused lipid emulsion volume remains
in plasma.
Queued fluid, blood, lipid, bolus dextrose, and sodium bicarbonate infusions
drain sequentially on separate intravenous channels.

Fluid also leaves the circulation through capillary leak into a third-space
compartment that slowly returns fluid when blood volume falls. Anaphylaxis
drives rapid plasma leak while keeping red cells intravascular, raising
hemoglobin concentration and approaching a calibrated extravasation cap at 40%
of baseline blood volume (up to 35% of blood volume within 10 minutes in Fisher
1986); epinephrine gently damps ongoing
endothelial leak, and the leak slows once the trigger is
removed, though ongoing reactions often need repeated crystalloid boluses.

Transfused packed red cells track donor red-cell volume and hemoglobin
separately from their protein-free supernatant, which follows
crystalloid kinetics. Fresh frozen plasma (FFP), platelets, and cryoprecipitate
retain a larger intravascular fraction alongside diluted donor albumin and
restore hemostatic factors in [`CoagulationModel`](../anasim/physiology/coagulation.py).
High left atrial pressure increases extravascular lung water, shunt,
and lung stiffness, connecting fluid balance to gas exchange. Hypoalbuminemia
and inflammatory permeability in sepsis or anaphylaxis lower the threshold for
pulmonary edema and accelerate filtration.

### Electrolytes and fluid composition

[Fluid balance](../anasim/physiology/fluid_balance.py) tracks sodium,
potassium, chloride, calcium, magnesium, and phosphate in a single
extracellular compartment, and tracks albumin separately in plasma and the
interstitium. Excess adipose tissue in obesity adds less extracellular and
intracellular water per kilogram than lean mass (obese versus nonobese women in
Waki 1991, applied in AnaSim above BMI 25), and baseline metabolic acid and buffer loads scale with lean mass
rather than total body weight. Water shifts between extracellular fluid and
cells to equalize tonicity (including extracellular glucose), distributing
osmotic water proportionally between plasma and interstitium while Starling
refill tracks interstitial volume during osmotic diuresis. Hyperglycemia therefore draws water out of cells and lowers plasma sodium by
roughly 1.6 to 1.8 mmol/L per 100 mg/dL rise in glucose (matching the
sub-400 mg/dL slope in somatostatin-clamped volunteers in Hillier 1999, without
reproducing its steeper decline above 400 mg/dL). Free water from lactated
Ringer's, dextrose solutions, and lipid emulsion distributes across total body
water.

Each fluid contributes its own ions, albumin, and buffer base according to its
strong ion difference. Large volumes of 0.9% saline therefore produce
hyperchloremic metabolic acidosis, whereas balanced crystalloids do not
(Scheingraber 1999; Hadimioglu 2008; Chowdhury 2012). Rapid crystalloid loads
and cardiopulmonary bypass pump primes equilibrate strong ions from an acute
central distribution volume into the full extracellular fluid over several
minutes, so strong-ion shifts equilibrate smoothly across extracellular water
while albumin dilutes faster in plasma (Liskaser 2000, 2009). Plasma-Lyte A /
148 contains 140 mmol/L Na⁺, 5 mmol/L K⁺, 1.5 mmol/L Mg²⁺, 98 mmol/L Cl⁻, 27
mmol/L acetate, and 23 mmol/L gluconate without calcium (Chowdhury 2012).
Acetate oxidizes rapidly through hepatic and extrahepatic pathways so
alkalinization is largely preserved in liver disease, while severe systemic
hypoperfusion slows extrahepatic acetate clearance (informed by canine
hemorrhagic shock data in Kveim and Nesbakken 1979). Gluconate clears slowly
(predominantly by unchanged urinary excretion within physiologic urine
osmolarity limits without generating base, plus minor slow metabolism) and binds
ionized calcium weakly (Davies 2011; Weinberg 2015, 2018; Chaussard 2020).

Stored packed red cells use a fixed Day 21 SAGM additive-solution supernatant
composition (potassium, lactate, glucose, pH 6.50, and PCO₂ 13.0 kPa from
Rabcuka 2025 Table 3), delivering potassium, lactate, and acid loads during
massive transfusion (intraoperative RBC transfusion-associated hyperkalemic
cardiac arrest series in Smith 2008). Fresh frozen plasma and platelets carry ~20 mmol/L citrate (CPD and additive-solution
calculations in Dzik and Kirkley 1988, extended to cryoprecipitate in AnaSim),
delivering roughly four times the citrate load per
250 mL FFP or platelet unit (and ~1.5 times per 100 mL cryoprecipitate pool)
compared with an additive-solution packed red-cell unit, driving deeper
hypocalcemia during rapid balanced resuscitation (Giancarelli 2016). Hepatic
metabolism of citrate (Kramer 2003; Kahn 1979) and exogenous lactate returns
base over time, which can lead to post-transfusion metabolic alkalosis.
Cirrhosis and hypothermia impair citrate clearance (Kramer 2003; Ludbrook and
Wynn 1958); scaling citrate and D-lactate clearance with liver function and
halting clearance when oxygen delivery fails are model assumptions.

Potassium exchanges with a large intracellular pool over minutes. Mineral
metabolic acidemia shifts potassium into plasma much more strongly than acute
respiratory acidemia, whereas lactic acidemia causes negligible direct potassium
shift; mixed metabolic acidemia partitions mineral and organic acid loads in
standard base excess space so coexisting lactic acid does not cancel mineral
hyperkalemia and compensated organic acidemia does not drive potassium
efflux (canine acid-infusion data in Oster 1978; Adrogué and Madias 1981;
Orringer 1977). Acute exogenous potassium loads
(stored packed red cells, Plasma-Lyte, and KCl cardioplegia) assimilate slowly
into cells with blunted extrarenal disposal in end-stage renal disease (oral KCl
loading in Allon 1993, extended to intravenous and transfusion loads).
Alkalemia, circulating epinephrine, and systemic inhaled albuterol spillover
(Duarte 1996) shift potassium into cells via beta-2 receptors; both adrenergic
pathways are blunted by beta-2 blockade and attenuated by a calibrated up to 50%
in end-stage renal disease (informed by alpha-adrenergic blunting of epinephrine
hypokalemia in Allon and Shanklin 1991, extended here to the pooled adrenergic
input). Insulin (preserved in end-stage renal disease; Alvestrand
1984; Allon and Copkney 1990) also shifts potassium into cells, and
succinylcholine releases potassium into plasma (Martyn and Richtsfeld 2006). Malignant hyperthermia and severe
hypoxia release cumulative cellular potassium that clears slowly over hours
after the insult resolves.

Intravenous 8.4% sodium bicarbonate (1 mEq/mL Na⁺ and HCO₃⁻, 2,000 mOsm/L)
enters the shared blood and extracellular buffer pool with exact strong-ion and
total-carbon stoichiometry (matching acid-base distribution in 7.2% to 7.5%
human studies: Singer 1955; Cooper 1990; Mark 1993). Under fixed ventilation,
buffering of infused bicarbonate raises PaCO₂ (Mark 1993; Cooper 1990) and
produces a rapid end-tidal CO₂ rise (Cooper 1990), whereas inadequate
ventilation or apnea traps the generated CO₂. Increasing pH lowers ionized
calcium via albumin binding (Thode 1983, matching the ionized calcium drop in
Cooper 1990), and the hyperosmolar sodium load draws intracellular water into
extracellular fluid. When hyperkalemia accompanies mineral metabolic acidemia,
restoring pH toward normal lowers plasma potassium; in non-acidemic end-stage
renal disease, sodium bicarbonate produces minimal short-term potassium
lowering compared with insulin (matching hypertonic and isotonic dialysis data
in Blumberg 1988). Rapid hypertonic pushes cause brief rate-dependent
hyperosmolar vasodilation that fades within two minutes and disappears on slow
infusions (canine bolus-versus-slow-infusion data in Huseby and Gumprecht 1981;
transient 1-minute systolic dip in porcine data of Zaballos 2019), and as a
conservative calibration anchored to halothane-volunteer alkalosis data (7.5%
sodium bicarbonate in Kaplan 1975), severe alkalemia above pH 7.50 directly
lowers systemic vascular resistance.

Ionized calcium depends on albumin, citrate, gluconate, and 37 °C pH (Thode
1983; Bolan 2001), so dilution and rapid citrated transfusion lower it without
shifting during hypothermia. Once rapid transfusion stops, ionized calcium
rebounds partially as citrate redistributes and clears (Kahn 1979), while
dilutional losses persist. Intravenous calcium chloride mixes into extracellular
fluid and clears with circulation through predominantly renal (75%) and residual
non-renal pathways, so a dose given during arrest waits for flow; calibrated to 1 g 10-minute infusions during
cesarean delivery, 1 g raises ionized calcium by about 0.4 mmol/L, with half of
the rise gone roughly 30 minutes after infusion start (Ansari 2025). Shed blood
removes calcium, and calcium lost to dilution or bound by citrate is not
replaced by endogenous stores within a session (consistent with progressive
ionized calcium falls during citrate apheresis in Bolan 2001).

Electroneutral intravenous magnesium sulfate (1 g heptahydrate = 4.057 mmol
Mg²⁺) follows a two-compartment renal-elimination model anchored to obstetric
and preeclampsia pharmacokinetics (Lu and Nightingale 2000; Brookfield 2016;
Du 2019), reflecting gestational hyperfiltration in healthy pregnancy and
accumulating during oliguria or renal impairment without altering strong ion
difference. Therapeutic hypermagnesemia potentiates nondepolarizing neuromuscular blockade
(calibrated in [`nmba.py`](../anasim/patient/pd/nmba.py)). Higher
concentrations produce vasodilation (ramping above a calibrated 1.2 mmol/L
onset) and myocardial depression (above 3.5 mmol/L). Presynaptic muscle weakness starts above a calibrated 3.8 mmol/L onset (aligned
with patellar reflex loss at 3.5 to 5.0 mmol/L and mild maternal adverse effects
at 3.8 to 5.0 mmol/L in Lu and Nightingale 2000), progressing to respiratory muscle weakness
and paralysis across 5.0 to 6.8 mmol/L (aligned with respiratory paralysis at
5.0 to 6.5 mmol/L in Lu and Nightingale 2000). Cardiac conduction block ramps
from 5.5 mmol/L with P-wave fade above ~9.4 mmol/L (altered conduction above
7.5 mmol/L in Lu and Nightingale 2000) and progresses to asystole above 12.5
mmol/L (modeling cardiac arrest above 12.5 mmol/L in Lu and Nightingale 2000).
Intravenous calcium chloride antagonizes all of these cardiovascular and
neuromuscular effects.

During zero-flow cardiac arrest, arterial blood gases, glucose, hemoglobin,
electrolytes, and lactate remain isolated from peripheral venous and fluid
changes until circulation resumes.

### Renal acid-base handling

When urine output and renal perfusion allow, the kidneys excrete daily fixed
acid, excrete excess sodium and bicarbonate during volume expansion and
alkalemia, and gradually adjust bicarbonate toward chronic compensation for
sustained hypercapnia (González 2018) or hypocapnia (Krapf 1991). Chloride
moves opposite to bicarbonate, while urinary sodium follows extracellular
strong-ion balance and volume load (Reid 2003; Chowdhury 2012); surgical
antidiuretic hormone surges (Philbin and Coggins 1978) are not explicitly
modeled.

### Loop diuretics (furosemide)

Furosemide uses a two-compartment intravenous model (`FurosemidePK`, mcg/mL)
with 70% active proximal tubular secretion and 30% non-renal clearance
(Hammarlund 1984; Andreasen 1983; Beermann 1977; Van Wart 2014). Loop diuresis
is driven by the lagged luminal urinary excretion rate rather than plasma
concentration alone, with blunted output in chronic kidney disease, heart
failure, and acute hypovolemic tolerance (Hammarlund 1985;
Hammarlund-Udenaes and Benet 1989; Brater 1981, 1986, 1998; Chawla 2013).
Loop-diuretic urine excretes sodium, potassium, calcium, magnesium, and excess
chloride while conserving Stewart strong-ion charge, producing hypokalemia (with
slow intracellular potassium re-equilibration) and hypochloremic contraction
metabolic alkalosis. Before major diuresis develops, a faster extrarenal
prostaglandin-mediated venodilation compartment lowers stressed venous volume
and left atrial pressure (Dikshit 1973; Pickkers 1997; Jhund 2000). During
hypervolemic pulmonary edema, unloading left atrial pressure alongside active
furosemide diuresis accelerates extravascular lung-water clearance and restores
oxygenation (Biddle and Yu 1979; Schuster 1984; Wickerts 1991).

## Glucose, insulin, and dextrose

[Glucose homeostasis](../anasim/physiology/glucose.py) shares one conserved
extracellular glucose pool in [`FluidBalance`](../anasim/physiology/fluid_balance.py)
across dextrose infusions, packed red cell transfusions (Rabcuka 2025),
hemorrhage, osmotic water shifts, and metabolic fluxes. Exogenous intravenous regular insulin (`InsulinPK` in
[`pk_models.py`](../anasim/patient/pk_models.py)) adapts the three-compartment
porcine-insulin model of Sherwin 1974 to lean body mass (keeping exogenous
metabolic clearance per body surface area roughly steady in obesity, informed by
Polonsky 1988) and expands clearance across pregnancy (longitudinal clamp data
in Catalano 1998). Total clearance uses a calibrated 55% hepatic, 27% renal,
and 18% peripheral split informed by renal extraction in kidney disease (Rabkin
1970) and reduced clearance in compensated cirrhosis (Letiexhe 1993), and slows
with low cardiac output and hypothermia.

Endogenous and exogenous insulin act through a fast hepatic pool that suppresses
endogenous glucose production and a slower remote interstitial pool that drives
peripheral disposal (healthy volunteer clamps in Sherwin 1974 and Rizza 1981).
Type 2 diabetes, obesity, chronic uremia, cirrhosis, and late pregnancy reduce
peripheral insulin-stimulated glucose disposal (Kolterman 1981; Alvestrand 1984;
Letiexhe 1993), while insulin-mediated potassium uptake remains intact in
chronic uremia (Alvestrand 1984). In pregnancy, longitudinal clamp data show a
56% decline in peripheral disposal by 34 to 36 weeks with preserved hepatic
suppression and compensatory fasting hyperinsulinemia (Catalano 1991, 1992),
modeled as a late-gestation ramp to -55% at term. Modeled insulin-mediated potassium lowering depends on insulin concentration
rather than baseline potassium. In hyperkalemic hemodialysis studies, 10 U
insulin with dextrose lowers plasma potassium by 0.65 to 0.83 mmol/L (25 g
dextrose in Allon and Copkney 1990; 50 g dextrose in Chothia 2014), whereas
50 g dextrose alone produces a smaller 0.50 mmol/L drop via endogenous insulin
secretion (Chothia 2014). Sustained euglycemic clamps in healthy and
non-dialyzed uremic subjects lower potassium by roughly 1 mmol/L (Alvestrand
1984). Hyperglycemia above the renal reabsorption
threshold produces urine-flow-dependent glycosuria and a calibrated osmotic
diuresis, with higher maximal reabsorption and a calibrated higher onset
threshold in type 2 diabetes (DeFronzo 2013); in non-diabetic patients, the
resting glucose setpoint is capped at 180 mg/dL so fasting baselines up to that
threshold hold while severe acute preoperative hyperglycemia drifts back down.

Below 68 mg/dL, counterregulatory glucagon and endogenous epinephrine rise to
restore hepatic glucose production and limit peripheral uptake (healthy
volunteer studies in Rizza 1979 and Mitrakou 1991), while supraphysiological
insulin overdoses override this defense as a model calibration. Exogenous epinephrine raises glucose through transient glycogenolysis, lower
peripheral clearance, and blunting of stimulated insulin secretion (glycemic
thresholds in Clutter 1980; holding insulin near basal levels despite
hyperglycemia in Porte 1966, with additional calibrated basal suppression during
high-dose epinephrine and non-septic shock in the model). Glycemic sensitivity to
epinephrine is blunted in older adults (awake volunteers in Marker 1998). General anesthesia
attenuates the cardiovascular response to hypoglycemic epinephrine surges as a
model calibration. Sevoflurane suppresses
glucose-stimulated insulin secretion across 0.5 to 1.5 MAC (measured with
nitrous oxide before incision in Tanaka 2005). General anesthesia independently
reduces obligate central-nervous-system glucose uptake by up to a calibrated
30% at full anesthetic depth alongside cerebral metabolic suppression (Kaisti
2003; persistent intraoperative glucose clearance reductions of 24 to 29% in
Lattermann 2002 and Schricker 2001, 2004) and suppresses basal hepatic
endogenous glucose production by up to a calibrated 20%, keeping unstimulated
general anesthesia near baseline glycemia (isoflurane anesthesia in Diltoer and
Camu 1988 and isoflurane versus propofol in Cok 2011, extended to sevoflurane;
epidural-anesthetized colorectal surgery in Lattermann 2002). Surgical
stimulation adds a moderate endogenous glucose production rise (12-minute onset
time constant) and blunts hepatic suppression during dextrose infusion
(Schricker 2004, with added peripheral resistance in the model). Neuraxial
afferent blockade matching the surgical site suppresses surgical endogenous
glucose production by up to a calibrated 85% while leaving a 15% residual
humoral floor alongside the persistent anesthetic clearance reduction (anchored
to epidural colorectal-surgery kinetics in Lattermann 2002), and high-dose
opioid analgesia (>2.5 ng/mL remifentanil equivalent) provides additional
attenuation (Schricker 2001). Sepsis doubles basal glucose production
with insulin resistance (Revelly 2005), and hypothermic cardiopulmonary bypass
suppresses insulin during cooling with further hyperglycemia and rebound
hyperinsulinemia during rewarming (Lehot 1992).

Below a calibrated 42 mg/dL threshold, severe hypoglycemia causes reversible
neuroglycopenic cortical slowing and unresponsiveness in
[`CerebralModel`](../anasim/physiology/cerebral.py), lowering BIS and
consciousness (awake EEG slowing near 36 mg/dL in type 1 diabetes in Pramming
1988 and cognitive dysfunction near 43 to 49 mg/dL in Mitrakou 1991, extended to
BIS). Intravenous D10W (10 g) and D50W (25 g) both reverse neuroglycopenia over
minutes, with D10W producing smaller glycemic overshoot (matching median
titrated doses and 8-minute recovery in prehospital hypoglycemic adults in Moore
and Woollard 2005).

## Respiratory control

[Ventilatory control](../anasim/physiology/respiration.py) integrates
anesthetic effects, CO₂ feedback, hypoxic drive, and respiratory muscle
strength.

Propofol lowers tidal volume and blunts the hypercapnic rate slope while preserving
resting respiratory rate during sedation before deep-bolus slowing (Goodman 1987;
Blouin 1991), whereas opioids slow breathing rate at normocapnia (Olofsen 2010)
and flatten the hypercapnic CO₂ slope. During awake
hypercapnia, remifentanil boluses reduce tidal volume more than frequency until
deep bradypnea or apnea approaches (Babenco 2000), with age-dependent room-air
bolus desaturation checked against Egan 2004. Fentanyl adds a calibrated respiratory lag and saturating potency shift on top
of its EEG effect site, anchored to equidepressant fentanyl-versus-remifentanil
boluses (Gelberg 2012), fentanyl hypercapnic depression (Yassen 2007a), and
fentanyl-propofol induction apnea recovery (Naguib 2005). Under sevoflurane
anesthesia, fentanyl blunts volatile tachypnea and lengthens expiration so tidal
volume rises modestly while minute ventilation falls (Ferguson and Drummond
2006, extended to remifentanil in the model, where capped inspiratory time
lengthens expiration as rate slows), and sub-anesthetic sevoflurane shifts
resting hypercapnic opioid C₅₀ leftward alongside propofol (remifentanil-propofol
in Olofsen 2010 and alfentanil-sevoflurane in Dahan 2001, extended across
opioids and GABAergic hypnotics) while hypoxic ventilatory depression omits the
synergistic C₅₀ shift (calibrated from the additive alfentanil-sevoflurane
hypoxic interaction in Dahan 2001). Etomidate blunts the hypercapnic slope
while preserving resting ventilation better than methohexital (Choi 1985) and
better than propofol in the model. Sevoflurane causes rapid shallow breathing at
surgical concentrations (Doi and Ikeda 1987) and leads to apnea near 2 MAC.
Ketamine shifts the steady-state CO₂ response slightly (Bourke 1987), while
rapid high-dose boluses briefly depress central drive. Dexmedetomidine preserves
spontaneous rhythmic breathing without central apnea across sedative
concentrations while raising resting PaCO₂ mildly, attenuating hypercapnic
sensitivity, and shifting toward slightly faster, shallower breaths (Belleville
1992; Hsu 2004; Ebert 2000). Despite sparing central respiratory rhythm,
dexmedetomidine depresses hypoxic ventilatory drive similarly to propofol
(Lodenius 2016) and causes CPAP-reversible pharyngeal airway collapsibility at
sedative concentrations (Lodenius 2019). Hypocapnia and
neuromuscular block suppress respiratory effort, and rising CO₂ can restore
breathing during opioid administration. Under anesthesia, the apneic threshold
shifts alongside the drug-elevated resting PaCO₂ (Hickey 1971) as wakefulness
drive washes out with a calibrated 12 s time constant anchored to propofol bolus
apnea data (Rolly and Versichelen 1985; Taylor 1986; Goodman 1987; Blouin 1991),
while active hypoxic drive lowers the threshold during light sedation on room
air.

For morphine and hydromorphone, respiratory rate is modeled separately from
overall ventilatory drive (Olofsen 2026), combining Olofsen's fractional opioid
response with Bouillon's nonlinear CO₂ curve (Bouillon 2004b). Concomitant
propofol, midazolam, and sevoflurane apply the same leftward hypercapnic opioid
potency shift (extended from Olofsen 2010 and Dahan 2001) to morphine and
hydromorphone controller output and rate while omitting the synergistic shift on
hypoxic ventilatory drive. At overdose
concentrations, both drugs flatten CO₂ sensitivity and raise the apneic
threshold enough to cause apnea on room air. Core hypothermia scales
spontaneous ventilation down with metabolic demand and further slows
respiratory rate below about 31 °C.

Hypoxic ventilatory drive fades during sustained hypoxia and recovers roughly
four times faster under hyperoxia than room air (Easton 1988). Low doses of propofol
(Blouin 1993; Nieuwenhuijs 2000), sevoflurane (Sarton 1996), halothane (Knill
and Gelb 1978), and analgesic morphine (Weil 1975; sex-dependent in Dahan 1998)
depress hypoxic drive steeply, and fentanyl-midazolam sedation also produces
hypoxemia and apnea (Bailey 1990). Extending surgical halothane abolition of hypoxic drive (Knill and Gelb 1978),
AnaSim abolishes hypoxic drive under surgical sevoflurane, propofol, and
high-dose opioids while CO₂ drive remains; nitrous oxide applies a calibrated
modest hypoxic-drive attenuation at 0.1 to 0.2 MAC (compromising between ~42%
reduction at 0.1 MAC in Knill and Clement 1982 and no depression at 20% N₂O in
Dahan and Ward 1994) and steeper depression at 0.3 to 0.5 MAC and above
(anchored to 30 to 50% N₂O in Yacoub 1976 and extrapolated to higher clinical
concentrations). Competitive antagonism by intravenous naloxone (`NALOXONE_KB_NG_ML` calibrated
between the QSP/PBPK simulation model of Moss 2020 and buprenorphine reversal
in Yassen 2007b) rapidly restores ventilation and consciousness, shortening
respiratory-controller recovery lag toward clinical reversal times (IM and IN
naloxone reversing IV fentanyl in van Lemmen 2025; IV naloxone reversing
buprenorphine in Yassen 2007b). Abrupt displacement of high opioid occupancy
triggers a calibrated acute sympathetic surge, and renarcotization can occur as
short-lived naloxone clears faster than long-acting agonists (naloxone PK in
Ngai 1976 and Dowling 2008; buprenorphine reversal in Yassen 2007b). Flumazenil
competitively antagonizes midazolam hypnosis and seizure protection (Roncari
1986; Klotz and Kanto 1988), permitting resedation after heavy midazolam
loading. Rapid high-dose fentanyl or remifentanil boluses produce supraspinal
skeletal-muscle rigidity and glottic vocal-cord closure (extrapolated from
alfentanil in Benthuysen 1986 and sufentanil in Bennett 1997) that impede mask
ventilation and intubation until reversed by a neuromuscular blocker or
naloxone. Published age effects on chemoreflexes vary by method
(García-Río 2007; Poulin 1993; Peterson 1981; Lhuissier 2012); as a
calibration, acute hypoxic sensitivity declines substantially in older adults
while CO₂ sensitivity declines much less. As a calibration reflecting
tidal-volume recruitment before rate acceleration (Hey 1966), excess hypercapnic
and hypoxic rate expansion scales relative to a 12 /min reference so high
baseline respiratory rates do not accelerate into dead-space ventilation. During
airway obstruction, airflow is restricted while inspiratory effort continues;
passive pharyngeal collapse partially releases on expiration like a Starling
resistor (Eastwood 2005; Hillman 2009) and is reduced in the left lateral
decubitus position (Isono 2002). Acute upper-airway inspiratory loads trigger
saturating load compensation and longer inspiratory duty cycles that largely
preserve tidal volume during mild-to-moderate obstruction before dropping
steeply under severe collapse (Im Hof 1986; Hoshino 2009), without prolonging
inspiration during distal bronchospasm.

Metabolic acidosis lowers the PaCO₂ setpoint over a couple of minutes, and
metabolic alkalosis raises it by roughly 0.7 mmHg per mmol/L of excess base
chiefly through smaller tidal volume (calibrated from chronic metabolic
alkalosis in Javaheri 1982), though anesthetics and opioids still limit the
ventilatory response. Acute somatic surgical stimulation adds
chemoreflex-independent tonic ventilatory drive and shifts the CO₂ response and
unconscious apneic threshold leftward during spontaneous breathing, raising
respiratory rate and minute ventilation while lowering PaCO₂ until blunted by
opioids, deep volatile anesthesia, or neuraxial sensory block (Eger 1972;
Borgbjerg 1996; Sarton 1997).

[Respiratory muscles fatigue](../anasim/physiology/fatigue.py) when sustained
inspiratory load, such as breathing against an obstructed airway, exceeds a
safe fraction of available strength. Baseline maximal inspiratory pressure at
functional residual capacity scales with age and sex (anchored to FRC values in
García-Río 2007 and adult reference slopes in Evans and Whitelaw 2009 and
Lista-Paz 2023), with a conservative reduction in heart failure with reduced
ejection fraction (Hughes 1999). Neural demand is compared against surviving
muscle capacity (including any residual neuromuscular block), so
fatigued muscles do not recover while obstruction continues. Endurance drops
steeply at higher loads (Bellemare and Grassino 1982), and inadequate oxygen
delivery accelerates fatigue. Fatigue lowers spontaneous tidal volume, while
pressure support and mandatory breaths unload the muscles (Leung 1997).
High-frequency fatigue (Aubier 1981) and repeat endurance time (Rohrbach 2003)
recover within minutes of rest, whereas low-frequency contractile depression
recovers more slowly over 15 to 60 minutes (Aubier 1981; Rohrbach 2003) and up
to 24 hours after prolonged heavy loading (Laghi 1995; Travaline 1997).

## Gas exchange and blood chemistry

### Oxygenation

Ventilation exchanges gas with alveolar stores that govern preoxygenation,
apneic desaturation, changes during blood loss, and circuit oxygen uptake.
Shunt mixes venous and capillary blood by total oxygen content, including both
hemoglobin-bound and dissolved oxygen.

Part of pulmonary blood flow also passes through poorly ventilated low-V/Q
units, which lower PaO₂ strongly at low FiO₂ and minimally at high FiO₂. Their
share grows with age to reproduce the normal sea-level A-a gradient on room air
(Crapo 1999). COPD (Wagner 1977) and acute bronchospasm (Ballester 1989) add
further low-V/Q mismatch, and COPD adds parallel alveolar dead space that widens
during acute bronchospasm. In acute bronchospasm, hyperoxia releases hypoxic pulmonary vasoconstriction
and expands low-V/Q perfusion (acute severe asthma data in Ballester 1989 and
Rodríguez-Roisin 1989), adds a calibrated alveolar dead-space increase, and
develops absorption shunt behind severely obstructed airways (mechanically
ventilated status asthmaticus in Rodríguez-Roisin 1989). Lowering FiO₂ alone while bronchospasm remains severe clears that absorption
shunt only slowly in AnaSim (calibrated to persistent absorption atelectasis
without recruitment in Rothen 1995), whereas relieving airway obstruction or
applying a high-pressure recruitment maneuver resolves it faster. In COPD,
intermittent 2-minute 100% O₂ cycles did not significantly increase overall
shunt (n = 9, ANOVA p = 0.052, with persistent post-oxygen shunt in 1 of 8
subjects completing recovery; Elliott 2020). Supplemental oxygen
therefore corrects most hypoxemia while potentially raising PaCO₂ through
hypoventilation and V/Q redistribution in acute COPD (Robinson 2000; controlled
oxygen in DeGaute 1981) and bronchospasm, as well as Haldane displacement of CO₂
from hemoglobin (Dash 2016; O'Neill and Robbins 2017). High PEEP can also
overdistend aerated units and add alveolar dead space, widening the PaCO₂-to-EtCO₂
gradient.

In unconscious patients, anesthesia adds a small basal low-V/Q dispersion
(~0.5%), and dependent airway closure raises low-V/Q perfusion linearly with age
above 30 years (Gunnarsson 1991) and with BMI across overweight (25 to 32 kg/m²,
Rothen 1998) and obese ranges up to 50 kg/m² (Hedenstierna 2020; Santesson
1976; preoperative saturation in Bluth 2019), attenuated when COPD
hyperinflation opposes obesity's restrictive FRC loss (Ora 2009).
Supine female FRC scales by 0.85 relative to height-matched men (aligned with
supine pre-induction FRC in Edmark 2003). Volatile
anesthetics (driven by pulmonary/arterial MAC with a steep Hill threshold above
1.5 MAC) and milrinone blunt hypoxic pulmonary vasoconstriction and raise venous
admixture across flooded, bronchospastic, or extra parenchymal shunt regions,
while leaving basal induction atelectasis shunt unchanged at routine volatile
MAC relative to propofol (Lumb and Slinger 2015; Beck 2001; Kellow 1995;
Pruszkowski 2007; Hedenstierna 2020). AnaSim calibrates the
opening-PEEP threshold at 6.0 cmH₂O (rising at 0.45 cmH₂O per BMI unit above
25 kg/m²; informed by mechanical-ventilation closing pressure in Hedenstierna
and McCarthy 1980, age-dependent closing capacity in Bergman and Tien 1983, and
review thresholds in Hedenstierna and Edmark 2015). Positive-pressure
ventilation at ZEEP retains a calibrated small intrinsic end-expiratory
distending pressure (~1.8 cmH₂O, tapering off by PEEP 5 cmH₂O; 2.5 cmH₂O
intrinsic ventilator PEEP at ZEEP reported in Weingarten 2010). Older patients
therefore oxygenate worse under anesthesia without PEEP.
Conducting dead space scales at 2.2 mL/kg predicted body weight on native
airways (`None` or `Mask`), whereas secured airways (`ETT`, `SGA`, or `FONA`)
bypass extrathoracic dead space to ~1.1 mL/kg predicted body weight
intrathoracic volume (Nunn 1959; Nunn and Hill 1960) plus 75 mL fixed adult
apparatus dead space covering the tube lumen, elbow, and in-vivo heat and
moisture exchanger (ICU HME/HMEF measurements in Le Bourdellès 1996, Prat 2003,
and Morán 2006 applied to adult OR circuits), synced with `Capnograph` while
keeping chemoreflex-driven spontaneous compensation separate from open-loop
tidal volume. Anesthetized positive-pressure ventilation also adds age-dependent
parallel alveolar dead space (`0.015 + 0.0022 * age`, clamped to 0.06 to 0.26;
Nunn and Hill 1960; Fletcher and Jonson 1984; Maisch 2008), reducing effective
alveolar ventilation and widening the PaCO₂-to-EtCO₂ gradient across
ventilation levels, together with sequential Phase III alveolar dead space
(`0.5 * (15 / 38) * VT_alv`, capped at 0.14; Fletcher 1981; Fletcher and Jonson
1984) that accounts for volume-weighted mean expired alveolar PCO₂ sitting below
peak end-tidal PCO₂ without adding parallel dilution to EtCO₂ or end-tidal
volatile fractions. On the capnogram, this anesthetized alveolar dead space
persists across spontaneous breathing and ventilator pauses (Nunn and Hill
1960), scales with alveolar tidal volume along Phase III (Fletcher 1981;
Fletcher and Jonson 1984), widens during shallow breaths that fail to clear
conducting dead space, and narrows during late pregnancy (Bhavani-Shankar
1992). When pulmonary
perfusion falls under positive-pressure ventilation, West Zone 1 dead space
expands and further dilutes end-tidal CO₂ (halothane IPPV human data in Askrog
1966; canine hemorrhagic-shock inert-gas data in Robinson 1983), with a smooth
washout taper below 35% of baseline pulmonary flow during low-flow arrest.
After upper abdominal surgery, FRC stays depressed after emergence so this
closure persists (Wahba 1975; Putensen-Himmer 1992). Lower abdominal surgery
causes persistent postoperative hypoxemia, atelectasis, and about a one-third
decline in FVC and FEV₁ (Lindberg 1992), which AnaSim models by retaining
roughly half (0.55) of anesthetic airway closure after emergence.

### Gas transport and stores

[Gas transport](../anasim/physiology/gas_transport.py) moves oxygen, CO₂, and
buffer base through pulmonary capillary, arterial, and mixed venous blood
bidirectionally (including reverse alveolar oxygen diffusion during hyperoxic
venovenous ECMO lung rest) while shunt bypasses the lungs. Resting awake oxygen consumption and CO₂ production anchor to 252 mL/min O₂
(263 ± 54 mL/min preoperative mean in Jakobsson 2019; older-adult indirect
calorimetry in Jakobsson 2021) and scale across sex, weight, and height by
Mifflin-St Jeor resting energy expenditure relative to the default 40-year,
70 kg, 170 cm male (Mifflin 1990; lowest-bias adult REE basis across
validation cohorts in Frankenfield 2005, 2013; Weijs 2008; Cioffi 2021)
evaluated on an adult plateau through age 60 followed by a 0.7%/year decline
above age 60 (doubly labeled water and basal expenditure trajectory in Pontzer
2021; consistent with age bands in Henry 2005), shared symmetrically with
`ThermalModel` and reduced by 20% at normothermic surgical depth (Jakobsson
2019, 2021). Two tissue pools and an extracellular pool store CO₂,
equilibrating over 30 to 60 minutes (or longer during controlled ventilation)
after ventilation or metabolic changes (Henneberg 1987; Taskar 1995;
Magor-Elliott 2021). Blood flow governs exchange with tissue stores, and
ventilatory control senses arterial PCO₂. Lung tissue itself accounts for 5% of
oxygen uptake and CO₂ production directly with alveolar gas (Loer 1997), so
ventilating a patient with no pulmonary blood flow still leaves a trace
alveolar PCO₂.

When the airway is closed or circuit gas runs out, gas absorbed from the
alveoli is not replaced, causing lung volume to shrink down toward anatomic
dead space and adding absorption atelectasis and shunt once volume falls below
closing capacity. Opening the airway lets circuit gas refill the lungs
(computational model in Laviola 2020).

During apnea with an open airway, passive convective inflow moves gas through a
shared dead-space buffer so circuit, dead space, and alveoli conserve mass
together. Uptake of nitrous oxide and sevoflurane draws extra gas into the
alveoli, whereas gas washout refills lost volume first and then flows outward,
diluting alveolar oxygen and CO₂ when inspired oxygen is low.

### Oxygen delivery and lactate

Oxygen consumption matches metabolic demand until oxygen delivery falls to a
critical threshold around a 60% extraction ratio (Ronco 1993). Because critical
delivery scales with demand, hypothermia and anesthesia lower it. Below that
threshold, oxygen uptake and aerobic CO₂ production drop in proportion to
delivery, and the oxygen debt produces [lactate](../anasim/physiology/lactate.py)
at a rate fitted to hemorrhagic shock data in dogs (Dunham 1991).

Epinephrine (Grip 2015), sepsis (Revelly 2005), local-anesthetic convulsions
(generalized seizure data in Orringer 1977), and calibrated severe-hypotension
(MAP below 40 mmHg), vasopressin-in-LAST, and malignant hyperthermia terms also
raise lactate production. Lactate has a distribution volume
anchored to 0.26 L/kg (measured in stable septic ICU patients in Levraut 1998
and scaled to lean mass in AnaSim) and clears with saturable Michaelis-Menten
kinetics slowed by hypothermia. The liver provides the majority of clearance,
scaled by hepatic function and oxygen delivery, while extrahepatic clearance
holds until severe hypoxia and stops when oxygen delivery ceases.

Endogenous lactate removes buffer base one-for-one as it accumulates and
returns that base when cleared. During hypoxic low-flow states, lactic acid
consumes buffer base primarily in venous blood, raising venous PCO₂ and
reproducing the arterial-to-venous acid-base divergence seen during ventilated
CPR (Weil 1986). Lactated Ringer's raises measured lactate modestly without
acidosis (within-group rise after 30 mL/kg in Zitek 2018, though the
between-group difference versus saline was not significant). Exogenous sodium
lactate generates bicarbonate and undergoes substrate oxidation (Chioléro 1993,
where net pulmonary VCO₂ fell slightly as bicarbonate was retained), and
citrate metabolism likewise generates base (Kahn 1979; Kramer 2003); AnaSim
adds the corresponding oxidized CO₂ load. Blood gas analyzers report only the
L-isomer, which is half of the racemic lactate in Ringer's.

### Acid-base

Acid-base chemistry is solved at 37 °C (alpha-stat PCO₂), alveolar exchange
equilibrates against in-vivo PaCO₂ at core temperature, and arterial pH, PaCO₂,
and EtCO₂ reflect core temperature. Ionized calcium, renal compensation, and
myocardial acidosis use the 37 °C values. [Blood
buffering](../anasim/physiology/blood_chemistry.py) builds on Rees 2010 with
plasma albumin and phosphate charge from Figge 2018, and hemoglobin oxygen
affinity uses Dash 2016 bounded at extreme acidemia where the human alkaline
Bohr shift saturates near pH 6.4 (P₅₀ near 70 mmHg; in vitro human blood
tonometry in Refsum 1997). Gas exchange and
oxygen-affinity shifts conserve CO₂, oxygen, and buffer base, and bleeding,
fluids, transfusion, and urine add or remove buffer base directly.

Interstitial weak-acid buffering follows Wooten 2003, 2010, extended with
cellular buffering calibrated to keep acute PaCO₂ changes within human pH and
bicarbonate ranges (Brackett 1965; Arbus 1969) with minimal shift in standard
base excess. Standard base excess is computed with the Van Slyke equation as in
clinical analyzers, sitting near 0 mmol/L in nonpregnant adults and around
−2 mmol/L in late pregnancy.

## Respiratory mechanics and aeration

The [mechanics model](../anasim/physiology/resp_mech.py) combines airway
resistance, compliance, tissue viscoelasticity (Jonson 1993; D'Angelo 1991,
keeping viscoelastic-to-static elastance proportional while prolonging the
relaxation time constant during parenchymal ARDS shunt; paralyzed ARDS data in
Eissa 1991, extended to hydrostatic alveolar flooding),
and inspiratory and active expiratory muscle pressure, scaled to body size
(anesthetized paralyzed obesity data in Pelosi 1998 and Behazin 2010), term
pregnancy chest-wall stiffening with preserved lung compliance (Gee 1967; Marx
1970), and calibrated lung conditions. Intrinsic airway resistance combines with
device-specific linear and flow-dependent quadratic Rohrer resistance across
endotracheal tubes, calibrated supraglottic airways, and small-lumen
cricothyrotomy cannulas, with higher inspiratory than expiratory turbulent
pressure drop across tracheal tubes that balances rising late-expiratory
intrinsic time constants during passive deflation (tracheal and tracheostomy
tube data in Wright 1989 and Guttmann 1993, 1995, extended to calibrated
supraglottic and cricothyrotomy profiles). Compared with an endotracheal tube,
a supraglottic airway lowers inspiratory resistance and peak airway pressure
(lower mean airway resistance and peak inspiratory pressure with LMA versus ETT
in paralyzed patients in Berry 1999) while retaining a calibrated expiratory
glottic resistance across the unbypassed vocal cords, and extrathoracic tube
resistance remains downstream of intrathoracic equal-pressure-point flow
limitation. Alveolar pressure (including
trapped auto-PEEP during severe expiratory obstruction, rather than proximal
pressure behind an obstructed airway) transmits to the pleural space in
proportion to chest-wall-to-total elastance (Jardin 1985a), setting the
intrathoracic pressure transmitted to venous return.

Ventilator assistance lowers inspiratory muscle effort, though intrinsic PEEP
remains a calibrated inspiratory threshold load on patient-triggered breaths
(ICU weaning studies in Brochard 1989, Jubran 1995, and Leung 1997). Anesthesia
ends inspiratory effort earlier as the lung inflates, and severe hyperinflation
flattens the diaphragm and reduces maximal inspiratory pressure.

COPD combines moderate inspiratory resistance and intrinsic PEEP (ICU COPD data
in Jubran 1995) with markedly prolonged passive expiratory time constants
(paralyzed ICU COPD data in Lourens 2000), calibrated mild compliance
elevation, and passive tidal flow limitation (equal-pressure-point framework of
Mead 1967). Bronchospasm likewise raises expiratory resistance
as lung volume falls, increases steeply in severe anaphylaxis, and can limit
expiratory flow enough to cause gas trapping and intrinsic PEEP. Epinephrine and inhaled metered-dose albuterol (Dhand 1996) reverse
bronchospasm via beta-2 receptors and are antagonized by beta-2 blockade.
Albuterol delivery is gated by airway patency, mask seal, and minute
ventilation, and high doses produce mild systemic tachycardia and vasodilation
from pulmonary-perfusion-gated spillover (Duarte 1996). Alveolar sevoflurane
(Goff 2000), ketamine, and intravenous magnesium
sulfate during severe bronchospasm (Silverman 2002) provide additional
bronchodilation. Unopposed neostigmine triggers M3 muscarinic bronchospasm
unless covered by an antimuscarinic (Pratt 1988; Hazizaj and Hatija 2006).

[Lung aeration](../anasim/physiology/lung.py) depends on transpulmonary pressure
history (scaled inversely by chest-wall stiffness so abdominal insufflation or
chest-wall rigidity does not reopen airways), with recruitment and collapse
changing gas volume, shunt, and compliance. Two separate mechanisms govern
pressure-dependent mechanics and gas exchange: a high-pressure dense-atelectasis
pool (induction CT atelectasis in Brismar 1985) whose CT reopening uses a
calibrated 31 cmH₂O midpoint rising to near-complete recruitment at 40 cmH₂O
(30 to 40 cmH₂O CT reopening in Rothen 1993, 1999) and drives true atelectatic
shunt, and a low-pressure reversible small-airway and poorly aerated compartment
with calibrated static opening (~14.5 cmH₂O) and closing (~5.0 cmH₂O) thresholds
shifted gently upward with BMI (structure informed by the theoretical model in
Bates and Irvin 2002 and clinical data in Pelosi 1999, Maisch 2008, and Reinius
2009). Adding moderate PEEP (for example
0 to 5 cmH₂O) reopens closed small airways, relieves obesity-related
small-airway resistance (Pelosi 1999), and improves compliance without clearing
dense atelectatic shunt until a recruitment maneuver is performed (which also
clears bronchospasm-induced absorption shunt), matching pre-incision PEEP
compliance steps. High-volume alveolar overdistension stiffening and small-airway opening and
closing thresholds depend on lung mechanics rather than chest-wall elastance, so
abdominal insufflation raises airway pressure linearly via additive chest-wall
elastance without shifting lung elastance or collapsing reversible small airways
(Loring 2014), while its elevated dependent closing pressure still promotes
gas-absorption atelectasis on high FiO₂ (Andersson 2005). Gas-dependent
absorption collapse is evaluated against end-expiratory pressure relative to
dependent closing pressure while alveolar inert gas slows recollapse, and
atelectatic shunt evolves separately from bulk FRC and compliance (Rothen 1995;
Neumann 1999; Akça 1999; Edmark 2003, 2011; Östberg 2018). Under high FiO₂ with
low alveolar nitrogen, cyclic airway-closure low-V/Q units also reversibly
convert into true shunt while conserving total closed-airway perfusion
(Dantzker 1975; Lundh and Hedenstierna 1984). Preoxygenation and induction apnea leave roughly a 5%
shunt in non-obese adults, with maintenance-start post-induction atelectatic
fraction scaling gently upward above BMI 30 kg/m² (Eichenberger 2002; Reinius
2009). CT atelectasis scales with BMI across 18 to 30 kg/m² before flattening
in obesity, and peaks near middle age (47 to 50 years) before tapering in older
adults whose earlier small-airway closure retains alveolar nitrogen
(Hedenstierna 2020), mapped onto atelectatic shunt via Rothen 1998. In
normal-weight lungs, 5 cmH₂O PEEP prevents further dense absorption collapse,
whereas higher closing pressures in overweight and obese patients still allow
absorption atelectasis on 100% oxygen at 5 cmH₂O PEEP (Hedenstierna and Edmark
2015; individualized PEEP requirements in Nestler 2017) without double-counting
obesity's baseline compliance reduction (Behazin 2010). Above BMI 30 kg/m²,
excess chest-wall and abdominal load also drives gas-independent compressive
atelectatic recollapse whenever end-expiratory pressure falls below dependent
closing pressure beyond a calibrated 22% deficit threshold (recollapse at ZEEP
or PEEP 5 versus preservation at PEEP 10 on 50% oxygen in Reinius 2009 and
Talab 2009; ZEEP-to-PEEP oxygenation in Santesson 1976; attenuated by COPD
hyperinflation in Ora 2009). Atelectasis carries into emergence and early recovery (Benoît 2002;
Östberg 2019). After extubation, most atelectasis clears over the first 24
hours, fastest after nonabdominal surgery and slowest after upper abdominal
surgery (Strandberg 1986; Putensen-Himmer 1992). A smaller dependent fraction
resolves over several days (Lindberg 1992), and morbid obesity prevents
clearance over 24 hours (Eichenberger 2002).

## Temperature

Awake thermoregulation defends core temperature, with sweating and cutaneous
vasodilation limiting fever above a hypothalamic setpoint shifted upward by
sepsis. Pyrogenic fever raises vasoconstriction and shivering thresholds in
tandem and partially offsets volatile vasoconstriction suppression (sweating and
vasoconstriction shifts during IL-2 fever under desflurane in Lenhardt 1999,
extended to shivering, sevoflurane, and sepsis in AnaSim), whereas general
anesthetics widen the interthreshold range by slightly raising the sweating
threshold while markedly lowering cold-defense thresholds (Sessler 2000). Basal heat production scales across age, sex, weight, and height via the
adult-plateau Mifflin-St Jeor and post-60 trajectory anchored to the default
adult (Mifflin 1990; Frankenfield 2005, 2013; Weijs 2008; Henry 2005; Pontzer
2021; Cioffi 2021), shared symmetrically with `RespiratoryModel.vco2`, and
excess body fat lowers mean specific heat capacity. Anesthetized baseline
thermal conductance scales with the adult-plateau resting metabolic rate rather
than declining above age 60, so women and men cool comparably after accounting
for body size and adiposity (Kurz 1995a; Ozaki 1997) while older adults cool
faster from lower metabolic heat production. Temperature
scales metabolic heat production by 0.93 per °C (Q10 roughly 2.1) into deep
hypothermic bypass, where adding 20% anesthetic depression (normothermic
general-anesthesia VO₂ reduction in Jakobsson 2019) brings 20 °C uptake
near 23% of awake normothermic VO₂ (consistent with the 20 °C human CPB
asymptote of 35 mL/min/m² versus a 160 mL/min/m² normothermic animal composite,
apparent Q10 near 2.4, in Fox 1982), down to a calibrated 12% floor for deep
hypothermic circulatory arrest at 15 to 18 °C; sepsis raises metabolic heat
production. Forced-air warming shields 60% of
body surface area from room loss during surgery while delivering saturating
convective heat transfer across large air-to-core gradients so 38 °C routine
maintenance matches draped operating-room balance and 43 °C avoids 3-hour
overheating (Hynson and Sessler 1992; Just 1993; Giesbrecht 1994), and
surface cooling removes heat with core share scaling with circulatory flow. Unwarmed intravenous fluids and refrigerated
packed red cells cool the core unless the 37 °C fluid warmer is on, washing in
gradually with circulatory flow during low-flow CPR (circulation-time scaling
informed by canine CPR dye-transit data in Emerman 1988). Thermoregulatory
vasoconstriction limits peripheral heat loss below a single vasoconstriction
threshold shared by the thermal and hemodynamic models; this threshold shifts
lower in older adults (Sessler 2000; Ozaki 1997). Heat production also falls with oxygen delivery, so core temperature drops
faster during arrest. Baseline thermal conductance and resting respiratory CO₂
targets anchor to normothermia so hypothermic startups rewarm without
path-dependent drift.

General anesthetics suppress thermoregulation, reduce metabolic heat
production, and redistribute heat from the core to the periphery;
redistribution halts during cardiac arrest or anoxic brainstem failure and
clears gradually during awake normothermia. Propofol's thermal depth index
normalizes effect-site concentration against age- and pregnancy-adjusted BIS
Ce50 (Eleveld 2018; Mongardon 2009) so older and pregnant patients reach
equivalent vasoconstriction shifts and heat redistribution at lower
concentrations, while whole-body metabolic suppression reaches full effect at
surgical propofol concentrations (3.0 µg/mL, extending IV-versus-inhaled parity
in Jakobsson 2019 to propofol TIVA). This redistribution follows
propofol-fentanyl data (Matsukawa 1995a) and is extended to sevoflurane and
etomidate as a model assumption, whereas ketamine largely preserves peripheral
vasoconstriction and spares redistribution cooling (Ikeda 2001) and midazolam shifts thermoregulatory
thresholds much less (Kurz 1995b). Neuraxial anesthesia likewise causes
lower-body vasodilation and core-to-peripheral heat redistribution (epidural
data in Matsukawa 1995b), attenuates lower-body thermoregulatory vasoconstriction
in proportion to sympathetic block height, and removes lower-body shivering muscle mass. It
slightly raises the sweating threshold (epidural and spinal data in Ozaki 1994)
while lowering central vasoconstriction and shivering thresholds in tandem
(spinal data in Kurz 1993; comparable epidural and spinal shifts in Ozaki
1994), with a further drop in the shivering threshold in older adults (spinal
data in Vassilieff 1995). Opioids lower both vasoconstriction and shivering thresholds (alfentanil data in
Kurz 1995c, extended to opioids), and dexmedetomidine lowers vasoconstriction
and shivering thresholds linearly without shifting sweating (Talke 1997) while
reducing resting oxygen consumption (Belleville 1992). First-hour
redistribution cooling is smaller in heavier patients because of their higher
mass-to-surface ratio (Kurz 1995a).

Awake patients shiver below about 35.8 °C (matching the 35.9 °C unmedicated
volunteer threshold in Kurz 1995b, 1995c), while general anesthetics lower the
threshold and attenuate gain rather than imposing a hard cutoff; awake sessions
that begin hypothermic start with active shivering. Opioids,
neuromuscular block, and moderate-to-severe hypothermia (shivering ceases below
32 °C in Brown 2012, modeled here as tapering from 33 °C to zero at 31 °C)
suppress shivering, and it stops during cardiac arrest. Shivering increases
oxygen consumption, CO₂ production, HR, and cardiac output (Ralley 1988).

## Malignant hyperthermia

[Malignant hyperthermia](../anasim/physiology/malignant_hyperthermia.py) (MH)
can be triggered during sevoflurane anesthesia or within an hour of
succinylcholine, with succinylcholine accelerating simulated crisis progression
compared with volatile agents alone (calibrated from shorter median time to
initial sign, driven largely by early masseter spasm, in Visoiu 2014; clinical
presentation and dantrolene dosing in Larach 2010). Clinical onset varies
widely, from a median of 45 minutes with sevoflurane alone (30 minutes with
succinylcholine) into the second or third hour with desflurane or isoflurane (and 15.5 minutes with halothane;
Visoiu 2014), so the case or instructor determines when an episode begins. Once
established, skeletal muscle hypermetabolism continues even after the trigger
is stopped.

Left untreated, oxygen consumption and CO₂ production approach five times
baseline, with extra heat from anaerobic glycolysis and calcium cycling. The
coupled gas exchange, lactate, fluid, and temperature models then generate
hypercapnia, lactic acidosis, hyperkalemia, and rising core temperature.
Tachycardia and generalized muscle rigidity worsen alongside severity,
stiffening the chest wall, limiting spontaneous tidal volume, and persisting
despite neuromuscular block.

Dantrolene PK follows the Ryanodex label (DailyMed 2024). Dantrolene suppresses
the crisis and lowers twitch height without TOF fade while sparing ventilation
(awake volunteer data in Flewellen 1983). Ongoing arterial sevoflurane
perfusing skeletal muscle (rather than slow-washout residual tissue-compartment
vapor after vaporizer shutdown) or succinylcholine competitively opposes
dantrolene and prevents full resolution until triggers are eliminated, and
re-exposure to either trigger can restart the episode.

## Anesthesia machine and ventilation

### Medical gas supply

[`gas_supply.py`](../anasim/machine/gas_supply.py) models central wall
pipelines (50 psig nominal, low-pressure threshold 35 psig) and finite backup
E-cylinders for oxygen (660 L at 1,900 psig), medical air (625 L at 1,900
psig), and nitrous oxide (1,590 L liquefied at a 745 psig vapor-pressure
plateau until ~400 L remain). Secondary cylinder regulators feed at 45 psig so
opening a backup cylinder automatically takes over when pipeline pressure falls
below 45 psig while preserving cylinder gas whenever the wall pipeline is
intact. Oxygen pressure below the 25 psig fail-safe threshold shuts off nitrous oxide
delivery and scales oxygen flow down to zero.

Pneumatic bellows ventilators consume drive gas equal to delivered supported
minute ventilation across mandatory and patient-triggered breaths (`VCV`, `PCV`,
`PCV-VG`, `SIMV`, `PSV`) minus inspiratory fresh gas flow entering the circuit,
plus internal circuit-bellows compression volume (Szpisjak 2008), selectable across oxygen drive (`o2`, which switches
automatically to air if oxygen fails), oxygen-only drive (`o2_only`, which stops
on oxygen loss), air drive (`air`, with oxygen fallback), or electric drive
(`electric`, which consumes no drive gas). When pneumatic drive gas is lost, the
stalled ventilator stops positive-pressure delivery, circuit leak venting, and
mask airway splinting until drive gas is restored or manual bagging is started.
Opening an oxygen E-cylinder during wall oxygen failure
therefore depletes faster under pneumatic oxygen-driven ventilation or high
fresh gas flow than under manual bagging or electric drive. Separate
source-pressure alarms flag pipeline failure (`O2Pipeline`, `AirPipeline`,
`N2OPipeline`), low cylinder reserves (`O2Cylinder`, `AirCylinder`,
`N2OCylinder`), total oxygen loss (`O2Supply`), and lost pneumatic ventilator
drive gas (`VentDrive`).

### Breathing circuit

The [circle system](../anasim/machine/circuit.py) mixes fresh gas with circuit
gas in a 6 L circuit containing a 3 L reservoir bag and bellows, tracking
oxygen, volatile agent, nitrous oxide, nitrogen, and gas vented through the
scavenger.

When patient uptake exceeds fresh gas and vapor inflow, or when the ventilator
runs into an open circuit or zero mask seal, the reservoir empties without
drawing in room air. As the bellows collapses, delivered breaths are limited to
the remaining circuit gas plus inspiratory fresh gas flow, and PEEP, CPAP, or
airway splinting drops to zero once the bellows is empty without fresh gas flow.

Vaporizer output depends on fresh gas flow, dial setting, remaining agent
(from a 250 mL fill capacity that can be refilled during a session), and active
gas supply pressure. A
proportioning system limits nitrous oxide to three times the delivered oxygen
flow, and oxygen supply failure cuts off both oxygen and nitrous oxide. The O₂
flush valve delivers 45 L/min of oxygen directly into the circuit, bypassing the
vaporizer; it refills a collapsed bag, dilutes volatile agent and nitrous
oxide, raises circuit pressure if the APL valve is closed, and adds flow into
the inspiratory limb up to `Pmax` if pressed during mechanical inspiration.

### Ventilator

The [ventilator](../anasim/machine/ventilator.py) supports standard anesthesia
workstation modes (see the [mode names](../README.md#features)), combining GE
Carestation mode behavior with Dräger waveform resistance, rise-time, and
timing parameters.

| Mode | Behavior |
|------|----------|
| VCV | Delivers set tidal volume within the pressure limit |
| PCV | Holds set inspiratory pressure within the pressure limit for the set inspiratory time |
| PCV-VG | Adjusts inspiratory pressure toward target volume within the pressure limit |
| SIMV | Synchronizes mandatory breaths with patient efforts at the set rate within the pressure limit |
| PSV | Cycles support off inspiratory flow within the pressure limit, with apnea backup ventilation |
| CPAP | Maintains constant airway pressure during spontaneous breathing |

Mandatory breaths include volume already drawn by the patient's own effort.
Inspiratory setting changes take effect on the next breath, and PEEP applies
during expiration. Flow triggering requires active muscle effort rather than
passive PEEP shifts. Tracheal tube obstruction raises airway resistance, and
inflations without measurable exhaled volume do not count as breaths and blank
plateau pressure. Auto-PEEP decays as trapped gas empties during expiration or
pauses. Leaving mandatory modes or hitting an apnea timeout clears stale
pressure and compliance readings; leaving PSV clears apnea backup, and apnea
timeout immediately delivers a backup breath.

Steady-state maintenance initializes ventilator settings to target the patient's
resting PaCO₂, adjusting tidal volume within predicted-body-weight limits
before raising respiratory rate. COPD lowers the initial rate cap to preserve
expiratory time, so severe obstruction or obesity can leave PaCO₂ slightly
above baseline.

### Bag and mask ventilation

During manual bagging and unassisted spontaneous breathing, the APL valve sets
both the peak pressure limit and baseline circuit pressure once the reservoir
bag is more than half full. With APL fully open, bag squeezes create no
positive pressure and spontaneous breathing meets no valve resistance. Higher
settings allow positive pressure up to the APL limit, so obstruction or
bronchospasm reduces delivered volume. At routine settings up to 20 cmH₂O,
regular squeezes vent excess fresh gas and keep baseline PEEP low; setting APL
higher, running high fresh gas flow, or stopping bagging lets surplus gas build
PEEP up to the APL or mask-seal ceiling, which can depress arterial pressure.
Manual breaths synchronize with patient efforts, release once target volume is
reached, and can also be delivered one squeeze at a time. Mechanical
ventilation isolates the APL valve.

During mask ventilation, baseline APL pressure and mean airway pressure help
splint the pharynx open. A loose mask leaks assisted breaths and CPAP, lowers
airway pressure, and reduces measured flow and volume. To limit peak mask
pressures near the 15 to 20 cmH₂O gastric-insufflation threshold (Bouvet 2014),
AnaSim models external leakage above 20 cmH₂O with a standard tight mask seal
and raises the seal ceiling to 24 cmH₂O when explicit two-handed jaw thrust is
enabled. An 80% seal approximates the roughly 20% smaller tidal volume delivered
by a one-handed hold (Joffe 2010, which attributed that difference to
upper-airway patency rather than audible leak). Room air enters around a loose mask during unsupported breaths or when
patient effort exceeds assisted delivery, and PCV-VG raises inspiratory
pressure to compensate for leaks.

## Monitors

Optional monitor audio plays plethysmograph pulse tones and active alarms.
Alarm silence lasts 2 minutes of real time and ends early if a new alarm sounds
or an active alarm flips between low and high limits. Lethal rhythm alarms
(Asystole, VFIB, and VTACH; PEA has no rhythm alarm) highlight the HR tile red
and show the rhythm name in the monitor alarm banner (leaving numeric HR blank
during ventricular fibrillation). HR and measured MAP escalate to red
high-priority alarms (`HRExtreme` and `MAPExtreme`) 20 /min and 10 mmHg below
their low limits down to a floor of 40 (50 mmHg MAP by default, calibrated near
Wesselink 2018). Pulse-oximetry
alarms follow IEC 60601-1-8 and ISO 80601-2-61 priority tiers: valid-signal readings below the low limit (default
90%) and signal loss (`SpO₂ NO SIGNAL`) trigger yellow medium-priority alarms,
while severe valid-signal desaturation below `min(85%, SpO2_min)` (`SpO2Desat`)
escalates to a red high-priority alarm and tile highlight. Along with `SpO2Desat`,
`Apnea`, `ApneaBackup` (triggered immediately when PSV enters apnea backup
ventilation), low inspired oxygen (`FiO2`), oxygen supply failure (`O2Supply`, `O2Pipeline`),
lost ventilator drive gas (`VentDrive`), CPB low reservoir (`ReservoirLow`),
venous suction (`VenousSuction`), excessive rewarming gradient
(`RewarmGradient`), and high coronary sinus cardioplegia pressure
(`CSPressure`), lethal rhythm
and extreme-low alarms break prior silence, re-break silence if they recur after
clearing, and sound a faster, higher-pitched cadence. Core temperature alarms outside 35.5 to
38.0 °C. Peak airway pressure alarms above 40 cmH₂O, when a pressure-limited ventilator
breath hits `min(40, Pmax)` before delivering target volume, when the O₂ flush
drives a mechanical inspiration into `min(40, Pmax)`, or when continuous manual
bagging is pressure-limited at or above 40 cmH₂O.

`Apnea` is a high-priority alarm after no detected breath for the apnea time
(default 20 s). While the capnograph samples, a breath is an exhalation with
CO₂, so esophageal intubation also times as apnea; otherwise thoracic impedance
detects respiratory effort. The alarm replaces the RR and EtCO₂ low alarms it
causes, and `ApneaBackup` replaces the low-RR alarm. Alarm colors, flashing,
and audio follow IEC 60601-1-8 priorities, and limits adjust within the bounds
in [`alarms.py`](../anasim/monitors/alarms.py).

### ECG, arterial pressure, and pulse oximetry

ECG, arterial pressure, and plethysmography share the same cardiac beat timing,
with HR averaged over recent beats. A prolonged pause lowers displayed HR and
blanks it after 8 seconds without a beat. ECG renders a brief discharge artifact
during defibrillation, preserves ventricular tachycardia amplitude during
hyperkalemia, and displays rate-appropriate wide-complex, escape, or junctional
rhythm labels if severe conduction block slows ventricular or supraventricular
tachycardia below 100 bpm. ST depression blanks during non-analyzable rhythms (VF, asystole,
VT, ventricular pacing, and wide-complex conduction block). Lead V5 rescales
narrow complexes toward lateral precordial voltages (teaching calibration); ST
depression is not lead-specific, so both leads show the same ST.

With `central_line_enabled`, the CVP waveform adds a, c, and v waves and x and y
descents to mean right atrial pressure (teaching calibration), with a 6-second
averaged numeric readout (`display_cvp`). The a wave disappears without
organized atrial activity, and compressions transmit 80% of each pulse.

The arterial waveform reflects MAP, stroke volume, body surface area,
peripheral systolic wave-reflection amplification (lower effective peripheral
compliance than aortic-root compliance in Chemla 1998), convex post-40
fixed-MAP age stiffening with additional post-40 stiffening in women (McEniery
2005; Mitchell 2004; Franklin 1997; Zebekakis 2005), and structural arterial
elastance (Mahdi 2017), keeping beat-foot continuity across rhythm transitions. Because
local muscular and carotid compliance stay flat with excess adiposity while
aortic pulse-wave velocity changes little (Zebekakis 2005), AnaSim scales total
systemic compliance sub-proportionally with BSA above BMI 25 kg/m² while stroke
volume grows with total BSA, modestly widening obese pulse pressure. Chronic
hypertension above normal resting MAP (100 mmHg) adds structural wall elastance
in parallel with age-related stiffening (Reference Values for Arterial
Stiffness' Collaboration 2010), persisting even when acute pressure falls under
anesthesia. Acute compliance increases as distending pressure drops (in vitro
human cadaveric aorta data in Langewouters 1984), so pulse pressure narrows in
hypotension and widens with vasopressors. Under propofol, systolic pressure
falls roughly twice as much as diastolic pressure (compared with roughly 3.9
times in Ebert 1992 and 2.4 times raw or 3.0 times fitted Emax in Jeleazcov
2015). Epinephrine's inotropic effect widens pulse pressure beyond
stroke volume alone, consistent with human dobutamine data (Piccioli 2023).
Catheter and transducer dynamics filter the displayed trace, requiring
confirmed pulse excursions across rising baselines while rejecting nonpulsatile
bypass pressure ramps. At very low output,
diastolic pressure stays at or above venous pressure, and pulse pressure
narrows smoothly toward that floor.

Pulse oximetry depends on rhythm and peripheral perfusion, which reflects
cardiac output, vascular resistance, temperature, MAP, and pulse pressure. Poor
perfusion shrinks plethysmograph amplitude, slows averaging, and delays
displayed readings through a circulatory transit model (MacLeod 2005). After
pulse loss, numeric SpO₂ waits for sustained beats before locking back on.
Pulse rate counts pleth pulses over about 8 s and misses beats ejecting under
35% of average stroke or too poorly perfused to register, so it shows pulse
deficits and blanks in pulseless electrical activity. Perfusion index scales the
median healthy finger value, 1.4% (Lima 2002), by pulse amplitude.

Inspired CO₂ is the capnogram minimum over about one and a half breaths. BIS
suppression ratio is zero above BIS 40, reaches 40% at BIS 30, and then follows
BIS = 50 - SR/2 (Bruhn 2000). BIS EMG power (70 to 110 Hz, displayed on a 30 to
55 dB bar that stays blank below 30 dB) sits near 26 dB under deep neuromuscular
block, 31 to 34 dB under unparalyzed general anesthesia, and 48 to 50 dB awake
(Vivien 2003; Panousis 2007; Schuller 2015; Jin 2021), rising to a calibrated
55 to 60 dB during shivering or convulsions, while shivering,
neuromuscular-gated convulsions, and CPR artifact degrade signal quality.

Hyperkalemia progresses from peaked T waves (scaled to calcium-adjusted
effective potassium) through flattened P waves, prolonged PR interval, and a
widening QRS complex with an upright sine-wave T complex to asystole. Severe
hypermagnesemia likewise prolongs PR and QRS intervals and progresses to
asystole, relieved by calcium chloride. Hypokalemia below 3.5 mEq/L flattens the
T wave, depresses the ST segment, and adds an upright post-T U wave without
prolonging true QT (Surawicz 1957, 1967). Hypocalcemia below 1.10 mmol/L ionized
calcium selectively prolongs the isoelectric ST segment and QTc without widening
the T wave, capped at a 140% QTc ceiling (Surawicz 1967) with a calibrated
teaching slope aligned to human citrate-apheresis QTc excursions (Laspina
2002). Methemoglobinemia's 85% SpO₂ optical plateau and transient methylene blue
SpO₂ dip are detailed in
[Local anesthetic toxicity and methemoglobinemia](#local-anesthetic-toxicity-and-methemoglobinemia).

### Monitoring during arrest

When pulses cease, arterial pressure falls toward mean systemic filling
pressure, systolic and diastolic numerics blank after a brief hold, and MAP
follows static catheter pressure. During chest compressions, arterial pressure tracks each compression, ECG shows
compression artifact, and pulse oximetry remains blank. Active compressions
continue to drive ECG artifact, CVP and unclamped arterial compression waves,
NIBP cuff failure, and blanked pulse oximetry even during concurrent spontaneous
circulation or arterial pump support (bedside pulse oximeters cannot extract
usable real-time plethysmograms during active chest compressions; offline raw
waveform analysis in Xu 2021).

Chest compressions couple directly into [respiratory
mechanics](../anasim/physiology/resp_mech.py) and
[ventilation](../anasim/machine/ventilator.py) as a rhythmic thoracic pressure
pulse. Below end-expiratory equilibrium, respiratory stiffness rises (bench and
OHCA model in Cordioli 2016) and intrathoracic airway closure increases below
opening pressure (clinical OHCA capnograms with bench and cadaver mechanics in
Grieco 2019). Compressions raise peak pressure and clip
inspiratory flow at `Pmax` in VCV (human cadaver study in Orlob 2021), reverse
inspiratory flow during manual bagging (OHCA recordings in Duchatelet 2018),
lower delivered tidal volume in PCV and PCV-VG (PRVC in Neumamm 2021), and
trigger premature breaths when ventilator triggers are left sensitive (bench
manikin studies in Speer 2017 and Neumamm 2021, extended in AnaSim to PSV and
SIMV; porcine ventilator auto-triggering in Tan 2017). Spirometry reports net tidal
excursion rather than summed oscillatory flow (Orlob 2021) and blanks plateau
pressure, while the intrathoracic pressure passed to hemodynamics excludes
extrapulmonary compression spikes but retains the venous-return cost of PEEP,
hyperventilation, and thoracic distension (porcine CPR hemodynamics in
Aufderheide 2004, Tan 2017, and Lesimple 2022).

In [capnography](../anasim/monitors/capno.py), bidirectional flow produces CO₂
oscillations timed with each compression. Airway closure at low PEEP (Grieco
2019) or elevated closing pressure in obesity blunts recoil oscillations until
PEEP exceeds closing pressure, while large tidal volumes delay oscillations
until lung volume nears FRC (clinical OHCA, cadaver, and mechanical-lung data in
Lesimple 2022). Numeric EtCO₂ follows maximal
expired CO₂ between breaths (Grieco 2019), while AnaSim's alveolar-plateau
duration gate rejects brief chest-compression half-cycle oscillations that lack
a sustained plateau (informed by chest-compression capnogram artifact patterns
and ventilation-rate detection in Leturiondo 2018); during apneic compression-only CPR,
passive strokes smaller than dead space produce low CO₂ ripples (Deakin 2007),
while AnaSim's spirometry reads zero and apnea timeout blanks numeric EtCO₂.

Noninvasive blood pressure (NIBP) raises cuff inflation pressure when systolic
pressure is high and averages pressure over the deflation sweep. Measurement fails when VF, asystole, PEA, profound hypotension, chest compressions,
or minimal arterial pulsatility (calibrated below 5 mmHg pulse pressure; frequent
oscillometric cuff failure in continuous-flow LVADs in Bennett 2010) disrupt the
sweep, while atrial fibrillation adds scatter and occasional failure
while keeping DBP at or below MAP and SBP. A failed reading blanks displayed
NIBP values, triggers a low-MAP alarm when the patient is hypotensive or
nonpulsatile (unless bypass alarm silence is active), and automatically retries
after 20 seconds.

### Airway pressure, flow, and gases

Spirometry measures ventilator, bag, and unassisted breaths. Expired tidal
volume comes from completed breaths, respiratory rate and minute ventilation
average across a rolling window at least as long as the mandatory breath
period, and mandatory peak pressure holds across interposed spontaneous
breaths. Pressure-volume and flow-volume loops use synchronized pressure, flow,
and volume and clear when the airway disconnects. Plateau pressure is reported
only during an inspiratory pause with negligible flow and relaxed respiratory
muscles. Displayed PEEP reflects airway pressure, while intrinsic PEEP affects
plateau pressure and residual flow. During slow passive expiration,
end-expiratory pauses, and zero-flow inspiratory holds on a sealed airway,
pulsatile native pulmonary blood flow adds cardiac-synchronous airway flow and
pressure oscillations (calibrated to closed-chest baseline and open-chest
cardiopulmonary-bypass weaning airway pressure and flow data in Tusman 2009)
and corresponding late-expiratory capnogram ripples (qualitatively described in
Bhavani-Shankar 1992) that disappear during pulseless arrest, nonpulsatile
bypass, chest compressions, or esophageal intubation.

[Capnography](../anasim/monitors/capno.py) models dead-space transit time,
Y-piece sampling-port reversal washout, ongoing expiratory alveolar CO₂ rise
(DuBois 1952), and analyzer delay. Obstructive airway
disease widens the Phase II transition and steepens the Phase III upslope, which
also scales with EtCO₂ across breaths (Yaron 1996); reversible dependent
small-airway closure and atelectatic V/Q inhomogeneity (volumetric capnography
recruitment-maneuver review in Verscheure 2016, extended to time-based
capnography) and late pregnancy (Bhavani-Shankar 1992) add milder physiological
Phase III steepening, and term pregnancy narrows the baseline PaCO₂-to-EtCO₂
gradient (Bhavani-Shankar 1992). Sub-dead-space
diaphragmatic clefts in late Phase III rebound across a narrow airway front, a
rolling peak window holds
full-breath readings across shallow interposed breaths, shallow sub-dead-space
breaths refresh the trace without reporting false full-breath readings, and the
no-breath timeout extends automatically at slow rates. End-tidal oxygen and
anesthetic values hold the last exhaled sample during brief apnea and clear
when exhaled gas stops or during esophageal intubation, while staying live
during ventilated zero-flow arrest even when EtCO₂ reads zero; gas at the
sampling port decays without flow. Once an airway is connected or assisted
ventilation runs, EtCO₂ alarms activate after the first breath or after apnea
timeout, with the low EtCO₂ limit lowered during pregnancy to match expected
PaCO₂. Gas leaking around a facemask misses the sampling port, so large leaks
flatten the capnogram, and a zero mask seal projects as disconnected for
spirometry, capnography, and minute-ventilation alarms.

Without an airway device, impedance respiratory rate counts breathing efforts
even during obstruction. Whenever no deliverable mandatory or backup ventilation
is active (ventilator off, CPAP, spontaneous PSV before apnea backup, manual
bagging with an open APL valve, disconnect, esophageal intubation, or lost
drive gas), a low respiratory rate alarm sounds after 15 seconds below 5
breaths/min. A low FiO₂ alarm triggers
below
25% while the patient is connected to a sealed breathing circuit and stays
silent when disconnected on room air or with a zero mask seal, when the gas
monitor also blanks inspired circuit readings. The gas monitor
displays end-tidal age-adjusted MAC (without pregnancy scaling), whereas
anesthetic effects depend on brain MAC.

### BIS and neuromuscular monitoring

BIS applies Eleveld's age-dependent delay to propofol while routing sevoflurane
through an additional cortical EEG equilibration lag (combining with cerebral
equilibration and monitor calculation lag to match the ~3.5-minute effect-site
half-time in Olofsen and Dahan 1999 and Soehle 2008) and an oscillatory surgical
plateau that shifts upward with age at equal age-adjusted MAC (Kanazawa 2017;
Purdon 2015; Ni 2019; Kreuzer 2020) before a steep deep burst-suppression
roll-off (Soehle 2008), reflecting the BIS monitor's flat response below a 40%
suppression ratio (Bruhn 2000 for propofol; Ellerkmann 2004 for sevoflurane);
balanced startup solves age-adjusted MAC at the reference age
rather than chasing raw BIS in older adults. Sevoflurane, adjuncts, temperature, and arousal shifts pass through a
monitor calculation delay capped at 18 seconds (matching the
lower end of the 14 to 66 second delays measured on artificial EEG steps in
Pilge 2006), hypnotic synergy with propofol reads propofol's delayed
effect-site concentration so elderly co-induction does not drop BIS ahead of
Eleveld's transport lag, and sampled hypnotic sensitivity affects BIS under both
propofol and sevoflurane. Cortical
failure from cerebral ischemia appears on BIS within 20 seconds. High-BIS
alarms apply only when the patient is paralyzed or under active anesthetic
maintenance, and stay silent during rapid induction once the patient is already
deeply unconscious while the delayed display catches up.

The [neuromuscular monitor](../anasim/monitors/neuromuscular.py) measures TOF,
post-tetanic count (PTC; Viby-Mogensen 1981), or single twitch on demand or on
an interval. TOF reports twitch count and, when all four twitches return, the
T4/T1 ratio rounded down to a whole percentage so values below 90% never display
as 90%, alongside depressed T1 height so recovery is not marked complete while
T1 remains below 90%. Weak-twitch ratios are flagged, PTC counts 0 to 15
post-tetanic twitches during deep block and allows PTC soon after a zero TOF
count (using a 60-second post-tetanic lockout for simulation usability, shorter
than the 3-minute minimum interval recommended in Fuchs-Buder 2007), and single
twitch reports T1 relative to an unblocked baseline.

### Arterial blood gases

An [arterial blood gas](../anasim/monitors/blood_gas.py) records arterial
values at the time of the draw and reports the result 2 minutes later. As in a
clinical blood gas analyzer, pH, PaCO₂, and PaO₂ are warmed anaerobically to
37 °C under alpha-stat reporting, so a hypothermic sample reads higher PaCO₂
and PaO₂ and lower pH than in vivo. When CPB pH-stat management is enabled
during hypothermia, the report temperature-corrects pH, PaCO₂, PaO₂, and SaO₂ to
patient core temperature while keeping standard base excess and bicarbonate
temperature-independent. Reports include bicarbonate, standard base excess, lactate, glucose (mg/dL),
sodium, potassium, chloride, ionized calcium, serum magnesium (mmol/L),
methemoglobin (%), fractional SaO₂, hemoglobin, and FiO₂. During
extracorporeal support, samples can also be drawn from the right radial artery
(upper body), femoral artery (lower body), pre-oxygenator venous line, or
post-oxygenator outlet. A point-of-care blood glucose meter in the Exam & labs tab
reports arterial glucose in mg/dL after a 10-second analysis delay and flags
readings below 70 or above 180 mg/dL. A laboratory coagulation panel in the Exam & labs tab reports INR, Clauss fibrinogen
(g/L), and platelet count (×10⁹/L) after a 2-minute analysis delay, flagging
INR outside 0.9 to 1.2, fibrinogen outside 2.0 to 4.0 g/L, and platelets
outside 150 to 400 ×10⁹/L.

## Extracorporeal support and anticoagulation

### ECMO and cardiopulmonary bypass

Venovenous ECMO (VV ECMO), venoarterial ECMO (VA ECMO), and cardiopulmonary
bypass (CPB) live in [`anasim/extracorporeal/`](../anasim/extracorporeal/) and
couple into the shared blood-gas, hemodynamic, thermal, and pharmacokinetic
models. A two-stage crossflow membrane oxygenator shares AnaSim's blood-gas
chemistry (simulation of Joyce 2018), conserving O₂, CO₂, and buffer base across
the native and membrane lungs. Oxygen uptake rises mainly with blood flow,
hemoglobin, and sweep FiO₂, whereas CO₂ removal scales with sweep gas flow up to
blood-flow and membrane-area limits (Schmidt 2013; porcine data of Karagiannidis
2017).

- **VV ECMO** operates in series within the venous circulation with
  flow-ratio-dependent venous recirculation across dual-lumen, femoro-jugular,
  and femoro-femoral cannulation (informed by atrio-femoral data in Palmér
  2016). Extracorporeal CO₂ clearance reduces spontaneous respiratory drive
  (Mauri 2016), and an optional pulmonary shunt control supports severe ARDS
  cases.
- **VA ECMO** diverts venous blood in parallel into the arterial tree,
  separating native LV output, pulmonary flow, and pump flow (Donker 2019).
  Closed-circuit drainage is bounded by venous return volume and the venous
  drainage ceiling (bench adult ECMO venous drainage curves in Broman 2019), raising
  the `VenousSuction` alarm during closed-circuit VV or VA ECMO venous chatter
  when demand outstrips drainage, so total
  steady-state systemic flow (`Q_RV + Q_ECMO`, Dickstein 2018) cannot exceed the
  venous-return ceiling at fixed MCFP and native LV inflow stays bounded by
  pulmonary plus bronchial venous return. Higher retrograde flow raises aortic
  afterload, lowers native stroke volume (porcine data of Ostadal 2015), and
  elevates left atrial pressure unless relieved by lower pump flow (Aissaoui
  2012), LV venting, inotropes, or volume unloading (Donker 2019). During
  cardiac arrest, low-flow VA ECMO leaves severe myocardial and cerebral
  hypoperfusion until full flow restores perfusion pressure (porcine VA ECMO
  arrest data in Bělohlávek 2012). In peripheral femoral VA ECMO, antegrade LV
  output and retrograde pump flow meet at a flow-dependent aortic watershed (CFD
  simulation of Stevens 2017), causing differential oxygenation (Harlequin
  syndrome) when native lungs fail, whereas central cannulation mixes both
  streams uniformly. Regional upper, lower, and coronary arterial pools advect
  gases, hemoglobin, methemoglobin, and Stewart buffers at total aortic
  transit rate and wash out smoothly across transitions to VV ECMO, CPB, or
  native circulation so low pump flow preserves gas-transit lag. Upper-body
  arterial gas tensions drive cerebral oxygenation, chemoreflexes, and hypoxic
  pulmonary vasoconstriction. Nonpulsatile arterial support (VA ECMO or CPB)
  keeps perfusion at pump MAP, flattens the arterial waveform, blanks NIBP and
  SpO₂, suppresses cardiac arrest, and supports optional bypass alarm silence.
- **CPB** adds central arterial return and passive venous drainage from stressed
  volume into an open reservoir with a low-level alarm (Magder and De Varennes
  1998), supporting venous-line clamping and optional reservoir or full circuit
  reinfusion at separation. Prime hemodilution lowers viscosity and SVR (Gordon 1975),
  cooling raises viscosity (in vitro data of Eckmann 2000), and active heat
  exchange drives a two-compartment thermal model matching deep-hypothermic
  core-periphery gradients (Stone 1995) and forced-air-blunted rewarming
  afterdrop (Rajek 2000), tracking oxygenator arterial outlet temperature and
  triggering `RewarmGradient` alarms during active warming when arterial outlet
  temperature exceeds 37 °C or the outlet-to-venous gradient exceeds 4 °C once
  outlet temperature reaches 30 °C (Engelman 2015). CPB also models post-bypass
  inflammatory vasoplegia with catecholamine resistance and preserved
  vasopressin and methylene blue rescue (Argenziano 1998; Leyh 2003; Levin 2004;
  Hajjar 2017), LV venting (up to 3.0 L/min), alpha-stat versus pH-stat
  management with sweep CO₂ (0 to 10%; Murkin 1987), and aortic cross-clamping.
- **CPB cardioplegia** ([`cardioplegia.py`](../anasim/extracorporeal/cardioplegia.py))
  supports calcium- and lactate-free Buckberg 4:1 (~20 min redose; Buckberg
  1995; adult 15 to 20 min maintenance protocol in Mick 2015), del Nido 1:4
  (calibrated ~60 to 75 min single-dose protection with K⁺, Mg²⁺, and lidocaine;
  pediatric formulation in Matte and del Nido 2012; adult 90 min redose RCT
  versus whole-blood microplegia in Ad 2018), and warm
  reperfusion hot-shot doses, drawing the blood share from the bypass reservoir
  and preserving arrest protection across zero-flow deep-hypothermic unclamping
  until reperfusion resumes. Infusions credit only the net added crystalloid
  K⁺ and Mg²⁺ above the autologous blood share so peak systemic potassium stays
  near clinical adult valve-surgery ranges (Mick 2015), deliver dissolved oxygen
  while infusing, transfer lidocaine, fluid, and cooling to the patient and
  circuit, track myocardial temperature across weaning until coronary rewarming
  equilibrates, and model breakthrough risk.
  Antegrade delivery is impaired behind severe coronary stenosis, whereas
  retrograde coronary-sinus delivery bypasses epicardial stenoses but
  underperfuses the RV free wall and requires at least 200 mL/min when warm
  within the 40 mmHg `CSPressure` alarm, with calibrated shunting attenuation
  above 60 mmHg (canine data in Partington 1989; Ikonomidis 1994; Allen 1995).

Circuit priming expands central volume and dilutes albumin, raising unbound
propofol (CPB data in Hiraoka 2004, extended to ECMO). Because Dawson 1997 saw
only a transient early rise in unbound fraction (with stable unbound
concentration) on bypass, AnaSim models albumin dilution alone and
keeps concentration continuous across separation. Hypothermia slows
remifentanil and propofol clearance (Michelsen 2001; Leslie 1995) and lowers BIS
below 34 °C toward burst suppression and silence (calibrated from 16-channel EEG
burst-suppression and silence temperatures in Stecker 2001, omitting Mathew
2001's linear -1.12 BIS/°C slope above 34 °C). Lipophilic sedatives and opioids (propofol, fentanyl, midazolam, and
dexmedetomidine; ex vivo Shekar 2012, Khurana 2023, and Dallefeld 2020;
clinical VV ECMO Morales Castro 2025) undergo saturable, irreversible circuit
sequestration capped by circuit blood flow, extended by lipophilicity to
amiodarone, ketamine, etomidate, and local anesthetics (lidocaine, bupivacaine,
and ropivacaine). Hydrophilic morphine (Shekar 2012) and hydromorphone (lower ex
vivo pediatric loss than fentanyl in Heith 2019; negligible adult oxygenator
adsorption in Gao 2026) are spared in the model.

Oxygenator sevoflurane transfer uses an area- and sweep-scaled NTU-effectiveness
model: microporous CPB membranes equilibrate rapidly, whereas plasma-tight PMP
ECMO membranes transmit roughly tenfold less volatile (isoflurane CPB in
Wiesenack 2002 and Philipp 2002; sevoflurane CPB in Prasser 2008, Hinz 2013, and
Nitzschke 2013). PMP membranes retain nonzero sweep-scaled exchange (crystalloid
ex vivo circuits in Morales Castro 2026) and trigger a warning when oxygenator
sevoflurane is dialed on PMP. Ventilator-delivered volatile maintains anesthesia
during PMP VV and VA ECMO (extrapolated from isoflurane AnaConDa studies in Rand
2018 and Scherer 2020), with peripheral VA ECMO partitioning arterial volatile
tension across the aortic watershed (extending Stevens 2017). Giving 20% lipid
emulsion during active ECMO or CPB, or starting extracorporeal support during
an active or pending lipid infusion, raises a non-blocking advisory noting
thrombosis and oxygenator-failure risk at large cumulative loads (above the 10
mL/kg ECMO lipid threshold noted in Bear 2026, near the ~12 mL/kg ASRA rescue
limit in Neal 2018) or sustained hypertriglyceridemia (Lee 2015; Badulak 2020;
Bear 2026).

### Heparin, protamine, ACT, and dilutional hemostasis

[`coagulation.py`](../anasim/physiology/coagulation.py) models two-compartment
unfractionated heparin (`HeparinPK`) with temperature-sensitive saturable
cellular uptake (hypothermic CPB in Cohen 1977) and linear renal elimination so
half-life lengthens from ~30 min at 25 U/kg to 120 to 150 min at 300 U/kg
(extrapolated from 25 to 75 U/kg volunteer data in Bjornsson 1982). Activated clotting time (ACT; 60 s Exam & labs delay) rises from a 120 s
baseline to ~250 to 300 s at 100 U/kg and above 480 s at 300 U/kg with early
hemodilution lengthening (Bull 1975; on-CPB heparinase ACT in Baugh 1992),
calibrated hypothermia shifts, and prolongation during severe dilutional factor
or fibrinogen depletion (in vitro dilution of heparinized pre-CPB blood in
Huyzen 1996).

Protamine (`ProtaminePK`) neutralizes plasma heparin at 1 mg per 100 U and
clears rapidly (~4.5 min post-CPB half-life in Butterworth 2002), allowing
peripheral heparin rebound unless offset by a low-dose infusion (Teoh 2004);
excess free protamine above ~1.3:1 paradoxically prolongs ACT (in vitro
Mochizuki 1998). Rapid boluses or fast infusions cause rate-dependent Type I
vasodilation and venous pooling, while Type III pulmonary vasoconstriction
requires heparin-protamine complex formation, spikes PVR to cause acute RV
failure, and begins resolving spontaneously after roughly 5 minutes once dosing
and complex formation stop (Horrow 1985; Lowenstein 1983).

Tranexamic acid (`TranexamicAcidPK`) uses a two-compartment renal-cleared model
calibrated to cardiopulmonary bypass pharmacokinetics (Dowd 2002, with
allometric clearance and linear volume scaling from Grassin-Delyle 2013 applied
to lean body weight in obesity) and inhibits hyperfibrinolysis with an in vitro
adult whole-blood ROTEM EC₅₀ of 6.8 mg/L (reviewed in Picetti 2019; consistent
with clinical cardiac-surgery blood-loss EC₅₀ of 5.6 mg/L and dose-dependent
postoperative seizure risk in Zufferey 2021). Term pregnancy initializes elevated
baseline fibrinogen (4.9 g/L, within the 3.73 to 6.19 g/L third-trimester
reference range in Abbassi-Ghanavati 2009).

Major hemorrhage replaced with crystalloid, colloid, or PRBCs washes out
fibrinogen, clotting factors, and platelets by mass conservation against live
plasma and whole-blood volumes (Hiippala 1995: critical fibrinogen <1.0 g/L near
142% blood-volume loss, before factor and platelet depletion above 200% loss).
Non-bleeding hypervolemic loading reversibly dilutes all three without
double-counting hemorrhage washout (Ruttmann 2002; Mittermayr 2007). Circuit
primes, reservoir fluid, and crystalloid cardioplegia dilute hemostatic factors
by mass, while CPB adds mild consumption and transient platelet dysfunction that
recovers after weaning or dilutes with fresh platelets (Ternström 2010; Harker
1980).

Alongside the 2-minute coagulation panel, Exam & labs provides live-streaming
rotational thromboelastometry (ROTEM: EXTEM, INTEM, HEPTEM, FIBTEM, APTEM; 60 s
prep, 45 min live run) that progressively posts CT, CFT, alpha angle, A5, A10,
live MCF, and live ML along a smooth unimodal curve so slow non-lytic clots
never report false hyperfibrinolysis. As on the ROTEM delta, an asterisk marks
preliminary MCF and ML, and a low MCF is flagged only once the clot stops
growing. Clot firmness combines additive fibrin and
platelet shear elasticity at 37 °C (Whiting and DiNardo 2014; Schöchl 2010;
pediatric correlation in Haas 2012; cardiac-surgery thresholds in Weber 2012;
trauma VHA guidance in Baksaas-Aasen 2021). The five channels distinguish
heparin effect (prolonged or flatlined INTEM with preserved HEPTEM, gated
strictly on net circulating heparin; in vitro Mittermayr 2005 and Gertler 2011;
post-CPB CABG in Mittermayr 2009), hypofibrinogenemia (low FIBTEM), and platelet
loss or CPB dysfunction (low EXTEM with preserved FIBTEM). Factor deficiency or
protamine excess prolongs EXTEM, INTEM, and HEPTEM CT equally, whereas
thrombolysis or severe acidemia below pH 7.12 drives EXTEM hyperfibrinolysis up
to fulminant lysis under 30 minutes that APTEM corrects (trauma ROTEM patterns
in Schöchl 2009), and tranexamic acid inhibits lysis (in vitro human whole-blood
data in Dirkmann 2013 and review in Picetti 2019). Systemic thrombolysis also degrades circulating fibrinogen proportionally
to active lytic exposure (Dalla-Volta 1992; Meneveau 1998).

Targeted components mix by mass once circulating: FFP restores factors and
modest fibrinogen proportionally to dose (ICU dosing data in Chowdhury 2004;
cooling at 6 °C if unwarmed), platelets restore platelet
count, and cryoprecipitate delivers concentrated fibrinogen without direct
factor replacement (relieving only hypofibrinogenemic INR prolongation).
Anticoagulation, dilutional coagulopathy, CPB platelet dysfunction, calibrated
hypothermia (<35.5 °C, continuing below 32 °C) and acidemia (<pH 7.35)
thresholds, and hypocalcemia (<0.90 mmol/L) amplify active surgical bleeding
without shifting the 37 °C laboratory INR (porcine data in Martini 2005; in
vitro enzyme data in Meng 2003; trauma hypocalcemia data in Giancarelli 2016 and
Byerly 2020).

## Airway, thoracic, and embolic crises

### Difficult airway and esophageal intubation

[`airway_crisis.py`](../anasim/physiology/airway_crisis.py) models unanticipated
difficult laryngoscopy and accidental esophageal intubation along the ASA 2022
and DAS 2025 adult pathways (Apfelbaum 2022; Ahmad 2026). Two difficult-airway
profiles (`anterior_dl`, Cormack-Lehane Grade III, and `severe_cico`, Grade IV
obstruction) govern technique success across direct laryngoscopy,
videolaryngoscopy (VL), VL with bougie, flexible bronchoscopy, second-generation
supraglottic airway (SGA), and emergency front-of-neck access (eFONA). Repeated
failed laryngoscopy attempts add cumulative airway edema and trauma as a model
calibration aligned with ASA and DAS attempt limits (informed by rising
hypoxemia and complication rates beyond two outside-OR emergency attempts in
Mort 2004b), progressively impairing mask ventilation and plain VL. An oral
airway and two-handed jaw thrust relieve soft-tissue obstruction and improve
mask ventilation in both routine and difficult airways (Joffe 2010, with
calibrated seal ceilings of 24 cmH₂O for two-hand mask and 28 cmH₂O for
second-generation SGA), while eFONA bypasses glottic obstruction with calibrated
small-lumen tube resistance and elicits a somatic surgical-airway stimulus.

During esophageal intubation, circuit breaths inflate the esophagus and stomach
rather than the lungs, leaving alveolar ventilation at zero and returning only a
small passive expired volume to spirometry (calibrated to the low passive return
of 35 to 46 mL, up to 13% of delivered tidal volume, measured in surgical
patients in Sum-Ping 1989). If prior mask ventilation insufflated expired gas
into the stomach, initial breaths show attenuated, monotonically decaying
capnography from the first breath that washes out below 7.5 mmHg within a few
breaths (Linko 1983; Bhavani-Shankar 1992; PUMA consensus in Chrimes 2022);
without prior mask ventilation, exhaled CO₂ is zero from the
first breath. Because a preoxygenated lung holds oxygen for minutes before pulse
oximetry falls, capnography and returned tidal volume are the primary detection
cues, and immediate removal of an esophageal tube incurs no extubation safety
penalty.

### Tension pneumothorax

[`pneumothorax.py`](../anasim/physiology/pneumothorax.py) models a unilateral
one-way pleural air leak that expands far faster during positive-pressure
ventilation than during spontaneous breathing (Roberts 2015), gated by airway
patency so occluded airways halt leak entry and bounded so passive air
accumulation cannot pressurize the pleural space above peak driving airway
pressure. Rising pleural
volume collapses the ipsilateral lung, increases calibrated right-to-left shunt,
stiffens the effective chest wall so peak and plateau pressures climb together
in VCV and tidal volume collapses in PCV, and transmits mediastinal pressure to
the venae cavae to drive obstructive shock and pulseless electrical activity
(calibrated to ventilated porcine data in Nelson 2013). Blood-borne arterial
nitrous oxide diffuses into closed pleural air spaces toward Dalton equilibrium
while circulation persists, roughly doubling pleural volume by 10 minutes and
tripling it by 45 minutes under ~73% N₂O (canine pleural cavity kinetics in Eger
and Saidman 1965). Decompression vents trapped pleural gas rapidly and
reverses mediastinal compression (Nelson 2013).

### Pulmonary thromboembolism and venous air embolism

[`embolism.py`](../anasim/physiology/embolism.py) models both acute pulmonary
thromboembolism (PE) and venous air embolism (VAE). Both raise pulmonary
vascular resistance nonlinearly to produce acute right ventricular afterload
shock (calibrated to the obstruction thresholds for rising pulmonary and right
atrial pressures in patients without prior cardiopulmonary disease in McIntyre
and Sasahara 1971) and add parallel alveolar dead space with modest shunt,
dropping EtCO₂ and widening the PaCO₂-to-EtCO₂ gradient without a bronchospastic
Phase III capnogram upslope (Eriksson 1989). Systemic thrombolysis dissolves thromboemboli with kinetics calibrated to
accelerated 2-hour alteplase trials (Dalla-Volta 1992; Meneveau 1998; gated on
pulmonary circulation and leaving a small residual clot fraction) while depleting
fibrinogen and raising active and spontaneous surgical hemorrhage (gated on
systemic circulation; calibrated from the unstratified major-bleeding odds ratio
in Marti 2015), whereas therapeutic plasma heparin halts propagation and allows
slow endogenous lysis over hours when pulmonary circulation persists. For VAE,
ongoing surgical air entrainment scales with right-heart pulmonary circulation
and the hydrostatic pressure gradient (reduced by higher CVP, PEEP, or
head-down positioning), nitrous oxide expands intravascular gas bubbles
nonlinearly with alveolar N₂O (rabbit lethal air-dose reductions in Munson and
Merrick 1966) and 100% oxygen accelerates calibrated nitrogen washout compared
with room air when pulmonary circulation and alveolar ventilation persist.
Right-atrial central venous catheter aspiration removes a calibrated 45% of
proximal right-heart air per pass with a brief cooldown while leaving distal
pulmonary-bed air unrecoverable (within the 30 to 60% multiorifice catheter
range reviewed in Mirski 2007). Left-lateral Durant positioning provides
calibrated partial relief of proximal right-ventricular outflow obstruction
without affecting distal pulmonary-bed air (noting that experimental canine
hemodynamic data reviewed in Mirski 2007 showed no hemodynamic benefit despite
relocating intracardiac air, with no human data).

## Laparoscopic pneumoperitoneum

[`pneumoperitoneum.py`](../anasim/physiology/pneumoperitoneum.py) models
carbon dioxide insufflation across intra-abdominal pressures from 4 to 25 mmHg
(default 14 mmHg). Insufflation adds concave PEEP-unloaded chest-wall elastance via cephalad
diaphragmatic elevation (+10.8 cmH₂O/L at 15 mmHg IAP and ZEEP, exponentially
unloaded as PEEP offsets intra-abdominal pressure; Loring 2014; Valenza 2007;
Mazzinari 2020) while leaving lung elastance unchanged (Loring 2014), so static
compliance falls and plateau airway pressure rises without multiplicatively
inflating elastance in obesity (Fahy 1995; Sprung 2002; Joris 1993). Supine
insufflation also adds modest BMI-flat ohmic airway resistance relieved by PEEP
(Fahy 1995; Valenza 2007; viscoelastic component handled automatically by
tissue elastance in Sprung 2002 and Nguyen 2004), raises dependent airway
closing pressure, and expands atelectatic shunt (Andersson 2005). Modest alveolar
dead-space expansion widens the PaCO₂-to-EtCO₂ gradient only slightly beyond
cardiac-output perfusion effects (Nguyen 2004; Kazama 1996). Peritoneal CO₂
absorption adds a pure venous CO₂ load without extra oxygen consumption, scaled
with the square root of body surface area (relative to the default 1.81 m²
adult, avoiding adipose over-scaling in morbid obesity; Nguyen 2004) and rising
over several minutes toward a plateau near 30% of default resting production
before washing out slowly after desufflation (Tan 1992; Mullett 1993).

Hemodynamically, pneumoperitoneum triggers a neurohumoral surge in systemic and
pulmonary vascular resistance driven by posterior-pituitary vasopressin release
and a catecholamine limb (Joris 1998; abdominal-surgery vasopressin release in
Melville 1985), which requires viable brainstem autonomic pathways. Opioids,
deep volatile anesthesia, ketamine, and abdominal neuraxial blockade attenuate
the catecholamine component while leaving mechanical compression and
vasopressin tone intact (clonidine sympatholysis in Joris 1998; ketamine
MAC-BAR reduction during laparoscopy in Chen 2021). Insufflation also causes
transient peritoneal-stretch vagal bradycardia (blocked by antimuscarinics),
transdiaphragmatic intrathoracic pressure transmission, intracavitary atrial
filling-pressure elevation, and preload-dependent abdominal vascular zone
venous-return mechanics (canine data in Kashtan 1981 and Takata 1990): in Zone
III (normovolemia or hypervolemia at routine 11 to 15 mmHg IAP, preserving
cardiac output across propofol TIVA at 11 to 13 mmHg in Odeberg 1994 and with
colloid loading plus leg wrapping at 13 to 16 mmHg under isoflurane in Hirvonen
2000), abdominal compression mobilizes splanchnic blood toward the heart,
whereas in Zone II (hypovolemia or high IAP exceeding calibrated abdominal IVC
distending pressure), inferior vena cava waterfall collapse sharply cuts venous
return and cardiac output. At 14 mmHg, MAP, SVR, PVR, and central filling
pressures rise while cardiac index falls modestly (14 mmHg head-up laparoscopic
data in Joris 1993) and renal blood flow and urine output drop reversibly with
intra-abdominal pressure (systematic review of animal RBF and human/animal
renal-function studies in Demyttenaere 2007); higher insufflation pressures
progressively cut venous return and cardiac output, and desufflation restores
airway mechanics, renal perfusion, and hemodynamics.

## Surgical positioning

`Patient.position` supports `"supine"`, `"left_lateral"`, and
`"trendelenburg"`. In late pregnancy, `"left_lateral"` relieves aortocaval
compression (Humphries 2019), whereas `"trendelenburg"` preserves it; during
venous air embolism, `"trendelenburg"` lowers the hydrostatic air-entrainment
head without providing `"left_lateral"` Durant right-ventricular outflow relief
(Mirski 2007).

### Trendelenburg position

Head-down tilt (`"trendelenburg"`) transitions smoothly and adds a transient
gravitational venous autotransfusion that modestly raises cardiac output at
1 minute before baroreflex and capacitance adaptation return cardiac output
toward baseline over roughly 10 minutes, with blunted absolute gains during
hypovolemia (Sibbald 1979; Reich 1989; Terai 1995; Reuter 2003; Geerts 2012;
Odeberg 1994). Hydrostatic juxtacardiac loading elevates intracavitary CVP and
LAP by about 4 mmHg while preserving transmural filling pressures
(Lestar 2011; Kalmar 2010). Cephalad diaphragmatic displacement adds
PEEP-unloaded chest-wall elastance, modest airway resistance, and dependent
closing pressure that stack additively with pneumoperitoneum and obesity to
lower static compliance and FRC (Sprung 2002; Loring 2014; Cinnella 2013;
Tharp 2020; Ukere 2016; Andersson 2005). Head-down venous congestion raises
intracranial pressure (about 4.5 mmHg isolated, higher when stacked with
pneumoperitoneum or prolonged multi-hour tilt) while matched hydrostatic
arterial and venous shifts preserve baseline cerebral perfusion pressure and
cerebral blood flow (Mavrocordatos 2000; Kalmar 2010, 2012; Schramm 2014;
Robba 2016).

## Neuraxial anesthesia

[`neuraxial.py`](../anasim/physiology/neuraxial.py) models subarachnoid
(spinal) boluses, epidural catheter boluses and continuous infusions (building
block height gradually even without an initial bolus and blending repeat-bolus
concentrations), and accidental intrathecal high or total spinal block.
Hyperbaric and isobaric bupivacaine, ropivacaine, or lidocaine advance on a
continuous dermatome scale (S5 through C2 and brainstem), accumulating smoothly
across split or repeated boluses (fractionated spinal bupivacaine spread in
Badheka 2017) with proportional ceiling displacement. Hyperbaric spinal
spread is height- and weight-agnostic across adult statures (term-parturient
hyperbaric bupivacaine data in Norris 1990) with higher cephalad spread in
older adults (Veering 1988), whereas plain isobaric spinal blocks decrease with
greater height and increase with greater weight (Schnider 1996). Spinal
regression duration scales with intrathecal dose (Liu 1996; Langesæter 2008)
and age, while massive intrathecal overdoses retain a supra-ceiling CSF depot
so high/total spinal apnea and coma persist until cleared. Gestational-age
pregnancy enhancement starts in the first trimester for epidural block
(lidocaine data in Fagraeus 1983) and rises from the second trimester to term
for spinal block (amethocaine data in Hirabayashi 1995; second-trimester
hyperbaric bupivacaine in Lee 2009b); term cesarean analgesia requires a T4
sensory level, assessed alongside bedside cold/pinprick and modified Bromage
checks. Epidural boluses are capped at clinical concentrations (0.5% for bupivacaine,
0.75% for ropivacaine, and 2.0% for lidocaine; continuous infusions up to 0.5%
for bupivacaine and ropivacaine and 2.0% for lidocaine), weight repeat top-ups
by potency, hand off
cross-drug top-ups smoothly without dropping established block height, and
equilibrate depot-to-neural block density at the drug onset time constant
during dilute-to-surgical conversion (labor-to-cesarean epidural top-up
kinetics in Allam 2008).

Independent subarachnoid and epidural pools track each local anesthetic
separately and combine by pointwise envelope (so starting a dilute epidural
infusion cannot pull down an established spinal block) while preserving
drug-specific onset and regression kinetics (intermediate epidural mixture
duration in Seow 1982) and feeding biphasic systemic absorption pools (Burm
1987; Emanuelsson 1997; Olofsen 2008). Accidental intravascular epidural
injection routes the bolus directly into central plasma, producing systemic
toxicity without neuraxial block and an immediate tachycardia when
co-administered with 1:200,000 epinephrine (Neal 2018). Motor block lags sensory
height by 2.8 segments for spinal and 4.6 segments for surgical-concentration
epidural block (lidocaine data in Freund 1967, extended to bupivacaine and
ropivacaine), with additional motor sparing during dilute labor epidural
analgesia (0.1% bupivacaine hip-flexion preservation in COMET Study Group UK
2001, extended to dilute ropivacaine), while
sympathetic block is calibrated to extend roughly two dermatomes above the
sensory level. Thoracic neuraxial block attenuates somatic surgical stimulation
while leaving laryngoscopy airway reflexes intact.

Thoracolumbar sympathectomy pools blood into unstressed venous capacitance
(combining sub-additively with propofol and adjunct venous sympatholysis on
shared splanchnic and lower-body capacitance while keeping single-agent effects
unchanged), blunts endogenous reflex vasoconstriction while preserving exogenous pressors
(norepinephrine versus phenylephrine during cesarean spinal in Ngan Kee 2015),
and reduces arteriolar resistance more steeply in older adults and term
parturients (-35% SVR after cesarean spinal; Langesæter 2008; Dyer 2009) than
in young nonpregnant adults (lidocaine spinal and epidural data in Ward 1965
and elderly cardiac-disease hyperbaric lidocaine spinal data in Rooke 1997,
extended to bupivacaine and ropivacaine).
Epidural solutions containing 1:200,000 epinephrine add circulation-dependent
systemic beta-adrenergic absorption that raises heart rate and cardiac output
while lowering systemic vascular resistance (Ward 1965). Blocks above T4
attenuate cardioaccelerator drive and, when coupled with low venous preload,
trigger atropine- and volume-responsive Bezold-Jarisch vagal bradycardia
(Pollard 2001), while early oxygenation and epinephrine prevent progression to
spinal cardiac arrest (closed-claims review in Caplan 1988). High thoracic motor blocks up to T1 spare the diaphragm (Freund 1967), whereas
calibrated cervical motor ascent across C8 to C5 causes progressive phrenic
apnea and sensory spread across C4 to C2 produces loss of consciousness
permitting intubation without additional hypnotic drugs.

## Cases and clinical actions

### Cases

Cases run in guided mode, which shows step instructions and live requirement
checks, or independent mode, which hides instructions and defers non-blocking
safety warnings to the debrief.

Slow-onset crises (malignant hyperthermia, sepsis, and hemorrhage), emergence,
difficult-airway induction cases (failed laryngoscopy and esophageal
intubation), and the extracorporeal and anticoagulation cases run a hidden pre-case
simulation phase before case time starts at 0:00. Sampled vitals from that
phase populate negative-time trend history, so those cases open with developing
physiological signs, accumulated occult blood loss, lighter anesthesia
alongside residual neuromuscular block, post-induction airway crises, or active
extracorporeal support. Acute intraoperative crises (anaphylaxis, oxygen supply
failure, cardiac arrest, tension pneumothorax, venous air embolism, massive
pulmonary embolism, high spinal, and local anesthetic systemic toxicity) begin shortly into the case. Cues tied to
monitor changes wait until deterioration is visible, and initial ventricular
fibrillation shocks are refractory so learners practice multi-cycle
resuscitation.

Crisis cases stay coupled to the underlying physiology rather than using
scripted shortcuts. Requesting surgical source control in sepsis logs the
action without clearing established vasoplegia, so fluid resuscitation and
norepinephrine remain necessary. Malignant hyperthermia and balanced emergence
start on routine low-flow air/oxygen maintenance so high-flow oxygen washout is
mechanically required; malignant hyperthermia accepts non-triggering TIVA
(propofol, midazolam, or ketamine) for maintenance, aligns surface cooling at
38 °C, and allows a brief grace window after dantrolene before flagging
persistent crisis signs. Oxygen supply failure equilibrates baseline FiO₂ so
the circuit low-FiO₂ alarm warns before arterial desaturation.

Guided checks count learner actions from case start, or from crisis onset for
crisis management, so prompt treatment does not require repeat dosing. Induction,
emergence, and failed-laryngoscopy wake-up gate loss of consciousness and
extubation readiness on clinical responsiveness (`loss_of_response`) rather than
hard BIS cutoffs, while both balanced and TIVA induction (manual or TCI) accept
transitional BIS depth during maintenance handover as induction doses
equilibrate. Bedside physical exam and focused ultrasound assessments in
[`exam.py`](../anasim/core/exam.py) (consciousness and airway reflexes, chest
auscultation and rise, central pulse and skin perfusion, heart sounds and
bedside echo/TEE, and neuraxial block height) are derived directly from engine
physiology rather than scripted scenario text. Exam findings reflect
hypothermic cool skin and prolonged capillary refill (cold immersion and
temperature-dependent capillary refill in Schriger and Baraff 1988 and Anderson
2008), distinguish hypermagnesemic weakness and reflex loss (Lu and Nightingale
2000) from residual neuromuscular block, separate malignant hyperthermia
rigidity from opioid chest-wall rigidity, and gate audible wheeze and stridor on
airflow. Standard pressure
objectives require spontaneous circulation without compressions and verify both
displayed and true model MAP, requiring a current cuff reading within 60 seconds
when no arterial line is placed (a failed cuff reading during true hypotension
still satisfies checks at crisis onset); extracorporeal cases also accept
arterial pump flow of at least max(1.0 L/min, 25% of baseline cardiac output)
with MAP at least 25 mmHg as systemic perfusion, tapering linearly between
28 °C and 22 °C to 60% of that flow floor and 20 mmHg MAP during hypothermic
bypass. In cardiac
arrest, establishing VA ECMO or CPB at ELSO eCPR targets (at least 3.0 L/min
flow, MAP at least 60 mmHg, and upper-body arterial saturation at least 92%;
Richardson 2021) also satisfies post-arrest perfusion and stability outcomes;
refractory LAST and obstructive embolism cases (massive PE and VAE) similarly
accept VA ECMO or CPB rescue at least 2.0 L/min flow, MAP at least 65 mmHg, and
case oxygenation targets (at least 94% in LAST and 92% in PE or VAE). Debrief
hypotension time sums periods with MAP below 65 mmHg or without spontaneous
circulation or adequate arterial extracorporeal flow (using the same
baseline-CO and hypothermia-scaled arterial perfusion threshold), and
debrief hypoxemia time uses upper-body arterial saturation during arterial
extracorporeal support. Milestone outcomes remain credited once achieved,
extubation outcomes are evaluated when the tube is removed, and remaining
outcomes must hold at case end.

### Clinical action checks

Attempting tracheal intubation triggers a brief laryngoscopy stimulus whether
or not placement succeeds. When central muscle strength is more than half
intact, placement fails during severe laryngospasm, opioid-induced glottic
rigidity, or, while systemic perfusion continues, when the patient is responsive
or lacks adequate upper-airway reflex suppression, deep non-drug coma, or deep
sevoflurane anesthesia (sevoflurane MAC_EI in Kimura 1994; non-paralyzed
intubation with propofol versus etomidate in Erhan 2003 and review in Woods and
Allam 2005). During cardiac arrest or nonperfusing rhythms without
arterial extracorporeal support, placement succeeds unless severe laryngospasm
or opioid glottic rigidity closes the vocal cords.

[`clinical_actions.py`](../anasim/core/clinical_actions.py) also checks
supraglottic airway, oral airway, and emergency cricothyrotomy (eFONA) placement
against patient responsiveness (allowing placement during deep non-drug coma or
cardiac arrest), and skips extubation warnings when removing an esophageal tube.
Non-emergent eFONA is blocked in an awake unparalyzed patient without firing the
procedure stimulus, whereas attempting SGA or OPA placement triggers its
transient stimulus even when blocked in an awake patient (without provoking
glottic laryngospasm). The session interface also blocks the following unsafe
actions while still recording each attempt as a debrief safety event:

- starting cardiopulmonary bypass with an activated clotting time below 400
  seconds, or stopping or switching off bypass while the aortic cross-clamp or
  active cardioplegic arrest remains engaged
- administering protamine (bolus or infusion) during active ECMO or
  cardiopulmonary bypass, or starting extracorporeal support while a protamine
  infusion is running
- placing or removing a spinal or epidural needle or catheter during active
  heparinization, active thrombolysis, elevated INR (1.5 or higher, matching the
  `< 1.5` catheter-removal threshold and `<= 1.4` non-warfarin commentary in
  ASRA 5th edition guidelines in Kopp 2026, while noting ASRA requires a
  normalized INR for warfarin needle placement), or AnaSim's calibrated
  hemostatic cutoffs (platelets below 70 × 10⁹/L or fibrinogen below 1.5 g/L)
- removing or replacing an emergency surgical airway (eFONA) intraoperatively
- exceeding cumulative modeled safety ceilings (20% lipid emulsion above
  12 mL/kg lean-scaled weight, tranexamic acid above 50 mg/kg clamped between
  2 g and 4 g, dantrolene above 10 mg/kg, or methylene blue above 7 mg/kg,
  including starting or adjusting an infusion once the ceiling is reached)
- giving a bolus that would push a PK-modeled drug past its validated plasma
  concentration envelope (`DrugSpec.max_c1`), or starting or increasing an
  infusion or TCI target once plasma concentration has reached that ceiling

Induction-in-progress and sustained-hypnosis gates scale
with age-adjusted propofol `c50`, and concurrent hazards combine every distinct
warning rather than dropping later checks. The checks raise a warning without
blocking the action when:

- a tracheal tube or supraglottic airway is placed in a responsive, paralyzed
  patient with systemic perfusion, or emergency cricothyrotomy is performed
  without adequate hypnosis during systemic perfusion or without a difficult,
  obstructed, or failing airway
- a neuromuscular blocker is given to a responsive patient with systemic
  perfusion and without an induction dose in plasma
- succinylcholine or volatile sevoflurane (via vaporizer or oxygenator sweep) is
  given during active or susceptible malignant hyperthermia, or succinylcholine
  is given during significant hyperkalemia
- a tracheal tube or supraglottic airway is removed during
  apnea, reactive Stage II anesthesia, or incomplete neuromuscular recovery
  (excluding non-fading dantrolene weakness)
- assisted ventilation is stopped during apnea (including via gas-supply or
  ventilator drive-gas loss) without active extracorporeal
  gas exchange (blood flow at least 1.5 L/min and sweep gas at least 0.5 L/min)
- a defibrillator shock is delivered to a responsive patient with systemic
  perfusion, an unsynchronized shock is delivered during an organized perfusing
  rhythm (`SINUS`, `SINUS_BRADY`, `AFIB`, `SVT`, perfusing `VTACH`, or
  paced-captured `ASYSTOLE`), or an unsynchronized VF/VT shock is repeated
  within 60 seconds without a full CPR cycle
- an arrest-dose epinephrine bolus (1,000 mcg or more) is given after return of
  spontaneous circulation
- sugammadex is given when no residual rocuronium block remains (either after
  rocuronium recovery reaches T1 and TOF ratio at least 90%, or during
  succinylcholine paralysis or non-steroidal weakness without prior rocuronium),
  at a cumulative 10-minute dose below 3.5 mg/kg during deep block (TOF count
  below 2), or at a single bolus above 8 mg/kg during moderate block (TOF count
  at least 2)
- 20% lipid emulsion is administered during active ECMO or cardiopulmonary
  bypass, extracorporeal support is started during an active or pending 20%
  lipid emulsion infusion, or oxygenator sevoflurane is dialed on a PMP ECMO
  membrane
- cardiopulmonary bypass is stopped after unclamping while residual
  cardioplegic arrest is still washing out (residual protection above 5%)
- insulin is given during hypoglycemia (blood glucose below 70 mg/dL)
- insulin is given during hypokalemia (plasma potassium below 3.5 mmol/L)
- sodium bicarbonate is given during alkalemia (37 °C arterial pH above 7.50)
- sodium bicarbonate is given during severe hypernatremia (plasma sodium above
  155 mmol/L)
- vasopressin, beta-blockers (esmolol or labetalol), local anesthetics
  (lidocaine, bupivacaine, or ropivacaine, including neuraxial doses and del
  Nido cardioplegia),
  flumazenil, high-dose epinephrine (bolus above 1.0 mcg/kg or infusion above
  0.25 mcg/kg/min), or propofol (bolus of 0.70
  mg/kg or more, infusion of at least 75 mcg/kg/min, or TCI target of at least
  0.60 times age-adjusted propofol `c50`) during cardiovascular compromise are
  given during active LAST
- magnesium sulfate is given during severe renal impairment (`renal_function` at
  or below 0.45)
- furosemide is given during hypokalemia (plasma potassium below 3.5 mmol/L),
  hypovolemia or hypotension (volume deficit above 10% or MAP below 65 mmHg),
  or as a rapid bolus of 160 mg or more (ototoxicity risk)
- adenosine is given in COPD (bronchospasm risk), during ventricular
  tachycardia, or at 5 mg or more through a central venous line (where a
  reduced 3 mg initial bolus is recommended)
