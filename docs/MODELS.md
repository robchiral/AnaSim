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

AnaSim models adults aged 18 to 85 years within the
[input limits](CLI_USAGE.md#fields) for body size, hemoglobin, organ function,
and coexisting conditions.

### Patient conditions

Coronary artery disease lowers coronary flow reserve, which makes myocardial
oxygen delivery fall steeply when diastolic blood pressure drops.

Heart failure alters resting cardiac output, filling pressure, and sensitivity
to preload and afterload (Schwartzenberg 2012; Westermann 2008). In heart
failure with reduced ejection fraction (HFrEF), stroke volume is sensitive to
afterload, does not rise with fluid loading, and falls less when induction
reduces preload, matching low-output cardiac surgical patients (Sherry 1995).
Arterial vasodilation raises stroke volume in HFrEF (Schwartzenberg 2012),
capped in AnaSim at 30% above baseline. In heart failure with preserved
ejection fraction (HFpEF), the stiffer ventricle fills poorly during tachycardia,
so atrial pacing raises cardiac output only modestly at rest (Westermann 2008)
and fails to increase peak output during exercise (Reddy 2023), while arterial
vasodilation adds little stroke volume (Schwartzenberg 2012). In both forms,
inotropes and inodilators unload elevated left atrial pressure; this behavior
is extended from milrinone data in severe congestive heart failure (Baim 1983).

Beta-receptor downregulation blunts catecholamine inotropy while preserving
calcium responsiveness in failing myocardium (Fowler 1986). AnaSim attenuates
both inotropic and chronotropic catecholamine reserve in HFrEF, consistent with
modest post-bypass catecholamine responses (Steen 1978). In HFpEF, it
attenuates only inotropic reserve, and in both forms milrinone and calcium
effects remain intact. Chronic left atrial hypertension also increases
pulmonary lymphatic drainage, so pulmonary edema starts at a higher filling
pressure, though the safety margin above resting pressure remains narrower than
in a normal heart.

Severe aortic stenosis adds a fixed left-ventricular-to-aortic outflow
gradient, concentric diastolic stiffness, mildly elevated resting left atrial
pressure, and reduced subendocardial coronary flow reserve (Marcus 1982;
Rajappan 2002; Lumley 2016). The outflow gradient is calibrated near 75 mmHg
peak at resting stroke volume and scales quadratically with stroke volume.
Systemic vasodilation, as seen with propofol versus etomidate (Bendel 2007),
tachycardia, or atrial fibrillation (Burup Kristensen 2012) drops diastolic
aortic pressure and triggers subendocardial ischemia, driving elevated
perioperative risk in noncardiac surgery (Tashiro 2014). Phenylephrine supports
diastolic perfusion and preserves output (Goertz 1993, 1994).

Chronic precapillary pulmonary hypertension raises resting PVR roughly sixfold,
producing a mean pulmonary artery pressure near 43 to 44 mmHg with normal left
atrial pressure, and stiffens the right ventricle (Trip 2015; Oakland 2021;
Pilkington 2015; McGlothlin 2022). Chronic pressure overload narrows right
ventricular homeometric reserve (Tello 2019; acute afterload failure in Arrigo
2024). Cardiac sympathetic blockade (porcine data in Missant 2011) and
sevoflurane (porcine data in Kerbaul 2006) impair that reserve further. Output
therefore drops sharply with hypercapnia, hypoxemia, nitrous oxide
(Schulte-Sasse 1982), aggressive fluid loading, or RV ischemia when
`MAP - mPAP` falls below 30 mmHg. Phenylephrine raises PVR and can lower output
(Kwak 2002), whereas norepinephrine supports RV coronary perfusion and
vasopressin spares PVR (Tayama 2007; in vitro human vascular rings in Currigan
2014).

Unheld preoperative ACE inhibitor or ARB therapy increases post-induction
hypotension (Colson 1992; Coriat 1994; Brabant 1999; Bertrand 2001; Legrand
2024) and post-bypass vasoplegia (Tuman 1995; Mekontso-Dessap 2001). It blunts
alpha-1 pressor responsiveness (Licker 1996) while preserving vasopressin
responsiveness, anchored to terlipressin versus norepinephrine (Boccara 2003)
and post-CPB vasopressin data (Morales 2003). It also amplifies perioperative
anaphylaxis; this effect extends ACE-inhibitor registry severity and murine
mast-cell priming data (Nassiri 2015) to ARBs and perioperative anaphylaxis.

Chronic preoperative beta-blocker therapy lowers resting heart rate, blunts
sympathetic tachycardia across airway stimulation, hemorrhage, and surgery
(Pontén 1983; Stone 1988; Sear 1994), and increases spinal bradycardia risk
(Carpenter 1992). It attenuates catecholamine inotropy while sparing PDE-3
inhibition with milrinone (Lowes 2001; extended from enoximone versus
dobutamine data in Metra 2002). It also increases anaphylaxis severity (Nassiri
2015) and makes anaphylactic shock catecholamine-refractory through
beta-adrenergic blockade.

COPD combines persistent airflow obstruction, hyperinflation, gas trapping,
increased parallel alveolar dead space, elevated baseline pulmonary vascular
resistance, and impaired gas exchange while keeping resting PaCO₂ normal.
Trapped gas in hyperinflated alveoli is tracked separately from the rapidly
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

Pregnancy increases maternal blood volume, plasma volume, cardiac output, heart
rate, metabolism, and renal filtration across gestation (Dallmann 2017), with
late-pregnancy interstitial water calibrated to cesarean calcium dilution data
(Ansari 2025). From 20 to 36 weeks, aortocaval compression progressively
reduces venous return when supine, persists partially in right lateral
decubitus and reverse Trendelenburg, and is relieved by left lateral tilt
(Milsom and Forssman 1984; Higuchi 2015; Saravanakumar 2016; Humphries 2019).
AnaSim extends full compression to Trendelenburg, full relief to upright
sitting (extrapolated from upright standing in Milsom and Forssman 1984), and
minimal residual compression to the prone position.

Pregnancy also lowers FRC, increases ventilatory drive and lowers resting PaCO₂
(Contreras 1991), and stiffens the chest wall at term while keeping intrinsic
lung compliance intact (Gee 1967; Marx 1970). Inhaled MAC declines by up to 28%
by 14 weeks, extrapolated through term from 8-to-12-week isoflurane data (Gin
and Chan 1994). Propofol effect-site EC₅₀ falls only modestly, extrapolated from
early-pregnancy predicted Ce data (Mongardon 2009) and kept small because
Higuchi 2001 found no significant venous C₅₀ shift. Central distribution
volumes expand with maternal blood and extracellular water (Dallmann 2017;
Ansari 2025). Drug-specific pregnancy changes for local anesthetics, insulin,
and neuraxial block are noted in their sections.

### Patient variability

When `patient_variability` is off, every patient has the typical response for
their demographics and conditions. When it is on, each session draws a fixed
patient profile from the session seed across these sources of variability:

- propofol kinetics and hypnotic bispectral index (BIS) sensitivity (Eleveld
  2018; applied across hypnotics in the BIS model), with standard deviations
  halved to match VitalDB inductions with total intravenous anesthesia (TIVA)
- remifentanil kinetics (Eleveld 2017) and fentanyl kinetics (Bae 2020)
- sevoflurane potency for awakening and noxious stimuli (Heyse 2012)
- the effects of propofol and opioids on vascular resistance (Su 2023),
  applying the same propofol spread to sympathetic venous pooling and
  sevoflurane vascular resistance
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
| Morphine and hydromorphone | Meissner 2025, scaled with fat-free mass, age, and hepatic and renal function; renal impairment accumulates active morphine-6-glucuronide (Osborne 1993) |
| Midazolam | Albrecht 1999, with age-dependent distribution and effect-site equilibration; clearance scales with hepatic function |
| Remimazolam | Eleveld 2025 arterial model with opioid covariate, adjusted-body-weight scaling above BMI 25 (Masui 2022; spinal-sedation RCT in Kim 2026), carboxylesterase-1 clearance preserved in renal impairment and slowed in severe hepatic impairment (Stöhr 2021), and CNS7054 metabolite tracking (Schüttler 2020; remifentanil clearance inhibition in Vellinga 2025) |
| Etomidate | Arden 1986, with age-dependent central volume and clearance; clearance scales with hepatic function (Van Hamme 1978) |
| Ketamine | Kamp 2020, with hepatic clearance scaling, a cardiac-output effect site applying S-ketamine equilibration (Kamp 2021) to racemic ketamine, and a faster calibrated heart-rate effect site |
| Dexmedetomidine | Hannivoort 2015 arterial model with lean-weight clearance above BMI 27 (Morse 2020), CO-linked hepatic clearance spared in renal failure (Dutta 2000; De Wolf 2001; Weerink 2017), and separate BIS, sedation, chronotropic, sympatholytic, and vascular effect sites (Colin 2017a, 2017b; Bloor 1992; Talke 2003) |
| Lidocaine | Foong 2025, with cirrhosis enlarging volumes and lowering hepatic clearance (Thomson 1973), plus a biphasic epidural absorption pool slowed by epinephrine |
| Bupivacaine and ropivacaine | Olofsen 2008 arterial model, applying levobupivacaine parameters to bupivacaine (Burm 1987, 1994; Lee 1989; Emanuelsson 1997), with cirrhosis scaling extended from ropivacaine to bupivacaine (Jokinen 2007) and epinephrine-slowed epidural absorption pools |
| Naloxone and flumazenil | Naloxone uses Yassen 2007b (consistent with Ngai 1976 and Dowling 2008); flumazenil uses a two-compartment model anchored to Roncari 1986 and Klotz and Kanto 1988 |
| Methylene blue | Calibrated two-compartment model for methemoglobin reduction, propofol sparing, and vasoplegia rescue |
| Amiodarone | Korth-Bradley 1996, with hepatic clearance scaling and separate effect sites for bolus vasodilation, contractility and rhythm conversion, and sinus slowing |
| Rocuronium | Kleijn 2011, scaled toward ideal body weight in obesity (Meyhoff 2009); cirrhosis enlarges early distribution volumes (Khuenl-Brady and Sparr 1996; Magorian 1995) and lowers clearance (van Miert 1997) |

Models for succinylcholine, sugammadex, neostigmine, dantrolene, inhaled MDI
albuterol, cardiovascular drugs, furosemide, insulin, heparin, protamine, and
tranexamic acid are covered in their own sections below. Inhaled albuterol uses
airway-depot retention with pulmonary-perfusion-gated systemic spillover (Dhand
1996; Duarte 1996). In obesity, central volumes and clearances for most
intravenous drugs scale with lean body mass, whereas deep lipophilic peripheral
compartments, succinylcholine (Ingrande and Lemmens 2010), and dantrolene
retain total-body-weight scaling.

Inhaled anesthetics move among lung, blood, vessel-rich, muscle, bulk fat, and
perivisceral fat compartments (Davis and Mapleson 1981; Yasuda 1991; Eger and
Saidman 2005). Lean tissue volumes scale with fat-free mass while excess mass
expands bulk fat, and a perivisceral fat pool exchanges volatile agent directly
with the vessel-rich group by intertissue diffusion, matching 8-hour volunteer
sevoflurane kinetics (Eger 1997). Bulk adipose blood flow rises sublinearly with
fat volume so total fat perfusion increases while flow per unit fat mass
declines in obesity (Summers 1996; Frayn and Karpe 2014).

Sevoflurane uses measured human blood:gas and tissue:blood partition
coefficients (Strum and Eger 1987; Yasuda 1989) alongside well-stirred hepatic
metabolism of about 3.3% of 1-hour uptake (Shiraishi and Ikeda 1990), scaled by
lean mass, hepatic function, perfusion, and core temperature. Moderate cardiac
output falls preserve peripheral flow shares, extending rat muscle microsphere
data (Conzen 1992) to fat. Below 70% of resting cardiac output, flow shifts
from muscle and fat toward vessel-rich organs while cerebral autoregulation
preserves brain uptake, so hemorrhagic shock speeds up the rise in brain MAC.
The brain effect site equilibrates at resting cerebral perfusion (Davis and
Mapleson 1981), decoupled from lumped VRG volume and perivisceral diffusion.

Clinical effects follow brain partial pressure expressed as age-, pregnancy-,
and temperature-adjusted MAC (Mapleson 1996; Nickalls and Mapleson 2003; Gin
and Chan 1994). Core hypothermia increases volatile blood:gas solubility while
lowering MAC continuously down to 18 °C, conserving dissolved tissue mass and
slowing uptake and washout. These temperature curves extrapolate from 29 to
39 °C blood solubility data (Lockwood 1997) and 27 to 37 °C rat halothane and
isoflurane MAC data (Vitez 1974).

During zero pulmonary or cardiac flow, arterial volatile partial pressure
freezes and mixes smoothly as flow returns. Unperfused alveolar dead space
tracks inspired volatile gas and mixes into displayed end-tidal sevoflurane,
nitrous oxide, and MAC without changing perfused alveolar uptake or brain
partial pressure. Nitrous oxide uptake concentrates companion alveolar gases,
and its washout dilutes them.

When blood volume changes, the vascular share of each drug's central volume
scales accordingly. Shed blood removes drug at the current plasma
concentration, so blood loss alone does not dilute or concentrate plasma drug,
whereas fluid shifts conserve drug mass.

Clearance responds to organ function, circulation, temperature, and drug
interactions:

- Non-renal clearances for flow-dependent drugs scale with cardiac output,
  including fentanyl, lidocaine, morphine, hydromorphone, etomidate, ketamine,
  dexmedetomidine, naloxone, flumazenil, bupivacaine, ropivacaine, insulin,
  phenylephrine, labetalol, vasopressin, and nicardipine. Fentanyl and
  lidocaine are anchored to anesthetized output (Bae 2020; Foong 2025), and
  dexmedetomidine follows Dutta 2000. Lower-extraction and gently flow-coupled
  drugs, including midazolam, dantrolene, amiodarone, clevidipine, dobutamine,
  heparin, methylene blue, and non-renal furosemide, decline more gently as
  output falls.
- Renal perfusion scales only the fraction of renal clearance remaining after
  chronic renal impairment.
- Blood loss lowers propofol and remifentanil clearance based on swine
  hemorrhage studies (Johnson 2001, 2003). Volume replacement restores propofol
  clearance (Johnson 2004), and AnaSim applies the same recovery to
  remifentanil. Normovolemic low cardiac output also reduces clearance below
  calibrated thresholds of 75% of resting output for propofol and 80% of
  resting output for remimazolam (anchored to higher remimazolam concentrations
  at cardiac index below 2.4 L/min/m² in Inoue 2026).
- Between 18 and 38.5 °C, core temperature scales non-renal metabolic clearance
  with a Q10 of 2.0 and intercompartmental or effect-site transfer with a Q10
  of 1.6 across intravenous drugs, extrapolated from ~28% higher propofol
  concentrations and slower intercompartmental clearance at 34 °C (Leslie
  1995). Steeper scaling applies to rocuronium metabolic clearance (Q10 of 3.0)
  and neuromuscular effect-site transfer below 37 °C (Q10 of 2.6), both
  extrapolated from vecuronium (Caldwell 2000), and to clevidipine whole-blood
  esterase hydrolysis at a Q10 near 2.8 (in vitro blood hydrolysis in Ericsson
  1999a). Morphine-6-glucuronide uses a gentler Q10 of 1.65, extrapolated to
  adults
  from hypothermic neonatal encephalopathy data (Favié 2019). Resting
  endogenous norepinephrine stays invariant across core temperature shifts.
- Midazolam and propofol slow each other's clearance within clinically studied
  concentrations (Vuyk 2009; Lichtenbelt 2010).

During severe low-flow states and cardiac arrest, drug delivery to organs,
peripheral compartments, and effect sites falls with cardiac output. A drug
given during arrest waits for chest compressions to circulate it, sugammadex
binding waits for circulatory mixing, and endogenous norepinephrine spillover
stops without flow. Intravascular elimination continues without flow via blood
esterases for remifentanil, succinylcholine, esmolol, and clevidipine, via
vascular and blood denitration for nitroglycerin, and via erythrocyte uptake
for adenosine.

## Target-controlled infusion

Target-controlled infusion (TCI) varies infusion rates within pump limits to
reach a predicted plasma or effect-site target. Propofol, remimazolam,
remifentanil, fentanyl, and dexmedetomidine support plasma or effect-site
targeting.

As in clinical pumps, TCI for propofol, remimazolam, remifentanil, fentanyl,
and dexmedetomidine uses only age, weight, height, and sex, plus the opioid
covariate for propofol and remimazolam. The
pump prediction does not account for sampled patient variability, pregnancy,
measured creatinine clearance, organ impairment, blood loss, low cardiac output,
or midazolam interactions, so actual patient concentrations can drift
away from the pump target. After major blood loss, for instance, actual
propofol and remifentanil concentrations rise above the displayed target.

Population pump models ignore manual boluses, reset their drug history when
restarted after a manual infusion, and retain their own history across a stop.
Changing a target keeps the active plasma or effect-site mode, and setting a
manual rate turns off TCI for that drug. When a session starts in steady-state
maintenance, enabling TCI initializes a 30-minute pump history instead of
manual infusions.

## Anesthetic drug effects

Separate effect sites govern BIS, clinical responsiveness, and ventilatory
drive.

| Endpoint | Model |
|----------|-------|
| Baseline BIS | Eleveld 2018 propofol BIS model, keeping Eleveld's uncapped age-dependent delay, combined with calibrated sigmoid-Emax curves for sevoflurane, etomidate, midazolam, remimazolam, and dexmedetomidine plus a paradoxical ketamine shift; non-propofol agents, volatiles, temperature, and arousal share a calibrated 18-second monitor lag cap within the 14-to-66-second BIS processing delays in Pilge 2006 |
| Clinical responsiveness | Bouillon 2004a curves for shaking/shouting and laryngoscopy with Schnider 1999 age scaling and calibrated propofol clinical equilibration (Doufas 2004; Struys 2007) |
| Ventilatory depression | Bouillon 2004b propofol response combined with opioid and CO₂ control from Olofsen 2010 |

Two probabilities track clinical depth: loss of response to shaking or shouting
(`loc`) and tolerance of laryngoscopy (`tol`). Sevoflurane BIS and
responsiveness follow Olofsen and Dahan 1999, Ellerkmann 2004, Soehle 2008,
Purdon 2015, Hannivoort 2016, Kanazawa 2017, Kuizenga 2019, Ni 2019, and
Kreuzer 2020, with propofol-remifentanil and sevoflurane-remifentanil synergy
checked against Mertens 2003 and Manyam 2006. Propofol potency for loss of
response is scaled so patients become unresponsive at the higher BIS values
seen in older adults during stepped inductions (Lysakowski 2009), and propofol
potency for tolerating laryngoscopy also rises gently with age.

For clinical responsiveness, other opioids convert to remifentanil equivalents,
and etomidate, midazolam, and remimazolam convert to propofol equivalents
adjusted for patient age and endpoint. For BIS, etomidate uses its own
age-invariant sigmoid-Emax curve (Kaneda 2011; Arden 1986). Its late
supratherapeutic burst suppression is calibrated so routine 0.2 to 0.4 mg/kg
boluses reach BIS nadirs near 34 to 53 across ages without early burst
suppression, consistent with mean nadirs after 0.2 to 0.4 mg/kg boluses
(Lallemand 2003) and titrated induction infusions (Möller Petrun and Kamenik
2013).

Midazolam uses a sigmoid-Emax BIS curve scaled with age-dependent EEG potency
(Albrecht 1999), anchored to volunteer and conscious-sedation BIS data (Glass
1997; Morse 2002) and approaching a calibrated plateau near 48 above burst
suppression. Alone it cannot abolish movement to surgical incision, and it
preserves spontaneous breathing with a modest rise in PaCO₂ (Marty 1986a).
Co-administered with propofol, etomidate, or sevoflurane, midazolam acts
synergistically for hypnosis (Short 1992; Hendrickx 2008) and volatile MAC
sparing, extending halothane data (Inagaki 1993) to sevoflurane (Hendrickx
2008), with smaller BIS synergy than hypnotic synergy (Wilder-Smith 2001; Vuyk
2004).

Remimazolam acts at the same GABA-A benzodiazepine site with faster onset and
esterase offset than midazolam (Schüttler 2020; Doi 2020; Chae 2022; Eleveld
2025). Its BIS curve approaches an asymptotic floor of 46, keeping typical
surgical maintenance BIS near 50 to 58, higher than propofol at equivalent
unresponsiveness (Doi 2020; Shirozu 2022; Eleveld 2025). It acts
synergistically with propofol, sevoflurane, dexmedetomidine, and opioids for
hypnosis and sevoflurane MAC reduction (Wei 2023; Huang 2024; Zhou 2024;
Vellinga 2025). Compared with propofol, it suppresses upper-airway reflexes
less strongly and causes milder solo respiratory depression, though respiratory
depression becomes synergistic with opioids and companion sedatives (Schüttler
2020; Doi 2020; Oh 2024). During prolonged high-dose infusions, accumulating
CNS7054 metabolite produces modest competitive partial acute tolerance (Eleveld
2025), enhanced when co-infused remifentanil slows CNS7054 clearance (Vellinga
2025). Flumazenil competitively reverses
remimazolam hypnosis and respiratory depression, with dose- and
clearance-dependent resedation as short-lived flumazenil clears faster than
residual remimazolam (Masui 2023; Oh 2023; Li 2026).

Nitrous oxide and ketamine also depress responsiveness. Ketamine adds to opioid
analgesia and blunts responses to noxious stimuli. Alone it leaves awake BIS
unchanged (Suzuki 1998), whereas during depressed background anesthesia or
sedation it shifts BIS upward through high-frequency cortical activity that
persists under neuromuscular block, matching S-ketamine spectral entropy data
under rocuronium (Maksimow 2006). The shift is calibrated to be small at
0.2 mg/kg (Faraoni 2009; Sengupta 2011), moderate at 0.4 to 0.5 mg/kg (Hirota
1999; Sakai 1999; Vereecke 2003; Hans 2005; Sengupta 2011), and near +20 points
at 1.0 mg/kg (Hayashi 2007). It tapers to zero at awake baseline and deep
electrocerebral silence so BIS stays monotonic in every depressant hypnotic.

Dexmedetomidine lowers BIS along a sleep-like curve approaching a plateau above
burst suppression (Colin 2017a; Kasuya 2009; Kaskinoro 2011). Patients remain
rousable at sedative concentrations (Colin 2017a; Weerink 2019), with `loc`
staying low and showing age-dependent sensitivity (Weerink 2019). Under
sub-anesthetic background depth, noxious stimulation transiently shifts
dexmedetomidine's BIS EC₅₀ rightward before relaxing back toward sleep (Colin
2017a). With remifentanil, dexmedetomidine deepens BIS without shifting
clinical stimulus tolerance, extending Patient State Index data to BIS (Weerink
2019). Co-administered with propofol or sevoflurane, it lowers propofol
loss-of-responsiveness requirements (Dutta 2001; Peden 2001), reduces
BIS-guided propofol and sevoflurane requirements symmetrically (Ohtani 2008; Le
Guen 2014), and lowers somatic sevoflurane MAC modestly (Fragen and Fitzgerald
1999).

Lidocaine lowers anesthetic requirements, as shown for nitrous oxide in humans
and halothane in dogs (Himes 1977) and for propofol during stimulation (Hans
2010), though lidocaine alone does not produce surgical unresponsiveness.
Opioids well above analgesic concentrations add direct sedation and EEG
slowing. Core hypothermia depresses clinical depth and cortical EEG along two
calibrated curves. Direct hypothermic narcosis begins below 33 °C and reaches
full unresponsiveness and laryngoscopy tolerance at 27.5 °C, anchored to Swiss
staging thresholds of impaired consciousness below 32 °C and unconsciousness
below 28 °C (Brown 2012). Separately, BIS tracks cortical EEG suppression below
34 °C down to electrocerebral silence at 18 °C, anchored to mean nasopharyngeal
electrocerebral silence at 17.8 °C during deep hypothermic circulatory arrest
(Stecker 2001).

## Stimulation

BIS arousal during noxious stimulation tracks subcortical nociceptive-sympathetic
attenuation rather than somatic movement tolerance (Guignard 2000; Ryu 2018;
Hao 2025), is blunted by beta-adrenergic blockade (Menigaux 2002) and deep
cortical burst suppression, and vanishes in anoxic brainstem failure. Heart rate
(HR) and mean arterial pressure (MAP) responses use separate, stronger stimulus
intensities (Albertin 2005). Laryngoscopy, supraglottic or oral airway insertion,
or extubation under light anesthesia can trigger laryngospasm whenever brainstem
respiratory drive is intact; upper-airway reflex suppression excludes ketamine
and caps etomidate (Erhan 2003; Uzun 2007) and remimazolam well below propofol.
Laryngospasm does not occur during cardiac arrest or anoxic brainstem failure.
Without positive airway pressure it resolves slowly under light anesthesia, and
it breaks rapidly with succinylcholine, positive airway pressure, or an
intravenous propofol bolus acting at the fast clinical-response site, anchored
to a pediatric series (Afshan 2002) and a three-patient report (Nawfal and
Baraka 2002).

Propofol lowers baseline blood pressure without blunting the cardiovascular
response to laryngoscopy, whereas opioids blunt that response (Kazama 1997).
This interaction uses propofol at the slower BIS effect site because it was
calibrated at steady concentrations; during the first minutes after an
induction bolus, the faster clinical-response site reaches roughly twice that
concentration. Etomidate, midazolam, and remimazolam are excluded from
cardiovascular stimulus attenuation because neither etomidate nor midazolam
blunts sympathetic pressor surges alone or reduces opioid or volatile MAC-BAR
requirements, though all three contribute to sustained hypnosis for intubation
readiness. This exclusion draws on midazolam (Samuelson 1981; desflurane
MAC-BAR in No 2015) and etomidate data (Stockham 1988; Jiang 2023; Hao 2025),
extended by class to remimazolam.

Cardiovascular stimulus attenuation is evaluated separately from somatic
movement and EEG arousal across three monotonic pathways:

- **Mu-opioids with propofol potentiation:** Mu-opioids combine additively in
  remifentanil equivalents via isoflurane MAC reduction (Lang 1996; McEwan
  1993) and blunt pressor and HR surges along separate curves with saturable
  propofol potentiation. This unified pathway spans propofol-free etomidate
  intubation (Jiang 2023; Hao 2025), routine propofol-opioid intubation and
  incision (Billard 1994; Kazama 1998b; Guignard 2000; Albertin 2005; Sawano
  2013), and deep propofol-fentanyl intubation (Kazama 1997).
- **Volatile MAC-BAR:** Sevoflurane MAC-BAR, with additive nitrous oxide
  (Daniel 1998), is lowered by mu-opioids, ketamine, and dexmedetomidine under
  a shared saturating ceiling and checked against remifentanil MAC-BAR at
  incision (Albertin 2004). Ceiling calibration draws on ~92% opioid sparing at
  skin incision (Katoh 1999a), ~85% at laryngoscopy (Bi 2013), and 38 to 40%
  ketamine sparing during pneumoperitoneum extended across stimuli (Chen 2021).
  Scaling from incision to tracheal intubation preserves realistic surges under
  moderate sevoflurane plus an opioid (Katoh 1999b; Albertin 2005; Takaki
  2024).
- **Adjuncts:** Ketamine adds bounded direct NMDA antinociception (Satsumae
  2001), and intravenous lidocaine adds calibrated saturable attenuation capped
  at 25% (Wilson 1991; Kindler 1996; Qi 2013). Therapeutic magnesium sulfate
  blunts hemodynamic and BIS arousal surges across noxious stimuli without
  directly lowering baseline BIS, `loc`, or MAC, extending catecholamine data
  at intubation (James 1989). Dexmedetomidine lowers sevoflurane MAC-BAR
  steeply within the shared ceiling above, extending pneumoperitoneum MAC-BAR
  sparing across stimuli (Yuan 2025), and adds spinal alpha-2 blunting to
  mu-opioid attenuation of intubation surges (Lawrence and De Lange 1997;
  Kunisawa 2009).

Emerging through Stage II light anesthesia with an endotracheal tube (ETT) and
recovered neuromuscular transmission triggers tracheal-tube bucking and
coughing. Active expiratory pressure spikes airway pressure alongside transient
MAP and HR surges that opioids, lidocaine, and dexmedetomidine attenuate
(Minogue 2004; Güler 2005; Lee 2009a, 2011). Smooth extubation uses a lower
airway-reflex intensity than laryngoscopy (Inomata 1999; Lee 2009a), and
removing a tracheal tube during active circulation elicits a 5-minute
sympathoadrenal MAP, HR, and BIS arousal surge attenuated by opioids and
esmolol (Dyson 1990; Lowrie 1992; Nishina 1995; Shajar 1999; Lee 2009a).
Removing a supraglottic airway (SGA; Mathew and Mathew 2015; Ombaka 2019) or an
ETT (Asai 1998) during Stage II opens the same airway-reflex window, as does
decannulating an emergency cricothyrotomy (eFONA) through the engine API,
though the clinical session interface blocks eFONA removal. Non-drug coma from
cerebral ischemia or CO₂ narcosis suppresses these reflexes alongside
anesthetic drugs.

SGA and oropharyngeal airway (OPA) placement elicit smaller, shorter
hemodynamic surges than tracheal intubation (Hickey 1990; Wilson 1992) that
opioids strongly attenuate (Kazama 1998a). Placed under light anesthesia
without paralysis, SGA and OPA insertion can trigger BIS arousal and
laryngospasm along device-specific tolerance thresholds (Tagaito 1998; Casati
1999; Tanaka 1999; Heyse 2012), with a lower partial-spasm ceiling for OPA than
for hypopharyngeal SGA seating. Aborted awake attempts cause only a brief
pressor bump without glottic spasm. eFONA triggers a calibrated cervical
stimulus matching tracheal intubation's cardiovascular, BIS, and opioid-blunting
scale while bypassing glottic laryngospasm.

Peak HR and MAP surges at intubation follow Ebert 1992 and 1995, with HR
peaking ahead of arterial pressure at 35 s versus 45 s, calibrated from
staggered peaks in Takahashi 2002b. Post-intubation recovery follows Billard
1994 and Sawano 2013, including the SV-to-SVR split, and is checked against
Hayakawa-Fujii 2001. Recorded case replays use a clinical intubation profile
with the same staggered peak and intubation blunting intensity (Albertin 2005)
that decays three times more slowly after 45 s. This profile is calibrated to
VitalDB TIVA and propofol-sevoflurane inductions
([validation guide](../validation/vitaldb/README.md#notes)) while returning to
baseline within 5 minutes after etomidate and fentanyl.

Ongoing surgery combines a drug-attenuated sympathetic response with a
persistent rise in vascular resistance that anesthetics do not abolish. Under
light anesthesia, the sympathetic component raises HR and vascular resistance
(Inada 1997; Katoh 1999a; Albertin 2005) alongside a calibrated stroke-volume
rise. The acute skin-incision surge holds through 5 minutes and adapts
partially over 5 to 15 minutes as the unblocked vasoconstrictor plateau
develops with a 5-minute time constant. Opioids suppress the sustained HR surge
(Jung 2012), while the unblocked plateau matches the pre-incision to
intraoperative MAP rise in open supine VitalDB TIVA cases and near MAC-BAR
concentrations (Katoh 1999a). Insufflation effects are covered under
[Laparoscopic pneumoperitoneum](#laparoscopic-pneumoperitoneum). Septic shock
abolishes this surgical SVR rise, and anaphylaxis or post-bypass vasoplegia
partially blunts it, while HR, SV, and BIS arousal responses remain intact.
Nociception resets slow MAP feedback just as it resets the baroreflex, so
pressor responses persist while surgical stimulation continues.

In the browser interface, maintenance sessions and intraoperative crisis cases
generally start during surgery, whereas emergence cases, awake-onset crises,
and steady-state extracorporeal cases start without active surgical
stimulation.

## Neuromuscular block

The [neuromuscular model](../anasim/patient/pd/nmba.py) uses Kleijn 2011 for
rocuronium and sugammadex pharmacokinetics and prejunctional train-of-four
(TOF) equilibration. It pairs this with a faster postjunctional first-twitch
(T1) effect site and separate T1 and TOF-fade Hill curves calibrated to
onset-versus-recovery fade hysteresis and spontaneous recovery data (Carroll
1998; Lowry 1998; Jeong 2003; Kim 2012a; Lee 2016a; Şahin 2019; Schmartz 2021).

Sevoflurane potentiates TOF fade more strongly than T1 depression (Kleijn 2011;
Lowry 1998; prolonged T1 and post-tetanic count recovery in Jeong 2003 and
Şahin 2019) without slowing bolus onset (Lowry 1998; Lee 2016a). Peripheral
neuromuscular junction (NMJ) volatile equilibration uses a calibrated 12-minute
half-time so potentiation approaches steady state by 30 minutes, extending
30-minute vecuronium equilibration (Suzuki 2000; Lowry 1998) to rocuronium, and
continues gently above 1 MAC. High-perfusion central muscles track brain MAC
directly. Nitrous oxide equilibrates faster, with a 0.5-minute half-time and
smaller potentiation anchored to vecuronium data (Fiset 1991). Hypothermia
slows rocuronium clearance and equilibration, extrapolated from vecuronium
(Caldwell 2000), and increases neuromuscular sensitivity below a calibrated
32.5 °C core threshold. That threshold bridges unchanged sensitivity at 34.3 °C
(Caldwell 2000) to roughly halved effective plasma concentration at 25 to 28 °C
during hypothermic CPB, where lowered peripheral-muscle EC₅₀ persists during
core rewarming until the peripheral shell rewarms (Smeulers 1995).
Hypermagnesemia lowers effective rocuronium EC₅₀, prolonging block and allowing
recurarization during shallow recovery, anchored to rocuronium (Kussman 1997;
Czarnetzki 2010) and vecuronium data extended to rocuronium (Fuchs-Buder 1995;
Fuchs-Buder and Tassonyi 1996). Intravenous nicardipine also lowers effective
rocuronium EC₅₀ while preserving neostigmine reversal, extending vecuronium
potentiation data (Kawabata 1994) to rocuronium alongside faster bolus onset
(Lee 2016b). Arterial acidemia below pH 7.35 lowers effective rocuronium EC₅₀
to prolong block duration while preserving the multiplicative neostigmine
antagonism ratio (Taguchi 2016; rat in vitro data in Aziz 1994).

Sugammadex binds free rocuronium in plasma, accelerates saturable effect-site
washout across 2 to 16 mg/kg (Kleijn 2011; Pühringer 2008), and clears the
bound complex at sugammadex's rate. Severe renal impairment slows elimination
of sugammadex and the complex sharply while preserving rapid reversal (Staals
2010), and acute renal hypoperfusion scales only the remaining renal clearance
share. A perijunctional rocuronium buffer reproduces transient rebound weakness
after sub-therapeutic sugammadex doses (Eleveld 2007). Rocuronium, sugammadex, and
furosemide use measured creatinine clearance when supplied, or estimate it from
age, lean body size, renal function, and pregnancy hyperfiltration, clamped to
Kleijn 2011's 4.3 to 221 mL/min range.

Neostigmine uses two-compartment pharmacokinetics with 53% renal clearance
(Cronnelly 1979) and separate cardiac and NMJ effect sites. At the NMJ,
acetylcholinesterase inhibition raises effective rocuronium EC₅₀ toward a
saturable competitive ceiling. It reverses moderate and shallow blocks
dose-dependently over minutes, anchored to rocuronium (Blobner 2010; Schaller
2010; Kaufhold 2016; Thilen 2023) and
cisatracurium data (Kirkegaard 2002), while leaving deep block unreversed
(Jones 2008). Given after near-complete spontaneous recovery, neostigmine
produces cholinergic desensitization that reduces upper-airway dilator tone and
raises pharyngeal collapsibility even when peripheral TOF stays near normal
(Herbstreit 2010). Giving it without adequate antimuscarinic protection
triggers M3 muscarinic bronchospasm amplified in COPD (Pratt 1988; Hazizaj and
Hatija 2006).

TOF reflects the adductor pollicis. The diaphragm and larynx are more resistant
to rocuronium and recover earlier (Cantineau 1994a; Plaud 1995; Dhonneur 1999),
with faster laryngeal equilibration (Plaud 1995). Spontaneous breathing
recovers before full TOF recovery, while upper-airway inspiratory flow remains
impaired until TOF nears normal (Eikermann 2003). Residual neuromuscular block
lowers pharyngeal dilator tone and raises upper-airway closing pressure
(Herbstreit 2009). Severe hypermagnesemia applies the same pharyngeal weakening
by model extension, making collapse more likely under hypnotics and, as a
simulator calibration, even when awake during severe weakness. Depolarizing and
nondepolarizing blocks share the same passive pharyngeal floor so passive
apneic oxygenation remains possible.

Succinylcholine uses Roy 2002 PK, twitch onset and recovery calibrated to
Kopman 2003, central muscle sensitivity from Dhonneur 1999, and faster central
equilibration that relieves laryngospasm at sub-intubating doses (Chung and
Rowbottom 1993). Phase I block depresses single twitch without TOF fade and
releases skeletal-muscle potassium (Martyn and Richtsfeld 2006), whereas high
cumulative exposure produces Phase II fade and central weakness (Lee 1975).
Sub-paralyzing rocuronium pretreatment shifts Phase I succinylcholine EC₅₀
rightward, calibrated from d-tubocurarine pretreatment (Szalados 1990),
delaying onset and shortening block duration (Kim 2014). Recent neostigmine inhibits
plasma butyrylcholinesterase and prolongs Phase I succinylcholine two- to
threefold without premature Phase II fade (Sunew and Hicks 1978; vecuronium
reversal in Fleming 1996). That prolongation increases further when renal
impairment retains neostigmine (Bishop and Hornbein 1983) alongside reduced
uremic butyrylcholinesterase activity (Ryan 1977). Once established Phase II
block develops, neostigmine antagonizes it (Donati and Bevan 1985).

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

Propofol's arterial pressure effect equilibrates with a calibrated half-time of
12.6 to 13.2 minutes through age 65 (anchored to Jeleazcov 2015). Above age 65,
equilibration slows toward 24 minutes by applying Kazama 1999's roughly
1.8-fold slowing between ages 20 to 39 and 70 to 85 to the young-adult
baseline. Older adults also develop larger pressure drops, reflecting lower SBP
IC₅₀ (Kazama 1999) and large-cohort risk patterns (Reich 2005; Schonberger
2022). Intraoperative hypotension in the model reflects coupled drops in
preload, stroke volume, HR, and vascular tone (Kouz 2023).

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
(de Wit 2016). Over a few minutes, loss of sympathetic venous tone shifts up to
34% of stressed volume into unstressed capacitance at reference baseline MAP,
and up to about 51% when resting sympathetic tone is high, capped at 62% when
combined with high-opioid midazolam. This venous pooling explains why
induction lowers filling pressure and cardiac output more than systemic
vascular resistance (Zucker 2022; Sjøen 2024; delayed cardiac output decline in
Fairfield 1991). Acute blood loss draws on this pooled volume first, fluid
loading does not refill it, and alpha-adrenergic stimulation from epinephrine
reverses it directly. Phenylephrine and norepinephrine instead restore stressed
volume through sub-additive splanchnic venous recruitment.

### Opioids

Remifentanil equilibrates hemodynamically with a 2.85-minute half-time from
plasma. Slower opioids (fentanyl, morphine, and hydromorphone) enter directly
from their own effect sites as remifentanil equivalents without a second
cardiovascular lag.

Opioid hemodynamic effects plateau above 2.75 ng/mL remifentanil equivalent,
reflecting the similar drops in pressure and HR observed across 2, 4, and 8
ng/mL peak targets in Sjøen 2024. Given without a hypnotic, opioids have
minimal direct arterial pressure effect (Bolliger 2011) and cause modest
central vagal slowing (Garraza-Obaldia 2024). AnaSim models this as mild
vasodilation alongside HR slowing whose vagal component declines above age 65
with cardiovagal reserve (Dauchot and Gravenstein 1971; Kardos 2001). Propofol
drives the main arterial and stroke-volume opioid interaction, while etomidate
adds stroke-volume, vasodilation, and venous-pooling interactions alongside
opioids. Remimazolam engages opioid-potentiated vasodilation and venous pooling
at routine opioid concentrations while opioids blunt its vagolytic HR rise;
midazolam adds opioid-potentiated vasodilation and venous pooling only at high
cardiac-anesthesia opioid levels. Rapid high-dose intravenous morphine boluses
also release mast-cell histamine in proportion to dose and injection rate,
producing transient arterial vasodilation and mild venous pooling without
histamine release from fentanyl, remifentanil, or hydromorphone (Rosow 1982;
Philbin 1981).

Propofol-opioid interactions were fitted to routine inductions in VitalDB, as
summarized in the [validation guide](../validation/vitaldb/README.md#notes).
Opioid-propofol resistance overlap is bounded so adding remifentanil does not
raise systemic vascular resistance during induction (Sjøen 2024). Trials with
higher induction doses reported larger pressure drops (Sawano 2013; Sjøen 2023,
2024; Poterman 2017), and the model stays within two between-patient standard
deviations of those trials, with the stroke-volume interaction extending across
a wider propofol concentration range than in Su 2023.

### Sevoflurane and adjuncts

Sevoflurane lowers vascular resistance, stroke volume, and HR. Its hemodynamic
partition pairs substantial arteriolar vasodilation with gentler stroke-volume
depression than propofol, matching lower systemic vascular resistance and
higher cardiac index under sevoflurane than propofol (Xu 2014; greater
vasopressor requirement in van Limmen 2020; similar cardiac index in Beck 2001).
It also matches unstimulated volunteer measurements across 1 to 2 MAC (Malan
1995; Ebert 1995). Because sevoflurane combines direct vascular smooth-muscle
dilation with central sympatholysis, its vasodilation depends less steeply on
baseline blood pressure than propofol, consistent with flatter
chronic-hypertension BP dependence under sevoflurane (Rooke 1996).

The sevoflurane hemodynamic effect equilibrates with a 9.0-minute half-time,
matching the gradual fall in MAP during mask sevoflurane after propofol in
Ebert 1995 and the gentler early pressure drop of inhalation sevoflurane versus
propofol induction in adults and older patients (Thwaites 1997; Kirkbride
2001). During propofol-to-sevoflurane handoff, propofol and sevoflurane combine
sub-additively on vascular resistance, stroke volume, and HR rather than
stacking full independent drops, while remaining exact for each drug alone.

**Midazolam** has a flat cardiovascular response at low premedication
concentrations (Frölich 2011) and saturates to a mild fall in vascular
resistance, venous return, and MAP at induction doses (Forster 1980; Lebowitz
1982; Marty 1986a, 1986b; Sunzel 1988). Its arterial sympatholysis and venous
pooling overlap sub-additively with propofol and sevoflurane (Tzabar 1996;
Wilder-Smith 2001; Win 2007; Koh 2017). High opioid concentrations unmask
deeper midazolam vasodilation and venous pooling while sympathetic tone remains
intact (Samuelson 1981; Heikkilä 1984), attenuating once propofol or
sevoflurane has already withdrawn central sympathetic outflow.

**Remimazolam** produces less post-induction hypotension than propofol across
non-cardiac surgical inductions (Doi 2020; Fechner 2024; better preserved
cardiac output with unchanged SVR in Qiu 2022), while causing more hypotension
than etomidate with similar vasopressor use during coronary bypass induction
(Min 2025). AnaSim models this intermediate stability through gentler arterial
vasodilation and venous pooling than propofol, paired with a mild vagolytic
resting heart-rate rise (Schüttler 2020; Kleiman 2020) and asymmetric
baroreflex suppression (marked parasympathetic attenuation with lesser
sympathetic attenuation in Itaya 2026). As a model calibration, co-administered
opioids blunt up to 55% of its vagolytic HR rise and add modest vasodilation
and venous pooling at routine opioid concentrations, while dexmedetomidine
further suppresses its vagolytic tachycardia (informed by lower peri-induction
HR with dexmedetomidine before remimazolam-sufentanil induction in Wei 2023).
Remimazolam also attenuates hypercapnic chemoreflex drive and shares a
saturating central arterial sympatholysis pool with midazolam and
dexmedetomidine.

**Etomidate** preserves baroreflex control (Ebert 1992) and lowers blood
pressure very little alone in healthy adults (Gooding and Corssen 1977; canine
comparison in Brüssel 1989). Combined with opioids and advancing age, it adds a
slower fall in vascular resistance, venous return, and stroke volume (Lindeburg
1982; Stockham 1988; Weiss-Bloom and Reich 1992; Kaneda 2011; Möller Petrun and
Kamenik 2013; Hao 2025) while still preserving pressure better than propofol
(Reich 2005; Schonberger 2022). During established propofol or sevoflurane
maintenance, etomidate's cardiovascular effects overlap sub-additively with the
background anesthetic.

**Nitrous oxide** stimulates central sympathetic outflow and vascular
resistance (Ebert and Kampine 1989; Ebert 1990), preserving blood pressure when
added to sevoflurane (Malan 1995), whereas high-dose opioids blunt this drive
and unmask mild direct myocardial depression.

**Dexmedetomidine** produces a biphasic cardiovascular response through
separate central alpha-2A and peripheral alpha-2B pathways (Bloor 1992; Ebert
2000; Snapir 2006; Colin 2017b). Central alpha-2A sympatholysis lowers active
arterial, venous, and cardiac sympathetic tone at low steady awake
concentrations (Frölich 2011), preserves stroke volume, and enhances pressor
baroreflex slowing without depressing acute depressor tachycardia (Ebert 2000).
A faster antimuscarinic-reversible vagal component slows HR further; giving
atropine during peripheral vasoconstriction reverses bradycardia and unmasks a
transient MAP rebound (Lawrence and De Lange 1997).

Direct peripheral alpha-2B agonism raises SVR, PVR, and venous filling pressure
at high concentrations or during rapid boluses (Bloor 1992; Ebert 2000; Snapir
2006). Because central sympatholysis only withdraws active sympathetic tone,
general anesthesia unmasks peripheral alpha-2B vasoconstriction (Talke 2003;
Talke and Stapelfeldt 2006). High neuraxial block similarly limits further
central sympatholytic hypotension (anchored to spinal bupivacaine data in Kaya
2010) while preserving vagal bradycardia and peripheral vasoconstriction, and
co-induction reduces propofol-opioid induction drops (Kunisawa 2009). Beta
blockade overlaps with its cardiac sympatholytic slowing while preserving
antimuscarinic-reversible vagal bradycardia (Jalonen 1997), and central
sympatholysis engages the chronic ACE inhibitor or ARB vasoplegia pathway.
Severe acidemia blunts peripheral alpha-2B vasoconstriction alongside
catecholamine attenuation, based on rat microvessel data (McGillivray-Anderson
and Faber 1990).

### Reflexes

MAP feedback adjusts HR or vascular resistance depending on rhythm, anesthetic
depth, blood gases, and surgical stimulation. When muscarinic block or a fixed
rhythm prevents heart-rate slowing, high MAP lowers endogenous vascular
resistance instead, matching the drop in systemic resistance when output rises
at steady pressure under atropine or pacing (Weissler 1957; Tweed 1972). That
vascular withdrawal requires intact brainstem viability and stops during
uncaptured pulseless rhythms or chest compressions. Conversely, when a fixed
rhythm prevents reflex tachycardia during hypotension, endogenous
vasoconstriction compensates; that limb stops during pulseless rhythms,
electrical silence, chest compressions, and anoxic failure.

Anesthesia blunts the baroreflex and the tachycardia of blood loss (Ebert 1992;
Sellgren 1994). During mild-to-moderate blood loss up to 20% of blood volume
under general anesthesia, HR stays nearly flat as stroke volume and MAP fall
(Kungys 2009; Pizov 2012); severe hemorrhage beyond 20% partly breaks through
until terminal shock. Older adults have lower cardiovagal gain and weaker
reflex tachycardia while keeping baroreflex vascular control (Kardos 2001;
Laitinen 2004; Monahan 2007). Awake blood loss raises HR modestly through 15 to
20% volume loss (Johnson 2014) and rises further during severe central
hypovolemia (awake lower-body negative pressure in Xiang 2018), though clinical
hemorrhage often occurs without tachycardia (Reisner 2018). Acute normovolemic
anemia lowers viscosity and triggers compensatory rises in stroke volume and
HR, more strongly awake than anesthetized (Ickx 2000). Severe hypoxia slows HR,
depresses contractility, and blunts reflex tachycardia.

Under propofol, MAP has little effect on HR (Garraza-Obaldia 2024). Over a
2.8-minute half-time, propofol depresses central sympathetic outflow and
baroreflex tachycardia (Ebert 2005; Sawano 2013) while adding mild direct
cardiac sympatholytic HR slowing along the same autonomic effect site (Win
2005; Sato 2005). It attenuates fast pressor baroreflex slowing (Sato 2005)
while leaving slow pressure-induced HR slowing intact (Takahashi 2002a).
Opioids suppress reflex tachycardia without blunting reflex slowing and add
central bradycardia that is stronger for remifentanil than fentanyl (Stanley
and Webster 1978; Komatsu 2007; Vettorello 2008; Poterman 2017; Sjøen 2024).

Awake hypercapnia activates central sympathetic drive, raising HR, stroke
volume, output, and MAP, while directly dilating resistance vessels (Cullen and
Eger 1974). Anesthesia or CNS depression suppresses the sympathetic limb so
direct CO₂ vasodilation lowers pressure further (Ebert and Muzi 1994). Awake
hypoxemia triggers chemoreflex tachycardia, inotropy, and vasoconstriction
against local hypoxic vasodilation, amplified synergistically by concurrent
hypercapnia (Kontos 1967; Rowell 1989; Somers 1989). Extending anesthetic
carotid-body depression from halothane (Knill and Gelb 1978) and propofol
(Blouin 1993) to the cardiac limb, AnaSim blunts mild hypoxic tachycardia under
anesthesia and applies a calibrated breakthrough below PaO₂ 55 mmHg. Arteriolar
CO₂ vasodilation clears faster on return to normocapnia than it develops, COPD
shifts the chemoreflex PaCO₂ setpoint upward, and heart failure blunts cardiac
and vasodilator responses. Septic shock and moderate-to-severe anaphylaxis add
persistent tachycardia and blunt slow endogenous vascular and stroke-volume
feedback so untreated distributive shock does not self-correct.

### Preload and heart rate

Blood loss lowers filling pressure and preload. Reflex venoconstriction and
transcapillary refill from the interstitium compensate initially, though severe
hemorrhage exhausts venous recruitment and blunts pressor responsiveness
(porcine hemorrhage in Meybohm 2007; preload-dependent venous return in Maas
2013). Exogenous alpha-1 agonists recruit stressed venous volume above the
anatomical floor even under ganglionic or neuraxial sympathetic block, anchored
to canine venous control data (Appleton 1985). A non-recruitable unstressed
floor prevents vasopressors from restoring filling beyond roughly half of blood
volume without fluid or blood replacement. Venous compliance scales with
baseline blood volume so resting filling pressure stays consistent across body
sizes.

During general anesthesia, hypotension below baseline MAP also drives
reversible Starling transcapillary plasma refill from the interstitium. This
refill is calibrated at 0.36% of initial plasma volume per mmHg MAP drop up to
15% of initial plasma volume, with 7-minute influx and 12-minute return time
constants. Calibration draws on no-fluid general-anesthesia RCTs (Damén 2016,
2021), fluid-loaded studies (Ewaldsson and Hahn 2005; Kaneko 2020), and
Starling physiology review data (Dull and Hahn 2021). The protein-free fluid
enters expanded unstressed venous capacitance, diluting hemoglobin and plasma
albumin without opposing venodilation, raising left atrial pressure, or
diluting coagulation factors. It is gated on general anesthesia so awake
neuraxial hypotension does not recruit refill (Hahn 1992), and vasopressors or
emergence return the recruited water to the interstitium.

High intrathoracic pressure from PEEP or a closed adjustable pressure-limiting
(APL) valve raises right atrial pressure and impedes venous return, halting
return if it exceeds mean systemic filling pressure. Positive pleural pressure
transmits nearly 1:1 into intracavitary left atrial pressure (Bellemare 2007;
severe ARDS PEEP in Teboul 1989), while transmural filling pressure governs
Starling preload and coronary diastolic backpressure.

In untreated atrial fibrillation, atrioventricular nodal conduction limits peak
ventricular rate and rapid rates further reduce stroke volume. Amiodarone,
beta-blockers, and dexmedetomidine slow the ventricular rate in atrial
fibrillation and supraventricular tachycardia, and amiodarone and beta-blockers
can also convert perfusing supraventricular tachycardia back to sinus rhythm.
In normal hearts, stroke volume falls when arterial resistance rises faster
than contractility, following ventriculo-arterial coupling (Asanoi 1989; Chen
1998). High heart rates and strong inotropic or vasoconstrictor stimulation are
capped by venous return, sinus rate follows an age-dependent ceiling, and
extreme tachycardia further reduces diastolic filling.

Severe left ventricular failure, whether chronic or acute, shifts blood into
the pulmonary circulation. Left atrial pressure, lung water, and right
ventricular afterload rise until left and right ventricular outputs match.
After transient left ventricular depression resolves, accumulated pulmonary
congestion drains smoothly along vascular-decompression and RV/LV flow-imbalance
kinetics rather than dropping instantaneously.
Without circulation, left atrial pressure equilibrates with mean systemic
filling pressure and pulmonary filtration and transcapillary refill stop; chest
compressions partially restore left ventricular emptying. Under acute severe
pulmonary vascular resistance elevation, transmural right atrial filling
pressure above 12 mmHg causes right ventricular overdistension and septal shift
that impairs left ventricular filling and stroke volume while conserving
transpulmonary inflow. Severe acute PVR surges also trigger right ventricular
ischemia when `MAP - mPAP` falls below a calibrated 24 mmHg margin, lower than
the 30 mmHg threshold in chronic pulmonary hypertension and anchored to canine
acute RV hypertension data (Vlahakes 1981; Brooks 1971). Under acute afterload,
norepinephrine supports systemic perfusion and right ventricular output (canine
acute PVR data in Ghignone 1984), and dobutamine lowers pulmonary vascular
resistance while raising stroke volume and cardiac index in massive pulmonary
embolism (Jardin 1985b).

Pulmonary vascular resistance responds dynamically to blood gases: hypercapnia
raises PVR across a saturating curve while hypocapnia lowers it (Kiely 1996;
Balanos 2003). Nitrous oxide raises PVR modestly in healthy lungs and more
steeply in preexisting pulmonary hypertension, COPD, or heart failure
(Schulte-Sasse 1982), ketamine adds mild pulmonary vasoconstriction (Spotoft
1979), and alpha-1 pressors raise PVR whereas vasopressin spares the pulmonary
circulation (Currigan 2014). Volatile anesthetics and milrinone blunt hypoxic
pulmonary vasoconstriction (Lumb and Slinger 2015; Beck 2001; Kellow 1995), and
healthy right ventricles preserve stroke volume across modest acute hypercapnic
or hypoxic PVR increases through Anrep contractility reserve before failing
under severe afterload.

### Acidemia, electrolytes, and temperature

Below a 37 °C alpha-stat pH of 7.2, myocardial contractility, effective
catecholamine activity, and endogenous sympathetic vasoconstriction decline
steeply, extrapolated from isolated failing human myocardium tested at pH 7.2
(Schotola 2012) and canine lactic acidosis down to pH 7.1 (Teplinsky 1990).
Profound acidemia below pH 7.10 and severe alkalemia above pH 7.50 also cause
direct arteriolar vasodilation, reducing SVR by up to 25%.

Hypocalcemia depresses contractility and vascular resistance; intravenous
calcium restores contractility without raising systemic vascular resistance
above baseline, informed by normocalcemic halothane volunteers (Denlinger 1975)
and dialysis studies varying ionized calcium (Lang 1988). Hyperkalemia slows
conduction, weakens contractility, and can trigger ventricular arrhythmias or
asystole. High ionized calcium raises the potassium threshold for toxicity,
evaluated at resting pH so acidemic calcium dissociation does not mask
hyperkalemic arrhythmia. Sustained electrical silence from hyperkalemia,
hypermagnesemia, or local anesthetic toxicity progresses to asystole.

Moderate-to-severe core hypothermia slows HR, reaching roughly half of baseline
near 28 °C (Brown 2012), blunts cold vasoconstriction and reflex tachycardia,
depresses contractility, and increases the risk of ventricular fibrillation.
Active shivering raises oxygen demand, HR, and cardiac output (Ralley 1988),
modeled through higher sympathetic drive, HR, contractility, and skeletal-muscle
blood flow. Hyperthermia above 37.3 °C adds tachycardia at +8.5 bpm/°C above
37 °C, based on febrile axillary-temperature data (Karjalainen and Viitasalo
1986) and preserved under desflurane (Lenhardt 1999); this thermal tachycardia
is attenuated during sepsis to avoid double-counting septic tachycardia.
Non-septic cutaneous thermal vasodilation keeps MAP near baseline as cardiac
output rises, consistent with awake passive heat stress (Rowell 1969; Crandall
and González-Alonso 2010).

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
calibrated to Joachim 2024 and Kindermans 2023. Concentrations above the
resting endogenous equilibrium act with higher alpha-1 arterial affinity and a
steeper arterial concentration-response slope (Joachim 2024) than beta-1
cardiac sensitivity, so low-dose infusions and induction boluses constrict
arterioles before strong direct chronotropy appears (Poterman 2015; Sjøen 2026;
Vallée 2017). Arterial resistance and stroke-volume effects strengthen under
general anesthesia, with stroke-volume restoration scaled by pre-pressor
preload reserve and opposed by arterial afterload when preload reserve is
exhausted. Preload-depleted hypotensive patients therefore gain cardiac output,
matching unpreloaded volunteers (de Keijzer 2026) and preload-dependent
postoperative cardiac-surgery patients (Maas 2013). Volume-replete patients
show predominantly pressor responses with baroreflex slowing, mild
cardiac-output falls, and alpha-1 arterial stiffening that widens pulse
pressure (Poterman 2015; Vallée 2017; Kindermans 2023; Maas 2013; Sjøen 2026).
Norepinephrine recruits unstressed venous volume to raise filling pressure and
preload (Persichini 2012; Hamzaoui 2010), and it supports stroke volume in
septic shock with reduced ejection fraction (Hamzaoui 2010; Carelli 2026).
Septic shock roughly halves vascular alpha-1 responsiveness (phenylephrine Emax
in Bellissant and Annane 2000), and AnaSim applies the same calibrated
attenuation to cardiac beta-1 support so dobutamine added to norepinephrine
yields the modest cardiac-index rise seen in septic shock (Hernández 2013).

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

During anaphylaxis, rapid reversible venous capacitance pooling shifts stressed
volume into unstressed beds alongside plasma escape (Fisher 1977, 1986; Nicolas
1984; Dewachter 2009). When preload is supported with rapid fluid loading,
severe arterial vasodilation unmasks a high-output phenotype (Levy 1989; Moss
1981; Nicolas 1984), whereas stopping fluids or untreated plasma loss collapses
filling pressure and cardiac output (Nicolas 1984; Fisher 1986). Therapeutic
epinephrine recruits anaphylactic venous pooling via alpha-1 venoconstriction
(Dewachter 2009; canine wedge-pressure recovery in Bautista 2002) and
attenuates ongoing vascular dysfunction and capillary leak via beta-2 cAMP
signaling (Fisher 1986; Harper 2018). Already-vasodilated vascular beds and
maximal endogenous sympathoadrenal drive (Moss 1981) limit further exogenous
beta-2 arterial dilation and keep exogenous beta-1 cardiac increments
sub-additive. Without fluid replacement or
trigger removal, single epinephrine boluses provide only transient rescue before
hypotensive relapse (Brown 2004; canine anaphylactic shock in Bautista 2002 and
Mink 2004).

### Phenylephrine and ephedrine

Phenylephrine uses a calibrated three-compartment arterial-mixing PK model
fitted to volunteer infusion decay and plasma concentration-response data
(Hengstmann and Goronzy 1982; Martinsson 1986). Systemic clearance stays in
line with the FDA clinical pharmacology review (US Food and Drug Administration
2012) while capturing higher arterial bolus peaks and five-minute washout
(Sjøen 2026). Arterial alpha-1 gain increases under general anesthesia where
competing baroreflex sympathetic withdrawal is absent. This aligns awake graded
infusions (Martinsson 1986) with anesthetized infusions (Ko 2020; Poterman
2015), boluses (Meng 2011; Vallée 2017; Sjøen 2026), and relative potency
against norepinephrine measured during spinal anesthesia (Ngan Kee 2017; Qian
2022). During obstetric spinal anesthesia, graded phenylephrine restores
systemic vascular resistance with monotonic baroreflex heart-rate slowing and a
corresponding reduction in cardiac output as arterial pressure returns toward
baseline (Dyer 2009; Stewart 2010; Ngan Kee 2004). Venous recruitment acts at
lower concentrations than arterial constriction and equilibrates and relaxes
more slowly as splanchnic capacitance mobilizes and refills. Arterial offset
decays over minutes, and saturating afterload opposition plus alpha-1 arterial
stiffening widen pulse pressure and make the net cardiac-output response depend
on preload reserve (Rebet 2016; Vallée 2017; Kalmar 2018; Højlund 2024).
Acidemia, anaphylaxis, and alpha-blockade attenuate active arterial and venous
phenylephrine effects immediately rather than altering washout kinetics, and
co-infused alpha-1 pressors share the saturated SVR ceiling proportionally.

Ephedrine uses a calibrated two-compartment intravenous distribution model that
preserves the distribution volume, terminal half-life, renal elimination, and
tolerance behavior of oral ephedrine (Persky 2004) while matching intravenous
bolus onset and 60-minute pressor duration (Rådström 1995; 0.1 to 0.2 mg/kg in
Michelsen 1998). Propofol enhances its pressor response relative to awake and
sevoflurane states (Kanaya 2002), a moderate Hill slope keeps 5 to 10 mg
boluses and 0.1 to 0.2 mg/kg prophylactic doses from overshooting, and peak and
early post-induction responses are checked against Meng 2011 and Sjøen 2026.
Alpha and beta blockade shift its vascular and cardiac curves separately.
Repeated doses build multiplicative partial presynaptic tachyphylaxis
regardless of receptor blockade, attenuating the indirect-release pressor and
peak HR responses while preserving a direct-agonist floor and a smaller
saturating HR effect. The tachyphylaxis onset half-life and curve are adapted
from Persky 2004, with monotonic bolus ordering and repeat-dose decay checked
against Ngan Kee 2000 and Dings 2026.

### Other vasoactive drugs

**Vasopressin** follows label PK (DailyMed 2025) and raises SVR via V1
receptors with mild reflex HR slowing (Ebert 1986), calibrated around
0.04 U/min in vasodilatory shock. Because it bypasses adrenoceptors, its
pressor effect persists during adrenergic blockade, anaphylaxis, septic shock,
and brain death. Reflex HR slowing vanishes once brainstem autonomic control
fails (brain-dead donors in Pennefather 1995), and severe acidemia causes
milder calibrated attenuation than for catecholamines (acidemic impairment of
vasopressin response in Bauer 2022).

**Dobutamine and milrinone:** Dobutamine (Kates and Leier 1978) and largely
renally cleared milrinone (Baim 1983; DailyMed 2026) raise stroke volume and HR
while lowering SVR (Magnani 1977; Baim 1983). Dobutamine's HR response rises
across stress doses (Daly 1997) and lowers PVR during acute massive pulmonary
embolism (Jardin 1985b). Milrinone adds stronger arterial, venous, and
pulmonary vasodilation, reflecting post-bypass PVR reductions (Feneck 1992),
that unloads high filling pressures. Its effects stay intact during beta
blockade, heart failure, acidemia, anaphylaxis, and sepsis. In those states,
beta-agonist responses are blunted, reflecting beta-receptor downregulation in
heart failure (Fowler 1986), impaired adrenergic response in isolated failing
human myocardium at pH 7.2 (Schotola 2012), and calibrated septic attenuation
matching modest dobutamine responses (Hernández 2013).

**Receptor pooling and saturation:** Stacked catecholamines saturate on a
shared myocardial beta-1 pool (Hernández 2013; Levy 1997) while
norepinephrine's preload-mediated anesthetic stroke-volume recovery acts
separately. Alpha-1 vasoconstriction saturates before beta-2 vasodilation acts
in parallel. Norepinephrine, phenylephrine, and peripheral alpha-2B
dexmedetomidine agonism share sub-additive splanchnic venous recruitment.
Combined alpha-1, peripheral alpha-2B, and V1 vasoconstriction compresses
smoothly only above single-agent ceilings so septic-shock vasopressin rescue
stays uncompressed (Tsuneyoshi 2001; Patel 2002).

**Esmolol and labetalol:** Esmolol uses two-compartment blood-esterase PK
independent of cardiac output or organ function (de Bruijn 1987; Flaherty 1989;
Wiest 1995). It provides predominantly selective beta-1 blockade (Sum 1983;
Gold 1989; Oxorn 1990; Miller 1991; Wiest and Haney 2012) with modest partial
beta-2 spillover at high bolus peaks modeled after atenolol (Hiatt 1985).
Labetalol uses age-dependent hepatic PK (Daneshmend and Roberts 1982; McNeil
and Louis 1984; Abernethy 1987; organ-impairment PBPK in Hafsa 2022) and blocks
beta-1, beta-2, and alpha-1 receptors with roughly sevenfold higher IV beta
than alpha potency (Richards 1977), blunting epinephrine-driven hypokalemia and
hyperlactatemia. Competitive antagonists divide effective agonist
concentrations by the competitive dose ratio (`1 + sum(C / Kb)`), while
receptor occupancy drives resting tone depression, reflex attenuation, and rate
control in atrial fibrillation and SVT. Resting HR slowing splits at a
calibrated 78 bpm threshold into a smaller basal component below 78 bpm and a
stronger sympathetic component above 78 bpm (Daneshmend and Roberts 1982; Hiatt
1985; Reilly 1985; Gray 1987; Gold 1989; Menigaux 2002). The basal limb draws on intrinsic HR (Jose and Collison 1970)
and resting propranolol and labetalol slowing (Abernethy 1987).

### Antimuscarinics

Atropine pairs a faster cardiac M2 equilibration site for bolus heart-rate
onset with peripheral-compartment persistence (Hinderling 1985; Mirakhur 1981;
Ostheimer 1977), scaling the renally excreted fraction with renal function. Its
chronotropic gain declines with age alongside the fall in intrinsic heart rate
(Jose and Collison 1970; Dauchot and Gravenstein 1971). Atropine still raises
HR during halothane, enflurane, and opioid anesthesia, though with a smaller
rise under enflurane (Yamaguchi 1988). Propofol blunts its peak HR rise
(Horiguchi and Nishikawa 2002) and depresses cardiac vagal heart-rate
variability far more strongly than sevoflurane (Kanaya 2003; isoflurane versus
propofol reversal tachycardia in Kimura 2002). AnaSim applies strong propofol
attenuation and mild sevoflurane attenuation to both atropine and
glycopyrrolate without reducing vagal blockade. Glycopyrrolate uses
three-compartment population PK (Du 2025) with predominantly renal clearance
(Ali-Melkkilä 1993). Its reflex vagolytic potency follows Ali-Melkkilä 1993,
where 4 mcg/kg prevents oculocardiac bradycardia at ~11.8 ng/mL, while direct
cardioacceleration requires higher concentrations and rises gradedly across 5,
10, and 15 mcg/kg with a slower peak than atropine (Mirakhur 1981;
Ali-Melkkilä 1993).

Both drugs block resting vagal tone, baroreflex slowing, opioid bradycardia,
and neostigmine's cardiac M2 muscarinic bradycardia through saturable
competitive antagonism against accumulated synaptic acetylcholine at the
sinoatrial node. Because glycopyrrolate reaches the sinoatrial node faster than
neostigmine's indirect muscarinic slowing develops, co-administered 5:1
neostigmine and glycopyrrolate produces a brief early heart-rate rise before
settling near baseline across 2.5 to 5 mg doses. This trajectory matches
clinical time courses for fixed 0.5 mg glycopyrrolate with 2.5 mg neostigmine
(Ostheimer 1977), weight-based dosing (Cozanitis 1980), and flat early rates at
fixed 0.5 mg glycopyrrolate (Mirakhur 1977). By contrast, atropine after 2.5 mg
neostigmine produces a steeper early HR spike and mild late slowing (Mirakhur
1977). Both drugs also treat sinus bradycardia alongside
beta-agonists and milrinone. During unstimulated vagolytic tachycardia, venous
unloading lowers stroke volume over several minutes, sooner when preload is low
(Weissler 1957; Berry 1959); adrenergic drive restores stroke volume during
pacing (Ross 1965).

### Ketamine

Ketamine raises HR, stroke volume, and vascular resistance through central
sympathetic stimulation (Tweed 1972). In the model, its HR rise begins earlier
than its vascular effect, and its tachycardia persists after atropine (Bovill
and Dundee 1972). Baroreflex gain falls at anesthetic concentrations, based on
rat data (Akine 2001), and a calibrated pressure offset reduces reflex slowing
and vasodilation to match pressure rises after atropine and during pacing. Beta
blockade leaves a pressor response, whereas alpha blockade reduces it, modeled
on droperidol pretreatment (Bovill and Dundee 1972; Bålfors 1983).

Established volatile, propofol, opioid, midazolam, remimazolam, or
dexmedetomidine anesthesia suppresses ketamine's central sympathetic outflow.
This generalizes halothane and enflurane (Bidwai 1975), opioid-N₂O (Stanley
1973), and dexmedetomidine data (Levänen 1995) to sevoflurane, propofol,
midazolam, and remimazolam. High neuraxial sympathectomy likewise blocks its
vascular and cardioaccelerator efferent pathways, anchored to canine epidural
data (Traber and Wilson 1969) and a C8 spinal-cord transection case report
(Chodoff 1972); both suppressions unmask mild direct negative inotropy. During
early propofol co-induction, ketamine retains offsetting sympathetic tone while
propofol's slower cardiovascular effect site equilibrates, matching bolus
co-induction (Hui 1995) and continuous TIVA stability (Guit 1991). In heart
failure with reduced ejection fraction, myocardial beta-1 downregulation blunts
ketamine's positive inotropic and chronotropic support and partially unmasks
direct myocardial depression, reducing stroke volume while cardiac output stays
near baseline (valvular heart disease data in Spotoft 1979). When sympathetic
reserve is exhausted by severe hemorrhage, septic shock, profound hypotension,
severe acidemia, or myocardial energy failure, ketamine loses its sympathetic
drive and directly depresses contractility and vascular resistance (Waxman
1980).

### Vasodilators

**Nitroglycerin** uses a two-compartment vascular-clearance model (ng/mL) with
extrahepatic denitration largely independent of hepatic or renal function and a
slower peripheral compartment reflecting active dinitrate offset (McNiff 1981;
Armstrong 1982a, 1983; Noonan 1985). Low infusion rates mainly dilate systemic
venous capacitance to lower stressed volume, CVP, and LAP while leaving SVR
nearly unchanged; higher concentrations also lower arteriolar SVR and MAP
(Kaplan 1976; Miller 1976; Imhof 1980; Flaherty 1982; Levy 2007). In CAD,
nitroglycerin dilates epicardial stenoses, preserves collateral perfusion, and
unloads LV filling pressure to reduce ST depression, anchored to human
angina/CAD studies (Kaplan 1976; Mann 1978; Brown 1981) and canine collateral
blood flow and acute MI ST reduction (Chiariello 1976). It inhibits hypoxic
pulmonary vasoconstriction (HPV; post-CABG data in Anjou-Lindskog 1982, 1984;
attenuated PaO₂ fall in COPD in Casthely 1982) and lowers PVR. It also raises
ICP via cerebral venodilation (craniotomy and hydrocephalus data in Cottrell
1980 and Ghani 1983) and builds partial hemodynamic tolerance over multi-hour
infusions that recovers during drug-free intervals (Elkayam 1987; Packer 1987;
Zimrin 1988).

**Nicardipine** uses a three-compartment intravenous model (ng/mL) with
predominantly hepatic clearance that slows in cirrhosis and uremia (Razak 1990;
Ahmed 1991) and a weight-scaled deep lipophilic volume. It reproduces
1-to-2-minute bolus onset and prolonged offset after multi-hour infusions (Cook
1990; Cheung 1990, 1999; Bernard 1991, 1992). As an arterial dihydropyridine
vasodilator, it lowers SVR and MAP while preserving venous capacitance, filling
pressures, AV-nodal conduction, and ICP (Wallin 1989; Bernard 1991; Halpern
1992; Nishiyama 2000). Afterload unloading raises output in HFrEF despite mild
high-concentration negative inotropy (Aroney 1989; van Wezel 1989;
Schwartzenberg 2012). Meanwhile, HPV inhibition worsens hypoxemia (Vincent
1997; Suard 2025), and microvascular coronary dilation saturates against
stenosis-limited coronary flow reserve so diastolic hypotension or reflex
tachycardia still worsens ischemia (Rousseau 1984; Lambert 1985, 1987;
Thomassen 1987; Aarnoudse 2004). AnaSim also models stronger PVR reduction when baseline PVR is elevated.

**Clevidipine** uses an infusion-only three-compartment arterial whole-blood
esterase model (ng/mL) with an initial half-life near 0.6 to 1 min and terminal
half-life near 15 to 21 min (Ericsson 1999a, 1999b, 2000; Bailey 2002). Its
clearance is independent of hepatic and renal function, scales only weakly with
cardiac output, continues intravascularly without flow, and slows during
hypothermia, following in vitro blood hydrolysis (Ericsson 1999a) and
hypothermic CPB data (Vuylsteke 2000). Like nicardipine, it selectively dilates
systemic arterioles while preserving venous capacitance and filling pressures
(Kieler-Jensen 2000; Powroznyk 2003), unloads HFrEF afterload, inhibits HPV,
and leaves cerebral blood flow velocity and CO₂ reactivity unchanged (modeled
as ICP-neutral like nicardipine; Lemkuil 2016). Co-infused nicardipine and
clevidipine saturate monotonically on a shared L-type calcium-channel pool
across SVR, PVR, HPV, and microvascular coronary dilation, and stacked
multi-class arterial vasodilators compress smoothly toward a physiological SVR
floor without altering single-drug curves. Both nicardipine and clevidipine
raise non-blocking advisories during active LAST and malignant hyperthermia.
Clevidipine also warns during active ECMO or CPB for its 20% lipid emulsion
vehicle (extended from lipid-emulsion circuit thrombosis in Lee 2015), and all
three vasodilators warn during cardiac tamponade and severe aortic stenosis.

### Antiarrhythmics

**Amiodarone:** Rapid intravenous boluses briefly lower vascular resistance and
blood pressure, largely from the polysorbate 80 solvent (Munoz 1988), whereas
slower infusions lower pressure much less. Contractility declines over several
minutes, lowering output in HFrEF (Kosinski 1984) and producing a small delayed
dip in normal hearts (Munoz 1988). Over 15 to 30 minutes, amiodarone slows
sinus rate (Munoz 1988), slows ventricular rate in atrial fibrillation and SVT,
weakens sympathetic HR reflexes, and adds modest conversion to sinus rhythm.

**Adenosine:** Bolus-only whole-blood erythrocyte uptake (mcg/mL, plasma
half-life ~1.2 s; Klabunde 1983; Möser 1989) couples to a nine-stage
circulation-gated transit chain of six peripheral venous and three distal
cardiac stages. Peripheral boluses reach the AV node in ~10 to 15 s, whereas
central boluses enter the three cardiac stages directly for calibrated ~5 s
arrival and ~2-fold higher cardiac potency, reflecting faster termination and
~1.7-fold lower central effective doses (McIntosh-Yellin 1993). A1 activation
prolongs the PR interval and causes a single transient AV-block pause with
preserved atrial P waves without cardiac arrest (Favale 1985; Glatter 1999).
Beta-blockers add modest AV-nodal conduction delay without shifting adenosine's
AV-block concentration threshold (propranolol AH prolongation in Lai 1996;
beta-agonist invariance in Lauer 1994), and AnaSim extends that same modest
additive delay to amiodarone and dexmedetomidine. SVT converts
dose-dependently, atrial fibrillation pauses with unmasked f-waves without
converting, and VT is unaffected (DiMarco 1983, 1985, 1990; Belardinelli 1989;
Rankin 1989). Ventricular and dual-chamber pacing (`VVI`, `VOO`, `DDD`, `DOO`)
bypasses AV block, whereas `AAI` loses capture. Cardiac arrival adds brief A2A
systemic, coronary, and pulmonary vasodilation (calibrated from Sollevi 1984,
Biaggioni 1987, Wilson 1990, and Fullerton 1996) with coronary steal across
severe fixed stenoses (Ogilby 1992; Takeishi 1994; Aarnoudse 2004). In COPD,
adenosine triggers albuterol-reversible bronchospasm, extrapolated from
inhaled adenosine in asthma (Cushley 1983), while leaving normal airways
neutral and adding brief awake ventilatory stimulation attenuated by
dexmedetomidine alongside hypoxic drive depression (Biaggioni 1987; Burki
2005; Lodenius 2016).

## Heart and brain oxygen supply

### Myocardial oxygen balance

Myocardial oxygen demand follows the rate-pressure product (Gobel 1978) plus a
basal demand that remains even when mechanical work stops, anchored to canine
heart data (Harasawa 1992); fibrillating myocardium still consumes most of a
beating heart's resting demand. During ventricular fibrillation on nonpulsatile
VA ECMO or CPB, continuous intramyocardial compression raises coronary closing
pressure and limits vasodilator reserve. In a fibrillating heart with normal
coronary flow reserve and hemoglobin, subendocardial ischemia develops below
roughly 46 to 50 mmHg at 37 °C and rises toward ~55 mmHg when LV distension
pushes LAP to 25 mmHg. At 28 °C, hypothermic metabolic suppression lowers the
ischemic threshold to roughly 34 mmHg at normal filling pressure and toward 43
to 50 mmHg with LV distension and hemodilution, while flaccid asystole retains
diastolic conductance above zero-flow closing pressure. This nonpulsatile
model draws on canine VF perfusion studies (Hottenrott 1974; Buckberg and
Hottenrott 1975) and porcine low-flow VA ECMO data (Bělohlávek 2012).
Hypothermic cardioplegic arrest scales basal demand and ischemic injury down to
15 °C (canine data in Chitwood 1979; adult cross-clamp limits in Nissinen 2009
and Al-Sarraf 2011).

Coronary supply depends on diastolic duration, coronary flow reserve, arterial
oxygen content, and diastolic pressure above a coronary zero-flow pressure that
rises with left atrial pressure (Nanto 2001; canine data in Bellamy 1978,
Klocke 1981, and Jeremy 1986). Across pulseless rhythms, closing pressure
tapers smoothly between beating diastolic and nonpulsatile flaccid values.
Above 25 mmHg left atrial pressure, further rises in whole-wall zero-flow
pressure are moderated to reflect preserved subepicardial perfusion. Persistent
mismatch produces reversible contractile depression and ST depression, and
sustained severe ischemia gradually depletes myocardial energy reserves toward
Type 2 myocardial injury. Severe non-infarcting ischemia also builds reversible
post-ischemic stunning in viable myocardium, calibrated from 5- and 15-minute
canine coronary occlusion (Heyndrickx 1975). That stunning stays bounded
monotonically as it converts into permanent infarction, persists after rapid ST
normalization, decays over 15 to 45 minutes of aerobic reperfusion, and is
suppressed by cold cardioplegia.

### Cerebral oxygen balance and ischemic injury

Cerebral oxygen supply falls when arterial oxygen content drops or when
cerebral perfusion pressure, defined as brain-level MAP minus the greater of
dynamic ICP and CVP, falls below the lower autoregulatory limit, near 40 mmHg in
normotensive adults and shifted higher in chronic hypertension. Severe
hypertension above the upper autoregulatory limit drives breakthrough
hyperemia. Dynamic intracranial pressure rises with acute hypercapnia,
postanoxic edema, nitroglycerin cerebral venodilation, and head-down
Trendelenburg or prone positioning. Closed-chest CPR caps cerebral blood flow
to a fraction of normal (canine CPR in Michael 1984), slowing injury without
restoring wakefulness or spontaneous breathing even during hypothermia. Hypoxia
raises normocapnic cerebral blood flow, and acute hypercapnia augments that
vasodilation to help preserve oxygen delivery (Battisti-Charbonney 2011; Willie
2015). Acute hypocapnia constricts cerebral vessels without causing normoxic
ischemia, CSF bicarbonate adapts over hours, and during severe hypotension flow
becomes pressure-limited (Brian 1998).

Cerebral oxygen demand scales with core temperature down to 15 °C using a Q10
of 2.3 from adult deep hypothermic circulatory arrest measurements (McCullough
1999), along with anesthetic depth and seizures. Flow-metabolism coupling
adjusts flow when pressure and oxygen allow. Propofol and dexmedetomidine
preserve this coupling (Kaisti 2003; Drummond 2008), whereas sevoflurane and
half-weighted nitrous oxide add modest luxury perfusion (Kaisti 2003);
anesthetic suppression does not shift the cellular ischemic threshold itself,
based on barbiturate focal-ischemia data (Astrup 1981). Brain oxygen stores
buffer sudden circulatory arrest for a few seconds before electrical activity
fails (Astrup 1981), followed by loss of consciousness, airway tone, BIS (which
also tracks hypoperfusion during carotid occlusion in Nebout 2013), and
respiratory drive. At normothermia, EEG flattens in about 11 seconds (de Vries
1998). AnaSim models recovery over roughly 2 minutes after brief arrests under
4 minutes, slower than the ~20-second recovery observed after brief
defibrillation-testing pauses (de Vries 1998).

Prolonged severe hypoxia or low-flow CPR accumulates neuronal injury in
proportion to metabolic demand, anchored to primate focal-ischemia thresholds
(Jones 1981). Beyond roughly 4 minutes without perfusion (Weisfeldt and Becker
2002), cortical injury rises across 4 to 10 equivalent anoxic minutes (Astrup
1981) and suppresses postanoxic EEG (Jørgensen and Malchow-Møller 1981;
Hofmeijer 2015), mapped onto BIS after return of spontaneous circulation
(ROSC). Post-ROSC recovery slows beyond 4 anoxic minutes, while graded partial
neurologic survival remains possible through 8 to 9 minutes of arrest delay,
matching the bystander-CPR window for favorable neurologic survival (O'Keefe
2025).

Brainstem respiratory drive recovers ahead of cortical activity and fails
progressively with longer anoxia. As brainstem injury approaches brain death,
caudal medullary autonomic control fails: SVR falls by about 38% from
neurogenic vasoplegia, and heart rate shifts toward the denervated intrinsic
rate (Jose and Collison 1970). At the same time, vagal tone vanishes
alongside atropine cardioacceleration (Vaghadia 1986; Hüttemann 2000),
baroreflex gain (Conci 2001), and vasopressin reflex bradycardia (Pennefather
1995). Central diabetes
insipidus produces vasopressin-reversible hypotonic polyuria and hypernatremia
(Meyfroidt 2019), and central anesthetic sympatholysis, chemoreflexes,
thermoregulation, frontal EMG, pupillary light reflexes, and cranial IX/X
airway reflexes fail together. Direct vascular smooth-muscle effects and an
attenuated spinal pressor and HR surge to somatic incision remain intact
(Wetzel 1985; Pennefather 1993).

CO₂ narcosis depresses responsiveness and airway tone without anoxic injury.
Its severity depends on both PaCO₂ and pH (Westlake 1955; Sieker and Hickam
1956), evaluated at in-vivo temperature during hypothermic pH-stat management:
acidemia causes narcosis at lower PaCO₂ than compensated hypercapnia, and deep
hypercapnic coma depresses medullary respiratory drive into shallow
hypoventilation. Recovery after prolonged hypercapnic coma lags blood-gas
correction (Sieker and Hickam 1956). Hypercapnia does not alter BIS directly
under propofol anesthesia (Turnbull 2008).

## Cardiac arrest and resuscitation

Cardiac arrest is confirmed after 15 seconds of ventricular fibrillation (VF),
pulseless ventricular tachycardia (VT), asystole, extreme bradycardia, or
pulseless electrical activity (PEA). PEA requires an organized ECG with
near-absent mechanical pulse or profound vasoplegic collapse, consistent with
human pseudo-EMD aortic pulse pressures of 2 to 14 mmHg (Paradis 1992); exact
cutoffs are defined in the engine. The simulation keeps running during arrest
so learners can perform resuscitation and treat the underlying cause.

### Course of arrest

Severe myocardial ischemia or hypoxemia first drains a myocardial energy
reserve lasting about 4 minutes without perfusion. Restoring a perfusing rhythm
within this electrical phase restores circulation promptly (Weisfeldt and Becker
2002).

Once the energy reserve is spent, an organized rhythm slows over several
minutes from junctional through idioventricular and agonal rhythms to
asystole, while untreated VF degrades to fine VF and then asystole. At the same
time, cumulative ischemic injury lowers post-resuscitation contractility.
Reversible stunning is documented in cardiac arrest survivors (Laurent 2002),
and AnaSim also tracks permanent injury that ends the session around 11 minutes
after circulation stops.

### Chest compressions

[Chest compressions](../anasim/physiology/resuscitation.py) default to 110/min,
5.5 cm depth, and full chest recoil, and can be varied across rates of 60 to
160/min, depths of 2 to 7 cm, and recoil from 0 to 1. At guideline defaults,
compressions generate roughly a quarter of resting cardiac output when filling
and vascular tone are normal, about a fifth under anesthesia, and very little
after severe hemorrhage, with passive venous filling bypassing heart failure's
flat upper Starling limb. Forward flow and vascular resistance set diastolic
pressure between compressions, and each compression adds a pulse scaled by
filling and depth. Once intrinsic cardiac output overtakes compression output,
hemodynamic compression blending tapers smoothly to zero (porcine pseudo-PEA
transitions in Paradis 2012, Xu 2016, and Marill 2026) while chest-wall motion
still drives ECG artifact. Slow or excessively rapid rates reduce output
(canine 60 vs 120/min in Feneley 1988; 100 to 120/min guideline range in Meaney
2013), and shallow depth lowers output and EtCO₂ (Sheak 2015). Incomplete
recoil, or leaning, leaves residual intrathoracic pressure that raises right
atrial diastolic pressure and lowers forward flow and coronary perfusion
pressure (porcine arrest in Yannopoulos 2005 and Zuercher 2010).

Positive ventilatory intrathoracic pressure, PEEP, and excessive ventilation
rates during CPR similarly impede decompression venous return and reduce
forward flow and perfusion pressure. These penalties draw on porcine and
out-of-hospital cardiac arrest hyperventilation data (Aufderheide 2004),
porcine ventilator auto-triggering (Tan 2017), canine closed-chest PEEP (Ido
1982), and porcine asynchronous IPPV versus CPAP data (Kleinsasser 2002).
Pleural-to-right-atrial diastolic pressure transmission is bounded so right
atrial pressure stays below diastolic arterial pressure and PEEP right-atrial
shifts remain modest, anchored to porcine active compression-decompression CPR
with an inspiratory threshold valve (Voelckel 2001).

Coronary perfusion happens between compressions against venous, left atrial,
and myocardial closing pressures. Myocardial energy recovers when arterial
diastolic pressure exceeds about 25 mmHg, matching the CPR diastolic target in
Meaney 2013 and exceeding the 15 mmHg coronary perfusion pressure threshold for
return of spontaneous circulation in Paradis 1990 once right atrial pressure is
subtracted. In an anesthetized adult, guideline compressions produce roughly
70/25 mmHg and EtCO₂ around 15 to 20 mmHg, keeping VF coarse or converting fine
VF back to coarse VF.

Epinephrine raises arterial diastolic pressure (Kim 2025) and coronary
perfusion pressure (canine CPR in Michael 1984) during compressions, and lowers
EtCO₂ at fixed ventilation (Cantineau 1994b) through higher afterload reducing
forward flow.

Although transient cardiac activity occasionally resumed without intervention
after withdrawal of life support, no patient regained consciousness or survived
(Dhanani 2021). As a teaching calibration, AnaSim requires sustained perfusion
support via chest compressions, capturing pacing, VA ECMO, or unclamped
non-cardioplegic CPB, along with adequate coronary perfusion, viable myocardium, and
correction of severe hypothermia, acidemia, hypoxia, hyperkalemia,
hypermagnesemia, or local anesthetic conduction block before beats return from
primary asystole. Most primary asystole also requires a vasopressor on board.
Reversible conduction-block asystole from local anesthetic toxicity
(extrapolated from rat bupivacaine lipid resuscitation in Hiller 2009),
hyperkalemia, or hypermagnesemia after calcium can restart once the block
clears. Interrupting compressions or losing perfusion resets the recovery
interval.

### Defibrillation, cardioversion, and temporary pacing

Biphasic shock energy is selectable from 20 to 360 J (default 200 J), with
energy- and BMI/impedance-dependent termination curves normalized to 200 J at
normal BMI (Mittal 1999, 2000; Glover 2008; Stec 2011; Schmidt 2020). A first
200 J biphasic shock terminates VF roughly 9 times in 10 (Stiell 2007; Koster
2008), whereas efficacy drops steeply below 100 J for VF and across 70 to
200 J for atrial fibrillation, especially in obesity. Calibrated penalties
further reduce success in fine VF, pulseless VT, or hypoxic arrest, and severe
hypothermia, severe hyperkalemia, and local anesthetic sodium-channel block
sharply lower shock success until treated. Each shock causes energy-scaled
contractile stunning that develops smoothly over seconds and resolves over
several minutes of coronary perfusion, calibrated from internal defibrillator
shocks (Tokano 1998).

After brief VF, successful defibrillation returns directly to sinus rhythm, and
arterial pressure recovers over 5 to 20 seconds, matching post-VF pressure
recovery times (Park 1994) modeled as arterial refilling. After prolonged
arrest, terminating shocks often produce transient post-shock asystole before
escape beats or refibrillation (Pierce 2015). Recovering post-shock bradycardia
returns to sinus rhythm once heart rate improves, while cardiac output remains
limited by energy depletion, post-resuscitation stunning (Laurent 2002), and
cumulative injury. A late shock without CPR therefore leaves PEA or asystole,
and delayed resuscitation leaves persistent post-arrest hypotension.

Synchronized shocks deliver energy on the next R wave, including captured
ventricular paced beats during paced asystole, automatically clear sync mode
after delivery or cancellation, and usually convert atrial fibrillation,
supraventricular tachycardia, and perfusing VT. They do not fire during VF,
uncaptured asystole, cardioplegic arrest, or compression artifact without an
organized R wave. An unsynchronized shock landing near the T-wave peak of an
organized perfusing or captured paced rhythm can trigger VF. This risk peaks
near a calibrated 15% below 100 J biphasic and falls steeply at 200 J and
higher, anchored to clinical clustering below 200 J monophasic and cited canine
vulnerable-period probabilities (Gallagher 2008). Each shock requires a fresh
energy-scaled charge (5 seconds at 200 J) that expires after 60 seconds (ZOLL
2023); compressions can continue while charging, and disarming or changing
energy cancels a charge or pending sync shock.

[Temporary cardiac pacing](../anasim/physiology/pacing.py) supports
transcutaneous ventricular pacing (`VVI`, `VOO`; 0 to 200 mA) and epicardial
single- or dual-chamber pacing (`VVI`, `VOO`, `AAI`, `DDD`, `DOO`; 0 to 25 mA)
from 30 to 180 bpm (Zoll 1985; Hogue 1996). Capture requires output above a
threshold that rises with BMI for transcutaneous pads and with ischemia,
hypoxia, myocardial energy failure, hyperkalemia, local anesthetic
sodium-channel block, hypermagnesemia, hypothermia, and metabolic acid-base
shifts; acid-base shifts draw on canine data (Hughes 1975), while the other
modifiers are simulator calibrations. Core hypothermia also lengthens
myocardial refractory period and lowers maximal 1:1 capture into 2:1 or higher
exit block while pacing spikes still appear on the ECG, extrapolated from
porcine ventricular effective refractory period data (Kudlicka 2015) and
isolated rabbit action-potential duration (Dietrichs 2020).

Pacing does not capture VF, VT, SVT, cardioplegic arrest, or electrically
silent arrest from energy depletion, severe hyperkalemia, local anesthetic
block, or severe hypermagnesemia. Epicardial `AAI` pacing also fails to capture
atrial fibrillation, asystole, hyperkalemic atrial standstill, adenosine AV
block, or severe AV conduction block. Temporary `DDD` pacing lacks automated
mode switching and tracks atrial fibrillation up to an upper tracking rate
(default 130 bpm; Reade 2007). Asynchronous spikes (`VOO`, `DOO`) during
organized intrinsic rhythms carry a rare arrhythmia risk (Crossley 2011) scaled
with ischemia, hypoxia, electrolyte disturbance, or local anesthetic
sodium-channel block, except during 1:1-captured `DOO` overdrive well above a
native sinus rate.

Ventricular-only modes (`VVI`, `VOO`) lose atrial kick and lower stroke volume
relative to AV-synchronous modes (`AAI`, `DDD`, `DOO`), especially at low or
normal filling pressures (Greenberg 1979) and in stiff-ventricle severe aortic
stenosis, without double-counting that loss during atrial fibrillation. When
sinus rhythm persists during ventricular capture, ECG traces show marching
dissociated intrinsic P waves. Demand sensing uses narrow rate hysteresis
(2 to 5 bpm) with smoothed stroke-volume transitions between paced and
intrinsic beats. Fixed-rate capture engages baroreflex vascular regulation, and
without adrenergic drive paced cardiac output flattens above 100 to 120 bpm and
declines at very high rates as diastolic filling shortens (Ross 1965; Tweed
1972). Unsedated transcutaneous pacing adds sympathetic discomfort stress, and
ventricular capture blanks automated ST analysis.

### Ventricular arrhythmias

[Ventricular arrhythmias](../anasim/physiology/arrhythmia.py) (VT or VF) can be
triggered in a beating heart by severe ischemia, hypoxia, hyperkalemia,
hypokalemia, severe hypocalcemia, hypomagnesemia, or deep hypothermia, while
therapeutic magnesium stabilizes excitability. Hypokalemic triggering begins
below 3.2 mmol/L K⁺, calibrated between acute-MI VF thresholds at 3.5 mmol/L or
below (Nordrehaug 1985) and below 3.0 mmol/L (Goyal 2012). Hypocalcemic
triggering begins below a calibrated 0.75 mmol/L ionized Ca²⁺, anchored to
citrate-apheresis QTc prolongation (Laspina 2002). After a successful shock for
VF or pulseless VT, arrhythmia frequently recurs within 2 minutes (van Alem
2003; Koster 2008), driven by persistent ischemia or hypoxia.

Amiodarone and lidocaine convert sustained perfusing VT over tens of minutes
when potassium is not severely elevated, with amiodarone converting more
reliably (Scheinman 1995; Somberg 2002). In VF, both drugs reduced subsequent
shock needs and improved survival to admission in Kudenchuk 2016, modeled as
higher defibrillation success once CPR circulates them, though neither prevents
rearrest alone (Salcido 2018).

## Local anesthetic toxicity and methemoglobinemia

In awake patients, [local anesthetic systemic
toxicity](../anasim/physiology/toxicity.py) (LAST) progresses from prodromal
CNS symptoms, sympathetic stimulation, and seizures to CNS depression, apnea,
myocardial depression, QRS widening, ventricular arrhythmias, and cardiac
arrest (Foldes 1960; Jorfeldt 1968; Gitman and Barrington 2018). Two-site human
serum binding to saturable high-affinity alpha-1-acid glycoprotein and
low-affinity albumin, combined with Henderson-Hasselbalch protonation shifts,
raises unbound drug in acidemia, hypoalbuminemia, and low alpha-1-acid
glycoprotein (McNamara 1981; Coyle 1984; Denson 1984; Mazoit 1996; Taheri
2003), while hyperkalemia and hypoxemia intensify cardiac sodium-channel block.

Bupivacaine has a narrow cardiovascular-to-CNS margin with slow diastolic
sodium-channel recovery that intensifies block at faster heart rates, whereas
ropivacaine keeps a wider arrhythmia margin. This potency split draws on human
volunteer data (Knudsen 1997), guinea-pig papillary muscle (Clarkson and
Hondeghem 1985), conscious dogs (Feldman 1989), and a porcine intracoronary
study (Reiz 1989). Across gestation, pregnancy lowers maternal alpha-1-acid
glycoprotein toward a calibrated 0.75x nonpregnant baseline at term, between
0.42x (Wulf 1991) and 0.85x (Dallmann 2017). The resulting rise in unbound drug
shifts both CNS and cardiac LAST sensitivity conservatively across bupivacaine,
ropivacaine, and lidocaine without adding a separate cardiotoxicity multiplier
(ovine data in Morishima 1985 and Santos 1995; ASRA guidance in Neal 2018). Low
cardiac output slows lidocaine distribution and hepatic clearance while renal
failure leaves parent-drug disposition unchanged (Stenson 1971; Thomson 1973).
A 2 g 1-hour lidocaine infusion in HFrEF produces hypotension and coma in sinus
rhythm without arrest, matching the post-infusion concentration in Armstrong
1988 though linear clearance eliminates drug faster.

Midazolam, remimazolam, propofol, etomidate, sevoflurane, and nitrous oxide
suppress LAST seizures and their sympathetic surge; flumazenil removes
benzodiazepine protection and unmasks seizures (Klotz and Kanto 1988, extended
to LAST). Neuromuscular blockers mask convulsions without halting cerebral
seizure activity.

Intravenous 20% lipid emulsion rescue scales with local anesthetic
lipophilicity, strongest for bupivacaine, intermediate for ropivacaine, and
smallest for lidocaine. It also partitions co-administered lipophilic drugs,
including amiodarone, fentanyl, and by model extrapolation propofol,
midazolam, remimazolam, dexmedetomidine, and nicardipine, based on human-serum
regression data (French 2011). Partitioning
draws on in vitro binding (Mazoit 2009), isolated rat hearts (Zausig 2009),
volunteer PK (Litonius 2012a; Heinonen 2015; levobupivacaine and ropivacaine in
Dureau 2016), isolated rat heart bupivacaine washout (Weinberg 2006), and PBPK
shuttle analysis (Kuo and Akpa 2013). Because acidemia
reduces both lipid affinity (Mazoit 2009) and alpha-1-acid glycoprotein
binding, net whole-serum lipid extraction stays preserved in acidemia (Ruan
2012; Kuo and Akpa 2013, extended to ropivacaine) while the unbound local
anesthetic fraction rises.

Direct cardiotonic recovery, anchored to rat bupivacaine data (Fettiplace
2014), strengthens once sodium-channel block drops below complete paralysis
(Neal 2018). A direct peripheral vascular-tone effect also elevates SVR and
restores MAP ahead of slower cardiac-index recovery during tissue bupivacaine
washout, drawing on porcine bupivacaine rescue (SVR and MAP recovery in
Heinonen 2017; transient 10-to-15-minute MAP elevation without overall recovery
advantage in Litonius 2012b) and rat PBPK/PD modeling (Fettiplace 2014); in
AnaSim, high-dose epinephrine or vasopressin LAST harm attenuates both lipid
recovery pathways. Cumulative doses are hard-capped at 12 mL/kg
fat-free-mass-scaled weight in both the simulation engine, which truncates
boluses and stops active infusions, and the session interface (Neal 2021).
Small rescue epinephrine boluses of 1 mcg/kg or less are tolerated, whereas
high-dose epinephrine at 10 mcg/kg or more and vasopressin impair resuscitation
and are avoided in LAST (Neal 2018, 2021). These penalties draw on rat
resuscitation studies showing high-dose epinephrine impairing lipid rescue
(Hiller 2009) and vasopressin yielding worse cardiac recovery than lipid in
bupivacaine arrest (Di Gregorio 2009). Sodium bicarbonate attenuates
sodium-channel conduction block, calibrated conservatively from porcine QRS
recovery (Zaballos 2019), without substituting for lipid emulsion in reversing
myocardial depression.

[Methemoglobinemia](../anasim/physiology/methemoglobin.py) models oxidative
ferric-heme formation from benzocaine, prilocaine, or lidocaine, including a
mucosal and tissue rebound depot extended from benzocaine (Guay 2009) to
prilocaine. Oxidized hemoglobin cuts oxygen-carrying capacity at constant
dissolved PO₂ and shifts the remaining oxyhemoglobin curve leftward, impairing
tissue unloading while PaO₂ stays normal on supplemental oxygen. Two-wavelength
pulse oximetry applies canine optical bias (Barker 1989) so SpO₂ plateaus near
85% at high MetHb while fractional SaO₂ on blood gas falls linearly.

Intravenous methylene blue uses a calibrated two-compartment PK model anchored
to volunteer and septic-shock kinetics (Peter 2000; Kirov 2001) with 1 to
2 mg/kg clinical dosing (Guay 2009). Modeled on clinical pulse-oximeter dye
interference (Kessler 1986; Rong 2019), each bolus commits its optical dye load
directly to the arterial pool without changing true arterial saturation.
Displayed SpO₂ therefore nadirs near 20 seconds awake, or around 28 seconds
under vasoconstricted TIVA, and recovers over roughly 6 to 7 minutes. Methylene
blue then accelerates NADPH-methemoglobin reductase clearance, converting MetHb
back to deoxyhemoglobin while conserving blood oxygen across pulmonary,
arterial, and venous pools.

Methylene blue is bolus-only, and the session interface blocks additional
boluses above the 7 mg/kg total-body-weight clinical ceiling (Guay 2009). In
the engine, doses above 7 mg/kg trigger modest, reversible paradoxical oxidation
while NADPH-reductase activity tapers along a simulator calibration to a 35%
floor across 7.0 to 8.5 mg/kg. This bounded response reflects modest reversible
adult methemoglobinemia at ~4.8 mg/kg (Whitwam 1979), clinical toxicity
thresholds near 7 mg/kg (Clifton and Leikin 2003), and infant overdose reports
of prolonged dye cyanosis and delayed hemolysis without methemoglobinemia
(Goluboff and Wheaton 1961). Methylene blue also lowers propofol hypnotic EC₅₀
toward a 38% asymptotic cap, calibrated from ~50% lower propofol doses and
~31 to 33% lower predicted maintenance Ce at 5 mg/kg (Licker 2008). In
catecholamine-refractory septic, anaphylactic, and post-CPB vasoplegia, it
restores vascular tone on top of a calibrated 10% non-vasoplegic floor (Kirov
2001; Leyh 2003; Levin 2004). It also partially antagonizes nitroglycerin's
soluble-guanylate-cyclase vasodilation, HPV blunting, epicardial dilation, and
ICP rise without altering tolerance, calibrated conservatively from bovine
coronary artery inhibition (Gruetter 1981).

## Fluids

### Volume kinetics

Balanced crystalloids (lactated Ringer's and Plasma-Lyte) and 0.9% saline
distribute between plasma and the interstitium (Hahn 2017). Distribution slows
during hypotension relative to resting MAP, keeping crystalloid intravascular
longer after induction (Ewaldsson and Hahn 2001; Hahn 2021). Hypovolemia
suppresses renal crystalloid elimination (Drobin and Hahn 1999), while baseline
elimination tracks absolute arterial pressure (Hahn 2017). Normovolemic
vasopressor pressure rises preserve MAP-driven crystalloid diuresis, based on
ovine (Vane 2004) and human data (Li 2012), with only a mild baseline trim at
high SVR; high venous pressure during low-flow or arrest states continues to
drive extravasation. Urine output depends on MAP, cardiac output, blood volume,
renal vasoconstriction, age, and renal function, with hypervolemic diuresis at
high blood volumes. Dexmedetomidine adds concentration-dependent hypotonic
aquaresis through central ADH suppression, attenuated by exogenous
vasopressin, hypovolemia, renal impairment, and anoxic brainstem failure
(Jalonen 1997; Leino 2011; Balkanay 2015; canine vasopressin suppression in
Villela 2005). Under anesthesia, lactated Ringer's 150-minute excretion is
calibrated near 8%, anchored to acetated Ringer's medians of 11% under
isoflurane and 7% under propofol (Ewaldsson and Hahn 2005), whereas 0.9% saline
excretes more slowly, matching Hartmann's versus saline comparisons (Reid 2003).

Dextrose solutions (D5W, D10W, and D50W) shift free water into cells as glucose
is metabolized, expanding plasma less durably than crystalloid while
accelerating renal water clearance. These kinetics extend 2.5% and 5% glucose
studies (Sjöstrand 2001; Sjöstrand and Hahn 2004) to D10W and D50W, while
anesthetic hypotension still blunts diuresis. A larger fraction of 5% albumin
remains intravascular initially, and a quarter of infused lipid emulsion volume
stays in plasma.

Fluid also leaves the circulation through capillary leak into a third-space
compartment that returns fluid slowly when blood volume falls. Conversely,
general-anesthesia hypotension recruits reversible protein-free interstitial
water into unstressed venous capacitance (see
[Preload and heart rate](#preload-and-heart-rate)), diluting hemoglobin and
plasma albumin without expanding stressed volume, coagulation dilution volumes,
PK central volumes, or the central calcium mixing pool. Anaphylaxis
drives rapid plasma leak while keeping red cells intravascular, raising
hemoglobin toward a calibrated 40% extravasation cap (up to 35% within 10
minutes in Fisher 1986); epinephrine gently damps ongoing leak, and stopping the
trigger slows it further.

Transfused packed red cells track donor red-cell volume and hemoglobin
separately from their protein-free supernatant, which follows crystalloid
kinetics. Fresh frozen plasma (FFP), platelets, and cryoprecipitate retain a
larger intravascular fraction alongside donor albumin and restore hemostatic
factors in the [coagulation model](../anasim/physiology/coagulation.py). High
left atrial pressure increases extravascular lung water, shunt, and lung
stiffness, with hypoalbuminemia and inflammatory permeability lowering the
edema threshold in sepsis or anaphylaxis.

### Electrolytes and fluid composition

[Fluid balance](../anasim/physiology/fluid_balance.py) tracks sodium,
potassium, chloride, calcium, magnesium, and phosphate in one extracellular
compartment, and albumin separately in plasma and the interstitium. Excess
adipose tissue adds less water per kilogram than lean mass (Waki 1991, applied
above BMI 25), and baseline metabolic acid and buffer loads scale with lean
mass. Osmotic water shifts equalize extracellular and intracellular tonicity
(including glucose) while Starling refill tracks interstitial volume during
osmotic diuresis, so hyperglycemia lowers plasma sodium by 1.6 to 1.8 mmol/L
per 100 mg/dL glucose rise (matching the sub-400 mg/dL slope in Hillier 1999).
Free water from lactated Ringer's, dextrose solutions, and lipid emulsion
distributes across total body water.

Each fluid contributes ions, albumin, and buffer base by its strong ion
difference: large 0.9% saline volumes cause hyperchloremic metabolic acidosis,
whereas balanced crystalloids do not (Scheingraber 1999; Hadimioglu 2008;
Chowdhury 2012). Rapid crystalloid loads and CPB primes equilibrate strong ions
from an acute central volume into full extracellular fluid over several minutes
while albumin dilutes faster in plasma (Liskaser 2000, 2009). RBC-containing
transfusions and blood-primed CPB circuits enter that central mixing pool at a
calibrated 0.30 times the crystalloid disequilibrium gain to capture transient
central hyperkalemia during rapid stored-blood administration. Plasma-Lyte
A/148 is calcium-free and buffered with acetate and gluconate (Chowdhury 2012).
Its acetate alkalinizes blood through hepatic and extrahepatic oxidation that
holds in liver disease but slows in severe hypoperfusion, anchored to canine
shock data (Kveim and Nesbakken 1979). Its gluconate clears slowly, binds
ionized calcium weakly, and is excreted mostly unchanged in urine, so only a
small slowly metabolized fraction generates base (Davies 2011; Weinberg 2015,
2018; Chaussard 2020).

Stored packed red cells use a fixed Day 21 SAGM supernatant (Rabcuka 2025 Table
3), delivering potassium, lactate, glucose, and acid loads during massive
transfusion (Smith 2008). FFP, platelets, and cryoprecipitate carry high
citrate loads near 20 mmol/L, extended from FFP and platelet data (Dzik and
Kirkley 1988) to cryoprecipitate, driving deeper hypocalcemia during balanced
resuscitation (Giancarelli 2016). Hepatic metabolism of citrate (Kahn 1979;
Kramer 2003) and exogenous lactate returns base over time; cirrhosis and
hypothermia impair citrate clearance (Ludbrook and Wynn 1958; Kramer 2003), and
clearance halts when oxygen delivery fails.

Potassium exchanges with a large intracellular pool over minutes. Mineral
metabolic acidemia shifts potassium into plasma much more strongly than acute
respiratory acidemia, whereas lactic acidemia causes negligible direct shift.
Mixed metabolic acidemia partitions mineral and organic loads in standard base
excess space so lactic acid neither masks mineral hyperkalemia nor drives
potassium efflux (Orringer 1977; canine data in Oster 1978; Adrogué and Madias
1981). Acute exogenous potassium loads assimilate slowly with blunted
extrarenal disposal in ESRD, extending oral KCl data (Allon 1993) to IV and
transfusion loads.

Alkalemia, epinephrine, and systemic inhaled albuterol spillover (Duarte 1996)
shift potassium into cells via beta-2 receptors on a shared saturating
Na⁺/K⁺-ATPase ceiling antagonized by beta-2 blockade (Lipworth 1989). ESRD
attenuates epinephrine's hypokalemic shift by up to a calibrated 50% through
enhanced alpha-adrenergic K⁺ efflux (Allon and Shanklin 1991), whereas
selective beta-2 albuterol preserves potassium uptake in ESRD (Allon and
Copkney 1990). Insulin shifts potassium into cells even in ESRD (Alvestrand
1984; Allon and Copkney 1990), succinylcholine releases skeletal-muscle
potassium (Martyn and Richtsfeld 2006), and malignant hyperthermia or severe
hypoxia releases cumulative cellular potassium that clears slowly over hours.
Mild-to-moderate hypothermia shifts potassium reversibly into cells on an
ATP-gated 50-minute time constant at roughly 0.22 mmol/L per °C down to 29 °C,
tapering away below 22 °C during deep hypothermia. Because total body potassium
is conserved, aggressive potassium replacement during cooling causes rebound
hyperkalemia on rewarming (Koht 1983; Mirzoyev 2010; Langdon and Kingsley
1964).

Intravenous 8.4% sodium bicarbonate (1 mEq/mL, 2,000 mOsm/L) enters blood and
extracellular buffers with exact strong-ion and total-carbon stoichiometry
(Singer 1955; Cooper 1990; Mark 1993). Under fixed ventilation, buffering
raises PaCO₂ and EtCO₂ rapidly (Cooper 1990; Mark 1993), while apnea traps
generated CO₂. Rising pH lowers ionized calcium via albumin binding (Thode
1983; Cooper 1990), and hyperosmolarity draws cellular water into extracellular
fluid. Correcting mineral metabolic acidemia lowers potassium, whereas in
non-acidemic ESRD bicarbonate has minimal short-term potassium effect compared
with insulin (Blumberg 1988). Rapid hypertonic pushes cause brief vasodilation
lasting under 2 minutes that disappears on slow infusions, anchored to canine
(Huseby and Gumprecht 1981) and porcine data (Zaballos 2019). Severe alkalemia
above pH 7.50 directly lowers SVR, calibrated to halothane volunteers (Kaplan
1975).

Ionized calcium depends on albumin, citrate, gluconate, and 37 °C pH (Thode
1983; Bolan 2001), so dilution and citrated transfusion lower it without
shifting in hypothermia. Once transfusion stops, ionized calcium rebounds
partially as citrate clears metabolically (Kahn 1979) while dilutional loss
persists. IV calcium chloride clears with circulation, 75% via the kidneys, and
waits for flow during arrest. Anchored to a 10-minute cesarean infusion (Ansari
2025), a 1 g dose raises ionized calcium by about 0.4 mmol/L, and
redistribution and clearance halve that peak rise by roughly 30 minutes. Shed
blood removes calcium, and endogenous stores do not replace session losses
(Bolan 2001).

Electroneutral IV magnesium sulfate (4.057 mmol Mg²⁺/g) uses a two-compartment
renal model anchored to obstetric and preeclampsia PK (Lu and Nightingale 2000;
Brookfield 2016; Du 2019), reflecting gestational hyperfiltration and
accumulating in oliguria or CKD without changing strong ion difference.
Therapeutic levels potentiate nondepolarizing neuromuscular block. Higher
concentrations cause progressive toxicity antagonized by IV calcium chloride,
calibrated against clinical milestones in Lu and Nightingale 2000 of
respiratory paralysis at 5 to 6.5 mmol/L, conduction changes above 7.5 mmol/L,
and arrest above 12.5 mmol/L. In AnaSim, calcium-antagonized effective
magnesium causes vasodilation above 1.2 mmol/L, myocardial depression above 3.5
mmol/L, and presynaptic muscle weakness above 3.8 mmol/L that progresses to
respiratory paralysis across 5.0 to 6.8 mmol/L. Conduction block begins above
5.5 mmol/L, P waves fade above 9.4 mmol/L, and asystole occurs above 12.5
mmol/L.

During zero-flow cardiac arrest, arterial blood gases, glucose, hemoglobin,
electrolytes, and lactate remain isolated from peripheral venous and fluid
changes until circulation resumes.

### Renal acid-base handling

When urine output and renal perfusion allow, the kidneys excrete daily fixed
acid, excrete excess sodium and bicarbonate during volume expansion and
alkalemia, and gradually compensate for sustained hypercapnia (González 2018)
or hypocapnia (Krapf 1991). Chloride moves opposite to bicarbonate while
urinary sodium tracks strong-ion balance and volume load (Reid 2003; Chowdhury
2012); surgical ADH surges are unmodeled (Philbin and Coggins 1978).

### Loop diuretics (furosemide)

Furosemide uses a two-compartment IV model (mcg/mL) with 70% active proximal
tubular secretion driven by creatinine clearance and 30% age-preserved
non-renal clearance (Beermann 1977; Andreasen 1983; Kerremans 1983; Mühlberg
1986; Van Wart 2014). Diuresis tracks lagged luminal excretion rate, with
blunted output in CKD, heart failure, and hypovolemic tolerance (Brater 1981,
1986, 1998; Hammarlund 1985; Chawla 2013), excreting nearly iso-osmotic urine
rich in Na⁺, K⁺, Ca²⁺, Mg²⁺, and Cl⁻ to produce hypokalemia and hypochloremic
contraction alkalosis. Rising oncotic pressure drives Starling refill that
shifts most euvolemic loss onto interstitial fluid after the first hour
(Schuster 1984; Perhonen 2001; Zdolsek 2012; Noddeland 2025) and preferentially
mobilizes edema in heart failure (Marenzi 2001; Miller 2021; Aronson 2022). An
earlier prostaglandin-mediated venodilation effect unloads LAP ahead of peak
diuresis (Dikshit 1973; Pickkers 1997; Jhund 2000) and accelerates
extravascular lung-water clearance in pulmonary edema (Biddle and Yu 1979;
Schuster 1984; canine EVLW clearance in Wickerts 1991).

## Glucose, insulin, and dextrose

[Glucose homeostasis](../anasim/physiology/glucose.py) shares one conserved
extracellular glucose pool across dextrose infusions, packed red cells (Rabcuka
2025), hemorrhage, osmotic water shifts, and metabolic fluxes. Exogenous IV
regular insulin adapts the human three-compartment porcine-insulin model of
Sherwin 1974 to lean body mass (Polonsky 1988) and pregnancy (Catalano 1998).
Clearance uses a calibrated 55% hepatic, 27% renal, and 18% peripheral split
informed by Rabkin 1970 and Letiexhe 1993, and slows with low cardiac output
and hypothermia.

Endogenous and exogenous insulin act through a fast hepatic pool suppressing
endogenous glucose production (EGP) and a slower interstitial pool driving
peripheral disposal (Sherwin 1974; Rizza 1981). Type 2 diabetes, obesity,
uremia, cirrhosis, and late pregnancy reduce peripheral disposal (Kolterman
1981; Alvestrand 1984; Letiexhe 1993); late pregnancy ramps down to −55%
disposal at term with compensatory hyperinsulinemia (Catalano 1991, 1992),
while insulin-mediated potassium uptake remains intact in uremia (Alvestrand
1984). Insulin lowers plasma potassium in proportion to concentration, dropping
it by 0.65 to 0.83 mmol/L after 10 U with dextrose, about 0.50 mmol/L from
dextrose-triggered endogenous insulin, and about 1 mmol/L during sustained
clamps (Alvestrand 1984; Allon and Copkney 1990; Chothia 2014). Hyperglycemia
above the renal threshold drives urine-flow-dependent glycosuria and osmotic
diuresis, with a higher threshold in type 2 diabetes (DeFronzo 2013); in
non-diabetic patients, the resting setpoint caps at 180 mg/dL so acute severe
preoperative hyperglycemia drifts back down.

Below 68 mg/dL, counterregulatory glucagon and endogenous epinephrine restore
hepatic and renal EGP and limit peripheral uptake (Rizza 1979; Mitrakou 1991;
Meyer 1999), though massive insulin overdoses override this defense. Severe
renal impairment reduces the renal gluconeogenesis reserve, blunting both basal
EGP and epinephrine-driven counterregulatory recovery (Meyer 1999; Woerle
2003). Exogenous epinephrine raises glucose through glycogenolysis, reduced
peripheral clearance, and blunted glucose-stimulated insulin secretion (Porte
1966; Clutter 1980), along with calibrated suppression of basal insulin
secretion during high-dose epinephrine and non-septic shock. Systemic inhaled
albuterol spillover also drives beta-2-mediated hepatic glycogenolysis and mild
pancreatic insulin stimulation (Allon and Copkney 1990), both antagonized by
beta-2 blockade. Epinephrine's glycemic response is blunted in older adults
(Marker 1998), and general anesthesia attenuates the cardiovascular response to
hypoglycemic epinephrine surges.

General anesthesia reduces obligate CNS glucose uptake by up to 30% alongside
cerebral metabolic suppression (Kaisti 2003), matching the 24 to 29%
intraoperative clearance drop reported in Schricker 2001, 2004 and Lattermann
2002. It also lowers basal hepatic EGP by up to 20%, keeping unstimulated
anesthesia near baseline glycemia; this extends isoflurane and propofol data
(Diltoer and Camu 1988; Cok 2011) to sevoflurane, while sevoflurane also blunts
glucose-stimulated insulin secretion (Tanaka 2005). Surgical stimulation raises
EGP over a 12-minute time constant and blunts hepatic suppression during
dextrose infusion (Schricker 2004). Site-matched neuraxial blockade reduces the
surgical EGP increment by up to a calibrated 85%, anchored to perioperative
epidural EGP attenuation in Lattermann 2002. Opioid concentrations above a
calibrated 2.5 ng/mL remifentanil equivalent attenuate surgical EGP further
relative to the low-dose remifentanil surgical baseline in Schricker 2001.
Sepsis doubles basal EGP with insulin resistance (Revelly 2005). Hypothermia
lowers basal insulin secretion below 35 °C and progressively suppresses
glucose-stimulated insulin secretion below 33 °C. Cardiopulmonary bypass
induces peripheral insulin resistance (normothermic CPB in Kuntschen 1985), and
hypothermic CPB below 33 °C further suppresses hepatic EGP before triggering
rebound hyperinsulinemia and a glycogenolytic EGP surge above 31.5 °C on
rewarming (Kuntschen 1986; Lehot 1992).

Below a calibrated 42 mg/dL threshold, severe hypoglycemia causes reversible
neuroglycopenic cortical slowing and unresponsiveness, extending EEG slowing
near 36 mg/dL (Pramming 1988) and cognitive dysfunction near 43 to 49 mg/dL
(Mitrakou 1991) to BIS. Both D10W (10 g) and D50W (25 g) reverse
neuroglycopenia over minutes, with smaller glycemic overshoot after D10W (Moore
and Woollard 2005).

## Respiratory control

[Ventilatory control](../anasim/physiology/respiration.py) integrates
anesthetic effects, CO₂ feedback, hypoxic drive, and respiratory muscle
strength.

Propofol lowers tidal volume and blunts the hypercapnic slope while keeping
resting rate steady during sedation before deep-bolus slowing (Goodman 1987;
Blouin 1991). Opioids slow resting breathing rate and flatten the CO₂ slope
(Olofsen 2010), while awake remifentanil boluses drop tidal volume before rate
(Babenco 2000; age-dependent room-air desaturation in Egan 2004). Fentanyl adds
a calibrated respiratory lag and potency shift beyond its EEG effect site
(Naguib 2005; Yassen 2007a; Gelberg 2012). Under sevoflurane, opioids blunt
volatile tachypnea and lengthen expiration so tidal volume rises slightly as
minute ventilation falls, extending fentanyl data (Ferguson and Drummond 2006)
to remifentanil. Sub-anesthetic propofol (Olofsen 2010), sevoflurane (anchored
to alfentanil in Dahan 2001), and the benzodiazepines midazolam and remimazolam
(Oh 2024) shift the hypercapnic opioid C₅₀ leftward synergistically.
Benzodiazepines also add modest respiratory synergy with hypnotics, whereas
hypoxic ventilatory depression remains additive (Dahan 2001).

Sevoflurane causes rapid shallow breathing at surgical concentrations (Doi and
Ikeda 1987) and apnea near 2 MAC. Etomidate blunts hypercapnic slope while
preserving resting ventilation better than methohexital (Choi 1985) or
propofol, and ketamine shifts the CO₂ curve slightly (Bourke 1987) with brief
drive depression on rapid high-dose boluses. Dexmedetomidine preserves rhythmic
spontaneous breathing without central apnea while mildly raising PaCO₂ and
blunting hypercapnic slope (Belleville 1992; Ebert 2000; Hsu 2004), yet
depresses hypoxic drive like propofol (Lodenius 2016) and causes CPAP-reversible
pharyngeal collapse (Lodenius 2019). Under anesthesia, the apneic threshold
shifts with the drug-elevated resting PaCO₂ (Hickey 1971) as wakefulness drive
washes out over a 12-second time constant (Rolly and Versichelen 1985; Taylor
1986; Goodman 1987; Blouin 1991).

For morphine and hydromorphone, respiratory rate is modeled separately from
overall ventilatory drive (Olofsen 2026) combined with Bouillon's nonlinear CO₂
curve (Bouillon 2004b), sharing the leftward hypercapnic hypnotic-opioid shift
while keeping hypoxic depression additive. Overdose concentrations flatten CO₂
sensitivity and cause apnea on room air. Hypothermia holds resting spontaneous
ventilation steady from 37 down to 35 °C, then scales it downward with
metabolic demand below 35 °C to a 0.45 floor. Below 31 °C, additional medullary
depression lowers respiratory rate and alveolar ventilation together by up to
35% at 25 °C while leaving tidal volume unchanged.

Hypoxic ventilatory drive fades during sustained hypoxia and recovers up to
four times faster under hyperoxia than room air, reaching full 4-fold
acceleration at PaO₂ 300 mmHg or above with intermediate acceleration at lower
hyperoxic PaO₂. The 4-fold speedup matches the recovery acceleration observed
on FiO₂ 0.30 in Easton 1988. Low-dose propofol (Blouin 1993; Nieuwenhuijs
2000), sevoflurane (Sarton 1996), analgesic morphine (Weil 1975; Dahan 1998),
and fentanyl-midazolam sedation (Bailey 1990) steeply depress hypoxic drive.
Extending sub-anesthetic and surgical halothane data (Knill and Gelb 1978),
surgical sevoflurane, propofol, and high-dose opioids abolish hypoxic drive
while CO₂ drive persists. Nitrous oxide causes modest attenuation at 0.1 to 0.2
MAC, balancing Knill and Clement 1982 against Dahan and Ward 1994, and steeper
depression from 0.3 to 0.5 MAC upward (Yacoub 1976).

Competitive antagonism by IV naloxone restores ventilation and consciousness
rapidly, with receptor affinity calibrated between fentanyl-overdose receptor
modeling (Moss 2020) and human buprenorphine-reversal kinetics (Yassen 2007b),
and clinical reversal anchored to intramuscular and intranasal fentanyl-apnea
data (van Lemmen 2025) alongside Yassen 2007b. Abrupt reversal of high opioid
occupancy triggers a sympathetic surge, and renarcotization can follow as
short-lived naloxone clears faster than long-acting opioids (Ngai 1976;
Yassen 2007b; Dowling 2008).
Flumazenil competitively antagonizes midazolam and remimazolam hypnosis and
seizure protection (Roncari 1986; Klotz and Kanto 1988; Masui 2023; Oh 2023;
Li 2026), permitting resedation. Rapid high-dose fentanyl or remifentanil
boluses can trigger supraspinal chest-wall rigidity and glottic closure,
extended from alfentanil (Benthuysen 1986) and sufentanil (Bennett 1997) and
reversed by neuromuscular block or naloxone. Acute hypoxic sensitivity declines
markedly with age while CO₂ sensitivity declines modestly (Peterson 1981;
Poulin 1993; García-Río 2007; Lhuissier 2012), and rate expansion scales
relative to a 12/min reference so tidal volume recruits ahead of extreme
tachypnea (Hey 1966).

Metabolic acidosis lowers the PaCO₂ setpoint over minutes, and metabolic
alkalosis raises it by roughly 0.7 mmHg per mmol/L excess base chiefly through
smaller tidal volume (chronic alkalosis in Javaheri 1982), still limited by
anesthetics and opioids. Somatic surgical stimulation adds tonic ventilatory
drive and shifts the CO₂ response and apneic threshold leftward, anchored to
surgical isoflurane (Eger 1972), experimental pain with morphine (Borgbjerg
1996), and cutaneous pain under sevoflurane (Sarton 1997). Opioids, deep
volatile anesthesia, and site-matched neuraxial block blunt this drive.

During upper-airway obstruction, inspiratory effort continues against
restricted airflow; passive pharyngeal collapse partially releases on
expiration like a Starling resistor (Eastwood 2005; Hillman 2009) and is
reduced in lateral (Isono 2002), prone, and sitting positions. Acute
inspiratory loads trigger saturating load compensation and longer inspiratory
duty cycles that preserve tidal volume during mild-to-moderate obstruction
before dropping steeply under severe collapse (Im Hof 1986; Hoshino 2009),
without prolonging inspiration during distal bronchospasm.

[Respiratory muscles fatigue](../anasim/physiology/fatigue.py) when sustained
inspiratory load exceeds a safe fraction of available strength. Maximal
inspiratory pressure scales with age and sex (García-Río 2007; Evans and
Whitelaw 2009; Lista-Paz 2023) with a conservative reduction in HFrEF (Hughes
1999). Neural demand is compared against surviving muscle capacity (including
residual neuromuscular block), endurance falls steeply at higher loads
(Bellemare and Grassino 1982), and inadequate oxygen delivery accelerates
fatigue. Fatigue lowers spontaneous tidal volume, while pressure support and
mandatory breaths unload the muscles (Leung 1997). High-frequency fatigue
recovers within minutes (Aubier 1981; Rohrbach 2003), whereas low-frequency
contractile depression shows partial early recovery over an hour and takes up
to 24 hours to resolve after prolonged heavy loading (Laghi 1995; Travaline
1997).

## Gas exchange and blood chemistry

### Oxygenation

Ventilation exchanges gas with alveolar stores that govern preoxygenation,
apneic desaturation, changes during blood loss, and circuit oxygen uptake.
Shunt mixes venous and capillary blood by total oxygen content
(hemoglobin-bound and dissolved). Poorly ventilated low-V/Q units lower PaO₂
strongly at low FiO₂ and minimally at high FiO₂; awake age- and BMI-dependent
dispersion splits across moderate-V/Q and low-V/Q compartments to match the
normal room-air A-a gradient (Crapo 1999; Santesson 1976; Hedenstierna 2020)
without over-depressing PaO₂ under supplemental oxygen. COPD (Wagner 1977) and
acute bronchospasm (Ballester 1989) add low-V/Q mismatch and parallel alveolar
dead space. In acute bronchospasm, hyperoxia releases hypoxic pulmonary
vasoconstriction (Ballester 1989; Rodríguez-Roisin 1989), adds alveolar dead
space, and develops absorption shunt behind severely obstructed airways
(Rodríguez-Roisin 1989). That shunt clears slowly on FiO₂ reduction alone
(Rothen 1995) and faster after bronchodilation or recruitment, whereas
intermittent brief hyperoxia in stable COPD adds hyperoxic HPV-release alveolar
dead space (Aubier 1980; Sassoon 1987; Robinson 2000) without significantly
raising overall shunt (Elliott 2020). Supplemental oxygen can raise PaCO₂ in
acute COPD and bronchospasm through hypoventilation, V/Q redistribution
(DeGaute 1981; Robinson 2000), and Haldane displacement (Dash 2016; O'Neill and
Robbins 2017). High PEEP can also overdistend aerated units and widen the
PaCO₂-to-EtCO₂ gradient.

In unconscious patients, anesthesia adds small basal low-V/Q dispersion (~0.5%)
and dependent airway closure that rises with age above 30 (Gunnarsson 1991) and
BMI across overweight and obese ranges (Santesson 1976; Rothen 1998; Bluth
2019; Hedenstierna 2020), attenuated when COPD hyperinflation offsets obesity's
FRC loss (Ora 2009). Supine female FRC applies a calibrated 0.85 sex factor
alongside Devine predicted-body-weight scaling, matching the ~1.8 to 1.9 L
supine female FRC in Edmark 2003. Volatile anesthetics blunt hypoxic pulmonary
vasoconstriction steeply above 1.5 MAC across flooded, bronchospastic, or
additional parenchymal shunt while leaving basal induction atelectasis
unchanged across all MAC levels (isoflurane in Kellow 1995; Beck 2001;
Pruszkowski 2007; Lumb and Slinger 2015; Hedenstierna 2020). Direct IV
vasodilators (nitroglycerin, nicardipine, and clevidipine) also inhibit HPV and
amplify basal atelectatic, closure-absorption, and hyperoxic absorption shunt.
Both milrinone and direct IV vasodilators apply calibrated HPV blunting across
flooded, bronchospastic, and additional parenchymal shunt. The opening-PEEP
threshold starts at 6.0 cmH₂O and rises by a calibrated 0.45 cmH₂O per BMI unit
above 25 kg/m², anchored to closing-pressure guidance (Hedenstierna and
McCarthy 1980; Bergman and Tien 1983; Hedenstierna and Edmark 2015). PPV at
ZEEP retains a calibrated small intrinsic end-expiratory pressure near 1.8
cmH₂O that tapers away by PEEP 5 (ventilator intrinsic PEEP at ZEEP in
Weingarten 2010), so older adults oxygenate worse without PEEP.

Conducting dead space is 2.2 mL/kg predicted body weight on room air or
facemask. On a secured airway (ETT, SGA, or eFONA), it drops to about 1.1 mL/kg
intrathoracic volume (Nunn 1959; Nunn and Hill 1960) plus 75 mL of fixed adult
apparatus dead space anchored to ICU HME/HMEF measurements (Le Bourdellès 1996;
Prat 2003; Morán 2006), synchronized with capnography. Anesthetized PPV adds
calibrated age-dependent parallel alveolar dead space from 6% to 26% (Nunn and
Hill 1960; Fletcher and Jonson 1984; Maisch 2008), which widens the
PaCO₂-to-EtCO₂ gradient. It also adds calibrated sequential Phase III alveolar
dead space scaling with alveolar tidal volume up to 14% (Fletcher 1981;
Fletcher and Jonson 1984), because mean expired alveolar PCO₂ lies below peak
end-tidal PCO₂ without diluting EtCO₂ or end-tidal volatile fractions. On the
capnogram, alveolar dead space persists across spontaneous breaths and
ventilator pauses (Nunn and Hill 1960), narrows with larger tidal volumes along
Phase III (Fletcher 1981; Fletcher and Jonson 1984), widens during shallow
breaths, and narrows in late pregnancy (Bhavani-Shankar 1992).

Low pulmonary perfusion under PPV expands West Zone 1 dead space and dilutes
EtCO₂ (Askrog 1966; canine shock in Robinson 1983), tapering smoothly below 35%
of baseline flow during arrest. After upper abdominal surgery, depressed FRC
retains anesthetic airway closure after emergence (Wahba 1975; Putensen-Himmer
1992), and lower abdominal surgery retains roughly half of that closure
(Lindberg 1992).

### Gas transport and stores

[Gas transport](../anasim/physiology/gas_transport.py) moves oxygen, CO₂, and
buffer base bidirectionally across pulmonary capillary, arterial, and mixed
venous blood, including reverse alveolar O₂ diffusion during hyperoxic VV ECMO
lung rest, while shunt bypasses the lungs. Resting awake VO₂ anchors at
252 mL/min for a reference 70 kg adult, aligned with the 263 ± 54 mL/min
meta-analytic baseline (Jakobsson 2019) and indexed baseline (Jakobsson 2021).
It scales with sex, weight, and height via Mifflin-St Jeor resting energy
expenditure (Mifflin 1990; Frankenfield 2005, 2013; Weijs 2008; Cioffi 2021),
holding an adult plateau through age 60 before declining 0.7%/year above 60
(Henry 2005; Pontzer 2021). Shared with the thermal model, VO₂ drops by a
calibrated 20% at normothermic surgical depth, matching intraoperative
reductions (Jakobsson 2019, 2021). Two tissue pools and an extracellular pool
store CO₂, equilibrating over 30 to 60 minutes after ventilation or metabolic
shifts (Henneberg 1987; Taskar 1995; Magor-Elliott 2021), while lung tissue
exchanges 5% of VO₂ and VCO₂ directly with alveolar gas (Loer 1997) so
zero-flow ventilated lungs retain a trace alveolar PCO₂.

When the airway is closed or circuit gas runs out, unreplaced alveolar uptake
shrinks lung volume toward anatomic dead space and adds absorption atelectasis
below closing capacity; opening the airway lets circuit gas refill the lungs
(Laviola 2020). During open-airway apnea, passive convective inflow moves gas
through a shared dead-space buffer so circuit, dead space, and alveoli conserve
mass together. Nitrous oxide and sevoflurane uptake draw extra gas into the
alveoli, whereas washout refills volume first and then dilutes alveolar O₂ and
CO₂ when FiO₂ is low.

### Oxygen delivery and lactate

Oxygen consumption matches metabolic demand until delivery falls to a critical
threshold at 60% extraction (Ronco 1993), lowered only by methemoglobinemia.
Hypothermia and anesthesia lower metabolic demand and therefore critical oxygen
delivery rather than the extraction fraction. Below that threshold, O₂ uptake
and aerobic VCO₂ drop with delivery, and oxygen debt generates
[lactate](../anasim/physiology/lactate.py) at a rate fitted to canine
hemorrhagic shock (Dunham 1991).

Epinephrine (Grip 2015), systemic inhaled albuterol spillover, sepsis (Revelly
2005), LAST convulsions (Orringer 1977), severe hypotension (MAP below 40
mmHg), vasopressin in LAST, and malignant hyperthermia also raise lactate
production. Lactate distributes into a lean-scaled 0.26 L/kg volume (Levraut
1998) and clears by saturable Michaelis-Menten kinetics slowed by hypothermia:
hepatic clearance scales with liver function and oxygen delivery, while
extrahepatic clearance holds until severe hypoxia and stops when oxygen
delivery ceases.

Endogenous lactate removes buffer base one-for-one and returns it on clearance.
During hypoxic low flow, venous lactic acidosis raises venous PCO₂ and creates
the arterial-to-venous divergence seen in ventilated CPR (Weil 1986). Lactated
Ringer's modestly raises measured L-lactate without causing acidosis (Zitek
2018); blood gas analyzers report only the L-isomer, which makes up half of
racemic lactated Ringer's. Oxidation of exogenous lactate (Chioléro 1993) and
citrate (Kahn 1979; Kramer 2003) returns bicarbonate while adding the
corresponding oxidized CO₂ load.

### Acid-base

Acid-base chemistry is solved at 37 °C (alpha-stat PCO₂), alveolar exchange
equilibrates against in-vivo PaCO₂ at core temperature, and arterial pH, PaCO₂,
and EtCO₂ reflect core temperature. Ionized calcium, renal compensation, and
myocardial acidosis use the 37 °C values. [Blood
buffering](../anasim/physiology/blood_chemistry.py) builds on Rees 2010 with
plasma albumin and phosphate charge from Figge 2018, and hemoglobin oxygen
affinity uses Dash 2016 bounded at extreme acidemia where the human alkaline
Bohr shift saturates near pH 6.4 (P₅₀ near 70 mmHg; Refsum 1997). Gas exchange
and oxygen-affinity shifts conserve CO₂, oxygen, and buffer base, and bleeding,
fluids, transfusion, and urine add or remove buffer base directly.

Interstitial weak-acid buffering follows Wooten 2003, 2010, extended with
cellular buffering calibrated to keep acute PaCO₂ changes within human pH and
bicarbonate ranges (Brackett 1965; Arbus 1969) with minimal shift in standard
base excess. Standard base excess is computed with the Van Slyke equation as in
clinical analyzers, sitting near 0 mmol/L in nonpregnant adults and around
−2 mmol/L in late pregnancy.

## Respiratory mechanics and aeration

The [mechanics model](../anasim/physiology/resp_mech.py) combines airway
resistance, compliance, tissue viscoelasticity (D'Angelo 1991; Jonson 1993),
and inspiratory and active expiratory muscle pressure, scaled to body size
(Pelosi 1998; Behazin 2010), term pregnancy chest-wall stiffening (Gee 1967;
Marx 1970), and lung disease. ARDS shunt or alveolar flooding prolongs
viscoelastic relaxation (Eissa 1991).

Intrinsic airway resistance combines with device-specific linear and quadratic
Rohrer resistance across ETTs, SGAs, and eFONA cannulas, with higher
inspiratory than expiratory turbulent pressure drop across ETTs (Wright 1989;
Guttmann 1993, 1995). Compared with an ETT, an SGA lowers inspiratory resistance
and peak airway pressure (Berry 1999) while keeping expiratory glottic
resistance across the vocal cords; extrathoracic tube resistance remains
downstream of intrathoracic flow limitation. Alveolar pressure, including
trapped auto-PEEP, transmits to the pleural space by the chest-wall-to-total
elastance ratio (Jardin 1985a), setting the intrathoracic pressure felt by
venous return.

Ventilator assistance lowers inspiratory muscle effort, though intrinsic PEEP
remains an inspiratory threshold load on triggered breaths (Brochard 1989;
Jubran 1995; Leung 1997). Anesthesia terminates inspiratory effort earlier as
the lung inflates, and severe hyperinflation flattens the diaphragm and lowers
maximal inspiratory pressure.

COPD combines moderate inspiratory resistance and intrinsic PEEP (Jubran 1995)
with prolonged passive expiratory time constants (Lourens 2000), mild
compliance elevation, and passive tidal flow limitation (Mead 1967).
Bronchospasm raises expiratory resistance as lung volume falls, worsens steeply
in anaphylaxis, and causes gas trapping and auto-PEEP. Epinephrine and inhaled
MDI albuterol reverse bronchospasm through beta-2 receptors on a shared
bronchodilation ceiling and share catecholamine chronotropic gain, with both
effects antagonized by beta-2 blockade (Lipworth 1989). MDI delivery depends on
airway patency, mask or tube seal, and ventilation (Dhand 1996), with systemic
spillover at high doses (Duarte 1996). Sevoflurane (Goff 2000), ketamine, and
IV magnesium sulfate (Silverman 2002) provide additional bronchodilation,
whereas unopposed neostigmine triggers M3 bronchospasm (Pratt 1988; Hazizaj and
Hatija 2006).

[Lung aeration](../anasim/physiology/lung.py) depends on transpulmonary
pressure history, scaled inversely by chest-wall stiffness so abdominal
insufflation does not reopen alveoli. Lung aeration splits into two pools. A
high-pressure dense-atelectasis pool drives true shunt, with CT reopening
centered near 31 cmH₂O and near-complete by 40 cmH₂O (Brismar 1985; Rothen
1993, 1999). A low-pressure reversible small-airway pool opens near a
calibrated static 14.5 cmH₂O and closes near 5.0 cmH₂O, with both thresholds
rising gently with BMI (Pelosi 1999; Bates and Irvin 2002; Maisch 2008; Reinius
2009). Moderate PEEP (0 to 5 cmH₂O) reopens closed small airways, relieves
obese small-airway resistance (Pelosi 1999), and improves compliance without
clearing dense atelectatic shunt until a recruitment maneuver is applied.
Overdistension stiffening and small-airway thresholds depend on lung mechanics
rather than chest-wall elastance, so pneumoperitoneum raises airway pressure
via chest-wall elastance without collapsing small airways (Loring 2014) while
its higher closing pressure still promotes high-FiO₂ absorption collapse
(Andersson 2005).

Gas-absorption atelectasis depends on end-expiratory pressure relative to
dependent closing pressure, while alveolar inert gas slows collapse (Rothen
1995; Neumann 1999; Akça 1999; Edmark 2003, 2011; Östberg 2018). Under high
FiO₂ during general anesthesia, low-V/Q units prone to cyclic airway closure
and dependent age- or BMI-related low-V/Q units also convert reversibly to true
absorption shunt (Dantzker 1975; Lundh and Hedenstierna 1984; Gunnarsson 1991;
Hedenstierna 2020). PEEP above the greater of 5 cmH₂O and closing pressure
minus 5 cmH₂O attenuates this conversion down to a 15% residual floor.
Post-induction shunt sits near 5% at BMI 25. It scales with CT atelectasis
across BMI 18 to 30 before flattening, peaks near age 47 to 50 before tapering
in older adults whose earlier airway closure traps nitrogen (Rothen 1998;
Hedenstierna 2020), and adds an obesity step-up above BMI 30 (Eichenberger
2002; Reinius 2009). PEEP 5
prevents absorption collapse in lean lungs, whereas higher closing pressures in
overweight and obese adults still permit absorption on 100% O₂ (Hedenstierna
and Edmark 2015; Nestler 2017; Behazin 2010). Above BMI 30, excess chest-wall
load also drives gas-independent compressive recollapse when end-expiratory
pressure falls well below dependent closing pressure (Santesson 1976; Reinius
2009; Talab 2009), attenuated by COPD hyperinflation (Ora 2009).

Atelectasis persists into emergence and early recovery (Benoît 2002; Östberg
2019). After extubation, most resolves over 24 hours, fastest after
nonabdominal surgery and slowest after upper abdominal surgery (Strandberg
1986; Putensen-Himmer 1992); a smaller dependent fraction clears over days
(Lindberg 1992), and morbid obesity prevents 24-hour clearance (Eichenberger
2002).

## Temperature

Awake thermoregulation defends core temperature, with sweating and cutaneous
vasodilation limiting fever above a hypothalamic setpoint shifted upward by
sepsis. Pyrogenic fever raises vasoconstriction and shivering thresholds in
tandem alongside the sweating setpoint, and partly offsets general-anesthetic
suppression of vasoconstriction. This extends IL-2 fever data under desflurane
(Lenhardt 1999) to sevoflurane, all general anesthetics, and sepsis, while
anesthetic shivering suppression is not offset. General anesthetics widen the
interthreshold range by slightly raising sweating and markedly lowering cold
defenses (Sessler 2000).

Basal heat production shares the resting metabolic rate and 20% normothermic
anesthetic suppression described under [Gas transport and
stores](#gas-transport-and-stores), and excess body fat lowers mean specific
heat capacity. Anesthetized thermal conductance scales with adult-plateau
metabolic rate so women and men cool comparably for matched size and adiposity
(Kurz 1995a; Ozaki 1997) while older adults cool faster from lower heat
production. Metabolic heat production scales by 0.93 per °C (Q10 ~2.1) into
hypothermic bypass down to a 12% DHCA floor at 15 to 18 °C, anchored to the 20
°C CPB asymptote (Fox 1982); sepsis raises metabolic heat production, and
failing oxygen delivery lowers it. Forced-air warming, active across 32 to 43
°C and off at 0 °C, shields 60% of body surface area with saturating convective
transfer (Hynson and Sessler 1992; Just 1993; Giesbrecht 1994). Surface cooling
scales core extraction with circulation down to a 25 °C floor, whereas
extracorporeal cooling reaches 18 °C. Unwarmed fluids, refrigerated PRBCs, and
refrigerated FFP cool the core unless the 37 °C fluid warmer is on, washing in
with circulatory flow during CPR (canine transit in Emerman 1988); platelets
and cryoprecipitate remain at room temperature even when the warmer is on.
Thermoregulatory vasoconstriction limits peripheral heat loss below a shared
threshold that shifts lower with age during general anesthesia (Ozaki 1997;
Sessler 2000).

General anesthetics suppress thermoregulation, reduce metabolic heat
production, and redistribute core heat to the periphery. Core-to-peripheral
redistribution halts during zero-flow cardiac arrest, whereas anoxic brainstem
failure abolishes hypothalamic defenses and neuraxial redistribution while
driving poikilothermic vasodilatory redistribution whenever circulation
persists. Propofol's thermal depth normalizes Ce against age- and
pregnancy-adjusted BIS Ce₅₀ (Eleveld 2018; Mongardon 2009), reaching full
metabolic suppression at surgical concentrations (Jakobsson 2019).
Redistribution follows propofol-fentanyl data (Matsukawa 1995a), extended to
sevoflurane and etomidate. Ketamine preserves vasoconstriction and limits
redistribution cooling (Ikeda 2001), while midazolam shifts thermoregulatory
thresholds much less than propofol or volatiles (Kurz 1995b). Remimazolam
matches propofol's resting VO₂ and VCO₂ suppression (Yarimizu 2026) but keeps
the vasoconstriction threshold roughly 0.7 to 1.0 °C higher than surgical
propofol, limiting core cooling (Lee 2022b; smaller core-temperature drop than
sevoflurane in Choi 2025). Opioids lower vasoconstriction and shivering
thresholds, extending alfentanil data (Kurz 1995c) across opioids, and
dexmedetomidine lowers both linearly without shifting sweating (Talke 1997)
while reducing resting VO₂ (Belleville 1992). First-hour redistribution cooling
is smaller in heavier patients due to a higher mass-to-surface ratio (Kurz
1995a).

Neuraxial anesthesia causes lower-body vasodilation and core-to-peripheral
redistribution (epidural data in Matsukawa 1995b), attenuates lower-body
vasoconstriction with block height, and removes lower-body shivering muscle
mass. It slightly raises the sweating threshold while lowering central
vasoconstriction and shivering thresholds in tandem (Kurz 1993; Ozaki 1994).

Awake patients shiver below about 35.8 °C (Kurz 1995b, 1995c), with the
shivering threshold shifting lower in adults above age 60 across awake,
general, and neuraxial states (Vassilieff 1995). General anesthetics lower both
the threshold and gain, and hypothermic awake startups begin shivering
immediately. Opioids, neuromuscular block, moderate-to-severe hypothermia, and
cardiac arrest suppress shivering. Hypothermic suppression tapers from 33 °C to
zero at 31 °C around the 32 °C cessation threshold (Brown 2012). Shivering
increases VO₂, VCO₂, HR, and cardiac output (Ralley 1988).

## Malignant hyperthermia

[Malignant hyperthermia](../anasim/physiology/malignant_hyperthermia.py) (MH)
can be triggered during sevoflurane anesthesia or within an hour of
succinylcholine, progressing faster after succinylcholine (Visoiu 2014;
clinical features and dantrolene dosing in Larach 2010). Because clinical onset
times vary widely (Visoiu 2014), the case or instructor sets crisis onset. Once
established, skeletal muscle hypermetabolism continues even after the trigger
stops.

Left untreated, VO₂ and VCO₂ approach five times baseline with added heat from
anaerobic glycolysis and calcium cycling, driving hypercapnia, lactic acidosis,
hyperkalemia, and hyperthermia. Tachycardia and generalized muscle rigidity
worsen with severity, stiffening the chest wall and persisting despite
neuromuscular block.

Dantrolene PK follows the Ryanodex label (DailyMed 2024). Dantrolene suppresses
the crisis and lowers twitch height without TOF fade while sparing ventilation
(Flewellen 1983). Ongoing arterial sevoflurane or succinylcholine opposes
dantrolene until eliminated, and re-exposure can restart the episode. Giving
nicardipine or clevidipine during active MH raises a non-blocking advisory to
treat MH hypertension or tachyarrhythmias with dantrolene and esmolol or
amiodarone instead. Dantrolene-associated hyperkalemia and myocardial
depression are established for verapamil rather than non-MH dihydropyridine
exposure (swine data in Saltzman 1984; case report contrasting verapamil
against tolerated nifedipine in Rubin and Zablocki 1987), while nifedipine,
verapamil, and diltiazem all trigger Ca²⁺ release in human MH-susceptible
myotubes in vitro (Migita 2012).

## Anesthesia machine and ventilation

### Medical gas supply

[`gas_supply.py`](../anasim/machine/gas_supply.py) models central wall
pipelines at 50 psig nominal with a 35 psig low-pressure threshold, plus finite
backup E-cylinders holding 660 L of oxygen at 1,900 psig, 625 L of medical air
at 1,900 psig, and 1,590 L of liquefied nitrous oxide at 745 psig until roughly
400 L remain.
Cylinder regulators feed at 45 psig so an open cylinder takes over automatically
below 45 psig while preserving cylinder gas when the wall pipeline is intact.
Oxygen pressure below the 25 psig fail-safe threshold shuts off nitrous oxide
and scales oxygen flow down to zero.

Pneumatic bellows ventilators consume drive gas equal to delivered supported
minute ventilation minus inspiratory fresh gas flow plus internal bellows
compression volume (Szpisjak 2008). Drive gas can be set to oxygen with air
fallback, oxygen-only, air with oxygen fallback, or electric (no drive gas).
Losing pneumatic drive gas stalls positive-pressure delivery, circuit leak
venting, and mask splinting until drive gas is restored or manual bagging
starts; an oxygen E-cylinder therefore empties faster under oxygen-driven
ventilation or high fresh gas flow than under manual bagging or electric drive.
Separate alarms flag wall pipeline failure, low cylinder reserves, total oxygen
loss, and lost ventilator drive gas.

### Breathing circuit

The [circle system](../anasim/machine/circuit.py) mixes fresh gas with circuit
gas in a 6 L circuit containing a 3 L reservoir bag and bellows, tracking
oxygen, volatile agent, nitrous oxide, nitrogen, and scavenged gas.

When patient uptake exceeds fresh gas and vapor inflow, or when the ventilator
runs into an open circuit or zero mask seal, the reservoir empties without
drawing in room air. Once the bellows drops to 5% fill or below on the 0.5 L
collapse scale, delivered breaths are limited to remaining circuit gas plus
inspiratory fresh gas flow, and airway splinting falls to zero regardless of
fresh gas flow. Ventilator PEEP or CPAP also collapses whenever available
reserve is below 1.5 L, and stays off until reserve reaches 1.5 L or bellows
fill and fresh gas flow recover.

Vaporizer output depends on fresh gas flow, dial setting, remaining liquid
agent from a refillable 250 mL reservoir, and gas supply pressure. A
proportioning system limits nitrous oxide to three times delivered oxygen flow,
and oxygen failure cuts off both gases. The O₂ flush valve delivers 45 L/min of
oxygen bypassing the vaporizer; it refills a collapsed bag, dilutes volatile
and nitrous oxide, raises circuit pressure if APL is closed, and adds flow up
to the peak pressure limit during mechanical inspiration.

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
| SIMV (`SIMV-VC`, `SIMV-PC`, `SIMV-VG`) | Synchronizes mandatory breaths with patient efforts at the set rate within the pressure limit |
| PSV | Cycles support off inspiratory flow within the pressure limit, with apnea backup ventilation |
| CPAP | Maintains constant airway pressure during spontaneous breathing |

Mandatory breaths include volume already drawn by the patient's own effort.
Inspiratory setting changes take effect on the next breath, and PEEP applies
during expiration. Outside CPR, where chest-recoil inflow can auto-trigger PSV
or SIMV, flow triggering requires active muscle effort rather than passive PEEP
shifts. Tracheal tube obstruction raises airway resistance, and inflations
without measurable exhaled volume do not count as breaths and blank plateau
pressure. Auto-PEEP decays as trapped gas empties during expiration or pauses.
Leaving mandatory modes clears stale plateau pressure and mandatory tidal
volume, switching to CPAP also clears dynamic compliance, and hitting an apnea
timeout clears stale pressure and compliance readings. Leaving PSV clears apnea
backup, and apnea timeout immediately delivers a backup breath.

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
enabled. An 80% seal approximates the roughly 20% smaller tidal volume
delivered by a one-handed hold; Joffe 2010 attributed that difference to
upper-airway patency rather than audible leak. Room air enters around a loose
mask during unsupported breaths or when patient effort exceeds assisted
delivery, and PCV-VG raises inspiratory pressure to compensate for leaks.

## Monitors

### Alarms

Optional monitor audio plays plethysmograph pulse tones and IEC 60601-1-8 /
ISO 80601-2-61 priority-coded alarms, with customizable limits in
[`alarms.py`](../anasim/monitors/alarms.py). Alarm silence lasts 2 real minutes
and ends early if a new alarm triggers or an active alarm switches between low
and high limits.

- **High-priority (red, silence-breaking):**
  - Lethal rhythms: asystole, VF, and VT; PEA has no rhythm alarm, and VF
    blanks numeric HR.
  - Extreme low HR or MAP, set 20/min or 10 mmHg below the low limit and
    floored at 40, giving a default extreme MAP of 50 mmHg near Wesselink 2018.
  - Severe valid-signal desaturation below the lesser of 85% and the low SpO₂
    limit after a 5-second SpO₂ delay.
  - Apnea after 20 s without a detected breath by default, which suppresses
    redundant low RR and EtCO₂ alarms, and PSV apnea backup, which suppresses
    low RR.
  - Low inspired O₂ below 25% on a sealed circuit, or below 18% on an unsealed
    circuit. On a sealed circuit, the alarm is suppressed during initial
    room-air wash-in while fresh gas flow is at least 0.5 L/min at or above the
    FiO₂ limit.
  - Infrastructure and extracorporeal faults: oxygen supply or pipeline loss,
    lost ventilator drive gas, CPB low reservoir, ECMO venous suction,
    excessive extracorporeal rewarming gradient, and high coronary sinus
    cardioplegia pressure.
- **Medium-priority (yellow):**
  - Standard HR, MAP, EtCO₂, SpO₂ below 90% or signal loss after 5 s, and core
    temperature outside 35.5 to 38.0 °C.
  - Low respiratory rate below 5/min for 15 s when no deliverable mandatory or
    backup ventilation is active; high peak airway pressure above 40 cmH₂O or
    pressure-limited at the peak pressure limit; low minute ventilation below
    2.0 L/min for 15 s while the ventilator is on; and low exhaled tidal volume
    below 90% of set VT for 10 s in volume-targeted modes.
  - Sustained ST depression above 0.10 mV (1.0 mm) for 60 s, blanked during
    non-analyzable rhythms or bypass alarm silence.
  - Low BIS below 20, and high BIS above 70 either during active maintenance
    anesthesia or during neuromuscular paralysis (excluding hypermagnesemic
    weakness). High BIS is suppressed during rapid or projected induction lag
    and during ketamine, midazolam, or remimazolam paradoxical beta-EEG
    plateaus at deep unconsciousness.
  - Air or N₂O pipeline loss and low cylinder reserves.

While capnography samples, a breath is an exhalation with CO₂ so esophageal
intubation triggers apnea; otherwise thoracic impedance detects effort.

### ECG, arterial pressure, and pulse oximetry

ECG, arterial pressure, and plethysmography share cardiac beat timing, with HR
averaged over recent beats and blanked after 8 seconds without a beat. ECG
renders defibrillation discharge artifact, prolongs PR and displays an AV-block
pause with non-conducted atrial P waves during adenosine block, preserves VT
amplitude during hyperkalemia, and shows wide-complex, escape, or junctional
labels when severe conduction block slows tachycardia below 100 bpm. ST
analysis blanks during VF, asystole, VT, ventricular pacing, zero HR, and
adenosine AV-block pauses, and tapers linearly across progressive QRS widening.
Lead V5 rescales narrow complexes toward lateral precordial voltages, while ST
depression is shared across leads. When a central line is placed, the CVP
waveform adds a, c, and v waves and x and y descents to 6-second averaged mean
right atrial pressure, loses the a wave without organized atrial activity, and
transmits 80% of chest compression pulses.

The arterial waveform combines MAP, stroke volume, body surface area,
peripheral wave-reflection amplification (Chemla 1998), and structural
elastance (Mahdi 2017). Arterial compliance incorporates convex post-40 age
stiffening that is steeper in women (Franklin 1997; Mitchell 2004; McEniery
2005; Zebekakis 2005), chronic-hypertension wall elastance (Reference Values
for Arterial Stiffness' Collaboration 2010), pressure-dependent compliance from
cadaveric aorta data (Langewouters 1984) with steeper calibrated nonlinear
stiffening above 93 mmHg, and sub-proportional BSA scaling above BMI 25
(Zebekakis 2005). Under propofol, systolic pressure falls roughly twice as much
as diastolic pressure (Ebert 1992; Jeleazcov 2015), whereas epinephrine widens
pulse pressure beyond stroke volume alone, anchored to dobutamine data
(Piccioli 2023). Catheter dynamics filter the trace, rejecting nonpulsatile
bypass pressure ramps and narrowing pulse pressure smoothly toward venous
pressure at very low output. Arterial transducer zeroing switches between
`"heart"` at the phlebostatic axis and `"brain"` at the external auditory
meatus / tragus. Brain-level zeroing subtracts the hydrostatic column offset in
upright positions (`sitting` and `reverse_trendelenburg`) and adds 4.5 mmHg in
head-down `trendelenburg`, so displayed arterial pressure matches
circle-of-Willis perfusion pressure directly (Drummond 2019), while heart-level
zeroing and NIBP remain at heart level. In severe aortic stenosis, the arterial
waveform displays a dampened, delayed systolic upstroke (pulsus parvus et
tardus).

Noninvasive blood pressure (NIBP) scales cuff inflation pressure with systolic
pressure and averages pressure over deflation. Below MAP 60 mmHg, oscillometric
readings add progressive positive bias up to +14 mmHg near MAP 30 mmHg and
stochastic failure reaching 100% at or below 30 mmHg. Atrial fibrillation adds
scatter and occasional failure while keeping DBP at or below MAP and SBP.

Pulse oximetry depends on rhythm and peripheral perfusion across output,
resistance, temperature, MAP, and pulse pressure. Poor perfusion shrinks pleth
amplitude, slows averaging, and delays readings through circulatory transit
(MacLeod 2005); numeric SpO₂ waits for sustained beats after pulse loss. Pulse
rate counts pleth pulses over ~8 s and misses poorly perfused beats, showing
pulse deficits and blanking in PEA. Perfusion index scales a 1.4% median
healthy baseline (Lima 2002) by pulse amplitude.

Hyperkalemia progresses from peaked T waves (scaled to calcium-adjusted
potassium) through flattened P waves, PR prolongation, and widening sine-wave
QRS complexes to asystole; severe hypermagnesemia similarly prolongs PR and QRS
to asystole, antagonized by calcium. Hypokalemia below 3.5 mmol/L flattens T
waves, depresses ST, and adds an upright U wave without prolonging true QT
(Surawicz 1957, 1967). Hypocalcemia below 1.10 mmol/L ionized calcium prolongs
the isoelectric ST segment and QTc up to 140% without widening the T wave
(Surawicz 1967; citrate apheresis in Laspina 2002). Methemoglobinemia and
methylene blue SpO₂ effects are detailed under [Local anesthetic toxicity and
methemoglobinemia](#local-anesthetic-toxicity-and-methemoglobinemia).

### Monitoring during arrest

When pulses cease, arterial pressure falls toward mean systemic filling
pressure, systolic and diastolic numerics blank after a brief hold, and MAP
tracks static catheter pressure. Chest compressions drive arterial compression
waves, ECG artifact, CVP pulses, NIBP failure, and blanked pulse oximetry even
during concurrent spontaneous circulation or pump support (Xu 2021).

Chest compressions couple into [respiratory
mechanics](../anasim/physiology/resp_mech.py) and
[ventilation](../anasim/machine/ventilator.py) as rhythmic thoracic pulses.
Below end-expiratory equilibrium, respiratory stiffness rises (bench and OHCA
data in Cordioli 2016) and intrathoracic airway closure increases below opening
pressure (OHCA and cadaver data in Grieco 2019a). Compressions raise peak
pressure and clip VCV flow at the peak pressure limit (cadaver data in Orlob
2021), reverse inspiratory flow during manual bagging (Duchatelet 2018), lower
PCV and PCV-VG tidal volume (manikin data in Neumamm 2021), and auto-trigger
sensitive ventilator modes (manikin data in Speer 2017 and Neumamm 2021;
porcine data in Tan 2017). Spirometry reports net tidal excursion (cadaver data
in Orlob 2021) and blanks plateau pressure. The intrathoracic pressure sent to
hemodynamics excludes compression spikes while keeping the venous-return cost
of PEEP, hyperventilation, and distension, anchored to porcine hemodynamic data
(Aufderheide 2004; Tan 2017; Lesimple 2022).

In [capnography](../anasim/monitors/capno.py), bidirectional compression flow
creates CO₂ oscillations blunted by low-PEEP airway closure (Grieco 2019a) and
delayed by large tidal volumes (Lesimple 2022). Numeric EtCO₂ follows maximal
expired CO₂ between breaths (Grieco 2019a), while an alveolar-plateau duration
gate rejects brief compression half-cycles (Leturiondo 2018); during apneic
compression-only CPR, sub-dead-space strokes yield low CO₂ ripples (Deakin
2007) while spirometry reads zero and apnea blanks numeric EtCO₂.

NIBP fails during VF, asystole, PEA, profound hypotension, chest compressions,
or minimal pulsatility below 5 mmHg pulse pressure, anchored to continuous-flow
LVAD data (Bennett 2010). A failed reading blanks displayed NIBP, triggers a
low-MAP alarm when hypotensive or nonpulsatile unless bypass alarm silence is
active, and automatically retries after 20 seconds when automatic cycling is
enabled.

### Airway pressure, flow, and gases

Spirometry measures ventilator, bag, and unassisted breaths. Expired tidal
volume comes from completed breaths, rate and minute ventilation average across
at least one mandatory period, and recent mandatory and spontaneous peak
pressures hold symmetrically across mixed breaths. Pressure-volume and
flow-volume loops clear on disconnect, and plateau pressure reports only during
a zero-flow inspiratory pause with relaxed muscles. During slow passive
expiration and zero-flow pauses on a sealed airway, pulsatile pulmonary blood
flow adds cardiac-synchronous airway flow and pressure oscillations (Tusman
2009) and late-expiratory capnogram ripples (Bhavani-Shankar 1992) that vanish
during arrest, nonpulsatile bypass, compressions, or esophageal intubation.

[Capnography](../anasim/monitors/capno.py) models dead-space transit, Y-piece
washout, expiratory alveolar CO₂ rise (DuBois 1952), and analyzer delay.
Obstruction widens Phase II and steepens the Phase III slope (Yaron 1996).
Dependent small-airway closure (volumetric capnography review in Verscheure
2016) and late pregnancy (Bhavani-Shankar 1992) add milder Phase III
steepening, while term pregnancy narrows the PaCO₂-to-EtCO₂ gradient
(Bhavani-Shankar 1992). Inspired CO₂ is the
capnogram minimum over about 1.5 breaths, sub-dead-space late Phase III clefts
rebound cleanly, and a rolling peak window holds full-breath EtCO₂ across
shallow interposed breaths while extending timeout at slow rates.

End-tidal O₂ and anesthetic readings hold briefly during apnea, clear on
prolonged apnea or esophageal intubation, and stay live during ventilated
zero-flow arrest even when EtCO₂ reads zero. Once an airway is connected or
ventilation runs, EtCO₂ alarms arm after the first breath or the 15-second
capnograph readout timeout (extended at slow respiratory rates), with a lower
EtCO₂ limit in pregnancy. Facemask leaks bypass the sampling port, and a zero
mask seal blanks inspired gases and projects as disconnected. The gas monitor
displays end-tidal age-adjusted MAC without pregnancy scaling, whereas
anesthetic effects follow brain MAC.

### BIS and neuromuscular monitoring

BIS applies Eleveld's age-dependent delay to propofol and routes sevoflurane
through an additional 90-second cortical EEG lag beyond cerebral perfusion and
monitor delay, giving a ~3.5-minute combined end-tidal-to-BIS equilibration
half-time (Olofsen and Dahan 1999; Soehle 2008). Sevoflurane BIS follows an
age-shifted surgical plateau (Purdon 2015; Kanazawa 2017; Ni 2019; Kreuzer
2020) before rolling off into burst suppression (Bruhn 2000; Ellerkmann 2004;
Soehle 2008).
Sevoflurane, adjuncts, temperature, and arousal share a calibrated monitor
delay capped at 18 seconds, matching typical small-step BIS lag (Pilge 2006).
Hypnotic synergy reads propofol's delayed effect site, and sampled hypnotic
sensitivity scales BIS C₅₀ across all six hypnotics in the BIS model: propofol,
sevoflurane, etomidate, midazolam, remimazolam, and dexmedetomidine. Cerebral
ischemia appears on BIS within 20 seconds. BIS suppression ratio (SR) is zero
above BIS 40, reaches 40% at BIS 30, and follows `BIS = 50 - SR/2` (Bruhn
2000). Frontalis EMG power across 70 to 110 Hz, shown on a 30 to 55 dB display
bar, sits near 26 dB under deep paralysis, 33.5 to 35 dB under normothermic
unparalyzed anesthesia, and 48 to 50 dB awake (Vivien 2003; Panousis 2007;
Schuller 2015; Jin 2021); partial neuromuscular block or core temperature below
32 °C lowers it further. Shivering
or convulsions push EMG power to 55 to 60 dB and degrade signal quality
alongside CPR artifact.

The [neuromuscular monitor](../anasim/monitors/neuromuscular.py) measures TOF,
post-tetanic count (PTC; Viby-Mogensen 1981), or single twitch on the modeled
peripheral adductor pollicis on demand or on an interval, retaining lowered
peripheral EC₅₀ while the hand remains cold during post-CPB core rewarming
(Smeulers 1995). TOF reports twitch count and rounds T4/T1 ratio down to whole
percent alongside T1 height so recovery is not marked complete while T1 stays
below 90%. Weak-twitch ratios are flagged, PTC counts 0 to 15 post-tetanic
twitches with a 60-second simulation usability lockout (shorter than the 3-minute
clinical interval in Fuchs-Buder 2007), and single twitch reports T1 relative
to baseline.

### Blood gases and laboratory assays

An [arterial blood gas](../anasim/monitors/blood_gas.py) freezes values at draw
and reports after 2 minutes. Under alpha-stat reporting, pH, PaCO₂, PaO₂, and SaO₂
warm anaerobically to 37 °C; under hypothermic CPB pH-stat management, pH,
PaCO₂, PaO₂, and SaO₂ temperature-correct to core temperature while bicarbonate
and standard base excess stay temperature-independent. Reports include
electrolytes, lactate, glucose, ionized calcium, magnesium, methemoglobin,
fractional SaO₂, hemoglobin, and FiO₂, and during ECMO or CPB can also sample
right radial, femoral, pre-oxygenator, or post-oxygenator sites.

Exam & labs also provides a point-of-care glucose meter with a 10-second delay,
flagged outside 70 to 180 mg/dL, and a laboratory coagulation panel of INR,
Clauss fibrinogen, and platelets with a 2-minute delay; whole-blood ACT and
streaming 5-channel ROTEM are described under [Heparin, protamine, ACT, and
dilutional hemostasis](#heparin-protamine-act-and-dilutional-hemostasis).

## Extracorporeal support and anticoagulation

### ECMO and cardiopulmonary bypass

Venovenous ECMO (VV ECMO), venoarterial ECMO (VA ECMO), and cardiopulmonary
bypass (CPB) live in [`anasim/extracorporeal/`](../anasim/extracorporeal/) and
couple into the shared blood-gas, hemodynamic, thermal, and PK models. A
two-stage crossflow membrane oxygenator shares AnaSim's blood-gas chemistry
(Joyce 2018), conserving O₂, CO₂, and buffer base. Oxygen transfer scales with
blood flow, hemoglobin, and sweep FiO₂. CO₂ removal tracks sweep flow up to
membrane-area and blood-flow boundary-layer limits using a calibrated `Qb^0.52`
conductance scaling, anchored to clinical VV ECMO data (Schmidt 2013), porcine
studies (Karagiannidis 2017; Strassmann 2019), ex vivo human bank-blood
measurements (Zakhary 2020), and bovine bench data (Sun 2018). Active warming
across any extracorporeal mode triggers a rewarming gradient alarm when
arterial outlet temperature exceeds 37 °C or exceeds core temperature by more
than 4 °C once outlet temperature reaches 30 °C, adapting the
arterial-to-venous gradient guideline (Engelman 2015) against core temperature.

- **VV ECMO** runs in series in the venous circulation with flow-dependent
  recirculation across dual-lumen, femoro-jugular, and femoro-femoral
  cannulation (Palmér 2016), routing circuit fluid mixing and drug
  sequestration through non-recirculated effective exchange flow.
  Extracorporeal CO₂ clearance reduces spontaneous drive (Mauri 2016), and an
  optional pulmonary shunt control supports ARDS cases.
- **VA ECMO** diverts venous blood in parallel into the arterial tree,
  separating native LV output, pulmonary flow, and pump flow (Donker 2019).
  Closed-circuit drainage is bounded by venous return and triggers venous
  suction chatter when demand exceeds drainage (Dickstein 2018). Higher
  retrograde flow raises afterload, lowers native stroke volume (porcine
  cardiogenic shock in Ostadal 2015), and elevates LAP unless relieved by lower
  flow (Aissaoui 2012), LV venting, inotropes, or unloading (Donker 2019).
  Low-flow VA ECMO during arrest leaves myocardial and cerebral hypoperfusion
  until full flow restores pressure, based on porcine cardiac arrest data
  (Bělohlávek 2012). Peripheral femoral VA ECMO forms a flow-dependent aortic
  watershed (Stevens 2017) causing Harlequin differential oxygenation when
  native lungs fail, whereas central cannulation mixes uniformly. Regional
  upper, lower, and coronary arterial pools advect gases and buffers smoothly
  across transitions, and nonpulsatile arterial support flattens the arterial
  waveform, blanks NIBP and SpO₂, suppresses cardiac arrest, and supports
  optional bypass alarm silence.
- **CPB** adds central arterial return and passive venous drainage into an open
  reservoir with a low-level alarm (Magder and De Varennes 1998), venous
  clamping, LV venting (up to 3.0 L/min), aortic cross-clamping, and alpha-stat
  versus pH-stat sweep CO₂ management from 0 to 10% (Murkin 1987). Prime
  hemodilution lowers viscosity and SVR (Gordon 1975), cooling raises viscosity
  (Eckmann 2000), and heat exchange drives two-compartment cooling gradients
  and forced-air-blunted rewarming afterdrop (Rajek 2000). Post-bypass
  vasoplegia shows catecholamine resistance with preserved vasopressin and
  methylene blue rescue (Argenziano 1998; Leyh 2003; Levin 2004; Hajjar 2017).
- **CPB cardioplegia** ([`cardioplegia.py`](../anasim/extracorporeal/cardioplegia.py))
  supports Buckberg 4:1 (~20 min redose; Buckberg 1995; Mick 2015), del Nido
  1:4 (~60 to 75 min protection containing K⁺, Mg²⁺, and lidocaine; Matte and
  del Nido 2012; Ad 2018), and warm reperfusion hot-shot doses providing a
  10-minute window with an aerobic energy-recovery boost that is lower via
  retrograde-only delivery. Doses draw blood from the reservoir, credit only
  net added crystalloid K⁺ and Mg²⁺ (Mick 2015), preserve protection across
  zero-flow deep-hypothermic unclamping, and track myocardial temperature until
  reperfusion equilibrates. Antegrade flow is impaired behind severe coronary stenosis, whereas
  retrograde coronary-sinus delivery bypasses stenoses while underperfusing the
  RV free wall (Allen 1995; canine data in Partington 1989). Warm retrograde
  delivery requires at least 200 mL/min (Ikonomidis 1994), alarms above
  40 mmHg, and shunts above 60 mmHg.

Circuit priming dilutes albumin and raises unbound propofol continuously across
separation (Hiraoka 2004; Dawson 1997). Hypothermia slows remifentanil and
propofol clearance (Leslie 1995; Michelsen 2001) and lowers BIS below 34 °C
toward burst suppression and silence (Stecker 2001; Mathew 2001). Lipophilic
drugs undergo saturable, irreversible circuit sequestration, anchored to ex
vivo circuit data (Shekar 2012; Dallefeld 2020; pediatric circuits in Khurana
2023) and clinical adult VV ECMO data (Morales Castro 2025). Sequestration
applies to propofol, fentanyl, midazolam, and dexmedetomidine, and by
lipophilicity to amiodarone, ketamine, etomidate, and local anesthetics,
whereas hydrophilic morphine (ex vivo data in Shekar 2012) and hydromorphone
are spared. In blood-perfused ex vivo ECMO circuits, remimazolam shows greater
loss than midazolam (15 ± 2% versus 52 ± 13% 24-hour recovery from combined
adsorption and blood esterase hydrolysis; Nørholt 2026), while CPB hemodilution
raises its unbound fraction (Inoue 2026). Vasodilator sequestration remains
unmodeled because modern PMP-circuit loss curves are lacking, beyond legacy
nitroglycerin oxygenator data (Dasta 1983; Booth 1991).

Microporous CPB oxygenators transfer sevoflurane rapidly, whereas plasma-tight
PMP ECMO membranes transmit roughly tenfold less volatile while retaining
nonzero sweep-scaled exchange, anchored to clinical CPB sevoflurane (Prasser
2008; Nitzschke 2013) and isoflurane studies (Philipp 2002; Wiesenack 2002)
alongside ex vivo crystalloid PMP circuit data (Morales Castro 2026).
Ventilator-delivered volatile maintains anesthesia during PMP ECMO, anchored to
isoflurane data (Rand 2018; Scherer 2020) and partitioned across the femoral VA
ECMO watershed (Stevens 2017). Giving 20% lipid emulsion or lipid-formulated
clevidipine during active ECMO or CPB raises a non-blocking advisory for
thrombosis and oxygenator failure at high cumulative loads (Lee 2015; Neal
2018).

### Heparin, protamine, ACT, and dilutional hemostasis

[`coagulation.py`](../anasim/physiology/coagulation.py) models two-compartment
unfractionated heparin with temperature-sensitive saturable cellular uptake
(Cohen 1977) and renal elimination so half-life lengthens from ~30 min at
25 U/kg to 120 to 150 min at 300 U/kg, extrapolated from Bjornsson 1982.
Whole-blood ACT has a 60-second analysis delay and rises from 120 s to roughly
250 to 300 s at 100 U/kg and above 480 s at 300 U/kg. ACT lengthens further
with early hemodilution (Bull 1975; Baugh 1992), hypothermia, severe
fibrinogen depletion, and dilution of early clotting factors (in vitro CPB
hemodilution in Huyzen 1996).

Protamine neutralizes plasma heparin at 1 mg per 100 U and clears with a
~4.5-minute half-life (Butterworth 2002), permitting heparin rebound unless
covered by a low-dose infusion (Teoh 2004). Excess protamine above roughly a
1.3:1 ratio paradoxically prolongs ACT (in vitro post-CPB blood in Mochizuki
1998), delays INTEM and HEPTEM clotting, impairs platelet-dependent firmness
while sparing FIBTEM, and increases surgical bleeding until cleared or
neutralized by re-heparinization (Boer 2018; in vitro ROTEM in Hanke 2021).
Rapid doses cause rate-dependent Type I vasodilation, while Type III pulmonary
vasoconstriction requires heparin-protamine complexes, spikes PVR to cause RV
failure, and begins resolving roughly 5 minutes after dosing stops (Lowenstein
1983; Horrow 1985).

Tranexamic acid uses a two-compartment renal-cleared model (Dowd 2002; lean
scaling adapted from Grassin-Delyle 2013). It inhibits hyperfibrinolysis with
an EC₅₀ of 6.8 mg/L, bridging in vitro ROTEM EC₅₀ data (Picetti 2019) and a 5.6
mg/L clinical blood-loss EC₅₀ (Zufferey 2021). Term pregnancy starts with
elevated fibrinogen at 4.9 g/L, the midpoint of the 3.73 to 6.19 g/L
third-trimester range (Abbassi-Ghanavati 2009). Cirrhosis starts with
rebalanced hemostasis: lower baseline fibrinogen and prolonged baseline INR
paired with modest whole-blood ROTEM initiation delay while limiting unprovoked
bleeding amplification (O'Leary 2019; Bedreli 2017; Adam 2020). Hemorrhage
replaced with crystalloid, colloid, or PRBCs washes out fibrinogen, clotting
factors, and platelets by mass conservation coupled to bounded
hemorrhage-mobilized extravascular protein and splenic platelet reserve pools
(Aster 1966). This washout is calibrated to Hiippala 1995, reaching fibrinogen
below 1.0 g/L at ~142% CBV, clotting factors below 20% at ~201 to 236% CBV, and
platelets below 50 × 10⁹/L at ~230% CBV. Hypervolemic loading without
hemorrhage dilutes all three reversibly by pure intravascular mass conservation
(Ruttmann 2002; Mittermayr 2007). Capillary leak carries fibrinogen at a
calibrated 0.55 sieving coefficient and smaller clotting factors at 0.88
sieving into conserved extravascular pools while keeping cellular platelets
intravascular, returning leaked protein mass during lymphatic refill (Rippe and
Haraldsson 1994), and CPB adds dilution, mild consumption, and transient
platelet dysfunction (Harker 1980; Ternström 2010).

Streaming 5-channel ROTEM (EXTEM, INTEM, HEPTEM, FIBTEM, and APTEM) uses a
60-second prep and a 45-minute run. It posts CT, CFT, alpha angle, A5, A10,
MCF, and ML at 37 °C from additive fibrin and platelet elasticity (Schöchl
2010; pediatric comparison in Haas 2012; Weber 2012; Whiting and DiNardo 2014;
Baksaas-Aasen 2021). Across channels, prolonged or flatlined INTEM with
preserved HEPTEM identifies heparin effect (Mittermayr 2009; in vitro ROTEM in
Mittermayr 2005 and Gertler 2011), low FIBTEM identifies hypofibrinogenemia,
and low EXTEM with preserved FIBTEM identifies platelet depletion or CPB
dysfunction. Factor deficiency, severe hypofibrinogenemia, and excess protamine
prolong INTEM and HEPTEM CT identically, keeping the HEPTEM:INTEM ratio near
1.0, while also prolonging EXTEM CT; massive net heparin above 3.5 U/mL
prolongs EXTEM CT as well. Bedside ROTEM samples are recalcified and warmed to
37 °C, which masks patient hypothermia (in vitro human ROTEM in Dirkmann 2008)
just as standard 37 °C laboratory PT/INR does (swine data in Martini 2005).
When evaluated at patient temperature via `compute_rotem(assay_temp_c=...)`,
normothermic acidemia alone causes minimal ROTEM change, whereas hypothermia
and acidemia act synergistically to prolong CT and CFT and reduce
platelet-dependent MCF while leaving FIBTEM intact (in vitro whole-blood ROTEM
in Dirkmann 2008). Severe acidemia below pH 7.12 or thrombolysis drives EXTEM
hyperfibrinolysis, which is suppressed in temperature-matched hypothermic
assays and in vivo during cooling before unmasking on rewarming, while APTEM
corrects and tranexamic acid inhibits lysis (Schöchl 2009; Dirkmann 2013;
Picetti 2019). Thrombolysis also degrades circulating fibrinogen and, more
slowly, clotting factor activity (Dalla-Volta 1992; Meneveau 1998).

Blood components restore hemostasis by mass once circulating: FFP restores
factors and modest fibrinogen (Chowdhury 2004), apheresis platelets restore
platelet count, reverse CPB platelet dysfunction proportionally (Harker 1980),
and add donor-plasma factors and fibrinogen, and cryoprecipitate restores
fibrinogen without direct factor replacement. Surgical bleeding is amplified by
anticoagulation, dilutional coagulopathy, excess protamine (Boer 2018), CPB
platelet dysfunction, and systemic fibrinolysis. Synergistic hypothermia below
35.5 °C and acidemia below pH 7.35 (in vitro enzyme data in Meng 2003; swine
data in Martini 2005; in vitro human ROTEM in Dirkmann 2008), as well as
hypocalcemia below 0.90 mmol/L (trauma cohorts in Giancarelli 2016 and Byerly
2020), also increase surgical bleeding without shifting 37 °C laboratory INR.

## Airway, thoracic, and embolic crises

### Difficult airway and esophageal intubation

[`airway_crisis.py`](../anasim/physiology/airway_crisis.py) models unanticipated
difficult laryngoscopy and esophageal intubation along the ASA 2022 and DAS
2025 adult pathways (Apfelbaum 2022; Ahmad 2026). Two profiles, anterior
difficult laryngoscopy (Cormack-Lehane Grade III) and severe CICO (Grade IV
obstruction), govern success across direct laryngoscopy, videolaryngoscopy
(VL), VL with bougie, flexible bronchoscopy, second-generation SGA, and eFONA.
Repeated failed laryngoscopy attempts add cumulative airway edema (Mort 2004b)
that impairs mask ventilation and progressively causes plain VL, flexible
bronchoscopy, VL with bougie, and SGA seating to fail. Severe perioperative
anaphylaxis (severity >= 0.50) adds modest epinephrine-responsive supraglottic
and laryngeal edema in unintubated and SGA airways while remaining bypassed by
a tracheal tube or eFONA (Harper 2018; Ma 2025). An oral airway and
two-handed jaw thrust relieve soft-tissue obstruction (Joffe 2010), with mask
seal ceilings described under
[Bag and mask ventilation](#bag-and-mask-ventilation) and SGA seals holding up
to 28 cmH₂O, while eFONA bypasses glottic obstruction with small-lumen tube
resistance.

During esophageal intubation, circuit breaths inflate the stomach rather than
the lungs, leaving alveolar ventilation at zero and returning only a small
passive volume modeled at 14% of delivered tidal volume, calibrated near the
35 to 46 mL (up to 13%) passive returns reported in Sum-Ping 1989. If prior
mask ventilation insufflated expired gas into the stomach, capnography decays
monotonically below 7.5 mmHg within a few breaths (Linko 1983; Bhavani-Shankar
1992; Chrimes 2022); otherwise exhaled CO₂ is zero immediately. Because
preoxygenated lungs hold oxygen for minutes before SpO₂ falls, capnography and
returned tidal volume are the primary detection cues.

### Tension pneumothorax

[`pneumothorax.py`](../anasim/physiology/pneumothorax.py) models a unilateral
one-way pleural air leak that expands far faster during PPV than during
spontaneous breathing (Roberts 2015), gated by airway patency and bounded by
peak driving airway pressure and available circuit and lung gas. The
airway-to-pleura leak is tracked separately from blood-borne N₂O diffusion and
debited in STPD volume from the circle and alveolar gas budget. Rising pleural
volume collapses the ipsilateral lung, adds shunt, and stiffens the chest wall,
raising peak and plateau pressures together in VCV and dropping tidal volume in
PCV. Mediastinal compression impedes venous return to cause obstructive shock
and PEA (porcine data in Nelson 2013). Arterial nitrous oxide diffuses into
closed pleural gas toward Dalton equilibrium while circulation persists,
roughly doubling pleural volume by 10 minutes and tripling it by 45 minutes
under ~73% N₂O, anchored to canine kinetics (Eger and Saidman 1965).
Decompression vents trapped gas rapidly and reverses obstructive shock (Nelson
2013).

### Pulmonary thromboembolism and venous air embolism

[`embolism.py`](../anasim/physiology/embolism.py) models acute pulmonary
thromboembolism (PE) and venous air embolism (VAE). Both raise PVR nonlinearly
to cause acute RV afterload shock (McIntyre and Sasahara 1971) and add parallel
alveolar dead space with modest shunt, dropping EtCO₂ and widening the
PaCO₂-to-EtCO₂ gradient without a bronchospastic Phase III upslope (Eriksson
1989). Systemic thrombolysis dissolves PE over a 2-hour alteplase time course
(Dalla-Volta 1992; Meneveau 1998) while depleting fibrinogen and raising
hemorrhage risk (Marti 2015). Therapeutic heparin halts propagation and permits
slow endogenous lysis while pulmonary circulation persists.

For VAE, ongoing air entrainment scales with pulmonary circulation and the
hydrostatic gradient, and drops with higher CVP, PEEP, or head-down tilt
outside sitting neurosurgery. In non-laparoscopic sitting procedures, jugular
collapse acts as a Starling-resistor waterfall, so downstream CVP and routine
PEEP do not reduce cranial air entrainment until right atrial pressure exceeds
a calibrated 19 mmHg waterfall break (Iwabuchi 1986; Giebler 1998; canine data
in Toung 2000). Nitrous oxide expands intravascular gas bubbles (rabbit data in
Munson and Merrick 1966), and 100% oxygen accelerates nitrogen washout.
Central-catheter aspiration removes a calibrated 45% of proximal right-heart
air per pass, within the 30 to 60% multiorifice-catheter range (Mirski 2007),
while leaving distal pulmonary-bed air unrecoverable. Left-lateral Durant
positioning provides calibrated partial relief of proximal RV outflow
obstruction, despite mixed or negative canine evidence reviewed in Mirski 2007.

### Endobronchial intubation and one-lung ventilation

[`one_lung.py`](../anasim/physiology/one_lung.py) models accidental right
mainstem intubation and intentional one-lung ventilation (OLV) via 35 to 41 Fr
double-lumen tubes (bench Rohrer resistance in Spaeth 2016) or coaxial
bronchial blockers. Sex- and height-scaled incisor-to-carina distances (Owen
and Cheney 1987; Sitzwohl 2010) shift cephalad during pneumoperitoneum and
Trendelenburg tilt (Lobato 1998; Kim 2007b; Chang 2010). Deep single-lumen
tubes can then advance across a Murphy-eye transition into left-lung exclusion
and right upper lobe compromise (Benumof 1987; Ezri 2006), or into coaxial
right bronchial blocker malposition with elevated airway resistance and a
partial cuff leak that resolves on ETT withdrawal. `LungAeration` scales only
the pulmonary share (~55%) of baseline elastance inversely with the ventilated
lung fraction, preserving series chest-wall compliance so total compliance
falls by ~30 to 40% (Szegedi 1997; Slinger and Lesiuk 1998).

Split-lung perfusion uses anatomical (55% right, 45% left) and lateral
gravitational splits (Kaneko 1966; Szegedi 2010). The non-ventilated lung
collapses by recoil and gas absorption, accelerated by N₂O in ovine data and
slowed by N₂ (Pfitzner 2001; Ko 2009), and residual un-reexpanded collapse
persists on each side after isolation ends until reinflated. Collapse drives
biphasic HPV (human time course in Talbot 2005; Lumb and Slinger 2015) against
the geometric alveolar-venous O₂ stimulus anchored to isolated rat lung data
(Marshall and Marshall 1983). High-MAC sevoflurane and vasodilators attenuate
HPV relative to propofol TIVA, extending desflurane (Cho 2017) and sevoflurane
and other volatile data (Schorer 2023). Dependent PEEP follows a U-curve:
moderate PEEP (5 to 10 cmH₂O) recruits mediastinal compression (Klingstedt
1990; Fujiwara 2001; Slinger 2001; Michelet 2005; Spadaro 2018), whereas
excessive PEEP diverts flow to the non-ventilated lung (canine data in Domino
and Pinsky 1990). Non-dependent O₂ CPAP after a reinflation breath lowers
shunt, washes out trapped nitrogen and nitrous oxide from the non-ventilated
lung, and scales continuously with O₂ supply delivery (Hogue 1994; Karzai and
Schwarzkopf 2009; canine data in Alfery 1981). CPAP at or above a calibrated 8
cmH₂O threshold flags impaired surgical exposure, anchored to surgical-field
obstruction at 9 cmH₂O in Kim 2012b.

### Cardiac tamponade

[`tamponade.py`](../anasim/physiology/tamponade.py) models acute and chronic
pericardial compression on a BSA-scaled J-shaped pressure-volume curve coupled
to cardiac volume changes. This curve draws on canine pericardial
pressure-volume studies (Holt 1960; Freeman and LeWinter 1984; Freeman and
Little 1986) and canine tamponade hemodynamic intervention studies (Millard
1983; Koller 1983; Hoit 1990) alongside human chronic reserve and
fluid-response data (Shabetai 2004; Sagristà-Sauleda 2008). Asymmetric
pleural-to-pericardial pressure transmission causes PPV and PEEP to precipitate
obstructive collapse. Negative-pressure transmission uses baboon measurements
of 0.37 (Möller 1979). Positive PEEP transmission rises steeply with tamponade
severity: cardiac-chamber unloading buffers it near 0.50 to 0.70 in
sub-critical effusions, while tense tamponade pushes it toward 0.80 to 0.90
(intraoperative human data in Smiseth 1996; canine data in Kingma 1987; baboon
data in Möller 1979). Rising intrapericardial pressure restricts filling
through three-phase intracavitary equalization (`CVP ≈ LAP ≈ P_peri`) while
collapsing transmural `lap_tm` so hydrostatic pulmonary edema does not develop
(Boltwood 1987; canine data in Fowler 1988; Reddy 1990). Compensatory
alpha-adrenergic SVR and tachycardia defend MAP until sympathetic tone is lost
to propofol, benzodiazepines, dexmedetomidine, or vasodilators, whereas
spontaneous-breathing ketamine preserves perfusion (canine adrenergic data in
Cogswell 1986; Madhivathanan 2020).

During spontaneous breathing with pulsatile native ejection, respiratory swings
produce arterial pulsus paradoxus scaled to output loss; this swing is blunted
when baseline LVEDP exceeds pericardial pressure and abolished or reversed
under PPV (Reddy 1978; Curtiss 1988; Massumi 1973), while CVP shows a prominent
`x` descent and blunted `y` descent. Bedside ultrasound reports effusion grade,
RA/RV collapse, IVC plethora, and Doppler variation with PPV caveats (Armstrong
1982b; Gillam 1983; Appleton 1988; Himelman 1988; Faehnrich 2003).
Pericardiocentesis or pericardial window drainage rapidly restores stroke
volume along the steep P-V limb with transient rebound hypertension as
catecholamines wash out (Madhivathanan 2020).

## Laparoscopic pneumoperitoneum

[`pneumoperitoneum.py`](../anasim/physiology/pneumoperitoneum.py) models CO₂
insufflation from 4 to 25 mmHg (default 14 mmHg). Insufflation adds
PEEP-unloaded chest-wall elastance of +10.8 cmH₂O/L at 15 mmHg and ZEEP (Joris
1993; Fahy 1995; Sprung 2002; Valenza 2007; Loring 2014; Mazzinari 2020) while
leaving lung elastance unchanged (Loring 2014). It also adds modest
PEEP-relieved ohmic airway resistance (Fahy 1995; Sprung 2002; Nguyen 2004;
Valenza 2007), raises closing pressure and atelectatic shunt (Andersson 2005),
and modestly expands alveolar dead space (Kazama 1996; Nguyen 2004). Peritoneal
CO₂ absorption adds a pure venous CO₂ load scaled with the square root of BSA
(Nguyen 2004), plateauing near 30% of resting production and washing out slowly
after desufflation (Tan 1992; Mullett 1993).

Hemodynamically, insufflation triggers a brainstem-dependent neurohumoral SVR
and PVR surge driven by vasopressin and catecholamines (Melville 1985; Joris
1998). Extending clonidine catecholamine attenuation with preserved vasopressin
tone (Joris 1998) and low-dose ketamine MAC-BAR reduction (Chen 2021), AnaSim
lets opioids, deep volatiles, ketamine, and abdominal neuraxial block blunt the
catecholamine limb while preserving mechanical compression and vasopressin
tone. Insufflation also causes transient peritoneal-stretch vagal bradycardia,
raises intracavitary filling pressures, and shifts venous return by abdominal
vascular zone, anchored to canine data (Kashtan 1981; Takata 1990). In Zone
III, representing normovolemia at routine 11 to 15 mmHg IAP (Odeberg 1994;
Hirvonen 2000), compression mobilizes splanchnic blood toward the heart,
whereas in Zone II (hypovolemia or high IAP) IVC collapse sharply cuts cardiac
output. At 14 mmHg, MAP, SVR, PVR, and central filling pressures rise while
cardiac index falls modestly (Joris 1993), and renal blood flow and urine
output decline reversibly, consistent with animal RBF and human urine-output
reviews (Demyttenaere 2007).

## Surgical positioning

Session setup and intraoperative repositioning support all seven positions in
consistent canonical order: supine, left lateral, right lateral, Trendelenburg,
reverse Trendelenburg, prone, and sitting or beach-chair. Transitions are
subject to clinical safety checks, including blocking sitting transitions
during active chest compressions and warning on prone positioning with an
unsecured airway.
Both lateral positions reduce upper-airway collapse and drive OLV gravity;
pregnancy aortocaval compression is relieved in left lateral decubitus and
partially persists in reverse Trendelenburg and right lateral decubitus (Milsom
and Forssman 1984; Higuchi 2015; Saravanakumar 2016; Humphries 2019), and
AnaSim extends full relief to upright sitting (extrapolated from standing in
Milsom and Forssman 1984); Durant VAE relief occurs only in left lateral
decubitus (Mirski 2007).
During VAE, Trendelenburg lowers hydrostatic entrainment while sitting raises
it sharply (Black 1988; Mirski 2007).

**Trendelenburg:** Head-down tilt adds transient gravitational autotransfusion
that raises cardiac output briefly before baroreflex and capacitance adaptation
return output toward baseline over ~10 minutes, blunted in hypovolemia (Sibbald
1979; Odeberg 1994; Terai 1995; Geerts 2012). Hydrostatic juxtacardiac loading
raises intracavitary CVP and LAP by about 4 mmHg in isolated tilt
(Mavrocordatos 2000; Odeberg 1994) while preserving transmural filling under
steep combined tilt and pneumoperitoneum (Kalmar 2010; Lestar 2011). Cephalad
diaphragmatic shift adds PEEP-reversible lung elastance in isolated tilt (Fahy
1996) and combines with pneumoperitoneum and obesity to raise chest-wall
elastance, airway resistance, closing pressure, and airway opening pressure
while lowering compliance and FRC (Sprung 2002; Andersson 2005; Cinnella 2013;
Loring 2014; Ukere 2016; Brandão 2019; Grieco 2019b; Shono 2020; Tharp 2020;
Covotta 2024). Venous congestion raises ICP by ~4.5 mmHg in isolated tilt and
more with pneumoperitoneum or prolonged tilt, while matched hydrostatic shifts
preserve CPP and CBF (Mavrocordatos 2000; Kalmar 2010; Schramm 2014; Robba
2016).

**Reverse Trendelenburg:** Head-up tilt (~20 to 25 degrees) pools venous blood
caudally in proportion to available filling pressure. Cardiopulmonary baroreflex vasoconstriction preserves MAP when awake
(Bundgaard-Nielsen 2009) or under opioid-benzodiazepine anesthesia
(fentanyl-diazepam in Ebert 1988). Extending halothane baroreflex attenuation
(Ebert 1985) alongside propofol and isoflurane head-up tilt data (Gannedahl
1996; Hirvonen 2000), sevoflurane and propofol blunt this compensation and
lower cardiac output and MAP modestly without reflex tachycardia. Head-up tilt unloads the diaphragm in obesity
and laparoscopy to raise FRC, compliance, and oxygenation (Perilli 2000; Boyce
2003; Valenza 2007), and lowers ICP while preserving CPP (Feldman 1992; Tankisi
and Cold 2007; Ramos 2024).

**Prone:** Bolstered prone positioning raises chest-wall elastance slightly
while keeping total compliance near baseline or higher in obesity (Pelosi 1995;
Palmon 1998; Kumaresan 2018), redistributes dorsal ventilation and perfusion to
lower shunt and raise PaO₂ (Nyrén 2010; Henderson 2013; Guérin 2013), and
modestly unloads RV afterload in severe ARDS (Vieillard-Baron 2007). Mild IVC
compression lowers preload and cardiac index, more prominently under propofol
than sevoflurane (McNulty 1992; Toyota and Amaki 1998; Sudheer 2006), while
enhancing ephedrine sensitivity (Xia 2016) and adding a small ICP rise
(Nekludov 2006; Roth 2014). Prone chest compressions boost generated output and
arterial pressure relative to supine CPR, calibrated to higher systolic and
mean arterial pressures (Mazer 2003; prone reverse CPR review in Douma 2020).

**Sitting (beach-chair):** Upright sitting expands FRC (Ibañez and Raurich
1982) and pools venous blood caudally. Awake vasoconstriction and tachycardia
preserve MAP (van Lieshout 2005; Bundgaard-Nielsen 2009), whereas general
anesthesia blunts compensation to lower output and MAP, more steeply with
chronic antihypertensive therapy (Dalrymple 1979; Buhre 2000; Trentman 2011;
Larsen 2014). A height-scaled hydrostatic column offset calibrated for 65 to 80 degrees
separates circle-of-Willis from heart-level pressure, spanning roughly 19 to
24 mmHg across 150 to 190 cm adults and clamped between 16 and 28 mmHg
(Drummond 2019). Jugular
collapse shifts venous outflow to the vertebral plexus (Valdueza 2000; Gisolf
2004), so cerebral hypoperfusion can occur despite reassuring heart-level
readings (Pohl and Cullen 2005; McCulloch 2010). Severe preload underfilling
with beta-adrenergic stimulation can also trigger a reversible Bezold-Jarisch
reflex (Liguori 1998; Sia 2003; Tantry 2020).

## Neuraxial anesthesia

[`neuraxial.py`](../anasim/physiology/neuraxial.py) models spinal boluses,
epidural boluses and continuous infusions, and accidental high or total spinal
block with hyperbaric or isobaric bupivacaine, ropivacaine, or lidocaine. Block
height tracks on a continuous dermatome scale from S5 through C2 and brainstem,
accumulating across split or repeated boluses (Badheka 2017). Hyperbaric spinal
spread is height- and weight-agnostic (Norris 1990) and rises with age (Veering
1988). Early Trendelenburg tilt shifts hyperbaric spread cephalad and early
reverse Trendelenburg or upright sitting shifts it caudad before intrathecal
fixation locks block height with a calibrated ~11-minute time constant
(Sinclair 1982; Alston 1988; Loke 2002; Kim 2007a; Ariyama 2009; Hajian 2017).
Cross-drug spinal combinations preserve order symmetry and surgical density on
rescue top-ups. Isobaric spread instead decreases with height, increases with
weight (Schnider 1996), and is unaffected by tilt. Spinal duration scales with
dose and age (Liu 1996; Langesæter 2008), and massive intrathecal overdoses
retain a supra-ceiling CSF depot until cleared. IV dexmedetomidine prolongs
spinal sensory regression more than motor block (~38% versus ~21%) without
altering peak sensory height or onset (Kaya 2010; Abdallah 2013; Lee 2014).
Pregnancy enhances epidural spread from the first trimester (Fagraeus 1983) and
spinal spread from the second trimester to term, anchored to hyperbaric
amethocaine (Hirabayashi 1995) and bupivacaine data (Lee 2009b); term cesarean
analgesia targets a T4 sensory level. Epidural solutions are capped at clinical
concentrations of 0.5% bupivacaine, 0.75% ropivacaine bolus or 0.5% infusion,
and 2.0% lidocaine, and convert smoothly from dilute analgesia to surgical
density (extending lidocaine and levobupivacaine top-up data in Allam 2008).

Independent spinal and epidural drug pools preserve agent-specific onset,
epidural plateau reserves, and two-segment regression kinetics, with
epinephrine prolonging epidural lidocaine more than bupivacaine (Seow 1982;
Burm 1986, 1987; Abboud 1989). Properly sited epidural doses feed biphasic
systemic absorption pools slowed by epinephrine (lidocaine and bupivacaine in
Burm 1987; ropivacaine in Emanuelsson 1997; levobupivacaine and ropivacaine in
Olofsen 2008). Accidental intravascular epidural injection delivers the bolus
directly into plasma, causing LAST without neuraxial block and immediate
tachycardia if epinephrine is present (Neal 2018). Motor block lags sensory
height by 2.8 segments for spinal and 4.6 segments for surgical epidural block,
extending lidocaine data (Freund 1967) to bupivacaine and ropivacaine, with
extra motor sparing for ropivacaine and during dilute labor infusions (COMET
Study Group UK 2001). Sympathetic block extends roughly two dermatomes above
sensory level, and thoracic block attenuates somatic surgical stimulation while
leaving airway reflexes intact.

Thoracolumbar sympathectomy pools blood into unstressed venous capacitance,
combining sub-additively with propofol and adjunct venodilation. It blunts
reflex vasoconstriction while preserving exogenous pressors (Ngan Kee 2015) and
cuts SVR more steeply in older adults and term pregnancy, dropping SVR roughly
35% after cesarean spinal (Ward 1965; Rooke 1997; Langesæter 2008; Dyer 2009).
Epidural epinephrine adds systemic beta-adrenergic absorption that raises HR
and output while lowering SVR (Ward 1965). Blocks above T4 blunt
cardioaccelerator drive and can trigger atropine- and volume-responsive
Bezold-Jarisch bradycardia under low preload, scaled by age-dependent
cardiovagal tone so younger adults show stronger vagal slowing than older
patients (Pollard 2001; Kinsella and Tuckey 2001; Campagna and Carter 2003),
prevented from progressing to arrest by early oxygenation and epinephrine
(Caplan 1988). Motor
ascent from C7 through C5 causes progressive phrenic apnea (Freund 1967), and
sensory spread across C4 to C2 causes loss of consciousness permitting
intubation without hypnotics.

## Cases and clinical actions

### Cases

Cases run in guided mode, with live step instructions and requirement checks,
or in independent mode, where instructions stay hidden and non-blocking safety
warnings are deferred to the debrief. Slow-onset crises such as malignant
hyperthermia, sepsis, and hemorrhage, along with one-lung hypoxemia, cardiac
tamponade, emergence, difficult-airway cases, and extracorporeal cases, run a
hidden pre-case phase that populates negative-time trends before case time
starts at 0:00. Acute crises begin
shortly after case start, with refractory initial VF shocks so learners
practice multi-cycle resuscitation.

All cases stay coupled to live physiology rather than scripted shortcuts.
Sepsis source control logs without clearing established vasoplegia, and MH and
balanced emergence start on low-flow air/O₂ so high-flow washout is required.
Oxygen supply failure disconnects the O₂ wall pipeline after equilibrating
baseline FiO₂, so the low-FiO₂ alarm sounds before desaturation and opening the
backup O₂ E-cylinder or connecting backup oxygen restores supply. Guided checks
credit prompt actions from case or crisis onset and gate unconsciousness and
extubation readiness on clinical responsiveness rather than hard BIS cutoffs.
Bedside physical exam and focused ultrasound findings in
[`exam.py`](../anasim/core/exam.py) derive from live physiology, capturing
hypothermic capillary refill (Schriger and Baraff 1988; Anderson 2008),
hypermagnesemic weakness (Lu and Nightingale 2000), MH versus opioid rigidity,
and airflow-gated wheeze and stridor.

Standard perfusion objectives require spontaneous circulation and a recent valid
blood pressure reading. Extracorporeal cases accept adequate arterial pump flow
scaled down during deep hypothermia. Refractory cardiac arrest accepts VA ECMO or CPB rescue meeting ELSO targets of
flow `>= 3 L/min`, MAP `>= 60 mmHg`, and upper-body SaO₂ `>= 92%` (Richardson
2021). LAST and massive PE/VAE cases accept perfusing arterial ECMO or CPB flow
`>= 2 L/min` with MAP `>= 65 mmHg` and upper-body SaO₂ `>= 94%` for LAST or
`>= 92%` for PE/VAE. Debrief hypotension and hypoxemia timers and nadir
summaries track physiological values rather than displayed NIBP or
pulse-oximeter readings: MAP below 65 mmHg (or absent spontaneous and
mechanical arterial perfusion) and upper-body SaO₂ below 90%. Milestone outcomes latch once achieved, extubation
outcomes evaluate at tube removal, and remaining outcomes must hold at case
end.

### Clinical action checks

Attempting tracheal intubation always fires a brief laryngoscopy stimulus. When
central muscle strength is more than half intact, placement fails during severe
laryngospasm, opioid glottic rigidity, or, while perfusing, when the patient is
responsive or lacks adequate airway-reflex suppression, deep coma, or deep
sevoflurane anesthesia (Kimura 1994; Erhan 2003; Woods and Allam 2005). In
nonperfusing cardiac arrest, intubation succeeds unless severe laryngospasm or
opioid rigidity closes the cords.

[`clinical_actions.py`](../anasim/core/clinical_actions.py) checks airway
placement, safety guardrails, and non-blocking warnings across active learner
actions and evaluates declarative order-independent compatibility rules during
runtime transitions, combining all concurrent warnings rather than dropping
later checks. Hard blocks reject the action while recording a debrief safety
event; warnings allow the action and surface immediately in guided mode or in
the debrief in independent mode.

| Category | Hard blocks | Non-blocking debrief warnings |
|----------|-------------|-------------------------------|
| Airway and ventilation | Failed tracheal intubation from severe laryngospasm, opioid rigidity, intact reflexes while perfusing, or anatomical/trauma difficulty; tracheal intubation or eFONA while prone; 4th or later failed laryngoscopy attempt; failed SGA seating or SGA placement during opioid glottic rigidity; non-emergency eFONA in an awake unparalyzed patient; removing or replacing eFONA; awake SGA or OPA placement, which fires a brief pressor bump without spasm | ETT or SGA in a responsive paralyzed patient; turning prone with an unsecured airway or extubating while prone; eFONA without hypnosis or airway indication; successful 4th or later laryngoscopy attempt; removing a tracheal ETT or SGA during apnea, Stage II anesthesia, incomplete NMBA or hypermagnesemic recovery below 90% excluding dantrolene weakness, or developing neuromuscular block from an active rocuronium infusion or un-equilibrated NMBA bolus, with esophageal tubes exempt; stopping ventilation during apnea without adequate ECMO/CPB flow |
| Drugs and dosing | Exceeding a drug's plasma ceiling; cumulative dose exceeding 12 mL/kg lean-scaled 20% lipid emulsion, 50 mg/kg TXA clamped to 2 to 4 g, or 7 mg/kg methylene blue | NMBA in a responsive patient without adequate projected induction hypnosis, plus a deferred runtime warning if twitch falls below 80% while still responsive; cumulative dantrolene above 10 mg/kg, raising a MHAUS advisory to reconsider alternative diagnoses if hypermetabolism persists; sugammadex without prior rocuronium exposure, after recovery to T1 and TOF >= 90% including non-rocuronium weakness, below 3.5 mg/kg over 10 min in deep block, or above 8 mg/kg in moderate block; neostigmine in deep block at TOF count 0, moderate block at TOF count 1 to 3, or shallow block at TOF count 4 with ratio < 40% from rocuronium (Thilen 2023), without residual block, or without antimuscarinic cover after 15 s of simulation time; succinylcholine at K⁺ >= 5.5 mmol/L; succinylcholine or sevoflurane in active or susceptible MH; adenosine in COPD, in VT, or >= 5 mg via a central line; labetalol in active bronchospasm or severe COPD; phenylephrine or N₂O in chronic pulmonary hypertension; N₂O in pneumothorax or VAE; vasodilators in severe aortic stenosis; D50W, volume-unspecified D10W, or dextrose loads >= 25 g at glucose >= 250 mg/dL; remimazolam co-infused with balanced crystalloids including raised balanced maintenance infusions (Ringer's acetate and lactate precipitation in Sasaki 2021), or with neutral or alkaline Y-site drugs including furosemide, TXA, heparin, insulin, or ongoing and pending sodium bicarbonate infusions (Hofmann 2024) |
| Resuscitation | Starting chest compressions while sitting, or moving a patient to sitting during active chest compressions | Chest compressions started in or continued >= 10 s after return of perfusing circulation; shock in a non-shockable arrest rhythm such as asystole or PEA, excluding transient adenosine AV-block pauses; shock in a responsive perfusing patient including VA ECMO or CPB support; unsynchronized shock in an organized perfusing or paced-captured rhythm; repeat unsynchronized VF/VT shock within 60 s during arrest; arrest-dose epinephrine >= 1,000 mcg after ROSC; temporary pacing during VF, awake transcutaneous pacing actively delivering spikes at >= 20 mA, or competing asynchronous `VOO`/`DOO` pacing during organized intrinsic rhythms |
| Extracorporeal and anticoagulation | Starting CPB with ACT < 400 s (Shore-Lesserson 2018); stopping CPB while cross-clamped or cardioplegia-arrested; protamine during active ECMO/CPB, or starting ECMO/CPB during a protamine infusion or with circulating protamine > 2.0 mcg/mL | ACT falling below 400 s during active CPB, clearing at >= 420 s (Shore-Lesserson 2018); stopping CPB after unclamping with >5% cardioplegic arrest remaining; 20% lipid emulsion or clevidipine during active ECMO/CPB, or starting ECMO/CPB while either is infusing or >= 50 mL lipid circulates (Lee 2015); oxygenator sevoflurane on a PMP membrane; protamine administration or ongoing infusion without active heparinization; systemic thrombolysis during active hemorrhage or with an active neuraxial block or epidural catheter |
| Neuraxial | Placing or removing a spinal or epidural needle or catheter during active heparinization, thrombolysis, INR >= 1.5 (ASRA 5th edition; Kopp 2026), platelets < 70 × 10⁹/L, or fibrinogen < 1.5 g/L | Neuraxial blockade or ongoing epidural infusion during cardiac tamponade at pericardial pressure >= 10 mmHg, or neuraxial blockade in severe aortic stenosis; IV heparin within 1 hour of neuraxial needle placement or catheter removal, or full CPB heparinization at >= 150 U/kg or active CPB with an active neuraxial block or indwelling epidural catheter (ASRA 5th edition; Kopp 2026) |
| Metabolic and crisis contraindications | None | Insulin at glucose < 70 mg/dL or K⁺ < 3.5 mmol/L; sodium bicarbonate at 37 °C pH > 7.50 or Na⁺ > 155 mmol/L; magnesium (Lu and Nightingale 2000) or TXA (Dowd 2002; Lecker 2012) in renal impairment; furosemide at K⁺ < 3.5 mmol/L, during hypovolemia or hypotension, or as a rapid bolus >= 160 mg; furosemide, nitroglycerin, nicardipine, or clevidipine during cardiac tamponade at pericardial pressure >= 10 mmHg; nicardipine or clevidipine during active MH, where the advisory notes MHAUS distinguishes dihydropyridines from verapamil and diltiazem outside active MH; contraindicated drugs during active LAST: vasopressin, beta-blockers, nicardipine, clevidipine, local anesthetics including neuraxial dosing and del Nido cardioplegia, flumazenil, high-dose epinephrine, or large propofol doses during CV compromise |
