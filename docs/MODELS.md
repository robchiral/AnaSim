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
reduces preload, consistent with low-output cardiac surgical patients (Sherry
1995). Arterial vasodilation raises stroke volume substantially in HFrEF
(Schwartzenberg 2012), capped at 30% above baseline. In heart failure with
preserved ejection fraction (HFpEF), the stiffer ventricle fills poorly during
tachycardia, so atrial pacing raises cardiac output only modestly at rest
(Westermann 2008) and fails to increase peak output during exercise (Reddy
2023), while arterial vasodilation adds little stroke volume (Schwartzenberg
2012). In both forms, inotropes and inodilators unload elevated left atrial
pressure (extended from milrinone data in severe congestive heart failure in
Baim 1983).

Beta-receptor downregulation blunts catecholamine inotropy while preserving
calcium responsiveness in failing myocardium (Fowler 1986). AnaSim attenuates
both inotropic and chronotropic catecholamine reserve in HFrEF (consistent with
modest post-bypass catecholamine responses in Steen 1978), attenuates only
inotropic reserve in HFpEF, and keeps milrinone and calcium effects intact.
Chronic left atrial hypertension also increases pulmonary lymphatic drainage, so
pulmonary edema starts at a higher filling pressure, though the safety margin
above resting pressure remains narrower than in a normal heart.

Severe aortic stenosis adds a fixed left-ventricular-to-aortic outflow gradient
(calibrated near 75 mmHg peak at resting stroke volume and scaling quadratically
with stroke volume), concentric diastolic stiffness, mildly elevated resting
left atrial pressure, and reduced subendocardial coronary flow reserve (Marcus
1982; Rajappan 2002; Lumley 2016). Because stroke volume cannot rise readily
across the stenotic valve, systemic vasodilation (propofol versus etomidate in
Bendel 2007), tachycardia, or loss of atrial kick in atrial fibrillation (Burup
Kristensen 2012) drops diastolic aortic pressure and triggers subendocardial
ischemia, whereas alpha-1 vasoconstriction with phenylephrine supports
diastolic perfusion and preserves stroke volume and output (Goertz 1993, 1994;
perioperative risk in Tashiro 2014).

Chronic precapillary pulmonary hypertension raises resting pulmonary vascular
resistance roughly sixfold (resting mPAP near 43 to 44 mmHg with normal left
atrial pressure) and stiffens the right ventricle (Trip 2015; Oakland 2021;
Pilkington 2015; McGlothlin 2022). Chronic pressure overload narrows right
ventricular homeometric reserve (Tello 2019; disrupted by cardiac sympathetic
blockade in porcine pulmonary-artery banding in Missant 2011; acute RV
afterload failure in Arrigo 2024; sevoflurane RV contractility depression in
porcine PVR elevation in Kerbaul 2006), making output vulnerable to
hypercapnia, hypoxemia, nitrous oxide (Schulte-Sasse 1982), aggressive fluid
loading, or RV ischemia when `MAP - mPAP` drops below 30 mmHg. Phenylephrine
raises PVR and can lower cardiac output (Kwak 2002), whereas norepinephrine
supports RV coronary perfusion pressure and vasopressin spares PVR (cardiac
surgery PH in Tayama 2007; human vascular rings in Currigan 2014).

Unheld chronic preoperative ACE inhibitor or ARB therapy increases
post-induction hypotension (Colson 1992; Coriat 1994; Brabant 1999; Bertrand
2001; Roshanov 2017; Marcucci 2023; Legrand 2024) and post-bypass vasoplegia
(Tuman 1995; Mekontso-Dessap 2001). It blunts alpha-1 pressor responsiveness
(Licker 1996) while preserving vasopressin responsiveness (terlipressin versus
norepinephrine in Boccara 2003; prophylactic post-CPB vasopressin in Morales
2003), and amplifies perioperative anaphylaxis (mast-cell priming in Nassiri
2015).

Chronic preoperative beta-blocker therapy lowers resting heart rate and blunts
sympathetic tachycardia across laryngoscopy, intubation, hemorrhage, and
surgery (Pontén 1983; Stone 1988; Sear 1994), increases spinal bradycardia
risk (Carpenter 1992), attenuates catecholamine inotropy (dobutamine in heart
failure) while sparing PDE-3 inhibition with milrinone (Lowes 2001; enoximone
versus dobutamine in Metra 2002, extended to milrinone), and worsens
catecholamine-refractory anaphylaxis (Nassiri 2015).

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
(Ansari 2025). From 20 weeks onward, the supine position compresses venous
return and left lateral tilt restores it (Humphries 2019).

Pregnancy also lowers FRC, increases ventilatory drive and lowers resting PaCO₂
(Contreras 1991), and stiffens the chest wall at term while keeping intrinsic
lung compliance intact (Gee 1967; Marx 1970). Inhaled MAC declines by up to 28%
by 14 weeks (extrapolated through term from 8-to-12-week isoflurane data in Gin
and Chan 1994), propofol effect-site EC₅₀ falls modestly (extrapolated from
early-pregnancy predicted Ce data in Mongardon 2009 and kept modest because
Higuchi 2001 found no significant venous C₅₀ shift), and central distribution
volumes expand with maternal blood and extracellular water (Dallmann 2017;
Ansari 2025). Drug-specific pregnancy changes for local anesthetics, insulin,
and neuraxial block are noted in their sections.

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
| Remimazolam | Eleveld 2025 arterial model with its opioid covariate, age- and sex-scaled carboxylesterase-1 clearance (preserved in renal impairment and slowed in severe hepatic impairment; Stöhr 2021), and mass-conserving inactive CNS7054 metabolite tracking (Schüttler 2020) |
| Etomidate | Arden 1986, with age-dependent central volume and clearance; clearance scales with hepatic function (Van Hamme 1978) |
| Ketamine | Kamp 2020, with hepatic clearance scaling, a cardiac-output effect site (S-ketamine equilibration in Kamp 2021 applied to racemic ketamine), and a faster calibrated heart-rate effect site |
| Dexmedetomidine | Hannivoort 2015 arterial model with lean-weight clearance and partial adipose scaling above BMI 27 (Morse 2020), CO-linked clearance (Dutta 2000), renal preservation (De Wolf 2001), hepatic scaling (Weerink 2017), and separate BIS, sedation, chronotropic (Colin 2017a, 2017b), sympatholytic, and vascular effect sites (Bloor 1992; Talke 2003) |
| Lidocaine | Foong 2025, with cirrhosis enlarging volumes and lowering hepatic clearance (Thomson 1973), plus a biphasic epidural absorption pool slowed by epinephrine |
| Bupivacaine and ropivacaine | Olofsen 2008 arterial model (levobupivacaine applied to bupivacaine; Burm 1987, 1994; Lee 1989; Emanuelsson 1997), with cirrhosis scaling (ropivacaine data in Jokinen 2007 extended to bupivacaine) and epinephrine-slowed epidural absorption pools |
| Naloxone and flumazenil | Naloxone uses Yassen 2007b (consistent with Ngai 1976 and Dowling 2008); flumazenil uses a two-compartment model anchored to Roncari 1986 and Klotz and Kanto 1988 |
| Methylene blue | Calibrated two-compartment model for methemoglobin reduction, propofol sparing, and vasoplegia rescue |
| Amiodarone | Korth-Bradley 1996, with hepatic clearance scaling and separate effect sites for bolus vasodilation, contractility and rhythm conversion, and sinus slowing |
| Rocuronium | Kleijn 2011, scaled toward ideal body weight in obesity (Meyhoff 2009); cirrhosis enlarges early distribution volumes (Khuenl-Brady and Sparr 1996; Magorian 1995) and lowers clearance (van Miert 1997) |

Models for succinylcholine, sugammadex, neostigmine, dantrolene, inhaled MDI
albuterol (airway-depot retention with pulmonary-perfusion-gated systemic
spillover; Dhand 1996; Duarte 1996), cardiovascular drugs, furosemide, insulin,
heparin, protamine, and tranexamic acid are covered in their own sections below.
In obesity, central volumes and clearances for most intravenous drugs scale with
lean body mass, whereas deep lipophilic peripheral compartments, succinylcholine
(Ingrande and Lemmens 2010), and dantrolene retain total-body-weight scaling.

Inhaled anesthetics move among lung, blood, vessel-rich, muscle, bulk fat, and
perivisceral fat compartments (Davis and Mapleson 1981; Yasuda 1991; Eger and
Saidman 2005). Lean tissue volumes scale with fat-free mass while excess mass
expands bulk fat, and a perivisceral fat pool exchanges volatile agent directly
with the vessel-rich group by intertissue diffusion (consistent with 8-hour
volunteer sevoflurane kinetics in Eger 1997). Bulk adipose blood flow rises
sublinearly with fat volume so total fat perfusion increases while flow per unit
fat mass declines in obesity (Summers 1996; Frayn and Karpe 2014).

Sevoflurane uses measured human blood:gas and tissue:blood partition
coefficients (Strum and Eger 1987; Yasuda 1989) alongside well-stirred hepatic
metabolism (~3.3% of 1-hour uptake in Shiraishi and Ikeda 1990, scaled by lean
mass, hepatic function, perfusion, and core temperature). Moderate cardiac
output falls preserve peripheral flow shares (rat muscle microsphere data in
Conzen 1992, extended to fat). Below 70% of resting cardiac output, flow shifts
from muscle and fat toward vessel-rich organs while cerebral autoregulation
preserves brain uptake, so hemorrhagic shock speeds up the rise in brain MAC.
The brain effect site equilibrates at resting cerebral perfusion (Davis and
Mapleson 1981), decoupled from lumped VRG volume and perivisceral diffusion.

Clinical effects follow brain partial pressure expressed as age-, pregnancy-,
and temperature-adjusted MAC (Mapleson 1996; Nickalls and Mapleson 2003; Gin
and Chan 1994). Core hypothermia increases volatile blood:gas solubility while
lowering MAC continuously down to 18 °C (extrapolated from 29 to 39 °C blood
solubility in Lockwood 1997 and 27 to 37 °C rat halothane and isoflurane MAC
data in Vitez 1974), conserving dissolved tissue mass and slowing uptake and
washout.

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

- Non-renal clearances for flow-dependent drugs (such as fentanyl, lidocaine,
  morphine, hydromorphone, etomidate, ketamine, dexmedetomidine, and vasoactive
  or local anesthetic agents) scale with cardiac output, with fentanyl and
  lidocaine anchored to anesthetized output (Bae 2020; Foong 2025) and
  dexmedetomidine following Dutta 2000. Low-extraction hepatic drugs
  (midazolam, dantrolene, and amiodarone) decline more gently as output falls.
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
given during arrest waits for chest compressions to circulate it, sugammadex
binding waits for circulatory mixing, and endogenous norepinephrine spillover
stops without flow. Intravascular elimination continues without flow for
remifentanil, succinylcholine, esmolol, and clevidipine (blood esterases),
nitroglycerin (vascular and blood denitration), and adenosine (erythrocyte
uptake).

## Target-controlled infusion

Target-controlled infusion (TCI) varies infusion rates within pump limits to
reach a predicted plasma or effect-site target. Propofol, remimazolam,
remifentanil, fentanyl, and dexmedetomidine support plasma or effect-site
targeting.

As in clinical pumps, TCI for propofol, remimazolam, remifentanil, fentanyl,
and dexmedetomidine uses only age, weight, height, and sex (plus the opioid
covariate for propofol and remimazolam). The
pump prediction does not account for sampled patient variability, pregnancy,
measured creatinine clearance, organ impairment, blood loss, low cardiac output,
or midazolam interactions, so actual patient concentrations can drift
away from the pump target. After major blood loss, for instance, actual
propofol and remifentanil concentrations rise above the displayed target.

Population pump models ignore manual boluses, reset their drug history when
restarted after a manual infusion, and retain their own history across a stop.
Changing a target keeps the active plasma or effect-site mode, and setting a
manual rate turns off TCI for that drug. When a session starts in steady-state maintenance, enabling TCI initializes a
30-minute pump history instead of manual infusions.

## Anesthetic drug effects

Separate effect sites govern BIS, clinical responsiveness, and ventilatory
drive.

| Endpoint | Model |
|----------|-------|
| Baseline BIS | Eleveld 2018 propofol BIS model (keeping Eleveld's uncapped age-dependent delay) combined with calibrated sigmoid-Emax curves for sevoflurane, etomidate, midazolam, remimazolam, and dexmedetomidine, plus a paradoxical ketamine shift; non-propofol agents, volatiles, temperature, and arousal share an 18-second monitor lag cap (Pilge 2006) |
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
tolerance of laryngoscopy also rises gently with age.

For clinical responsiveness, other opioids convert to remifentanil equivalents,
and etomidate and midazolam convert to propofol equivalents adjusted for
patient age and endpoint. For BIS, etomidate uses its own age-invariant
sigmoid-Emax curve (Kaneda 2011; Arden 1986), with late supratherapeutic burst
suppression calibrated so routine 0.2 to 0.4 mg/kg boluses bottom near 34 to 53
without early burst suppression (Lallemand 2003; Möller Petrun and Kamenik
2013).

Midazolam uses an age-scaled sigmoid-Emax BIS curve approaching an EEG plateau
near 48 above burst suppression (Glass 1997; Morse 2002; Albrecht 1999), cannot
abolish movement to surgical incision alone, and preserves spontaneous
breathing with a modest rise in PaCO₂ (Marty 1986a). Co-administered with
propofol, etomidate, or sevoflurane, midazolam acts synergistically for
hypnosis (Short 1992; Hendrickx 2008) and volatile MAC sparing (halothane data
in Inagaki 1993, extended to sevoflurane; Hendrickx 2008), with smaller BIS
synergy than hypnotic synergy (Wilder-Smith 2001; Vuyk 2004).

Remimazolam acts at the same GABA-A benzodiazepine site with faster onset and
esterase offset than midazolam (Schüttler 2020; Doi 2020; Chae 2022; Eleveld
2025). Its BIS curve reaches a higher surgical plateau (~50 to 58) than
propofol at equivalent unresponsiveness (Doi 2020; Shirozu 2022; Eleveld 2025),
acts synergistically with propofol, sevoflurane, and opioids for hypnosis (Zhou
2024; Vellinga 2025) while leaving upper-airway reflexes less suppressed than
propofol, and produces milder solo respiratory depression that becomes strongly
synergistic with opioids (Schüttler 2020; Doi 2020). Prolonged high-dose
infusions also build slow calibrated partial acute tolerance. Flumazenil
competitively reverses remimazolam hypnosis and respiratory depression, with
dose- and clearance-dependent resedation as short-lived flumazenil clears faster
than residual remimazolam (Masui 2023; Oh 2023; Li 2026).

Nitrous oxide and ketamine also depress responsiveness. Ketamine adds to opioid
analgesia and blunts responses to noxious stimuli; alone it leaves awake BIS
unchanged (Suzuki 1998), whereas during depressed background anesthesia or
sedation it shifts BIS upward through high-frequency cortical activity that
persists under neuromuscular block (S-ketamine spectral entropy under
rocuronium in Maksimow 2006). The shift is calibrated to be small at 0.2 mg/kg
(Faraoni 2009; Sengupta 2011), moderate at 0.4 to 0.5 mg/kg (Hirota 1999; Sakai
1999; Vereecke 2003; Hans 2005; Sengupta 2011), and near +20 points at
1.0 mg/kg (Hayashi 2007), tapering to zero at awake baseline and deep
electrocerebral silence so BIS stays monotonic in every depressant hypnotic.

Dexmedetomidine lowers BIS along a sleep-like curve approaching a plateau above
burst suppression (Colin 2017a; Kasuya 2009; Kaskinoro 2011) while patients
remain rousable at sedative concentrations (`loc` stays low with age-dependent
sensitivity; Colin 2017a; Weerink 2019). Under sub-anesthetic background depth,
noxious stimulation transiently shifts dexmedetomidine's BIS EC₅₀ rightward
before relaxing back toward sleep (Colin 2017a). With remifentanil,
dexmedetomidine deepens BIS without shifting clinical stimulus tolerance
(applied to BIS from Patient State Index data in Weerink 2019). Co-administered
with propofol or sevoflurane, it lowers propofol loss-of-responsiveness
requirements (Dutta 2001; Peden 2001) and reduces BIS-guided propofol and
sevoflurane requirements symmetrically (Ohtani 2008; Le Guen 2014) while
lowering somatic sevoflurane MAC modestly (Fragen and Fitzgerald 1999).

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
respiratory drive is intact; upper-airway reflex suppression excludes ketamine
and caps etomidate well below propofol (Erhan 2003; Uzun 2007). Laryngospasm
does not occur during cardiac arrest or anoxic brainstem failure, resolves slowly
under light anesthesia without positive airway pressure, and breaks rapidly with
succinylcholine, positive airway pressure, or an intravenous propofol bolus
acting at the fast clinical-response site (pediatric series in Afshan 2002;
three-patient report in Nawfal and Baraka 2002).

Propofol lowers baseline blood pressure without blunting the cardiovascular
response to laryngoscopy, whereas opioids blunt that response (Kazama 1997).
This interaction uses propofol at the slower BIS effect site because it was
calibrated at steady concentrations; during the first minutes after an
induction bolus, the faster clinical-response site reaches roughly twice that
concentration. Etomidate, midazolam, and remimazolam are excluded from
cardiovascular stimulus attenuation because none blunts sympathetic pressor
surges alone nor reduces opioid or volatile MAC-BAR requirements (Samuelson
1981; Stockham 1988; No 2015; Jiang 2023; Hao 2025), though all three
contribute to sustained hypnosis for intubation readiness.

Cardiovascular stimulus attenuation is evaluated separately from somatic
movement and EEG arousal across three monotonic pathways:

- **Mu-opioids with propofol potentiation:** Mu-opioids combine additively in
  remifentanil equivalents via isoflurane MAC reduction (Lang 1996; McEwan
  1993) and blunt pressor and HR surges along separate curves with saturable
  propofol potentiation. This unified pathway spans propofol-free etomidate
  intubation (Jiang 2023; Hao 2025), routine propofol-opioid intubation and
  incision (Billard 1994; Kazama 1998b; Guignard 2000; Albertin 2005; Sawano
  2013), and deep propofol-fentanyl intubation (Kazama 1997).
- **Volatile MAC-BAR:** Sevoflurane MAC-BAR (with additive nitrous oxide;
  Daniel 1998) is lowered by mu-opioids and ketamine under a shared saturating
  ceiling (up to ~92% opioid sparing at skin incision in Katoh 1999a, ~85% at
  laryngoscopy in Bi 2013, and 38 to 40% ketamine sparing for pneumoperitoneum
  in Chen 2021, extended across surgical and airway stimuli), checked against
  remifentanil MAC-BAR at incision (Albertin 2004). Scaling from incision to
  tracheal intubation preserves realistic surges under moderate sevoflurane
  plus an opioid (Katoh 1999b; Albertin 2005; Takaki 2024).
- **Adjuncts:** Ketamine adds bounded direct NMDA antinociception (Satsumae
  2001), intravenous lidocaine adds saturable attenuation capped at 25% (Wilson
  1991; Kindler 1996; Qi 2013), therapeutic magnesium sulfate blunts intubation
  catecholamine surges (James 1989), and dexmedetomidine lowers sevoflurane
  MAC-BAR steeply (pneumoperitoneum MAC-BAR in Yuan 2025, extended across
  stimuli) while adding spinal alpha-2 blunting to mu-opioid intubation
  attenuation (Lawrence and De Lange 1997; Kunisawa 2009).

Emerging through Stage II light anesthesia with an endotracheal tube and
recovered neuromuscular transmission triggers tracheal-tube bucking and
coughing. Active expiratory pressure spikes airway pressure alongside transient
MAP and HR surges that opioids, lidocaine, and dexmedetomidine attenuate
(Minogue 2004; Güler 2005; Lee 2009a, 2011). Smooth extubation uses a lower
airway-reflex intensity than laryngoscopy (Inomata 1999; Lee 2009a), and
removing a tracheal tube during active circulation elicits a 5-minute
sympathoadrenal MAP, HR, and BIS arousal surge attenuated by opioids and
esmolol (Dyson 1990; Lowrie 1992; Nishina 1995; Shajar 1999; Lee 2009a).
Removing an SGA (Mathew and Mathew 2015; Ombaka 2019) or an ETT (Asai 1998), or
decannulating a FONA in AnaSim, during Stage II opens the same airway-reflex
window; non-drug coma (cerebral ischemia or CO₂ narcosis) suppresses these
reflexes alongside anesthetic drugs.

Supraglottic airway (SGA) and oropharyngeal airway (OPA) placement elicit
smaller, shorter hemodynamic surges than tracheal intubation (Hickey 1990;
Wilson 1992) that opioids strongly attenuate (Kazama 1998a). Placed under light
anesthesia without paralysis, SGA and OPA insertion can trigger BIS arousal and
laryngospasm along device-specific tolerance thresholds (Tagaito 1998; Casati
1999; Tanaka 1999; Heyse 2012), with a lower partial-spasm ceiling for OPA than
for hypopharyngeal SGA seating; aborted awake attempts cause only a brief
pressor bump without glottic spasm. Emergency cricothyrotomy (eFONA) triggers a
calibrated cervical stimulus matching tracheal intubation's cardiovascular, BIS,
and opioid-blunting scale while bypassing glottic laryngospasm.

Peak HR and MAP surges at intubation follow Ebert 1992, 1995, with HR peaking
ahead of arterial pressure (35 s vs 45 s; calibrated from staggered peaks in
Takahashi 2002b). Post-intubation recovery follows Billard 1994 and Sawano 2013
(including the SV-to-SVR split), checked against Hayakawa-Fujii 2001. Recorded
case replays use a clinical intubation profile with the same staggered peak and
intubation blunting intensity (Albertin 2005) that decays three times more
slowly after 45 s, calibrated to VitalDB TIVA and propofol-sevoflurane
inductions ([validation guide](../validation/vitaldb/README.md#notes)) while
returning to baseline within 5 minutes after etomidate and fentanyl.

Ongoing surgery combines a drug-attenuated sympathetic response (raising HR and
vascular resistance under light anesthesia in Inada 1997, Katoh 1999a, and
Albertin 2005, plus a calibrated stroke-volume rise) with a persistent rise in
vascular resistance that anesthetics do not abolish. The acute skin-incision
surge holds through 5 minutes and adapts partially over 5 to 15 minutes as the
unblocked vasoconstrictor plateau develops with a 5-minute time constant.
Opioids suppress the sustained HR surge (Jung 2012), while the unblocked
plateau matches the pre-incision to intraoperative MAP rise in open supine
VitalDB TIVA cases and near Katoh's MAC-BAR concentrations. Insufflation
effects are covered under [Laparoscopic pneumoperitoneum](#laparoscopic-pneumoperitoneum).
Septic shock abolishes this surgical rise. Nociception resets slow MAP feedback
just as it resets the baroreflex, so pressor responses persist while surgical
stimulation continues.

In the browser interface, maintenance sessions and intraoperative crisis cases
start during surgery, whereas emergence cases start after surgery ends.

## Neuromuscular block

The [neuromuscular model](../anasim/patient/pd/nmba.py) uses Kleijn 2011 for
rocuronium and sugammadex pharmacokinetics and prejunctional TOF equilibration,
paired with a faster postjunctional first-twitch (T1) effect site and separate
T1 and TOF-fade Hill curves calibrated to onset-versus-recovery fade hysteresis
and spontaneous recovery data (Carroll 1998; Lowry 1998; Jeong 2003; Kim 2012a;
Lee 2016; Şahin 2019; Schmartz 2021).

Sevoflurane potentiates TOF fade more strongly than T1 depression (Kleijn 2011;
Lowry 1998; prolonged T1 and PTC recovery in Jeong 2003 and Şahin 2019) without
slowing bolus onset (Lowry 1998; Lee 2016). Peripheral NMJ volatile
equilibration uses a 12-minute half-time so potentiation approaches steady
state by 30 minutes (vecuronium equilibration in Suzuki 2000 extended to
rocuronium; Lowry 1998) and continues gently above 1 MAC, whereas high-perfusion
central muscles track arterial MAC directly. Nitrous oxide equilibrates faster
(0.5-minute half-time) with smaller potentiation (vecuronium data in Fiset
1991). Hypothermia slows rocuronium clearance and equilibration (extrapolated
from vecuronium in Caldwell 2000) and increases sensitivity below 32.5 °C
(hypothermic CPB data in Smeulers 1995). Hypermagnesemia lowers effective
rocuronium EC₅₀, prolonging block and allowing recurarization during shallow
recovery (rocuronium in Kussman 1997 and Czarnetzki 2010; vecuronium in
Fuchs-Buder 1995 and Fuchs-Buder and Tassonyi 1996, extended to rocuronium).

Sugammadex binds free rocuronium in plasma, accelerates saturable effect-site
washout across 2 to 16 mg/kg (Kleijn 2011; Pühringer 2008), and clears the
bound complex at sugammadex's rate. Severe renal impairment slows elimination
of sugammadex and the complex sharply while preserving rapid reversal (Staals
2010), and acute renal hypoperfusion scales only the remaining renal clearance
share. A perijunctional rocuronium buffer reproduces transient rebound weakness
after sub-therapeutic sugammadex doses (Eleveld 2007). Both drugs use measured
creatinine clearance when supplied, or estimate it from age and renal function.

Neostigmine uses two-compartment pharmacokinetics with 53% renal clearance
(Cronnelly 1979) and separate cardiac and neuromuscular junction effect sites.
At the NMJ, acetylcholinesterase inhibition raises effective rocuronium EC₅₀
toward a saturable competitive ceiling, reversing moderate and shallow blocks
dose-dependently over minutes (rocuronium in Blobner 2010, Schaller 2010,
Kaufhold 2016, and Thilen 2023; cisatracurium in Kirkegaard 2002) while leaving
deep block unreversed (Jones 2008). Given after near-complete recovery,
neostigmine produces cholinergic desensitization that modestly reduces
upper-airway dilator tone even when peripheral TOF stays near normal
(Herbstreit 2010), and giving it without adequate antimuscarinic protection
triggers M3 muscarinic bronchospasm amplified in COPD (Pratt 1988; Hazizaj and
Hatija 2006).

Train-of-four (TOF) reflects the adductor pollicis. The diaphragm and larynx
are more resistant to rocuronium and recover earlier (Cantineau 1994a; Plaud
1995; Dhonneur 1999), with faster laryngeal equilibration (Plaud 1995).
Spontaneous breathing and vital capacity recover before full TOF recovery,
while upper-airway inspiratory flow remains impaired until TOF nears normal
(Eikermann 2003). Residual neuromuscular block and severe hypermagnesemia lower
pharyngeal dilator tone and raise upper-airway closing pressure (Herbstreit
2009), making collapse more likely under hypnotics (and even when awake during
severe weakness as a simulator calibration). Depolarizing and nondepolarizing
blocks share the same passive pharyngeal floor so passive apneic oxygenation
remains possible.

Succinylcholine uses Roy 2002 PK, twitch onset and recovery calibrated to
Kopman 2003, central muscle sensitivity from Dhonneur 1999, and faster central
equilibration that relieves laryngospasm at sub-intubating doses (Chung and
Rowbottom 1993). Phase I block depresses single twitch without TOF fade and
releases skeletal-muscle potassium (Martyn and Richtsfeld 2006), whereas high
cumulative exposure produces Phase II fade and central weakness (Lee 1975).
Sub-paralyzing rocuronium pretreatment shifts Phase I succinylcholine EC₅₀
rightward (calibrated from d-tubocurarine pretreatment in Szalados 1990),
delaying onset and shortening block duration (Kim 2014). Recent neostigmine
inhibits plasma butyrylcholinesterase and prolongs Phase I succinylcholine two-
to threefold without premature Phase II fade (Sunew and Hicks 1978; vecuronium
reversal in Fleming 1996), prolonged further when renal impairment retains
neostigmine (Bishop and Hornbein 1983) alongside reduced uremic
butyrylcholinesterase activity (Ryan 1977). Once established Phase II block
develops, neostigmine antagonizes it (Donati and Bevan 1985).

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

**Midazolam** has a flat cardiovascular response at low premedication
concentrations (Frölich 2011) and saturates to a mild fall in vascular
resistance, venous return, and MAP at induction doses (Forster 1980; Lebowitz
1982; Marty 1986a, 1986b; Sunzel 1988). Its arterial sympatholysis and venous
pooling overlap sub-additively with propofol and sevoflurane (Tzabar 1996;
Wilder-Smith 2001; Win 2007; Koh 2017). High opioid concentrations unmask
deeper midazolam vasodilation and venous pooling while sympathetic tone remains
intact (Samuelson 1981; Heikkilä 1984), attenuating once propofol or
sevoflurane has already withdrawn central sympathetic outflow.

**Remimazolam** produces less post-induction hypotension and smaller SVR drops
than propofol across routine and cardiac surgical inductions (Doi 2020; Qiu
2022; Fechner 2024; Min 2025), paired with a mild vagolytic resting heart-rate
rise (Schüttler 2020; Kleiman 2020) and asymmetric baroreflex preservation
(Itaya 2026).

**Etomidate** preserves baroreflex control (Ebert 1992) and lowers blood
pressure very little alone in healthy adults (Gooding and Corssen 1977; canine
comparison in Brüssel 1989). Combined with opioids and advancing age, it adds a
slower fall in vascular resistance, venous return, and stroke volume (Lindeburg
1982; Larsen 1988; Stockham 1988; Weiss-Bloom and Reich 1992; Kaneda 2011;
Möller Petrun and Kamenik 2013; Hannam 2019; Hao 2025) while still preserving
pressure better than propofol (Reich 2005; Schonberger 2022). During
established propofol or sevoflurane maintenance, etomidate's cardiovascular
effects overlap sub-additively with the background anesthetic.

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
Talke and Stapelfeldt 2006), and high neuraxial block limits further central
sympatholytic hypotension (spinal bupivacaine in Kaya 2010) while preserving
vagal bradycardia and peripheral vasoconstriction; co-induction also reduces
propofol-opioid induction drops (Kunisawa 2009). Severe acidemia blunts
peripheral alpha-2B vasoconstriction (rat microvessel data in
McGillivray-Anderson and Faber 1990) alongside catecholamine attenuation.

### Reflexes

MAP feedback adjusts HR or vascular resistance depending on rhythm, anesthetic
depth, blood gases, and surgical stimulation. When muscarinic block or a fixed
rhythm prevents heart-rate slowing, high MAP lowers endogenous vascular
resistance instead, matching the drop in systemic resistance when output rises
at steady pressure under atropine or pacing (Weissler 1957; Tweed 1972). That
compensation stops during pulseless rhythms, electrical silence, chest
compressions, and anoxic failure.

Anesthesia blunts the baroreflex and the tachycardia of blood loss (Ebert 1992;
Sellgren 1994). During mild-to-moderate blood loss up to 20% of blood volume
under general anesthesia, HR stays nearly flat as stroke volume and MAP fall
(Kungys 2009; Pizov 2012); severe hemorrhage beyond 20% partly breaks through
until terminal shock. Older adults have lower cardiovagal gain and weaker
reflex tachycardia while keeping baroreflex vascular control (Kardos 2001;
Laitinen 2004; Monahan 2007). Awake blood loss raises HR modestly through 15 to
20% volume loss (Johnson 2014) and rises further during severe central
hypovolemia (awake LBNP in Xiang 2018), though clinical hemorrhage often occurs
without tachycardia (Reisner 2018). Acute normovolemic anemia lowers viscosity
and triggers compensatory rises in stroke volume and HR, more strongly awake
than anesthetized (Ickx 2000). Severe hypoxia slows HR, depresses contractility,
and blunts reflex tachycardia.

Under propofol, MAP has little effect on HR (Garraza-Obaldia 2024). Propofol
depresses central sympathetic outflow and baroreflex tachycardia over a
2.8-minute half-time (Ebert 2005; Sawano 2013), attenuates fast pressor
baroreflex slowing (Sato 2005), and leaves slow pressure-induced HR slowing
intact (Takahashi 2002a). Opioids suppress reflex tachycardia without blunting
reflex slowing and add central bradycardia stronger for remifentanil than
fentanyl (Stanley and Webster 1978; Komatsu 2007; Vettorello 2008; Poterman
2017; Sjøen 2024).

Awake hypercapnia activates central sympathetic drive (raising HR, stroke
volume, output, and MAP) while directly dilating resistance vessels (Cullen
and Eger 1974); anesthesia or CNS depression suppresses the sympathetic limb so
direct CO₂ vasodilation lowers pressure further (Ebert and Muzi 1994). Awake
hypoxemia triggers chemoreflex tachycardia, inotropy, and vasoconstriction
against local hypoxic vasodilation, amplified synergistically by concurrent
hypercapnia (Kontos 1967; Rowell 1989; Somers 1989). Extending anesthetic
carotid-body depression (halothane in Knill and Gelb 1978; propofol in Blouin
1993) to the cardiac limb, AnaSim blunts mild hypoxic tachycardia under
anesthesia while applying a calibrated breakthrough below PaO₂ 55 mmHg.
Arteriolar CO₂ vasodilation clears faster on return to normocapnia than it
develops, COPD shifts the chemoreflex PaCO₂ setpoint upward, and heart failure
blunts cardiac and vasodilator responses. Septic shock and moderate-to-severe
anaphylaxis add persistent tachycardia and blunt slow endogenous vascular and
stroke-volume feedback so untreated distributive shock does not self-correct.

### Preload and heart rate

Blood loss lowers filling pressure and preload. Reflex venoconstriction and
transcapillary refill from the interstitium compensate initially, though severe
hemorrhage exhausts venous recruitment and blunts pressor responsiveness
(porcine hemorrhage in Meybohm 2007; preload-dependent venous return in Maas
2013). Exogenous alpha-1 agonists recruit stressed venous volume above the
anatomical floor even under ganglionic or neuraxial sympathetic block (canine
venous control in Appleton 1985), while a non-recruitable unstressed floor
prevents vasopressors from restoring filling beyond roughly half of blood
volume without fluid or blood replacement. Venous compliance scales with
baseline blood volume so resting filling pressure stays consistent across body
sizes.

High intrathoracic pressure from PEEP or a closed adjustable pressure-limiting
(APL) valve raises right atrial pressure and impedes venous return, halting
return if it exceeds mean systemic filling pressure. Positive pleural pressure
transmits nearly 1:1 into intracavitary left atrial pressure (Bellemare 2007;
severe ARDS PEEP in Teboul 1989), while transmural filling pressure governs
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

**Vasopressin** follows label PK (DailyMed 2025) and raises SVR via V1
receptors with mild reflex HR slowing (Ebert 1986), calibrated around
0.04 U/min in vasodilatory shock. Because it bypasses adrenoceptors, its
pressor effect persists during adrenergic blockade, anaphylaxis, septic shock,
and brain death, whereas reflex HR slowing vanishes once brainstem autonomic
control fails (brain-dead donors in Pennefather 1995), and severe acidemia
causes only mild attenuation (Bauer 2022).

**Dobutamine and milrinone:** Dobutamine (Kates and Leier 1978) and largely
renally cleared milrinone (Baim 1983; DailyMed 2026) raise stroke volume and HR
while lowering SVR (Magnani 1977; Baim 1983). Dobutamine's HR response rises
across stress doses (Daly 1997) and lowers PVR during acute massive pulmonary
embolism (Jardin 1985b). Milrinone adds stronger arterial, venous, and
pulmonary vasodilation (post-bypass PVR reductions in Feneck 1992) that unloads
high filling pressures and stays intact during beta blockade, heart failure,
acidemia, anaphylaxis, and sepsis where beta-agonist responses are blunted
(Fowler 1986; Schotola 2012; Hernández 2013).

**Receptor pooling and saturation:** Stacked catecholamines saturate on a
shared myocardial beta-1 pool (Hernández 2013; Levy 1997) while
norepinephrine's preload-mediated anesthetic stroke-volume recovery acts
separately. Alpha-1 vasoconstriction saturates before beta-2 vasodilation acts
in parallel, norepinephrine and phenylephrine share sub-additive splanchnic
venous recruitment, and combined alpha-1 plus V1 vasoconstriction compresses
smoothly only above single-agent ceilings so septic-shock vasopressin rescue
stays uncompressed (Tsuneyoshi 2001; Patel 2002).

**Esmolol and labetalol:** Esmolol uses two-compartment blood-esterase PK
independent of cardiac output or organ function (de Bruijn 1987; Flaherty 1989;
Wiest 1995) with predominantly selective beta-1 blockade (Sum 1983; Gold 1989;
Oxorn 1990; Miller 1991; Wiest and Haney 2012) and modest partial beta-2
spillover at high bolus peaks (modeled after atenolol in Hiatt 1985). Labetalol
uses age-dependent hepatic PK (Daneshmend and Roberts 1982; McNeil and Louis
1984; Abernethy 1987; organ-impairment PBPK in Hafsa 2022) and blocks beta-1,
beta-2, and alpha-1 receptors with roughly sevenfold higher IV beta than alpha
potency (Richards 1977), blunting epinephrine-driven hypokalemia and
hyperlactatemia. Competitive antagonists scale effective agonist concentrations
by occupancy and split resting HR slowing into a smaller basal component below
78 bpm (Jose and Collison 1970; Abernethy 1987) and a stronger sympathetic
component above 78 bpm (Daneshmend and Roberts 1982; Hiatt 1985; Reilly 1985;
Gray 1987; Gold 1989; Menigaux 2002), alongside reflex attenuation and rate
control in atrial fibrillation and SVT.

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

Nitroglycerin uses a two-compartment vascular-clearance model (ng/mL) with
extrahepatic blood and vessel-wall denitration largely independent of hepatic
or renal function, paired with a slower peripheral compartment reflecting
active dinitrate offset (McNiff 1981; Armstrong 1982a, 1983; Noonan 1985). Low
infusion rates predominantly dilate systemic venous capacitance to lower
stressed volume, CVP, and LAP while leaving SVR nearly unchanged, whereas
higher concentrations also lower arteriolar SVR and MAP (Kaplan 1976; Miller
1976; Imhof 1980; Flaherty 1982; Levy 2007). In coronary artery disease,
nitroglycerin dilates epicardial stenoses, preserves collateral perfusion, and
unloads LV filling pressure, improving subendocardial oxygen balance and
reducing ST depression (Kaplan 1976; Chiariello 1976; Mann 1978; Brown 1981).

Nitroglycerin inhibits hypoxic pulmonary vasoconstriction to increase
intrapulmonary shunt and lower PaO₂ (post-CABG data in Anjou-Lindskog 1982,
1984), lowers pulmonary vascular resistance, and shows an attenuated PaO₂ fall
in COPD (Casthely 1982). Cerebral venodilation raises ICP, with a steeper rise
when intracranial compliance is reduced (craniotomy and hydrocephalus data in
Cottrell 1980 and Ghani 1983, coupled to postanoxic cortical injury).
Continuous multi-hour infusions gradually build partial hemodynamic tolerance
that recovers during drug-free intervals (Elkayam 1987; Packer 1987; Zimrin
1988).

### Nicardipine

Nicardipine uses a three-compartment intravenous model (ng/mL) with
predominantly hepatic elimination (slowed in cirrhosis and uremia; Razak 1990;
Ahmed 1991) and a weight-scaled deep lipophilic peripheral volume, reproducing
1-to-2-minute bolus blood-pressure onset and prolonged offset after multi-hour
infusions (Cook 1990; Cheung 1990, 1999; Bernard 1991, 1992). As a selective
arterial dihydropyridine vasodilator, it lowers SVR and MAP while preserving
venous capacitance and filling pressures (Wallin 1989; Bernard 1991; Halpern
1992). In HFrEF, afterload unloading raises cardiac output through
ventriculo-arterial coupling despite mild high-concentration negative inotropy
(Aroney 1989; van Wezel 1989; Schwartzenberg 2012).

Nicardipine inhibits hypoxic pulmonary vasoconstriction and worsens hypoxemia
(Vincent 1997; Suard 2025) while leaving intracranial pressure unchanged
(Nishiyama 2000). Microvascular coronary dilation raises flow in normal vessels
but saturates against the stenosis-limited coronary flow reserve ceiling in
fixed CAD, so diastolic hypotension or reflex tachycardia still worsens
subendocardial ischemia (Rousseau 1984; Lambert 1985, 1987; Thomassen 1987;
Aarnoudse 2004). AnaSim also models stronger PVR reduction when baseline
pulmonary vascular resistance is elevated and neutral AV-nodal conduction.

### Clevidipine

Clevidipine uses an infusion-only two-compartment whole-blood esterase model
(ng/mL; initial half-life ~1 min, terminal ~15 min; Ericsson 1999a, 1999b,
2000; Bailey 2002) whose clearance is independent of hepatic function, renal
function, and cardiac output, continues intravascularly without flow, and slows
during core hypothermia (in vitro blood hydrolysis in Ericsson 1999a;
hypothermic CPB in Vuylsteke 2000). Like nicardipine, it selectively dilates
systemic arterioles while preserving venous capacitance and filling pressures
(Kieler-Jensen 2000; Powroznyk 2003; Aronson 2008), unloads HFrEF afterload to
support cardiac output, inhibits hypoxic pulmonary vasoconstriction, leaves
intracranial pressure and cerebral CO₂ reactivity unchanged (Lemkuil 2016), and
triggers the same non-blocking advisories during active LAST and MH or
dantrolene therapy.

### Adenosine

Adenosine uses a bolus-only whole-blood erythrocyte-uptake model (mcg/mL,
plasma half-life about 1.2 s; Klabunde 1983; Möser 1989) coupled to a
nine-stage circulation-gated transit chain (six peripheral venous stages and
three distal cardiac stages). Peripheral boluses reach the AV node in about 10
to 15 seconds, whereas central venous boluses (engaged when a central line is
placed) enter the three cardiac stages directly for about 5-second onset and
roughly twofold higher cardiac potency (McIntosh-Yellin 1993). A1-receptor
activation prolongs the PR interval and produces a single transient ventricular
AV-block pause without triggering cardiac arrest, preserving non-conducted
atrial P waves during sinus rhythm and SVT (Favale 1985; Glatter 1999); sinus
conversion is dose-dependent in supraventricular tachycardia, atrial
fibrillation pauses with unmasked fibrillatory f-waves and no conversion, and
ventricular tachycardia is unaffected (DiMarco 1983, 1985, 1990; Belardinelli
1989; Rankin 1989). Ventricular and dual-chamber pacing (`VVI`, `VOO`, `DDD`,
`DOO`) bypasses AV block, whereas atrial-only pacing (`AAI`) loses ventricular
capture during the pause.

Cardiac arrival also triggers brief A2A-mediated systemic, coronary, and
pulmonary vasodilation (calibrated to bolus delivery from systemic, coronary,
and pulmonary infusion and bolus studies in Sollevi 1984, Biaggioni 1987,
Wilson 1990, and Fullerton 1996), capped by maximal coronary flow reserve with
coronary steal across severe fixed epicardial stenoses (Ogilby 1992; Takeishi
1994; Aarnoudse 2004). In COPD, AnaSim models reversible
bronchospasm responsive to inhaled albuterol while sparing normal airways
(extrapolated from inhaled-adenosine bronchoconstriction in asthma in Cushley
1983; IV normal-airway neutrality and brief awake ventilatory stimulation in
Biaggioni 1987 and Burki 2005).

## Heart and brain oxygen supply

### Myocardial oxygen balance

Myocardial oxygen demand follows the rate-pressure product (Gobel 1978) plus a
basal demand that remains even when mechanical work stops (canine heart data in
Harasawa 1992); fibrillating myocardium still consumes most of a beating
heart's resting demand. Under nonpulsatile VA ECMO or CPB, continuous
intramyocardial compression raises coronary closing pressure and limits
vasodilator reserve, so subendocardial ischemia develops at perfusion pressures
of 50 mmHg or less at 37 °C or 28 °C and worsens with LV distension (canine VF
in Hottenrott 1974 and Buckberg and Hottenrott 1975; porcine low-flow VA ECMO
in Bělohlávek 2012). Hypothermic cardioplegic arrest scales basal demand and
ischemic injury down to 15 °C (canine data in Chitwood 1979; adult cross-clamp
limits in Nissinen 2009 and Al-Sarraf 2011).

Coronary supply depends on diastolic pressure above a coronary zero-flow
pressure that rises with left atrial pressure (Nanto 2001; canine data in
Bellamy 1978, Klocke 1981, and Jeremy 1986), tapering smoothly between beating
diastolic and nonpulsatile flaccid closing pressures across pulseless rhythms,
along with diastolic duration, coronary flow reserve, and arterial oxygen
content. Above 25 mmHg left atrial pressure, further rises in whole-wall
zero-flow pressure are moderated to reflect preserved subepicardial perfusion.
Persistent mismatch produces reversible contractile depression and ST
depression, and sustained severe ischemia gradually depletes myocardial energy
reserves toward Type 2 myocardial injury.

### Cerebral oxygen balance and ischemic injury

Cerebral oxygen supply falls when arterial oxygen content drops or when
cerebral perfusion pressure (MAP minus the greater of dynamic ICP and CVP)
falls below the lower autoregulatory limit (about 40 mmHg in normotensive
adults, shifted higher in chronic hypertension); severe hypertension above the
upper autoregulatory limit drives breakthrough hyperemia. Dynamic intracranial
pressure rises with acute hypercapnia, postanoxic edema, nitroglycerin cerebral
venodilation, and head-down Trendelenburg. Closed-chest CPR caps cerebral blood
flow to a fraction of normal (canine CPR in Michael 1984), slowing injury
without restoring wakefulness or spontaneous breathing even during hypothermia.
Hypoxia raises normocapnic cerebral blood flow, and acute hypercapnia augments
that vasodilation to help preserve oxygen delivery (Battisti-Charbonney 2011;
Willie 2015). Acute hypocapnia constricts cerebral vessels without causing
normoxic ischemia, CSF bicarbonate adapts over hours, and during severe
hypotension flow becomes pressure-limited (Brian 1998).

Cerebral oxygen demand scales with core temperature down to 15 °C (Q10 of 2.3
from adult DHCA measurements in McCullough 1999), anesthetic depth, and
seizures, with flow-metabolism coupling adjusting flow when pressure and oxygen
allow. Propofol and dexmedetomidine preserve flow-metabolism coupling (Kaisti
2003; Drummond 2008), whereas sevoflurane adds modest luxury perfusion (Kaisti
2003); anesthetic suppression does not shift the cellular ischemic threshold
itself (barbiturate focal-ischemia data in Astrup 1981). Brain oxygen stores
buffer sudden circulatory arrest for a few seconds before electrical activity
fails (Astrup 1981), followed by loss of consciousness, airway tone, BIS (also
tracking hypoperfusion during carotid occlusion in Nebout 2013), and
respiratory drive. At normothermia, EEG flattens in about 11 seconds (de Vries
1998); AnaSim models recovery over roughly 2 minutes after brief (<4 min)
arrest (brief defibrillation-testing pauses recovered within ~20 s in de Vries
1998).

Prolonged severe hypoxia or low-flow CPR accumulates neuronal injury in
proportion to metabolic demand (primate focal-ischemia thresholds in Jones
1981). Beyond roughly 4 minutes without perfusion (Weisfeldt and Becker 2002),
cortical injury rises across 4 to 10 equivalent anoxic minutes (Astrup 1981)
and suppresses postanoxic EEG (Jørgensen and Malchow-Møller 1981; Hofmeijer
2015), mapped onto BIS after ROSC. Post-ROSC recovery slows beyond 4 anoxic
minutes while graded partial recovery stays possible past 5 minutes (O'Keefe
2025).

Brainstem respiratory drive recovers ahead of cortical activity and fails
progressively with longer anoxia. As brainstem injury approaches brain death,
caudal medullary autonomic control fails: SVR falls by about 38% (neurogenic
vasoplegia), heart rate shifts toward the denervated intrinsic rate (Jose and
Collison 1970), and vagal tone, atropine cardioacceleration (Vaghadia 1986;
Hüttemann 2000), baroreflex gain (Conci 2001), and vasopressin reflex
bradycardia (Pennefather 1995) vanish. Central diabetes insipidus produces
vasopressin-reversible hypotonic polyuria and hypernatremia (Meyfroidt 2019),
and central anesthetic sympatholysis, chemoreflexes, thermoregulation, frontal
EMG, pupillary light reflexes, and cranial IX/X airway reflexes fail together.
Direct vascular smooth-muscle effects and an attenuated spinal pressor and HR
surge to somatic incision remain intact (Wetzel 1985; Pennefather 1993).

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
near-absent mechanical pulse or profound vasoplegic collapse (consistent with
human pseudo-EMD aortic pulse pressures of 2 to 14 mmHg in Paradis 1992; exact
cutoffs are defined in the engine). The simulation keeps running during arrest
so learners can perform resuscitation and treat the underlying cause.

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
pressure between compressions, and each compression adds a pulse scaled by
filling and depth. Once intrinsic cardiac output overtakes compression output,
hemodynamic compression blending tapers smoothly to zero (porcine pseudo-PEA
transitions in Paradis 2012, Xu 2016, and Marill 2026) while chest-wall motion
still drives ECG artifact. Slow or excessively rapid rates reduce output
(canine 60 vs 120/min in Feneley 1988; 100 to 120/min range in Meaney 2013),
shallow depth lowers output and EtCO₂ (Sheak 2015), and incomplete recoil
(leaning) leaves residual intrathoracic pressure that raises right atrial
diastolic pressure and lowers forward flow and coronary perfusion pressure
(porcine arrest in Yannopoulos 2005 and Zuercher 2010).

Positive ventilatory intrathoracic pressure, PEEP, and excessive ventilation
rates during CPR similarly impede decompression venous return and reduce
forward flow and perfusion pressure (porcine and OHCA hyperventilation in
Aufderheide 2004; porcine ventilator auto-triggering in Tan 2017; canine
closed-chest PEEP in Ido 1982; porcine asynchronous IPPV vs CPAP in Kleinsasser
2002). Pleural-to-right-atrial diastolic pressure transmission is bounded so
right atrial pressure stays below diastolic arterial pressure and PEEP
right-atrial shifts remain modest (porcine ACD+ITV CPR in Voelckel 2001).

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
support (chest compressions, capturing pacing, or VA ECMO) with adequate
coronary perfusion, viable myocardium, and correction of severe hypothermia,
acidemia, hypoxia, hyperkalemia, hypermagnesemia, or local anesthetic
conduction block before beats return from primary asystole. Most primary
asystole also requires a vasopressor on board, whereas reversible
conduction-block asystole from local anesthetic toxicity (extrapolated from rat
bupivacaine lipid resuscitation in Hiller 2009), hyperkalemia, or
hypermagnesemia (after calcium) can restart once the block clears. Interrupting
compressions or losing perfusion resets the recovery interval.

### Defibrillation, cardioversion, and temporary pacing

Biphasic shock energy is selectable from 20 to 360 J (default 200 J), with
energy- and BMI/impedance-dependent termination curves normalized to 200 J at
normal BMI (Mittal 1999, 2000; Glover 2008; Stec 2011; Schmidt 2020). A first
200 J biphasic shock terminates VF roughly 9 times in 10 (Stiell 2007; Koster
2008), whereas lower energies drop steeply below 100 J for VF and across 70 to
200 J for atrial fibrillation, especially in obesity; calibrated penalties apply
in fine VF, pulseless VT, or hypoxic arrest. Severe hypothermia, severe
hyperkalemia, and local anesthetic sodium-channel block sharply lower shock
success until treated. Each shock causes energy-scaled contractile stunning
that resolves over several minutes of coronary perfusion, calibrated from
internal defibrillator shocks (Tokano 1998).

After brief VF, successful defibrillation returns directly to sinus rhythm, and
arterial pressure recovers over 5 to 20 seconds (matching post-VF pressure
recovery times in Park 1994, modeled as arterial refilling). After prolonged
arrest, terminating shocks often produce transient post-shock asystole before
escape beats or refibrillation (Pierce 2015), recovering post-shock bradycardia
returns to sinus rhythm once heart rate improves, and cardiac output remains
limited by energy depletion, post-resuscitation stunning (Laurent 2002), and
cumulative injury. A late shock without CPR therefore leaves PEA or asystole,
and delayed resuscitation leaves persistent post-arrest hypotension.

Synchronized shocks deliver energy on the next R wave (including captured
ventricular paced beats during paced asystole), automatically clear sync mode
after delivery or cancellation, and usually convert atrial fibrillation,
supraventricular tachycardia, and perfusing VT. They do not fire during VF,
uncaptured asystole, cardioplegic arrest, or compression artifact without an
organized R wave. An unsynchronized shock landing near the T-wave peak of an
organized perfusing or captured paced rhythm can trigger VF, peaking near 15%
below 100 J biphasic and falling steeply at 200 J and higher (monophasic
external cardioversion VF clustering in Gallagher 2008). Each shock requires a
fresh energy-scaled charge (5 seconds at 200 J) that expires after 60 seconds
(ZOLL 2023); compressions can continue while charging, and disarming or
changing energy cancels a charge or pending sync shock.

[Temporary cardiac pacing](../anasim/physiology/pacing.py) supports
transcutaneous ventricular pacing (`VVI`, `VOO`; 0 to 200 mA) and epicardial
single- or dual-chamber pacing (`VVI`, `VOO`, `AAI`, `DDD`, `DOO`; 0 to 25 mA)
from 30 to 180 bpm (Zoll 1985; Hogue 1996). Capture requires output above a
threshold that rises with BMI for transcutaneous pads and with ischemia,
hypoxia, hyperkalemia, local anesthetic sodium-channel block, hypermagnesemia,
hypothermia, and metabolic acid-base shifts (canine acid-base data in Hughes
1975; other modifiers are simulator calibrations). Core hypothermia also
lengthens myocardial refractory period and lowers maximal 1:1 capture into 2:1
or higher exit block while pacing spikes still appear on the ECG (porcine ERP
in Kudlicka 2015; rabbit action-potential duration in Dietrichs 2020).

Pacing does not capture VF, VT, SVT, cardioplegic arrest, or electrically
silent arrest (energy depletion, severe hyperkalemia, local anesthetic block,
or severe hypermagnesemia). Epicardial `AAI` pacing also fails to capture
atrial fibrillation, asystole, hyperkalemic atrial standstill, adenosine AV
block, or severe AV conduction block. Temporary `DDD` pacing lacks automated
mode switching and tracks atrial fibrillation up to an upper tracking rate
(default 130 bpm; Reade 2007). Asynchronous spikes (`VOO`, `DOO`) during
organized intrinsic rhythms carry a rare arrhythmia risk (Crossley 2011) scaled
with ischemia, hypoxia, or electrolyte disturbance, except during 1:1-captured
`DOO` overdrive well above a native sinus rate.

Ventricular-only modes (`VVI`, `VOO`) lose atrial kick and lower stroke volume
relative to AV-synchronous modes (`AAI`, `DDD`, `DOO`), especially at low or
normal filling pressures (Greenberg 1979), without double-counting atrial-kick
loss during atrial fibrillation. Demand sensing uses narrow rate hysteresis
(2 to 5 bpm) with smoothed stroke-volume transitions between paced and
intrinsic beats. Fixed-rate capture engages baroreflex vascular regulation, and
without adrenergic drive paced cardiac output flattens above 100 to 120 bpm and
declines at very high rates as diastolic filling shortens (Ross 1965; Tweed
1972). Unsedated transcutaneous pacing adds sympathetic discomfort stress, and
ventricular capture blanks automated ST analysis.

### Ventricular arrhythmias

[Ventricular arrhythmias](../anasim/physiology/arrhythmia.py) (VT or VF) can be
triggered in a beating heart by severe ischemia, hypoxia, hyperkalemia,
hypokalemia (below 3.2 mmol/L K⁺; acute-MI VF data at 3.5 mmol/L or below in
Nordrehaug 1985 and below 3.0 mmol/L in Goyal 2012), severe hypocalcemia (below
a calibrated 0.75 mmol/L ionized Ca²⁺; citrate-apheresis QTc prolongation in
Laspina 2002), hypomagnesemia, or deep hypothermia, while therapeutic magnesium
stabilizes excitability. After a successful shock for VF or pulseless VT,
arrhythmia frequently recurs within 2 minutes (van Alem 2003; Koster 2008),
driven by persistent ischemia or hypoxia.

Amiodarone and lidocaine convert sustained perfusing VT over tens of minutes
when potassium is not severely elevated, with amiodarone converting more
reliably (Scheinman 1995; Somberg 2002). In VF, both drugs reduced subsequent
shock needs and improved survival to admission in Kudenchuk 2016, modeled as
higher defibrillation success once CPR circulates them, though neither prevents
rearrest alone (Salcido 2018).

## Local anesthetic toxicity and methemoglobinemia

In awake patients, [local anesthetic systemic toxicity](../anasim/physiology/toxicity.py)
(LAST) progresses from prodromal CNS symptoms, sympathetic stimulation, and
seizures to CNS depression, apnea, myocardial depression, QRS widening,
ventricular arrhythmias, and cardiac arrest (Foldes 1960; Jorfeldt 1968; Gitman
and Barrington 2018). Two-site human serum binding (saturable high-affinity
alpha-1-acid glycoprotein plus low-affinity albumin) with Henderson-Hasselbalch
protonation shifts raises unbound drug in acidemia, hypoalbuminemia, and low
alpha-1-acid glycoprotein (McNamara 1981; Coyle 1984; Denson 1984; Mazoit 1996;
Taheri 2003), while hyperkalemia and hypoxemia intensify cardiac sodium-channel
block.

Bupivacaine has a narrow cardiovascular-to-CNS margin with slow diastolic
sodium-channel recovery that intensifies block at faster heart rates, whereas
ropivacaine keeps a wider arrhythmia margin (volunteer data in Knudsen 1997;
guinea-pig papillary muscle in Clarkson and Hondeghem 1985; conscious dogs in
Feldman 1989; porcine intracoronary study in Reiz 1989). Pregnancy adds a
modest gestational-age-ramped sensitivity increase for bupivacaine
cardiotoxicity (ovine data in Morishima 1985; ASRA guidance in Neal 2018;
protein shifts in Dallmann 2017), extended conservatively to ropivacaine and
kept modest because Santos 1995 found no shift in blinded ovine experiments.
Low cardiac output slows lidocaine distribution and hepatic clearance while
renal failure leaves parent-drug disposition unchanged (Stenson 1971; Thomson
1973); a 2 g 1-hour lidocaine infusion in HFrEF produces hypotension and coma
in sinus rhythm without arrest (matching post-infusion concentration in
Armstrong 1988, though linear clearance eliminates drug faster).

Midazolam, remimazolam, propofol, etomidate, sevoflurane, and nitrous oxide
suppress LAST seizures and their sympathetic surge; flumazenil removes
benzodiazepine protection and unmasks seizures (Klotz and Kanto 1988, extended
to LAST).
Neuromuscular blockers mask convulsions without halting cerebral seizure
activity.

Intravenous 20% lipid emulsion rescue scales with local anesthetic
lipophilicity (strongest for bupivacaine, intermediate for ropivacaine,
smallest for lidocaine) and also partitions co-administered lipophilic drugs
(amiodarone, fentanyl, and by model extrapolation propofol and midazolam;
human-serum regression in French 2011). Partitioning draws on in vitro binding
(Mazoit 2009), isolated rat hearts (Zausig 2009), volunteer PK (Litonius 2012;
Heinonen 2015; Dureau 2016), and PBPK shuttle analysis (Kuo and Akpa 2013).
Because acidemia reduces both lipid affinity (Mazoit 2009) and alpha-1-acid
glycoprotein binding, net lipid extraction stays nearly preserved at moderate
bupivacaine levels (Ruan 2012; Kuo and Akpa 2013, extended to ropivacaine) and
attenuates modestly only after protein binding saturates.

Direct cardiotonic recovery (rat bupivacaine in Fettiplace 2014) strengthens
once sodium-channel block drops below complete paralysis (Neal 2018);
cumulative doses above 12 mL/kg are blocked in the session interface (Neal
2021). Small rescue epinephrine boluses (1 mcg/kg or less) are tolerated,
whereas high-dose epinephrine (10 mcg/kg or more in rat resuscitation, Hiller
2009) and vasopressin (rat bupivacaine arrest in Di Gregorio 2009) impair lipid
rescue and cardiac recovery (Neal 2018, 2021). Sodium bicarbonate attenuates
sodium-channel conduction block (calibrated conservatively from porcine QRS
recovery in Zaballos 2019) without substituting for lipid emulsion in reversing
myocardial depression.

[Methemoglobinemia](../anasim/physiology/methemoglobin.py) models oxidative
ferric-heme formation from benzocaine, prilocaine, or lidocaine, including a
mucosal/tissue rebound depot (benzocaine in Guay 2009, extended to prilocaine).
Oxidized hemoglobin cuts oxygen-carrying capacity at constant dissolved PO₂ and
shifts the remaining oxyhemoglobin curve leftward, impairing tissue unloading
while PaO₂ stays normal on supplemental oxygen. Two-wavelength pulse oximetry
applies canine optical bias (Barker 1989) so SpO₂ plateaus near 85% at high
MetHb while fractional SaO₂ on blood gas falls linearly.

Intravenous methylene blue (PK from Peter 2000 and Kirov 2001; 1 to 2 mg/kg
dosing in Guay 2009) produces a transient optical SpO₂ dip peaking near 30 to
45 seconds and resolving over 4 to 5 minutes without changing true arterial
saturation (Kessler 1986; Rong 2019). It then accelerates NADPH-methemoglobin
reductase clearance, converting MetHb back to deoxyhemoglobin while conserving
blood oxygen across pulmonary, arterial, and venous pools. Methylene blue is
bolus-only; additional boluses exceeding the 7 mg/kg clinical ceiling (Guay
2009) are blocked in the session interface, while doses above 7 mg/kg cause
calibrated paradoxical oxidation in the engine. Methylene blue also lowers
propofol hypnotic EC₅₀ across 2 to 5 mg/kg toward a 38% asymptotic cap (~19% at
2 mg/kg, ~31% at 5 mg/kg; interpolated from the single 5 mg/kg dose in Licker
2008) and restores vascular tone in catecholamine-refractory septic and
post-CPB vasoplegia (Kirov 2001; Leyh 2003; Levin 2004).

## Fluids

### Volume kinetics

Balanced crystalloids (lactated Ringer's and Plasma-Lyte) and 0.9% saline
distribute between plasma and the interstitium (Hahn 2017). Distribution slows
during hypotension relative to resting MAP, keeping crystalloid intravascular
longer after induction (Ewaldsson and Hahn 2001; Hahn 2021), while hypovolemia
suppresses renal crystalloid elimination (Drobin and Hahn 1999) and baseline
elimination tracks absolute arterial pressure (Hahn 2017). Normovolemic
vasopressor pressure rises preserve MAP-driven crystalloid diuresis (ovine data
in Vane 2004; human data in Li 2012) with only a mild baseline trim at high
SVR, and high venous pressure during low-flow or arrest states continues to
drive extravasation. Urine output depends on MAP, cardiac output, blood volume,
renal vasoconstriction, age, and renal function, with hypervolemic diuresis at
high blood volumes. Under anesthesia, lactated Ringer's 150-minute excretion is
calibrated near 8% (acetated Ringer's medians of 11% under isoflurane and 7%
under propofol in Ewaldsson and Hahn 2005), whereas 0.9% saline excretes more
slowly (Hartmann's versus saline in Reid 2003).

Dextrose solutions (D5W, D10W, and D50W) shift free water into cells as glucose
is metabolized, expanding plasma less durably than crystalloid while
accelerating renal water clearance (2.5% and 5% glucose studies in Sjöstrand
2001 and Sjöstrand and Hahn 2004, extended to D10W and D50W), though anesthetic
hypotension still blunts diuresis. A larger fraction of 5% albumin remains
intravascular initially, and a quarter of infused lipid emulsion volume stays
in plasma.

Fluid also leaves the circulation through capillary leak into a third-space
compartment that returns fluid slowly when blood volume falls. Anaphylaxis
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
while albumin dilutes faster in plasma (Liskaser 2000, 2009). Plasma-Lyte A /
148 (calcium-free, buffered with acetate and gluconate; Chowdhury 2012)
alkalinizes via hepatic and extrahepatic acetate oxidation that holds in liver
disease but slows in severe hypoperfusion (canine shock in Kveim and Nesbakken
1979), while gluconate clears slowly in urine without generating base and binds
ionized calcium weakly (Davies 2011; Weinberg 2015, 2018; Chaussard 2020).

Stored packed red cells use a fixed Day 21 SAGM supernatant (Rabcuka 2025 Table
3), delivering potassium, lactate, glucose, and acid loads during massive
transfusion (Smith 2008). FFP, platelets, and cryoprecipitate carry high
citrate loads (~20 mmol/L; Dzik and Kirkley 1988, extended to cryoprecipitate),
driving deeper hypocalcemia during balanced resuscitation (Giancarelli 2016).
Hepatic metabolism of citrate (Kahn 1979; Kramer 2003) and exogenous lactate
returns base over time; cirrhosis and hypothermia impair citrate clearance
(Ludbrook and Wynn 1958; Kramer 2003), and clearance halts when oxygen delivery
fails.

Potassium exchanges with a large intracellular pool over minutes. Mineral
metabolic acidemia shifts potassium into plasma much more strongly than acute
respiratory acidemia, whereas lactic acidemia causes negligible direct shift;
mixed metabolic acidemia partitions mineral and organic loads in standard base
excess space so lactic acid neither masks mineral hyperkalemia nor drives
potassium efflux (Orringer 1977; canine data in Oster 1978; Adrogué and Madias
1981). Acute exogenous potassium loads assimilate slowly with blunted
extrarenal disposal in ESRD (oral KCl in Allon 1993, extended to IV and
transfusion loads).

Alkalemia, epinephrine, and systemic inhaled albuterol spillover (Duarte 1996)
shift potassium into cells via beta-2 receptors, blunted by beta-2 blockade and
attenuated up to 50% in ESRD (Allon and Shanklin 1991). Insulin shifts
potassium into cells even in ESRD (Alvestrand 1984; Allon and Copkney 1990),
succinylcholine releases skeletal-muscle potassium (Martyn and Richtsfeld
2006), and malignant hyperthermia or severe hypoxia releases cumulative
cellular potassium that clears slowly over hours.

Intravenous 8.4% sodium bicarbonate (1 mEq/mL, 2,000 mOsm/L) enters blood and
extracellular buffers with exact strong-ion and total-carbon stoichiometry
(Singer 1955; Cooper 1990; Mark 1993). Under fixed ventilation, buffering
raises PaCO₂ and EtCO₂ rapidly (Cooper 1990; Mark 1993), while apnea traps
generated CO₂. Rising pH lowers ionized calcium via albumin binding (Thode
1983; Cooper 1990), and hyperosmolarity draws cellular water into extracellular
fluid. Correcting mineral metabolic acidemia lowers potassium, whereas in
non-acidemic ESRD bicarbonate has minimal short-term potassium effect compared
with insulin (Blumberg 1988). Rapid hypertonic pushes cause brief (<2 min)
vasodilation that disappears on slow infusions (canine data in Huseby and
Gumprecht 1981; porcine dip in Zaballos 2019), and severe alkalemia above
pH 7.50 directly lowers SVR (calibrated to halothane volunteers in Kaplan
1975).

Ionized calcium depends on albumin, citrate, gluconate, and 37 °C pH (Thode
1983; Bolan 2001), so dilution and citrated transfusion lower it without
shifting in hypothermia. Once transfusion stops, ionized calcium rebounds
partially as citrate redistributes and clears (Kahn 1979) while dilutional loss
persists. IV calcium chloride clears with circulation (75% renal) and waits for
flow during arrest; 1 g raises ionized calcium by about 0.4 mmol/L with half
cleared by roughly 30 minutes (cesarean infusions in Ansari 2025). Shed blood
removes calcium, and endogenous stores do not replace session losses (Bolan
2001).

Electroneutral IV magnesium sulfate (4.057 mmol Mg²⁺/g) uses a two-compartment
renal model anchored to obstetric and preeclampsia PK (Lu and Nightingale 2000;
Brookfield 2016; Du 2019), reflecting gestational hyperfiltration and
accumulating in oliguria or CKD without changing strong ion difference.
Therapeutic levels potentiate nondepolarizing neuromuscular block. Higher
concentrations cause progressive toxicity (aligned with clinical thresholds in
Lu and Nightingale 2000), all antagonized by IV calcium chloride: vasodilation
above 1.2 mmol/L, myocardial depression above 3.5 mmol/L, presynaptic muscle
weakness above 3.8 mmol/L progressing to respiratory paralysis across 5.0 to
6.8 mmol/L, cardiac conduction block from 5.5 mmol/L (P-wave fade above
9.4 mmol/L), and asystole above 12.5 mmol/L.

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

Furosemide uses a two-compartment intravenous model (mcg/mL) with 70% active
proximal tubular secretion driven directly by creatinine clearance (slowing
with renal aging) and 30% age-preserved non-renal clearance (Beermann 1977;
Andreasen 1983; Kerremans 1983; Hammarlund 1984; Mühlberg 1986; Van Wart
2014). Loop diuresis tracks the lagged luminal urinary excretion rate rather
than plasma concentration alone, with blunted output in CKD, heart failure, and
acute hypovolemic tolerance (Brater 1981, 1986, 1998; Hammarlund 1985;
Hammarlund-Udenaes and Benet 1989; Chawla 2013). Nearly iso-osmotic
loop-diuretic urine excretes sodium, potassium, calcium, magnesium, and excess
chloride while conserving Stewart strong-ion charge, causing hypokalemia (with
slow intracellular re-equilibration) and hypochloremic contraction alkalosis.
Rising plasma colloid oncotic pressure drives Starling interstitial-to-plasma
refill that shifts most euvolemic diuretic volume loss onto interstitial fluid
after the first hour (Baylis and De Beer 1981; Schuster 1984; Perhonen 2001;
Zdolsek 2012; Ogawa 2013; Noddeland 2025) and mobilizes congested interstitial
edema preferentially in decompensated heart failure (Marenzi 2001; Miller and
Mullan 2014; Miller 2021; Aronson 2022). Ahead of peak diuresis, a faster
prostaglandin-mediated venodilation site lowers stressed volume and left atrial
pressure (Dikshit 1973; Pickkers 1997; Jhund 2000). In hypervolemic pulmonary
edema, unloading LAP alongside active diuresis accelerates extravascular
lung-water clearance and restores oxygenation (Biddle and Yu 1979; Schuster
1984; experimental edema in Wickerts 1991).

## Glucose, insulin, and dextrose

[Glucose homeostasis](../anasim/physiology/glucose.py) shares one conserved
extracellular glucose pool across dextrose infusions, packed red cells (Rabcuka
2025), hemorrhage, osmotic water shifts, and metabolic fluxes. Exogenous IV
regular insulin adapts the three-compartment porcine model of Sherwin 1974 to
lean body mass (Polonsky 1988) and pregnancy (Catalano 1998), using a 55%
hepatic, 27% renal, and 18% peripheral clearance split (Rabkin 1970; Letiexhe
1993) that slows with low cardiac output and hypothermia.

Endogenous and exogenous insulin act through a fast hepatic pool suppressing
endogenous glucose production (EGP) and a slower interstitial pool driving
peripheral disposal (Sherwin 1974; Rizza 1981). Type 2 diabetes, obesity,
uremia, cirrhosis, and late pregnancy (ramping to -55% disposal at term with
compensatory hyperinsulinemia; Catalano 1991, 1992) reduce peripheral disposal
(Kolterman 1981; Alvestrand 1984; Letiexhe 1993), while insulin-mediated
potassium uptake remains intact in uremia (Alvestrand 1984). Insulin lowers
plasma potassium concentration-dependently (0.65 to 0.83 mmol/L after 10 U with
dextrose, ~0.50 mmol/L from dextrose-triggered endogenous insulin, and ~1 mmol/L
on sustained clamps; Alvestrand 1984; Allon and Copkney 1990; Chothia 2014).
Hyperglycemia above the renal threshold drives urine-flow-dependent glycosuria
and osmotic diuresis, with a higher threshold in type 2 diabetes (DeFronzo
2013); in non-diabetic patients, the resting setpoint caps at 180 mg/dL so acute
severe preoperative hyperglycemia drifts back down.

Below 68 mg/dL, counterregulatory glucagon and endogenous epinephrine restore
hepatic EGP and limit peripheral uptake (Rizza 1979; Mitrakou 1991), though
massive insulin overdoses override this defense. Exogenous epinephrine raises
glucose through glycogenolysis, reduced peripheral clearance, and blunted
stimulated insulin secretion (Porte 1966; Clutter 1980, with added calibrated
basal suppression during high-dose epinephrine and non-septic shock), blunted
in older adults (Marker 1998), while general anesthesia attenuates the
cardiovascular response to hypoglycemic epinephrine surges.

General anesthesia reduces obligate CNS glucose uptake by up to 30% alongside
cerebral metabolic suppression (Kaisti 2003; 24 to 29% intraoperative clearance
drop in Schricker 2001, 2004 and Lattermann 2002) and lowers basal hepatic EGP
by up to 20%, keeping unstimulated anesthesia near baseline glycemia (isoflurane
and propofol in Diltoer and Camu 1988, Lattermann 2002, and Cok 2011, extended
to sevoflurane); sevoflurane also blunts glucose-stimulated insulin secretion
(Tanaka 2005). Surgical stimulation raises EGP over a 12-minute time constant
and blunts hepatic suppression during dextrose infusion (Schricker 2004).
Site-matched neuraxial blockade reduces surgical EGP by up to 85% (Lattermann
2002), and high-dose opioids (>2.5 ng/mL remifentanil equivalent) attenuate it
further (Schricker 2001). Sepsis doubles basal EGP with insulin resistance
(Revelly 2005), and hypothermic CPB suppresses insulin during cooling with
rebound hyperinsulinemia on rewarming (Lehot 1992).

Below a calibrated 42 mg/dL threshold, severe hypoglycemia causes reversible
neuroglycopenic cortical slowing and unresponsiveness (EEG slowing near
36 mg/dL in Pramming 1988; cognitive dysfunction near 43 to 49 mg/dL in
Mitrakou 1991, extended to BIS). Both D10W (10 g) and D50W (25 g) reverse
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
minute ventilation falls (Ferguson and Drummond 2006, extended to
remifentanil). Sub-anesthetic propofol, midazolam, and sevoflurane shift
hypercapnic opioid C₅₀ leftward synergistically (Olofsen 2010; Dahan 2001),
whereas hypoxic ventilatory depression remains additive (Dahan 2001).

Sevoflurane causes rapid shallow breathing at surgical concentrations (Doi and
Ikeda 1987) and apnea near 2 MAC. Etomidate blunts hypercapnic slope while
preserving resting ventilation better than methohexital or propofol (Choi
1985), and ketamine shifts the CO₂ curve slightly (Bourke 1987) with brief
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
sensitivity and cause apnea on room air. Hypothermia scales spontaneous
ventilation down with metabolic demand and further slows rate below 31 °C.

Hypoxic ventilatory drive fades during sustained hypoxia and recovers roughly
four times faster on hyperoxia than room air (Easton 1988). Low-dose propofol
(Blouin 1993; Nieuwenhuijs 2000), sevoflurane (Sarton 1996), halothane (Knill
and Gelb 1978), analgesic morphine (Weil 1975; Dahan 1998), and
fentanyl-midazolam sedation (Bailey 1990) steeply depress hypoxic drive.
Extending surgical halothane abolition (Knill and Gelb 1978), surgical
sevoflurane, propofol, and high-dose opioids abolish hypoxic drive while CO₂
drive persists; nitrous oxide causes modest attenuation at 0.1 to 0.2 MAC
(balancing Knill and Clement 1982 and Dahan and Ward 1994) and steeper
depression from 0.3 to 0.5 MAC upward (Yacoub 1976).

Competitive antagonism by IV naloxone (affinity calibrated between Moss 2020
and Yassen 2007b) restores ventilation and consciousness rapidly (van Lemmen
2025; Yassen 2007b); abrupt reversal of high opioid occupancy triggers a
sympathetic surge, and renarcotization can follow as short-lived naloxone
clears faster than long-acting opioids (Ngai 1976; Yassen 2007b; Dowling 2008).
Flumazenil competitively antagonizes midazolam and remimazolam hypnosis and
seizure protection (Roncari 1986; Klotz and Kanto 1988; Masui 2023; Oh 2023;
Li 2026), permitting resedation. Rapid high-dose
fentanyl or remifentanil boluses can trigger supraspinal chest-wall rigidity
and glottic closure (alfentanil in Benthuysen 1986; sufentanil in Bennett
1997), reversed by neuromuscular block or naloxone. Acute hypoxic sensitivity
declines markedly with age while CO₂ sensitivity declines modestly (Peterson
1981; Poulin 1993; García-Río 2007; Lhuissier 2012), and rate expansion scales
relative to a 12/min reference so tidal volume recruits ahead of extreme
tachypnea (Hey 1966).

Metabolic acidosis lowers the PaCO₂ setpoint over minutes, and metabolic
alkalosis raises it by roughly 0.7 mmHg per mmol/L excess base chiefly through
smaller tidal volume (chronic alkalosis in Javaheri 1982), still limited by
anesthetics and opioids. Somatic surgical stimulation adds tonic ventilatory
drive and shifts the CO₂ response and apneic threshold leftward until blunted
by opioids, deep volatile anesthesia, or neuraxial block (Eger 1972; Borgbjerg
1996; Sarton 1997).

During upper-airway obstruction, inspiratory effort continues against
restricted airflow; passive pharyngeal collapse partially releases on
expiration like a Starling resistor (Eastwood 2005; Hillman 2009) and is
reduced in the left lateral position (Isono 2002). Acute inspiratory loads
trigger saturating load compensation and longer inspiratory duty cycles that
preserve tidal volume during mild-to-moderate obstruction before dropping
steeply under severe collapse (Im Hof 1986; Hoshino 2009), without prolonging
inspiration during distal bronchospasm.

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
contractile depression recovers over 15 to 60 minutes and up to 24 hours after
prolonged heavy loading (Laghi 1995; Travaline 1997).

## Gas exchange and blood chemistry

### Oxygenation

Ventilation exchanges gas with alveolar stores that govern preoxygenation,
apneic desaturation, changes during blood loss, and circuit oxygen uptake.
Shunt mixes venous and capillary blood by total oxygen content (hemoglobin-bound
and dissolved). Poorly ventilated low-V/Q units lower PaO₂ strongly at low FiO₂
and minimally at high FiO₂; their share grows with age to match the normal
room-air A-a gradient (Crapo 1999). COPD (Wagner 1977) and acute bronchospasm
(Ballester 1989) add low-V/Q mismatch and parallel alveolar dead space. In
acute bronchospasm, hyperoxia releases hypoxic pulmonary vasoconstriction
(Ballester 1989; Rodríguez-Roisin 1989), adds alveolar dead space, and develops
absorption shunt behind severely obstructed airways (Rodríguez-Roisin 1989)
that clears slowly on FiO₂ reduction alone (Rothen 1995) and faster after
bronchodilation or recruitment (intermittent brief hyperoxia in stable COPD did
not significantly raise overall shunt in Elliott 2020). Supplemental oxygen can
raise PaCO₂ in acute COPD and bronchospasm through hypoventilation, V/Q
redistribution (DeGaute 1981; Robinson 2000), and Haldane displacement (Dash
2016; O'Neill and Robbins 2017). High PEEP can also overdistend aerated units
and widen the PaCO₂-to-EtCO₂ gradient.

In unconscious patients, anesthesia adds small basal low-V/Q dispersion (~0.5%)
and dependent airway closure that rises with age above 30 (Gunnarsson 1991) and
BMI across overweight and obese ranges (Santesson 1976; Rothen 1998; Bluth
2019; Hedenstierna 2020), attenuated when COPD hyperinflation offsets obesity's
FRC loss (Ora 2009). Supine female FRC scales by 0.85 relative to height-matched
men (Edmark 2003). Volatile anesthetics (steeply above 1.5 MAC) and milrinone
blunt hypoxic pulmonary vasoconstriction across flooded, bronchospastic, or
extra parenchymal shunt while leaving basal induction atelectasis unchanged at
routine MAC (Kellow 1995; Beck 2001; Pruszkowski 2007; Lumb and Slinger 2015;
Hedenstierna 2020). Direct IV vasodilators (nitroglycerin, nicardipine, and clevidipine) also
inhibit HPV and amplify basal atelectatic and closure-absorption shunt. The
opening-PEEP threshold starts at 6.0 cmH₂O and rises by 0.45 cmH₂O per BMI unit
above 25 kg/m² (Hedenstierna and McCarthy 1980; Bergman and Tien 1983;
Hedenstierna and Edmark 2015); PPV at ZEEP retains a small intrinsic
end-expiratory pressure (~1.8 cmH₂O, tapering by PEEP 5; Weingarten 2010), so
older adults oxygenate worse without PEEP.

Conducting dead space is 2.2 mL/kg predicted body weight on native airways
(room air or facemask), dropping on secured airways (ETT, SGA, or eFONA) to
about 1.1 mL/kg intrathoracic volume (Nunn 1959; Nunn and Hill 1960) plus 75 mL
fixed adult apparatus dead space (ICU HME/HMEF measurements in Le Bourdellès
1996, Prat 2003, and Morán 2006), synced with capnography. Anesthetized PPV
adds age-dependent parallel alveolar dead space (6% to 26%; Nunn and Hill 1960;
Fletcher and Jonson 1984; Maisch 2008) that widens the PaCO₂-to-EtCO₂ gradient,
plus sequential Phase III alveolar dead space (scaling with alveolar tidal
volume up to 14%; Fletcher 1981; Fletcher and Jonson 1984) that reflects mean
expired alveolar PCO₂ sitting below peak end-tidal PCO₂ without diluting EtCO₂
or volatile fractions. On the capnogram, alveolar dead space persists across
spontaneous breaths and ventilator pauses (Nunn and Hill 1960), narrows with
larger tidal volumes along Phase III (Fletcher 1981; Fletcher and Jonson 1984),
widens during shallow breaths, and narrows in late pregnancy (Bhavani-Shankar
1992).

Low pulmonary perfusion under PPV expands West Zone 1 dead space and dilutes
EtCO₂ (Askrog 1966; canine shock in Robinson 1983), tapering smoothly below 35%
of baseline flow during arrest. After upper abdominal surgery, depressed FRC
retains anesthetic airway closure after emergence (Wahba 1975; Putensen-Himmer
1992), and lower abdominal surgery retains roughly half of that closure
(Lindberg 1992).

### Gas transport and stores

[Gas transport](../anasim/physiology/gas_transport.py) moves oxygen, CO₂, and
buffer base bidirectionally across pulmonary capillary, arterial, and mixed
venous blood (including reverse alveolar O₂ diffusion during hyperoxic VV ECMO
lung rest) while shunt bypasses the lungs. Resting awake VO₂ anchors at
252 mL/min (Jakobsson 2019, 2021) and scales with sex, weight, and height via
Mifflin-St Jeor resting energy expenditure (Mifflin 1990; Frankenfield 2005,
2013; Weijs 2008; Cioffi 2021) on an adult plateau through age 60 followed by a
0.7%/year decline above 60 (Henry 2005; Pontzer 2021), shared with the thermal
model and reduced by 20% at normothermic surgical depth (Jakobsson 2019, 2021).
Two tissue pools and an extracellular pool store CO₂, equilibrating over 30 to
60 minutes after ventilation or metabolic shifts (Henneberg 1987; Taskar 1995;
Magor-Elliott 2021), while lung tissue exchanges 5% of VO₂ and VCO₂ directly
with alveolar gas (Loer 1997) so zero-flow ventilated lungs retain a trace
alveolar PCO₂.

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
threshold near 60% extraction (Ronco 1993), lowered by hypothermia and
anesthesia. Below that threshold, O₂ uptake and aerobic VCO₂ drop with
delivery, and oxygen debt generates [lactate](../anasim/physiology/lactate.py)
at a rate fitted to canine hemorrhagic shock (Dunham 1991).

Epinephrine (Grip 2015), sepsis (Revelly 2005), LAST convulsions (Orringer
1977), severe hypotension (MAP below 40 mmHg), vasopressin in LAST, and
malignant hyperthermia also raise lactate production. Lactate distributes into
a lean-scaled 0.26 L/kg volume (Levraut 1998) and clears by saturable
Michaelis-Menten kinetics slowed by hypothermia: hepatic clearance scales with
liver function and oxygen delivery, while extrahepatic clearance holds until
severe hypoxia and stops when oxygen delivery ceases.

Endogenous lactate removes buffer base one-for-one and returns it on clearance.
During hypoxic low flow, venous lactic acidosis raises venous PCO₂ and creates
the arterial-to-venous divergence seen in ventilated CPR (Weil 1986). Lactated
Ringer's modestly raises measured L-lactate without acidosis (Zitek 2018; blood
gas analyzers report only the L-isomer, half of racemic Ringer's), and
oxidation of exogenous lactate (Chioléro 1993) and citrate (Kahn 1979; Kramer
2003) returns bicarbonate while adding the corresponding oxidized CO₂ load.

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
resistance, compliance, tissue viscoelasticity (D'Angelo 1991; Jonson 1993,
with prolonged viscoelastic relaxation during ARDS shunt or alveolar flooding
from Eissa 1991), and inspiratory and active expiratory muscle pressure, scaled
to body size (Pelosi 1998; Behazin 2010), term pregnancy chest-wall stiffening
(Gee 1967; Marx 1970), and lung disease.

Intrinsic airway resistance combines with device-specific linear and quadratic
Rohrer resistance across ETTs, SGAs, and eFONA cannulas, with higher
inspiratory than expiratory turbulent pressure drop across ETTs (Wright 1989;
Guttmann 1993, 1995). Compared with an ETT, an SGA lowers inspiratory resistance
and peak airway pressure (Berry 1999) while keeping expiratory glottic
resistance across the vocal cords; extrathoracic tube resistance remains
downstream of intrathoracic flow limitation. Alveolar pressure (including
trapped auto-PEEP) transmits to the pleural space by the chest-wall-to-total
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
MDI albuterol (Dhand 1996, gated by patency, seal, and ventilation, with
high-dose systemic spillover in Duarte 1996) reverse bronchospasm via beta-2
receptors and are antagonized by beta-2 blockade; sevoflurane (Goff 2000),
ketamine, and IV magnesium sulfate (Silverman 2002) provide additional
bronchodilation, whereas unopposed neostigmine triggers M3 bronchospasm (Pratt
1988; Hazizaj and Hatija 2006).

[Lung aeration](../anasim/physiology/lung.py) depends on transpulmonary
pressure history (scaled inversely by chest-wall stiffness so abdominal
insufflation does not reopen alveoli) and splits into two pools: a
high-pressure dense-atelectasis pool driving true shunt (Brismar 1985; CT
reopening midpoint 31 cmH₂O, near-complete by 40 cmH₂O; Rothen 1993, 1999) and
a low-pressure reversible small-airway pool (static opening ~14.5 cmH₂O,
closing ~5.0 cmH₂O, rising gently with BMI; Pelosi 1999; Bates and Irvin 2002;
Maisch 2008; Reinius 2009). Moderate PEEP (0 to 5 cmH₂O) reopens closed small
airways, relieves obese small-airway resistance (Pelosi 1999), and improves
compliance without clearing dense atelectatic shunt until a recruitment
maneuver is applied. Overdistension stiffening and small-airway thresholds
depend on lung mechanics rather than chest-wall elastance, so pneumoperitoneum
raises airway pressure via chest-wall elastance without collapsing small
airways (Loring 2014) while its higher closing pressure still promotes high-FiO₂
absorption collapse (Andersson 2005).

Gas-absorption atelectasis is evaluated against end-expiratory pressure
relative to dependent closing pressure while alveolar inert gas slows collapse
(Rothen 1995; Neumann 1999; Akça 1999; Edmark 2003, 2011; Östberg 2018); under
high FiO₂, cyclic airway-closure low-V/Q units also reversibly convert to true
shunt (Dantzker 1975; Lundh and Hedenstierna 1984). Post-induction shunt sits
near 5% in lean adults and scales upward above BMI 30 (Eichenberger 2002;
Reinius 2009); CT atelectasis rises across BMI 18 to 30 before flattening and
peaks near age 47 to 50 before tapering in older adults whose earlier airway
closure traps nitrogen (Rothen 1998; Hedenstierna 2020). PEEP 5 prevents
absorption collapse in lean lungs, whereas higher closing pressures in
overweight and obese adults still permit absorption on 100% O₂ (Hedenstierna
and Edmark 2015; Nestler 2017; Behazin 2010). Above BMI 30, excess chest-wall
load also drives gas-independent compressive recollapse when end-expiratory
pressure falls well below dependent closing pressure (Santesson 1976; Reinius
2009; Talab 2009; attenuated by COPD hyperinflation in Ora 2009).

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
tandem and partly offsets volatile suppression (IL-2 fever under desflurane in
Lenhardt 1999, extended to shivering, sevoflurane, and sepsis), whereas general
anesthetics widen the interthreshold range by slightly raising sweating and
markedly lowering cold defenses (Sessler 2000).

Basal heat production shares the resting metabolic rate and 20% normothermic
anesthetic suppression described under [Gas transport and stores](#gas-transport-and-stores),
and excess body fat lowers mean specific heat capacity. Anesthetized thermal
conductance scales with adult-plateau metabolic rate so women and men cool
comparably for matched size and adiposity (Kurz 1995a; Ozaki 1997) while older
adults cool faster from lower heat production. Metabolic heat production scales
by 0.93 per °C (Q10 ~2.1) into hypothermic bypass down to a 12% DHCA floor at
15 to 18 °C (20 °C CPB asymptote in Fox 1982); sepsis raises metabolic heat
production, and failing oxygen delivery lowers it. Forced-air warming shields
60% of body surface area with saturating convective transfer (Hynson and
Sessler 1992; Just 1993; Giesbrecht 1994), and surface cooling scales core
extraction with circulation. Unwarmed fluids and refrigerated PRBCs cool the
core unless the 37 °C fluid warmer is on, washing in with circulatory flow
during CPR (canine transit in Emerman 1988). Thermoregulatory vasoconstriction
limits peripheral heat loss below a shared threshold that shifts lower in older
adults (Ozaki 1997; Sessler 2000).

General anesthetics suppress thermoregulation, reduce metabolic heat
production, and redistribute core heat to the periphery (halting in arrest or
anoxic brainstem failure). Propofol's thermal depth normalizes Ce against age-
and pregnancy-adjusted BIS Ce₅₀ (Eleveld 2018; Mongardon 2009), reaching full
metabolic suppression at surgical concentrations (Jakobsson 2019).
Redistribution follows propofol-fentanyl data (Matsukawa 1995a, extended to
sevoflurane and etomidate), whereas ketamine preserves vasoconstriction and
spares redistribution cooling (Ikeda 2001), midazolam shifts thresholds much
less (Kurz 1995b), and remimazolam preserves vasoconstriction thresholds roughly
0.4 °C higher than propofol (Lee 2022b; Choi 2025). Opioids lower vasoconstriction and shivering thresholds
(alfentanil in Kurz 1995c, extended to opioids), and dexmedetomidine lowers
both linearly without shifting sweating (Talke 1997) while reducing resting VO₂
(Belleville 1992). First-hour redistribution cooling is smaller in heavier
patients due to a higher mass-to-surface ratio (Kurz 1995a).

Neuraxial anesthesia causes lower-body vasodilation and core-to-peripheral
redistribution (epidural data in Matsukawa 1995b), attenuates lower-body
vasoconstriction with block height, and removes lower-body shivering muscle
mass. It slightly raises the sweating threshold while lowering central
vasoconstriction and shivering thresholds in tandem (Kurz 1993; Ozaki 1994),
with a larger shivering shift in older adults (Vassilieff 1995).

Awake patients shiver below about 35.8 °C (Kurz 1995b, 1995c), and general
anesthetics lower the threshold and gain; hypothermic awake startups begin
shivering immediately. Opioids, neuromuscular block, moderate-to-severe
hypothermia (tapering from 33 °C to zero at 31 °C; Brown 2012), and cardiac
arrest suppress shivering. Shivering increases VO₂, VCO₂, HR, and cardiac
output (Ralley 1988).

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
nicardipine or clevidipine during active MH or dantrolene therapy raises a
non-blocking advisory for calcium-channel blocker and dantrolene hyperkalemia
and myocardial-depression risk (swine data in Saltzman 1984 and Harrison 1988;
clinical reports in Rubin and Zablocki 1987 and Yoganathan 1988; human
myotubes in Migita 2012).

## Anesthesia machine and ventilation

### Medical gas supply

[`gas_supply.py`](../anasim/machine/gas_supply.py) models central wall
pipelines (50 psig nominal, low-pressure threshold 35 psig) and finite backup
E-cylinders for oxygen (660 L at 1,900 psig), medical air (625 L at 1,900
psig), and nitrous oxide (1,590 L liquefied at 745 psig until ~400 L remain).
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
drawing in room air. As the bellows collapses, delivered breaths are limited to
remaining circuit gas plus inspiratory fresh gas flow, and PEEP, CPAP, or
airway splinting drops to zero once the bellows is empty without fresh gas flow.

Vaporizer output depends on fresh gas flow, dial setting, remaining liquid
agent (250 mL capacity, refillable mid-session), and gas supply pressure. A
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

### Alarms

Optional monitor audio plays plethysmograph pulse tones and IEC 60601-1-8 /
ISO 80601-2-61 priority-coded alarms, with customizable limits in
[`alarms.py`](../anasim/monitors/alarms.py). Alarm silence lasts 2 real minutes
and ends early if a new alarm triggers or an active alarm switches between low
and high limits.

- **High-priority (red, silence-breaking):** Lethal rhythms (asystole, VF, and
  VT; PEA has no rhythm alarm, and VF blanks numeric HR), extreme low HR or MAP
  (20/min or 10 mmHg below the low limit, floored at 40; default extreme MAP
  50 mmHg near Wesselink 2018), severe valid-signal desaturation (below the
  lesser of 85% and the low SpO₂ limit), apnea (default 20 s without a detected
  breath; suppresses redundant low RR and EtCO₂ alarms), PSV apnea backup
  (suppresses low RR), low inspired O₂ (<25% on a sealed circuit), oxygen
  supply or pipeline loss, lost ventilator drive gas, CPB low reservoir, ECMO
  venous suction, excessive extracorporeal rewarming gradient, and high
  coronary sinus cardioplegia pressure.
- **Medium-priority (yellow):** Standard HR, MAP, SpO₂ (<90% or signal loss),
  EtCO₂, low respiratory rate (<5/min for 15 s when no deliverable mandatory
  or backup ventilation is active), high peak airway pressure (>40 cmH₂O or
  pressure-limited at the peak pressure limit), core temperature (outside 35.5
  to 38.0 °C), sustained ST depression (>0.10 mV / 1.0 mm for 60 s, blanked
  during non-analyzable rhythms or bypass alarm silence), high BIS (only when
  paralyzed or under active anesthesia, suppressed during rapid induction lag),
  and air/N₂O pipeline or low cylinder reserves.

While capnography samples, a breath is an exhalation with CO₂ so esophageal
intubation triggers apnea; otherwise thoracic impedance detects effort.

### ECG, arterial pressure, and pulse oximetry

ECG, arterial pressure, and plethysmography share cardiac beat timing, with HR
averaged over recent beats and blanked after 8 seconds without a beat. ECG
renders defibrillation discharge artifact, prolongs PR and displays an AV-block
pause with non-conducted atrial P waves during adenosine block, preserves VT
amplitude during hyperkalemia, and
shows wide-complex, escape, or junctional labels when severe conduction block
slows tachycardia below 100 bpm. ST analysis blanks during VF, asystole, VT,
ventricular pacing, zero HR, and adenosine AV-block pauses, and tapers linearly
across progressive QRS widening. Lead V5 rescales narrow complexes toward
lateral precordial voltages (ST depression is shared across leads). When a
central line is placed, the CVP waveform adds a, c, and v waves and x and y
descents to mean right atrial pressure (averaged over 6 s), loses the a wave
without organized atrial activity, and transmits 80% of chest compression
pulses.

The arterial waveform reflects MAP, stroke volume, body surface area,
peripheral wave-reflection amplification (Chemla 1998), convex post-40 age
stiffening with steeper stiffening in women (Franklin 1997; Mitchell 2004;
McEniery 2005; Zebekakis 2005), chronic-hypertension wall elastance (Reference
Values for Arterial Stiffness' Collaboration 2010), structural elastance (Mahdi
2017), and pressure-dependent compliance (cadaveric aorta in Langewouters 1984)
while scaling compliance sub-proportionally with BSA above BMI 25 (Zebekakis
2005). Under propofol, systolic pressure falls roughly twice as much as
diastolic pressure (Ebert 1992; Jeleazcov 2015), whereas epinephrine widens
pulse pressure beyond stroke volume alone (dobutamine data in Piccioli 2023).
Catheter dynamics filter the trace, rejecting nonpulsatile bypass pressure
ramps and narrowing pulse pressure smoothly toward venous pressure at very low
output. Arterial transducer zeroing switches between `"heart"` (phlebostatic
axis) and `"brain"` (external auditory meatus / tragus): in upright positions
(`sitting` and `reverse_trendelenburg`), brain-level zeroing subtracts the
hydrostatic column offset so displayed arterial pressure matches
circle-of-Willis perfusion pressure directly (Drummond 2019), while heart-level
zeroing and NIBP remain at heart level. In severe aortic stenosis, the arterial
waveform displays a dampened, delayed systolic upstroke (pulsus parvus et
tardus).

Noninvasive blood pressure (NIBP) scales cuff inflation pressure with systolic
pressure and averages pressure over deflation. Below MAP 60 mmHg, oscillometric
readings add progressive positive bias (up to +14 mmHg near MAP 30 mmHg) and
stochastic failure (100% failure at or below 30 mmHg), and atrial fibrillation
adds scatter and occasional failure while keeping DBP at or below MAP and SBP.

Pulse oximetry depends on rhythm and peripheral perfusion (output, resistance,
temperature, MAP, and pulse pressure). Poor perfusion shrinks pleth amplitude,
slows averaging, and delays readings through circulatory transit (MacLeod
2005); numeric SpO₂ waits for sustained beats after pulse loss. Pulse rate
counts pleth pulses over ~8 s and misses poorly perfused beats, showing pulse
deficits and blanking in PEA. Perfusion index scales a 1.4% median healthy
baseline (Lima 2002) by pulse amplitude.

Hyperkalemia progresses from peaked T waves (scaled to calcium-adjusted
potassium) through flattened P waves, PR prolongation, and widening sine-wave
QRS complexes to asystole; severe hypermagnesemia similarly prolongs PR and QRS
to asystole (antagonized by calcium). Hypokalemia below 3.5 mmol/L flattens T
waves, depresses ST, and adds an upright U wave without prolonging true QT
(Surawicz 1957, 1967). Hypocalcemia below 1.10 mmol/L ionized calcium prolongs
the isoelectric ST segment and QTc up to 140% without widening the T wave
(Surawicz 1967; citrate apheresis in Laspina 2002). Methemoglobinemia and
methylene blue SpO₂ effects are detailed under
[Local anesthetic toxicity and methemoglobinemia](#local-anesthetic-toxicity-and-methemoglobinemia).

### Monitoring during arrest

When pulses cease, arterial pressure falls toward mean systemic filling
pressure, systolic and diastolic numerics blank after a brief hold, and MAP
tracks static catheter pressure. Chest compressions drive arterial compression
waves, ECG artifact, CVP pulses, NIBP failure, and blanked pulse oximetry even
during concurrent spontaneous circulation or pump support (Xu 2021).

Chest compressions couple into [respiratory mechanics](../anasim/physiology/resp_mech.py)
and [ventilation](../anasim/machine/ventilator.py) as rhythmic thoracic pulses.
Below end-expiratory equilibrium, respiratory stiffness rises (Cordioli 2016)
and intrathoracic airway closure increases below opening pressure (Grieco
2019a). Compressions raise peak pressure and clip VCV flow at the peak pressure
limit (Orlob 2021), reverse inspiratory flow during manual bagging (Duchatelet
2018), lower PCV and PCV-VG tidal volume (Neumamm 2021), and auto-trigger
sensitive ventilator modes (Speer 2017; Tan 2017; Neumamm 2021). Spirometry
reports net tidal excursion (Orlob 2021) and blanks plateau pressure, while the
intrathoracic pressure sent to hemodynamics excludes compression spikes but
keeps the venous-return cost of PEEP, hyperventilation, and distension
(Aufderheide 2004; Tan 2017; Lesimple 2022).

In [capnography](../anasim/monitors/capno.py), bidirectional compression flow
creates CO₂ oscillations blunted by low-PEEP airway closure (Grieco 2019a) and
delayed by large tidal volumes (Lesimple 2022). Numeric EtCO₂ follows maximal
expired CO₂ between breaths (Grieco 2019a), while an alveolar-plateau duration
gate rejects brief compression half-cycles (Leturiondo 2018); during apneic
compression-only CPR, sub-dead-space strokes yield low CO₂ ripples (Deakin
2007) while spirometry reads zero and apnea blanks numeric EtCO₂.

NIBP fails during VF, asystole, PEA, profound hypotension, chest compressions,
or minimal pulsatility (<5 mmHg pulse pressure; continuous-flow LVADs in
Bennett 2010). A failed reading blanks displayed NIBP, triggers a low-MAP alarm
when hypotensive or nonpulsatile (unless bypass alarm silence is active), and
automatically retries after 20 seconds when automatic cycling is enabled.

### Airway pressure, flow, and gases

Spirometry measures ventilator, bag, and unassisted breaths. Expired tidal
volume comes from completed breaths, rate and minute ventilation average across
at least one mandatory period, and mandatory peak pressure holds across
interposed spontaneous breaths. Pressure-volume and flow-volume loops clear on
disconnect, and plateau pressure reports only during a zero-flow inspiratory
pause with relaxed muscles. During slow passive expiration and zero-flow pauses
on a sealed airway, pulsatile pulmonary blood flow adds cardiac-synchronous
airway flow and pressure oscillations (Tusman 2009) and late-expiratory
capnogram ripples (Bhavani-Shankar 1992) that vanish during arrest,
nonpulsatile bypass, compressions, or esophageal intubation.

[Capnography](../anasim/monitors/capno.py) models dead-space transit, Y-piece
washout, expiratory alveolar CO₂ rise (DuBois 1952), and analyzer delay.
Obstruction widens Phase II and steepens the Phase III slope (Yaron 1996);
dependent small-airway closure (Verscheure 2016) and late pregnancy
(Bhavani-Shankar 1992) add milder Phase III steepening, and term pregnancy
narrows the PaCO₂-to-EtCO₂ gradient (Bhavani-Shankar 1992). Inspired CO₂ is the
capnogram minimum over about 1.5 breaths, sub-dead-space late Phase III clefts
rebound cleanly, and a rolling peak window holds full-breath EtCO₂ across
shallow interposed breaths while extending timeout at slow rates.

End-tidal O₂ and anesthetic readings hold briefly during apnea, clear on
prolonged apnea or esophageal intubation, and stay live during ventilated
zero-flow arrest even when EtCO₂ reads zero. Once an airway is connected or
ventilation runs, EtCO₂ alarms arm after the first breath or apnea timeout
(with a lower EtCO₂ limit in pregnancy). Facemask leaks bypass the sampling
port, and a zero mask seal blanks inspired gases and projects as disconnected.
The gas monitor displays end-tidal age-adjusted MAC (without pregnancy
scaling), whereas anesthetic effects follow brain MAC.

### BIS and neuromuscular monitoring

BIS applies Eleveld's age-dependent delay to propofol while routing sevoflurane
through cortical EEG lag (~3.5-minute half-time; Olofsen and Dahan 1999; Soehle
2008) and an age-shifted surgical plateau (Purdon 2015; Kanazawa 2017; Ni 2019;
Kreuzer 2020) ahead of burst-suppression roll-off (Bruhn 2000; Ellerkmann 2004;
Soehle 2008). Sevoflurane, adjuncts, temperature, and arousal share a monitor
delay capped at 18 seconds (Pilge 2006), hypnotic synergy reads propofol's
delayed effect site, sampled sensitivity affects both propofol and sevoflurane,
and cerebral ischemia appears on BIS within 20 seconds. BIS suppression ratio
(SR) is zero above BIS 40, reaches 40% at BIS 30, and follows `BIS = 50 - SR/2`
(Bruhn 2000). BIS EMG power (70 to 110 Hz, 30 to 55 dB display bar) sits near
26 dB under deep paralysis, 31 to 34 dB under unparalyzed anesthesia, and 48 to
50 dB awake (Vivien 2003; Panousis 2007; Schuller 2015; Jin 2021), climbing to
55 to 60 dB during shivering or convulsions, which also degrade signal quality
alongside CPR artifact.

The [neuromuscular monitor](../anasim/monitors/neuromuscular.py) measures TOF,
post-tetanic count (PTC; Viby-Mogensen 1981), or single twitch on demand or on
an interval. TOF reports twitch count and rounds T4/T1 ratio down to whole
percent alongside T1 height so recovery is not marked complete while T1 stays
below 90%. Weak-twitch ratios are flagged, PTC counts 0 to 15 post-tetanic
twitches with a 60-second simulation usability lockout (shorter than the 3-minute
clinical interval in Fuchs-Buder 2007), and single twitch reports T1 relative
to baseline.

### Blood gases and laboratory assays

An [arterial blood gas](../anasim/monitors/blood_gas.py) freezes values at draw
and reports after 2 minutes. Under alpha-stat reporting, pH, PaCO₂, and PaO₂
warm anaerobically to 37 °C; under hypothermic CPB pH-stat management, pH,
PaCO₂, PaO₂, and SaO₂ temperature-correct to core temperature while bicarbonate
and standard base excess stay temperature-independent. Reports include
electrolytes, lactate, glucose, ionized calcium, magnesium, methemoglobin,
fractional SaO₂, hemoglobin, and FiO₂, and during ECMO or CPB can also sample
right radial, femoral, pre-oxygenator, or post-oxygenator sites.

Exam & labs also provides a point-of-care glucose meter (10 s delay, flagged
outside 70 to 180 mg/dL) and a laboratory coagulation panel (2 min delay: INR,
Clauss fibrinogen, and platelets); whole-blood ACT and streaming 5-channel
ROTEM are described under [Heparin, protamine, ACT, and dilutional hemostasis](#heparin-protamine-act-and-dilutional-hemostasis).

## Extracorporeal support and anticoagulation

### ECMO and cardiopulmonary bypass

Venovenous ECMO (VV ECMO), venoarterial ECMO (VA ECMO), and cardiopulmonary
bypass (CPB) live in [`anasim/extracorporeal/`](../anasim/extracorporeal/) and
couple into the shared blood-gas, hemodynamic, thermal, and PK models. A
two-stage crossflow membrane oxygenator shares AnaSim's blood-gas chemistry
(Joyce 2018), conserving O₂, CO₂, and buffer base; oxygen transfer scales with
blood flow, hemoglobin, and sweep FiO₂, while CO₂ removal tracks sweep flow up
to blood-flow and membrane limits (Schmidt 2013; porcine data in Karagiannidis
2017). Active warming across any extracorporeal mode triggers a rewarming
gradient alarm when arterial outlet temperature exceeds 37 °C or exceeds core
temperature by more than 4 °C once outlet temperature reaches 30 °C (Engelman
2015).

- **VV ECMO** runs in series in the venous circulation with flow-dependent
  recirculation across dual-lumen, femoro-jugular, and femoro-femoral
  cannulation (Palmér 2016). Extracorporeal CO₂ clearance reduces spontaneous
  drive (Mauri 2016), and an optional pulmonary shunt control supports ARDS
  cases.
- **VA ECMO** diverts venous blood in parallel into the arterial tree,
  separating native LV output, pulmonary flow, and pump flow (Donker 2019).
  Closed-circuit drainage is bounded by venous return and triggers venous
  suction chatter when demand exceeds drainage (Dickstein 2018; Broman 2019).
  Higher retrograde flow raises afterload, lowers native stroke volume (Ostadal
  2015), and elevates LAP unless relieved by lower flow (Aissaoui 2012), LV
  venting, inotropes, or unloading (Donker 2019); low-flow VA ECMO during
  arrest leaves myocardial and cerebral hypoperfusion until full flow restores
  pressure (Bělohlávek 2012). Peripheral femoral VA ECMO forms a flow-dependent
  aortic watershed (Stevens 2017) that causes Harlequin differential
  oxygenation when native lungs fail, whereas central cannulation mixes
  uniformly. Regional upper, lower, and coronary arterial pools advect gases
  and buffers smoothly across transitions and drive cerebral oxygenation,
  chemoreflexes, and HPV from upper-body tensions. Nonpulsatile arterial
  support flattens the arterial waveform, blanks NIBP and SpO₂, suppresses
  cardiac arrest, and supports optional bypass alarm silence.
- **CPB** adds central arterial return and passive venous drainage into an open
  reservoir with a low-level alarm (Magder and De Varennes 1998), venous
  clamping, LV venting (up to 3.0 L/min), aortic cross-clamping, and alpha-stat
  versus pH-stat sweep CO₂ management (0 to 10%; Murkin 1987). Prime
  hemodilution lowers viscosity and SVR (Gordon 1975), cooling raises viscosity
  (Eckmann 2000), and heat exchange drives two-compartment cooling gradients
  (Stone 1995) and forced-air-blunted rewarming afterdrop (Rajek 2000). CPB
  also models post-bypass vasoplegia with catecholamine resistance and
  preserved vasopressin and methylene blue rescue (Argenziano 1998; Leyh 2003;
  Levin 2004; Hajjar 2017).
- **CPB cardioplegia** ([`cardioplegia.py`](../anasim/extracorporeal/cardioplegia.py))
  supports Buckberg 4:1 (~20 min redose; Buckberg 1995; Mick 2015), del Nido
  1:4 (~60 to 75 min protection with K⁺, Mg²⁺, and lidocaine; Matte and del
  Nido 2012; Ad 2018), and warm reperfusion hot-shot doses (10-minute window
  with an aerobic myocardial energy-recovery boost, lower via retrograde-only
  delivery). Doses draw their blood share from the reservoir, credit only net
  added crystalloid K⁺ and Mg²⁺ (Mick 2015), preserve protection across
  zero-flow deep-hypothermic unclamping, and track myocardial temperature until
  reperfusion equilibrates. Antegrade flow is impaired behind severe coronary
  stenosis, whereas retrograde coronary-sinus delivery bypasses stenoses but
  underperfuses the RV free wall, requires at least 200 mL/min when warm,
  alarms above 40 mmHg coronary-sinus pressure, and shunts above 60 mmHg
  (canine data in Partington 1989; Ikonomidis 1994; Allen 1995).

Circuit priming dilutes albumin and raises unbound propofol continuously across
separation (Hiraoka 2004; Dawson 1997). Hypothermia slows remifentanil and
propofol clearance (Leslie 1995; Michelsen 2001) and lowers BIS below 34 °C
toward burst suppression and silence (Stecker 2001; Mathew 2001). Lipophilic
drugs (propofol, fentanyl, midazolam, dexmedetomidine, and by lipophilicity
amiodarone, ketamine, etomidate, and local anesthetics) undergo saturable
irreversible circuit sequestration (Shekar 2012; Dallefeld 2020; Khurana 2023;
Morales Castro 2025), whereas hydrophilic morphine (Shekar 2012) and
hydromorphone (Heith 2019; Gao 2026) are spared. Remimazolam shows lower ECMO
circuit sequestration than midazolam (ex vivo circuit data in Nørholt 2026) and
hemodilution-driven increases in unbound fraction on cardiopulmonary bypass
(Inoue 2026). Circuit sequestration for nitroglycerin, nicardipine, and
clevidipine stays unmodeled because published nitroglycerin losses reflect
legacy bubble and uncoated polypropylene oxygenators (Dasta 1983, 1986; Booth
1991) and no quantitative modern PMP-circuit loss curves exist for those agents.

Microporous CPB oxygenators transfer sevoflurane rapidly, whereas plasma-tight
PMP ECMO membranes transmit roughly tenfold less volatile while retaining
nonzero sweep-scaled exchange (Philipp 2002; Wiesenack 2002; Prasser 2008;
Hinz 2013; Nitzschke 2013; Morales Castro 2026). Ventilator-delivered volatile
maintains anesthesia during PMP ECMO (isoflurane in Rand 2018 and Scherer
2020), partitioned across the femoral VA ECMO watershed (Stevens 2017). Giving
20% lipid emulsion during active ECMO or CPB raises a non-blocking advisory for
thrombosis and oxygenator failure at high cumulative loads (Lee 2015; Neal
2018; Badulak 2020; Bear 2026).

### Heparin, protamine, ACT, and dilutional hemostasis

[`coagulation.py`](../anasim/physiology/coagulation.py) models two-compartment
unfractionated heparin with temperature-sensitive saturable cellular uptake
(Cohen 1977) and renal elimination so half-life lengthens from ~30 min at
25 U/kg to 120 to 150 min at 300 U/kg (extrapolated from Bjornsson 1982).
Whole-blood ACT (60 s delay) rises from 120 s to ~250 to 300 s at 100 U/kg and
over 480 s at 300 U/kg, lengthening with early hemodilution (Bull 1975; Baugh
1992), hypothermia, and severe factor or fibrinogen depletion (Huyzen 1996).

Protamine neutralizes plasma heparin at 1 mg per 100 U and clears rapidly
(~4.5 min half-life in Butterworth 2002), permitting heparin rebound unless
covered by a low-dose infusion (Teoh 2004); excess protamine above ~1.3:1
paradoxically prolongs ACT (Mochizuki 1998). Rapid doses cause rate-dependent
Type I vasodilation, while Type III pulmonary vasoconstriction requires
heparin-protamine complexes, spikes PVR to cause RV failure, and begins
resolving roughly 5 minutes after dosing stops (Lowenstein 1983; Horrow 1985).

Tranexamic acid uses a two-compartment renal-cleared model (Dowd 2002; lean
scaling adapted from Grassin-Delyle 2013) and inhibits hyperfibrinolysis with
an EC₅₀ of 6.8 mg/L (Picetti 2019; Zufferey 2021). Term pregnancy starts with
elevated fibrinogen (4.9 g/L; Abbassi-Ghanavati 2009). Hemorrhage replaced with
crystalloid, colloid, or PRBCs washes out fibrinogen, clotting factors, and
platelets by mass conservation (Hiippala 1995); hypervolemic loading dilutes
all three reversibly (Ruttmann 2002; Mittermayr 2007), and CPB adds dilution,
mild consumption, and transient platelet dysfunction (Harker 1980; Ternström
2010).

Streaming 5-channel ROTEM (EXTEM, INTEM, HEPTEM, FIBTEM, APTEM; 60 s prep,
45 min run) posts CT, CFT, alpha angle, A5, A10, MCF, and ML at 37 °C from
additive fibrin and platelet elasticity (Schöchl 2010; Haas 2012; Weber 2012;
Whiting and DiNardo 2014; Baksaas-Aasen 2021). Channels separate heparin effect
(prolonged or flatlined INTEM with preserved HEPTEM; Mittermayr 2005, 2009;
Gertler 2011), hypofibrinogenemia (low FIBTEM), and platelet depletion or CPB
dysfunction (low EXTEM with preserved FIBTEM). Factor deficiency, severe
hypofibrinogenemia, and excess protamine prolong INTEM and HEPTEM CT
identically (keeping the HEPTEM:INTEM ratio near 1.0) while also prolonging
EXTEM CT (which additionally prolongs under massive net heparin >3.5 U/mL).
ROTEM samples are recalcified and warmed to 37 °C; acidemia below pH 7.35
prolongs CT and lowers firmness, while thrombolysis or severe acidemia below
pH 7.12 drives EXTEM hyperfibrinolysis corrected by APTEM (Schöchl 2009) and
inhibited by tranexamic acid (Dirkmann 2013; Picetti 2019). Thrombolysis also
degrades circulating fibrinogen (Dalla-Volta 1992; Meneveau 1998).

Blood components restore hemostasis by mass once circulating: FFP restores
factors and modest fibrinogen (Chowdhury 2004), platelets restore platelet
count, and cryoprecipitate restores fibrinogen without direct factor
replacement. Anticoagulation, coagulopathy, CPB platelet dysfunction,
hypothermia (<35.5 °C), acidemia (<pH 7.35), and hypocalcemia (<0.90 mmol/L)
amplify surgical bleeding without shifting 37 °C laboratory INR (Meng 2003;
Martini 2005; Giancarelli 2016; Byerly 2020).

## Airway, thoracic, and embolic crises

### Difficult airway and esophageal intubation

[`airway_crisis.py`](../anasim/physiology/airway_crisis.py) models unanticipated
difficult laryngoscopy and esophageal intubation along the ASA 2022 and DAS
2025 adult pathways (Apfelbaum 2022; Ahmad 2026). Two profiles (anterior
difficult laryngoscopy, Cormack-Lehane Grade III, and severe CICO, Grade IV
obstruction) govern success across direct laryngoscopy, videolaryngoscopy
(VL), VL with bougie, flexible bronchoscopy, second-generation SGA, and eFONA.
Repeated failed laryngoscopy attempts add cumulative airway edema (Mort 2004b)
that impairs mask ventilation and plain VL. An oral airway and two-handed jaw
thrust relieve soft-tissue obstruction (Joffe 2010; mask seal ceilings described
under [Bag and mask ventilation](#bag-and-mask-ventilation), SGA seal up to
28 cmH₂O), while eFONA bypasses glottic obstruction with small-lumen tube
resistance.

During esophageal intubation, circuit breaths inflate the stomach rather than
the lungs, leaving alveolar ventilation at zero and returning only a small
passive volume (35 to 46 mL, up to 13% of tidal volume; Sum-Ping 1989). If
prior mask ventilation insufflated expired gas into the stomach, capnography
decays monotonically below 7.5 mmHg within a few breaths (Linko 1983;
Bhavani-Shankar 1992; Chrimes 2022); otherwise exhaled CO₂ is zero immediately.
Because preoxygenated lungs hold oxygen for minutes before SpO₂ falls,
capnography and returned tidal volume are the primary detection cues.

### Tension pneumothorax

[`pneumothorax.py`](../anasim/physiology/pneumothorax.py) models a unilateral
one-way pleural air leak that expands far faster during PPV than spontaneous
breathing (Roberts 2015), gated by airway patency and bounded by peak driving
airway pressure. Rising pleural volume collapses the ipsilateral lung, adds
shunt, and stiffens the chest wall (raising peak and plateau pressures together
in VCV and dropping tidal volume in PCV). Mediastinal compression impedes
venous return to cause obstructive shock and PEA (porcine data in Nelson 2013).
Arterial nitrous oxide diffuses into closed pleural gas toward Dalton
equilibrium while circulation persists, roughly doubling pleural volume by 10
minutes and tripling it by 45 minutes under ~73% N₂O (canine kinetics in Eger
and Saidman 1965). Decompression vents trapped gas rapidly and reverses
obstructive shock (Nelson 2013).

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

For VAE, ongoing air entrainment scales with pulmonary circulation and
hydrostatic gradient (reduced by higher CVP, PEEP, or head-down tilt), nitrous
oxide expands intravascular gas bubbles (rabbit data in Munson and Merrick
1966), and 100% oxygen accelerates nitrogen washout. Central-catheter
aspiration removes 45% of proximal right-heart air per pass while leaving
distal pulmonary-bed air unrecoverable, and left-lateral Durant positioning
provides calibrated partial relief of proximal RV outflow obstruction (Mirski
2007).

### Endobronchial intubation and one-lung ventilation

[`one_lung.py`](../anasim/physiology/one_lung.py) models accidental right
mainstem intubation and intentional one-lung ventilation (OLV) via left- or
right-sided double-lumen tubes (35 to 41 Fr) or coaxial bronchial blockers.
Sex- and height-scaled incisor-to-carina distances (Owen and Cheney 1987;
Sitzwohl 2010) shift cephalad during CO₂ pneumoperitoneum and Trendelenburg
tilt (Lobato 1998; Kim 2007b; Chang 2010), advancing borderline-deep single-lumen
tubes across a smooth Murphy-eye transition into complete left-lung exclusion
and right upper lobe bronchus compromise at deeper insertion (Ezri 2006;
Benumof 1987). Tube flow resistance uses bench DLT Rohrer coefficients (Spaeth
2016), while `LungAeration` scales only the pulmonary elastance share (~55%) so
series chest-wall compliance remains intact (~30 to 40% total compliance fall;
Szegedi 1997; Slinger and Lesiuk 1998).

Split-lung perfusion starts from anatomical (55% right, 45% left) and lateral
gravitational splits (Kaneko 1966; Szegedi 2010), so right-lateral positioning
with a dependent right lung oxygenates better than left-lateral OLV. The
non-ventilated lung collapses by open-chest recoil and blood-borne gas
absorption (accelerated by N₂O in ovine data and slowed by N₂ splinting;
Pfitzner 2001; Ko 2009), driving a biphasic human hypoxic pulmonary
vasoconstriction (HPV) response to the geometric alveolar-venous O₂ stimulus
(Marshall and Marshall 1983; Talbot 2005; Lumb and Slinger 2015). High-MAC
sevoflurane and systemic vasodilators attenuate HPV compared with propofol
TIVA, raising OLV shunt (Cho 2017; Schorer 2023). Dependent PEEP follows a
calibrated U-curve: moderate PEEP (5 to 10 cmH₂O) recruits lateral mediastinal
compression (Klingstedt 1990; Fujiwara 2001; Slinger 2001; Michelet 2005;
Spadaro 2018), whereas excessive total PEEP diverts blood flow back to the
non-ventilated lung (canine data in Domino and Pinsky 1990). Non-dependent O₂
CPAP (gated on active O₂ supply) lowers shunt through apneic oxygenation when
preceded by a recruitment reinflation breath, while CPAP at or above 8 cmH₂O
flags impaired surgical exposure (canine data in Alfery 1981; Hogue 1994;
Karzai and Schwarzkopf 2009; Kim 2012b).

### Cardiac tamponade

[`tamponade.py`](../anasim/physiology/tamponade.py) models acute and chronic
pericardial fluid compression on a BSA-scaled J-shaped pressure-volume curve
coupled to cardiac volume changes from preload, inotropy, and hypercarbia
(canine P-V and volume-coupling data in Holt 1960, Freeman and LeWinter 1984,
Freeman and Little 1986, Millard 1983, Koller 1983, and Hoit 1990; human
chronic reserve and fluid response in Shabetai 2004 and Sagristà-Sauleda 2008).
Asymmetric pleural-to-pericardial transmission (canine 0.37 negative versus 1.0
positive; Möller 1979) makes positive-pressure ventilation and PEEP precipitate
acute obstructive collapse. Rising intrapericardial pressure restricts venous
return and biventricular diastolic filling through three-phase intracavitary
equalization (`CVP ≈ LAP ≈ P_peri`) while collapsing transmural `lap_tm` so
hydrostatic pulmonary edema does not develop (Boltwood 1987; Fowler 1988; Reddy
1990). Compensatory alpha-adrenergic vasoconstriction and tachycardia defend
MAP until sympathetic tone is lost to propofol or vasodilators, whereas
spontaneous-breathing ketamine preserves perfusion (canine adrenergic data in
Cogswell 1986; Madhivathanan 2020).

During spontaneous breathing with pulsatile native ejection, respiratory swings
modulate the live arterial waveform to produce pulsus paradoxus scaled to
cardiac output loss (blunted when baseline LVEDP exceeds pericardial pressure
and abolished or reversed under PPV; Reddy 1978; Curtiss 1988; Massumi 1973),
while the CVP waveform displays a prominent `x` descent and blunted `y`
descent. Bedside cardiac ultrasound reports effusion grade, RA systolic
collapse, RV early diastolic collapse, IVC plethora, and transvalvular Doppler
variation with PPV reliability caveats (Armstrong 1982b; Gillam 1983; Appleton
1988; Himelman 1988; Faehnrich 2003). Pericardiocentesis or surgical
pericardial window drainage drops intrapericardial pressure rapidly along the
steep limb of the P-V curve, restoring stroke volume with transient rebound
hypertension as endogenous catecholamines wash out (Madhivathanan 2020).

## Laparoscopic pneumoperitoneum

[`pneumoperitoneum.py`](../anasim/physiology/pneumoperitoneum.py) models CO₂
insufflation from 4 to 25 mmHg (default 14 mmHg). Insufflation adds
PEEP-unloaded chest-wall elastance (+10.8 cmH₂O/L at 15 mmHg / ZEEP; Joris
1993; Fahy 1995; Sprung 2002; Valenza 2007; Loring 2014; Mazzinari 2020) while
leaving lung elastance unchanged (Loring 2014), adds modest PEEP-relieved ohmic
airway resistance (Fahy 1995; Sprung 2002; Nguyen 2004; Valenza 2007), raises
closing pressure and atelectatic shunt (Andersson 2005), and modestly expands
alveolar dead space (Kazama 1996; Nguyen 2004). Peritoneal CO₂ absorption adds
a pure venous CO₂ load scaled with the square root of BSA (Nguyen 2004),
plateauing near 30% of resting production and washing out slowly after
desufflation (Tan 1992; Mullett 1993).

Hemodynamically, insufflation triggers a brainstem-dependent neurohumoral SVR
and PVR surge driven by vasopressin and catecholamines (Melville 1985; Joris
1998), where opioids, deep volatiles, ketamine, and abdominal neuraxial block
attenuate the catecholamine limb while preserving mechanical compression and
vasopressin tone (Joris 1998; Chen 2021). Insufflation also causes transient
peritoneal-stretch vagal bradycardia, raises intracavitary filling pressures,
and shifts venous return by abdominal vascular zone (canine data in Kashtan
1981 and Takata 1990): in Zone III (normovolemia at routine 11 to 15 mmHg IAP;
Odeberg 1994; Hirvonen 2000), compression mobilizes splanchnic blood toward the
heart, whereas in Zone II (hypovolemia or high IAP) IVC collapse sharply cuts
cardiac output. At 14 mmHg, MAP, SVR, PVR, and central filling pressures rise
while cardiac index falls modestly (Joris 1993) and renal blood flow and urine
output decline reversibly (Demyttenaere 2007).

## Surgical positioning

Patient positioning supports supine, left lateral decubitus, right lateral
decubitus, Trendelenburg (head-down tilt), reverse Trendelenburg (head-up
tilt), prone, and sitting (beach-chair) at session setup. During a browser
session, intraoperative position changes follow the starting table setup:
horizontal setups allow bed tilts and lateral rolls without moving to prone or
sitting, sitting setups allow lowering flat, tilted, or lateral and raising
back to sitting, and prone setups allow an emergency flip to supine (after
which horizontal table tilts become available). Both lateral positions reduce
upper-airway soft-tissue collapse and drive dependent-lung gravity during OLV,
whereas aortocaval compression relief in late pregnancy (Humphries 2019) and
Durant RV outflow relief during VAE (Mirski 2007) remain specific to left
lateral decubitus. In late pregnancy, head-up and sitting positions provide
partial aortocaval relief while supine and Trendelenburg retain compression.
During VAE, Trendelenburg lowers the hydrostatic entrainment gradient whereas
sitting raises it sharply (Black 1988; Mirski 2007).

### Trendelenburg position

Head-down tilt transitions smoothly and adds transient gravitational venous
autotransfusion that modestly raises cardiac output at 1 minute before
baroreflex and capacitance adaptation return output toward baseline over ~10
minutes, with blunted gains during hypovolemia (Sibbald 1979; Reich 1989;
Odeberg 1994; Terai 1995; Reuter 2003; Geerts 2012). Hydrostatic juxtacardiac
loading raises intracavitary CVP and LAP by about 4 mmHg while preserving
transmural filling (Kalmar 2010; Lestar 2011). Cephalad diaphragmatic shift
adds primarily PEEP-reversible lung elastance in isolated tilt (Fahy 1996) and
combines with pneumoperitoneum and obesity to raise chest-wall elastance,
modest airway resistance, dependent closing pressure, and BMI-dependent airway
opening pressure while lowering compliance and FRC (Sprung 2002; Andersson
2005; Cinnella 2013; Loring 2014; Ukere 2016; Brandão 2019; Grieco 2019b,
2023; Shono 2020; Tharp 2020; Covotta 2024). Head-down venous
congestion raises ICP (~4.5 mmHg isolated, higher with pneumoperitoneum or
multi-hour tilt) while matched hydrostatic arterial and venous shifts preserve
baseline CPP and CBF (Mavrocordatos 2000; Kalmar 2010, 2012; Schramm 2014;
Robba 2016).

### Reverse Trendelenburg position

Head-up tilt (calibrated around 20 to 30 degrees) pools venous blood caudally
in proportion to available filling pressure (Goodchild and Serrao 1989; Hoka
1998) and triggers cardiopulmonary baroreflex vasoconstriction that preserves
MAP when awake or under benzodiazepine-opioid anesthesia but is attenuated by
volatile and propofol anesthesia, lowering cardiac output and arterial pressure
modestly without reflex tachycardia (Ebert 1985, 1988; Gannedahl 1996; Hirvonen
2000; Bundgaard-Nielsen 2009). It also unloads the diaphragm in obesity and
laparoscopy to increase FRC, respiratory compliance, and oxygenation (Perilli
2000; Boyce 2003; Valenza 2007), and lowers ICP while preserving cerebral
perfusion pressure (Feldman 1992; Tankisi and Cold 2007; Ramos 2024).

### Prone position

Bolstered prone positioning raises chest-wall elastance slightly while keeping
total respiratory compliance near baseline or modestly improved in obesity
(Pelosi 1995, 1996; Palmon 1998; Kumaresan 2018), redistributes dorsal
ventilation and perfusion more uniformly to lower atelectatic shunt and raise
PaO₂ (Nyrén 2010; Henderson 2013; Guérin 2013), and modestly unloads right
ventricular afterload in severe ARDS (Vieillard-Baron 2007). Mild inferior vena
cava compression lowers preload and cardiac index, more prominently under
propofol TIVA than sevoflurane (McNulty 1992; Toyota and Amaki 1998; Sudheer
2006), while enhancing ephedrine pressor sensitivity (Xia 2016) and adding a
small ICP rise (Nekludov 2006; Roth 2014). Prone chest compressions generate
about 75% of supine cardiac output (reverse CPR in Mazer 2003 and Douma 2020).

### Sitting (beach-chair) position

Upright sitting expands FRC (Ibañez and Raurich 1982) and pools venous blood in
the lower extremities. When awake, upright tilt evokes compensatory
vasoconstriction and tachycardia that maintain arterial pressure despite lower
stroke volume and cardiac output (van Lieshout 2005; Bundgaard-Nielsen 2009).
Under general anesthesia, blunted cardiopulmonary and baroreflex compensation
lowers cardiac output and arterial pressure without reflex tachycardia, with
deeper hypotension in patients on chronic antihypertensive therapy (Dalrymple
1979; Buhre 2000; Trentman 2011; Larsen 2014). A height-scaled hydrostatic
arterial column offset (~18 to 24 mmHg at 60 degrees upright; Drummond 2019)
separates circle-of-Willis arterial pressure from heart-level pressure; because
internal jugular collapse shifts venous drainage toward the vertebral plexus
(Valdueza 2000; Gisolf 2004), ICP falls less than hydrostatic arterial pressure
and cerebral hypoperfusion can develop despite reassuring heart-level readings
(Pohl and Cullen 2005; McCulloch 2010; Murphy 2010, 2014). Severe preload
underfilling combined with exogenous beta-adrenergic stimulation can also
trigger a reversible Bezold-Jarisch hypotensive-bradycardic reflex (Liguori
1998; Sia 2003; Tantry 2020).

## Neuraxial anesthesia

[`neuraxial.py`](../anasim/physiology/neuraxial.py) models spinal boluses,
epidural boluses and continuous infusions, and accidental high or total spinal
block with hyperbaric or isobaric bupivacaine, ropivacaine, or lidocaine. Block
height tracks on a continuous dermatome scale (S5 through C2 and brainstem) and
accumulates across split or repeated boluses (Badheka 2017). Hyperbaric spinal
spread is height- and weight-agnostic (Norris 1990), rises with age (Veering
1988), and shifts cephalad under early Trendelenburg tilt or caudad under early
reverse Trendelenburg or sitting tilt before intrathecal fixation locks block
height (~11 min time constant; Sinclair 1982; Loke 2002; Kim 2007a; Ariyama
2009), whereas isobaric spread decreases with height, increases with weight
(Schnider 1996), and is unaffected by tilt. Spinal duration scales with dose and age (Liu 1996; Langesæter
2008), and massive intrathecal overdoses retain a supra-ceiling CSF depot until
cleared. Pregnancy enhances epidural spread from the first trimester (Fagraeus
1983) and spinal spread from the second trimester to term (Hirabayashi 1995;
Lee 2009b); term cesarean analgesia targets a T4 sensory level. Epidural
solutions are capped at clinical concentrations (0.5% bupivacaine, 0.75%
ropivacaine bolus / 0.5% infusion, 2.0% lidocaine) and convert smoothly from
dilute analgesia to surgical density (Allam 2008).

Independent spinal and epidural drug pools preserve agent-specific onset and
regression kinetics (Seow 1982) and feed biphasic systemic absorption pools
slowed by epinephrine (Burm 1987; Emanuelsson 1997; Olofsen 2008). Accidental
intravascular epidural injection delivers the bolus directly into plasma,
causing LAST without neuraxial block and immediate tachycardia if epinephrine
is present (Neal 2018). Motor block lags sensory height by 2.8 segments for
spinal and 4.6 segments for surgical epidural block (lidocaine in Freund 1967,
extended to bupivacaine and ropivacaine), with extra motor sparing during
dilute labor infusions (COMET Study Group UK 2001). Sympathetic block extends
roughly two dermatomes above sensory level, and thoracic block attenuates
somatic surgical stimulation while leaving airway reflexes intact.

Thoracolumbar sympathectomy pools blood into unstressed venous capacitance
(combining sub-additively with propofol and adjunct venodilation), blunts
reflex vasoconstriction while preserving exogenous pressors (Ngan Kee 2015),
and cuts SVR more steeply in older adults and term pregnancy (-35% after
cesarean spinal; Ward 1965; Rooke 1997; Langesæter 2008; Dyer 2009). Epidural
epinephrine adds systemic beta-adrenergic absorption that raises HR and output
while lowering SVR (Ward 1965). Blocks above T4 blunt cardioaccelerator drive
and can trigger atropine- and volume-responsive Bezold-Jarisch bradycardia
under low preload (Pollard 2001), prevented from progressing to arrest by early
oxygenation and epinephrine (Caplan 1988). Motor ascent through C8 to C5 causes
progressive phrenic apnea (Freund 1967), and sensory spread across C4 to C2
causes loss of consciousness permitting intubation without hypnotics.

## Cases and clinical actions

### Cases

Cases run in guided mode (live step instructions and requirement checks) or
independent mode (instructions hidden and non-blocking safety warnings deferred
to the debrief). Slow-onset crises (malignant hyperthermia, sepsis,
hemorrhage), emergence, difficult-airway cases, and extracorporeal cases run a
hidden pre-case phase that populates negative-time trends before case time
starts at 0:00; acute crises begin shortly after case start, with refractory
initial VF shocks so learners practice multi-cycle resuscitation.

All cases stay coupled to live physiology rather than scripted shortcuts.
Sepsis source control logs without clearing established vasoplegia, MH and
balanced emergence start on low-flow air/O₂ so high-flow washout is required,
and oxygen supply failure equilibrates baseline FiO₂ so the low-FiO₂ alarm
sounds before desaturation. Guided checks credit prompt actions from case or
crisis onset and gate unconsciousness and extubation readiness on clinical
responsiveness rather than hard BIS cutoffs. Bedside physical exam and focused
ultrasound findings in [`exam.py`](../anasim/core/exam.py) derive from live
physiology, capturing hypothermic capillary refill (Schriger and Baraff 1988;
Anderson 2008), hypermagnesemic weakness (Lu and Nightingale 2000), MH versus
opioid rigidity, and airflow-gated wheeze and stridor.

Standard perfusion objectives require spontaneous circulation and a recent valid
blood pressure reading. Extracorporeal cases accept adequate arterial pump flow
(scaled down during deep hypothermia), and refractory cardiac arrest, LAST, and
massive PE/VAE cases also accept VA ECMO or CPB rescue meeting ELSO flow, MAP,
and upper-body oxygenation targets (Richardson 2021). Debrief hypotension and
hypoxemia timers track MAP below 65 mmHg (or inadequate arterial support) and
upper-body saturation. Milestone outcomes latch once achieved, extubation
outcomes evaluate at tube removal, and remaining outcomes must hold at case
end.

### Clinical action checks

Attempting tracheal intubation always fires a brief laryngoscopy stimulus. When
central muscle strength is more than half intact, placement fails during severe
laryngospasm, opioid glottic rigidity, or (while perfusing) when the patient is
responsive or lacks adequate airway-reflex suppression, deep coma, or deep
sevoflurane anesthesia (Kimura 1994; Erhan 2003; Woods and Allam 2005). In
nonperfusing cardiac arrest, intubation succeeds unless severe laryngospasm or
opioid rigidity closes the cords.

[`clinical_actions.py`](../anasim/core/clinical_actions.py) checks airway
placement, safety guardrails, and non-blocking warnings across active learner
actions, combining all concurrent warnings rather than dropping later checks.
Hard blocks reject the action while recording a debrief safety event; warnings
allow the action and surface immediately in guided mode (or in the debrief in
independent mode).

| Category | Hard blocks | Non-blocking debrief warnings |
|----------|-------------|-------------------------------|
| Airway and ventilation | Non-emergent eFONA in an awake unparalyzed patient; removing or replacing eFONA intraoperatively; awake SGA or OPA placement (still fires brief pressor bump without glottic spasm) | ETT or SGA placement in a responsive paralyzed patient; eFONA without adequate hypnosis or airway indication; >3 laryngoscopy attempts; removing ETT or SGA during apnea, Stage II anesthesia, or incomplete NMBA recovery (exempting esophageal tubes and dantrolene weakness); stopping ventilation during apnea without active ECMO/CPB (effective non-recirculated flow >= 1.5 L/min, sweep >= 0.5 L/min) |
| Drugs and dosing | Bolus, infusion, or TCI exceeding a drug's validated plasma ceiling; cumulative ceiling exceeded for 20% lipid (>12 mL/kg lean-scaled), tranexamic acid (>50 mg/kg, clamped 2 to 4 g), dantrolene (>10 mg/kg), or methylene blue (>7 mg/kg) | Neuromuscular blocker in a responsive patient without induction drug; sugammadex without residual rocuronium, underdosed (<3.5 mg/kg over 10 min) in deep block, or >8 mg/kg single bolus in moderate block; succinylcholine at K⁺ >= 5.5 mmol/L; succinylcholine or sevoflurane during MH; adenosine in COPD, in VT, or >= 5 mg via central line; remimazolam co-administered with lactated Ringer's or balanced crystalloids (precipitation risk; Sasaki 2021) |
| Resuscitation | None | Shock in a responsive perfusing patient; unsynchronized shock in an organized perfusing or paced-captured rhythm; repeat unsynchronized VF/VT shock within 60 s without CPR; arrest-dose epinephrine (>= 1,000 mcg) after ROSC |
| Extracorporeal and anticoagulation | Starting CPB with ACT < 400 s; stopping CPB while cross-clamped or cardioplegia-arrested; protamine during active ECMO/CPB, or starting ECMO/CPB during a protamine infusion | Stopping CPB after unclamping while >5% cardioplegic arrest remains; 20% lipid during active ECMO/CPB (or starting ECMO/CPB with lipid infusing); oxygenator sevoflurane on a PMP membrane |
| Neuraxial | Placing or removing a spinal or epidural needle or catheter during active heparinization, thrombolysis, INR >= 1.5 (ASRA 5th edition; Kopp 2026), platelets < 70 × 10⁹/L, or fibrinogen < 1.5 g/L | None |
| Metabolic and crisis contraindications | None | Insulin during hypoglycemia (<70 mg/dL) or hypokalemia (<3.5 mmol/L); sodium bicarbonate during alkalemia (37 °C pH > 7.50) or hypernatremia (>155 mmol/L); magnesium sulfate in severe renal impairment; furosemide during hypokalemia (<3.5 mmol/L), hypovolemia/hypotension, or rapid bolus >= 160 mg; nicardipine or clevidipine during active MH or dantrolene therapy; contraindicated drugs during active LAST (vasopressin, beta-blockers, nicardipine, clevidipine, local anesthetics including neuraxial and del Nido cardioplegia, flumazenil, high-dose epinephrine, or large propofol doses during CV compromise) |
