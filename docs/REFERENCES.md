# Model references

These studies are the sources for the model parameters, core calibrations, and
scenario guidance. Additional clinical trial arms used in the hemodynamic
calibration benchmark are cited in `validation/calibration/literature_runner.py`.
The sections broadly follow the [model guide](MODELS.md), which explains how
the studies are used.

Abbreviations: PK, pharmacokinetics; PD, pharmacodynamics; IV, intravenous; HR,
heart rate; BIS, bispectral index; MAC, minimum alveolar concentration; TCI,
target-controlled infusion; CPR, cardiopulmonary resuscitation; VF, ventricular
fibrillation; VT, ventricular tachycardia; EEG, electroencephalogram; FRC,
functional residual capacity; PEEP, positive end-expiratory pressure; V/Q,
ventilation-perfusion; SIMV, synchronized intermittent mandatory ventilation;
ECMO, extracorporeal membrane oxygenation; CPB, cardiopulmonary bypass; ACT,
activated clotting time; ARDS, acute respiratory distress syndrome.

## Patient conditions

- Asanoi et al. (1989). *Circ Res*. [Ventriculoarterial coupling in normal and failing heart in humans](https://pubmed.ncbi.nlm.nih.gov/2752553/).
- Chen et al. (1998). *J Am Coll Cardiol*. [Coupled systolic-ventricular and vascular stiffening with age](https://pubmed.ncbi.nlm.nih.gov/9809929/).
- Schwartzenberg et al. (2012). *J Am Coll Cardiol*. [Hemodynamic responses to vasodilation in reduced- and preserved-EF heart failure](https://pubmed.ncbi.nlm.nih.gov/22281246/).
- Westermann et al. (2008). *Circulation*. [Ventricular stiffness and filling during tachycardia in preserved-EF heart failure](https://pubmed.ncbi.nlm.nih.gov/18413502/).
- Reddy et al. (2023). *JAMA*. [Rate-adaptive atrial pacing in heart failure with preserved ejection fraction](https://pubmed.ncbi.nlm.nih.gov/36871285/).
- Sherry et al. (1995). *J Cardiothorac Vasc Anesth*. [Propofol infusion in normal and low cardiac output states](https://pubmed.ncbi.nlm.nih.gov/7579104/).
- Fowler et al. (1986). *Circulation*. [Beta-adrenergic receptor down-regulation and subsensitivity in heart failure](https://pubmed.ncbi.nlm.nih.gov/3022962/).
- Steen et al. (1978). *Circulation*. [Dopamine, dobutamine, and epinephrine after cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/618630/).
- Marcus et al. (1982). *N Engl J Med*. [Decreased coronary flow reserve in aortic stenosis with normal coronary arteries](https://pubmed.ncbi.nlm.nih.gov/6215582/).
- Rajappan et al. (2002). *Circulation*. [Coronary microcirculatory dysfunction in aortic stenosis](https://pubmed.ncbi.nlm.nih.gov/11815430/).
- Lumley et al. (2016). *J Am Coll Cardiol*. [Coronary physiology during exercise and vasodilation in severe aortic stenosis](https://pubmed.ncbi.nlm.nih.gov/27515327/).
- Bendel et al. (2007). *Acta Anaesthesiol Scand*. [Propofol versus etomidate induction hypotension in severe aortic stenosis](https://pubmed.ncbi.nlm.nih.gov/17390417/).
- Burup Kristensen et al. (2012). *Cardiovasc Ultrasound*. [Atrial fibrillation in aortic stenosis](https://pubmed.ncbi.nlm.nih.gov/23006976/).
- Goertz et al. (1993). *Anesthesiology*. [Phenylephrine bolus effects on left ventricular function in coronary disease and aortic stenosis](https://pubmed.ncbi.nlm.nih.gov/8489054/).
- Goertz et al. (1994). *Anesthesiology*. [Phenylephrine bolus effects on left ventricular filling in coronary disease and aortic stenosis](https://pubmed.ncbi.nlm.nih.gov/8042810/).
- Tashiro et al. (2014). *Eur Heart J*. [Perioperative risk of noncardiac surgery in severe aortic stenosis](https://pubmed.ncbi.nlm.nih.gov/24553722/).
- Trip et al. (2015). *Eur Respir J*. [Right ventricular diastolic stiffness in pulmonary hypertension](https://pubmed.ncbi.nlm.nih.gov/25882798/).
- Oakland et al. (2021). *J Appl Physiol*. [Arterial load and right ventricular-vascular coupling in pulmonary hypertension](https://pubmed.ncbi.nlm.nih.gov/34043473/).
- Pilkington et al. (2015). *Anaesthesia*. [Pulmonary hypertension management in noncardiac surgery](https://pubmed.ncbi.nlm.nih.gov/25267493/).
- McGlothlin et al. (2022). *J Heart Lung Transplant*. [ISHLT consensus statement on perioperative pulmonary hypertension and right heart failure](https://pubmed.ncbi.nlm.nih.gov/36123001/).
- Tello et al. (2019). *Circ Cardiovasc Imaging*. [Right ventricular-arterial coupling in severe pulmonary hypertension](https://pubmed.ncbi.nlm.nih.gov/31500448/).
- Missant et al. (2011). *Eur J Anaesthesiol*. [Thoracic epidural cardiac sympathetic blockade and right ventricular homeometric autoregulation in pigs](https://pubmed.ncbi.nlm.nih.gov/21505344/).
- Arrigo et al. (2024). *Eur Heart J Acute Cardiovasc Care*. [Diagnosis and treatment of right ventricular failure from acute afterload increase](https://pubmed.ncbi.nlm.nih.gov/38135288/).
- Kerbaul et al. (2006). *J Cardiothorac Vasc Anesth*. [Sevoflurane effects on right ventricular performance and pulmonary vascular resistance in pigs](https://pubmed.ncbi.nlm.nih.gov/16616661/).
- Kwak et al. (2002). *Anaesthesia*. [Phenylephrine versus norepinephrine in chronic pulmonary hypertension](https://pubmed.ncbi.nlm.nih.gov/11843735/).
- Tayama et al. (2007). *Interact Cardiovasc Thorac Surg*. [Arginine vasopressin for vasodilatory hypotension with pulmonary hypertension after cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/17704123/).
- Colson et al. (1992). *Anesth Analg*. [Hemodynamic effects of anesthesia during chronic ACE inhibitor therapy](https://pubmed.ncbi.nlm.nih.gov/1595911/).
- Coriat et al. (1994). *Anesthesiology*. [Chronic ACE inhibition and hemodynamic responses to anesthetic induction](https://pubmed.ncbi.nlm.nih.gov/8053578/).
- Brabant et al. (1999). *Anesth Analg*. [Anesthetic induction hemodynamics during chronic angiotensin II receptor antagonist therapy](https://pubmed.ncbi.nlm.nih.gov/10589613/).
- Bertrand et al. (2001). *Anesth Analg*. [Preoperative continuation versus discontinuation of angiotensin II receptor antagonists](https://pubmed.ncbi.nlm.nih.gov/11133595/).
- Licker et al. (1996). *Anesthesiology*. [Chronic ACE inhibitor attenuation of adrenergic pressor responsiveness in cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/8638832/).
- Boccara et al. (2003). *Anesthesiology*. [Terlipressin versus norepinephrine for refractory hypotension during renin-angiotensin system blockade](https://pubmed.ncbi.nlm.nih.gov/12766641/).
- Tuman et al. (1995). *Anesth Analg*. [ACE inhibitors and vasoconstrictor requirements after cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/7864410/).
- Mekontso-Dessap et al. (2001). *Ann Thorac Surg*. [Risk factors for post-cardiopulmonary bypass vasoplegia](https://pubmed.ncbi.nlm.nih.gov/11383777/).
- Morales et al. (2003). *Ann Thorac Surg*. [Prophylactic vasopressin for post-cardiopulmonary bypass hypotension](https://pubmed.ncbi.nlm.nih.gov/12645718/).
- Legrand et al. (2024). *JAMA*. [Continuation versus discontinuation of renin-angiotensin system inhibitors before noncardiac surgery (STOP-or-NOT)](https://pubmed.ncbi.nlm.nih.gov/39212270/).
- Nassiri et al. (2015). *J Allergy Clin Immunol*. [Ramipril and metoprolol mast-cell priming in human and murine anaphylaxis](https://pubmed.ncbi.nlm.nih.gov/25441633/).
- Pontén et al. (1983). *Anesth Analg*. [Maintenance versus withdrawal of long-term metoprolol therapy in coronary surgery](https://pubmed.ncbi.nlm.nih.gov/6338760/).
- Stone et al. (1988). *Anesthesiology*. [Preoperative beta-adrenergic blockade and perioperative myocardial ischemia](https://pubmed.ncbi.nlm.nih.gov/2895596/).
- Sear et al. (1994). *Br J Anaesth*. [Antihypertensive therapy and hemodynamic responses to induction and intubation](https://pubmed.ncbi.nlm.nih.gov/7946853/).
- Carpenter et al. (1992). *Anesthesiology*. [Incidence and risk factors for bradycardia and hypotension during spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/1599111/).
- Lowes et al. (2001). *Int J Cardiol*. [Milrinone versus dobutamine in heart failure during chronic carvedilol therapy](https://pubmed.ncbi.nlm.nih.gov/11744130/).
- Metra et al. (2002). *J Am Coll Cardiol*. [Dobutamine versus enoximone in heart failure during chronic metoprolol or carvedilol therapy](https://pubmed.ncbi.nlm.nih.gov/12383572/).
- Wagner et al. (1977). *J Clin Invest*. [Ventilation-perfusion inequality in COPD](https://pubmed.ncbi.nlm.nih.gov/833271/).
- DeGaute et al. (1981). *Am Rev Respir Dis*. [Controlled oxygen therapy in acute exacerbation of COPD](https://pubmed.ncbi.nlm.nih.gov/6789729/).
- Robinson et al. (2000). *Am J Respir Crit Care Med*. [Hypoventilation and V/Q redistribution in oxygen-induced hypercapnia in COPD](https://pubmed.ncbi.nlm.nih.gov/10806149/).
- Aubier et al. (1980). *Am Rev Respir Dis*. [Oxygen administration, ventilation, and blood gases in acute COPD respiratory failure](https://pubmed.ncbi.nlm.nih.gov/6778278/).
- Sassoon et al. (1987). *Am Rev Respir Dis*. [Hyperoxia-induced hypercapnia and dead-space rise in stable COPD](https://pubmed.ncbi.nlm.nih.gov/3565937/).
- Dallmann et al. (2017). *Clin Pharmacokinet*. [Gestation-specific anatomical and physiological parameter regressions](https://pubmed.ncbi.nlm.nih.gov/28401479/).
- Contreras et al. (1991). *Am Rev Respir Dis*. [Ventilatory drive, lung volumes, and respiratory muscles during pregnancy](https://pubmed.ncbi.nlm.nih.gov/1928958/).
- Gee et al. (1967). *J Clin Invest*. [Pulmonary mechanics during pregnancy](https://pubmed.ncbi.nlm.nih.gov/6026099/).
- Marx et al. (1970). *Br J Anaesth*. [Static compliance before and after vaginal delivery](https://pubmed.ncbi.nlm.nih.gov/5504452/).
- Humphries et al. (2019). *J Matern Fetal Neonatal Med*. [Supine positioning and maternal hemodynamics in late pregnancy](https://pubmed.ncbi.nlm.nih.gov/29772936/).
- Milsom and Forssman (1984). *Am J Obstet Gynecol*. [Aortocaval compression across maternal postures in late pregnancy](https://pubmed.ncbi.nlm.nih.gov/6702946/).
- Higuchi et al. (2015). *Anesthesiology*. [MRI abdominal aorta and inferior vena cava compression across lateral tilt angles in pregnancy](https://pubmed.ncbi.nlm.nih.gov/25603203/).
- Saravanakumar et al. (2016). *Int J Obstet Anesth*. [Reverse Trendelenburg positioning and aortocaval compression in obese pregnant women](https://pubmed.ncbi.nlm.nih.gov/26597402/).
- Gin and Chan (1994). *Anesthesiology*. [Decreased isoflurane MAC in pregnant humans](https://pubmed.ncbi.nlm.nih.gov/7943833/).
- Mongardon et al. (2009). *Anesth Analg*. [Predicted propofol effect-site concentration for induction and emergence in early pregnancy](https://pubmed.ncbi.nlm.nih.gov/19439683/).
- Higuchi et al. (2001). *Anesth Analg*. [Early pregnancy and propofol C₅₀ for loss of consciousness](https://pubmed.ncbi.nlm.nih.gov/11726445/).
- Abbassi-Ghanavati et al. (2009). *Obstet Gynecol*. [Pregnancy and laboratory studies: a reference table for clinicians](https://pubmed.ncbi.nlm.nih.gov/19935037/).
- Keir et al. (2020). *Hypertension*. [Age, sex, and resting muscle sympathetic nerve activity variability in healthy adults](https://pubmed.ncbi.nlm.nih.gov/32783757/).
- Charkoudian et al. (2005). *J Physiol*. [Balance of sympathetic nerve activity, vascular resistance, and cardiac output in normotensive humans](https://pubmed.ncbi.nlm.nih.gov/16037092/).
- Charkoudian et al. (2006). *J Physiol*. [Vascular adrenergic responsiveness and tonic sympathetic nerve activity in humans](https://pubmed.ncbi.nlm.nih.gov/16513672/).
- Jacob et al. (2008). *Acta Anaesthesiol Scand*. [Preoperative blood volume after overnight fasting before elective surgery](https://pubmed.ncbi.nlm.nih.gov/18339157/).
- Bundgaard-Nielsen et al. (2010). *Acta Anaesthesiol Scand*. [Preoperative functional intravascular volume deficit before elective surgery](https://pubmed.ncbi.nlm.nih.gov/20002360/).

## Intravenous drug models

### Propofol and remifentanil

- Eleveld et al. (2017). *Anesthesiology*. [Remifentanil PK/PD](https://pubmed.ncbi.nlm.nih.gov/28509794/).
- Egan et al. (1998). *Anesthesiology*. [Remifentanil PK in obese versus lean patients](https://pubmed.ncbi.nlm.nih.gov/9743391/).
- Eleveld et al. (2018). *Br J Anaesth*. [Propofol PK/PD](https://pubmed.ncbi.nlm.nih.gov/29661412/) and [correction](https://pubmed.ncbi.nlm.nih.gov/30032904/).
- Doufas et al. (2004). *Anesthesiology*. [Propofol plasma-effect site equilibration across infusion speeds](https://pubmed.ncbi.nlm.nih.gov/15505446/).
- Struys et al. (2007). *Anesthesiology*. [Administration rate and propofol plasma-effect site equilibration](https://pubmed.ncbi.nlm.nih.gov/17721240/).
- Servin et al. (1990). *Br J Anaesth*. [Propofol PK in cirrhosis](https://pubmed.ncbi.nlm.nih.gov/2223333/).
- Ickx et al. (1998). *Br J Anaesth*. [Propofol PK/PD in end-stage renal disease](https://pubmed.ncbi.nlm.nih.gov/10211008/).

### Hemorrhagic shock

- Johnson et al. (2003). *Anesthesiology*. [Propofol PK/PD in hemorrhagic shock](https://pubmed.ncbi.nlm.nih.gov/12883414/).
- Johnson et al. (2001). *Anesthesiology*. [Remifentanil PK/PD in hemorrhagic shock](https://pubmed.ncbi.nlm.nih.gov/11176098/).
- Johnson et al. (2004). *Anesthesiology*. [Propofol after hemorrhagic shock and crystalloid resuscitation](https://pubmed.ncbi.nlm.nih.gov/15329589/).

### Obesity and hypothermia

- Ingrande and Lemmens (2010). *Br J Anaesth*. [Anesthetic dose adjustment in morbid obesity](https://pubmed.ncbi.nlm.nih.gov/21148651/).
- Leslie et al. (1995). *Anesth Analg*. [Mild hypothermia, propofol PK, and atracurium duration](https://pubmed.ncbi.nlm.nih.gov/7726398/).

### Other opioids

- Bae et al. (2020). *Br J Anaesth*. [Adult fentanyl PK](https://pubmed.ncbi.nlm.nih.gov/32861508/).
- Shibutani et al. (2004). *Anesthesiology*. [Pharmacokinetic mass for fentanyl in lean and obese patients](https://pubmed.ncbi.nlm.nih.gov/15329584/).
- Scott and Stanski (1987). *J Pharmacol Exp Ther*. [Fentanyl effect-site equilibration and age](https://pubmed.ncbi.nlm.nih.gov/3100765/).
- McEwan et al. (1993). *Anesthesiology*. [Fentanyl reduction of isoflurane MAC](https://pubmed.ncbi.nlm.nih.gov/8489058/).
- Lang et al. (1996). *Anesthesiology*. [Remifentanil reduction of isoflurane MAC](https://pubmed.ncbi.nlm.nih.gov/8873541/).
- Meissner et al. (2023). *Anesthesiology*. [Morphine and hydromorphone effects and respiratory time courses](https://pubmed.ncbi.nlm.nih.gov/37014986/).
- Meissner et al. (2025). *Br J Anaesth*. [Morphine and hydromorphone population PK](https://pubmed.ncbi.nlm.nih.gov/39592363/).
- Olofsen et al. (2026). *Br J Anaesth*. [Morphine and hydromorphone PD for each endpoint](https://pubmed.ncbi.nlm.nih.gov/41656122/), [supplement](https://ars.els-cdn.com/content/image/1-s2.0-S0007091225009134-mmc1.docx), and [correction](https://pubmed.ncbi.nlm.nih.gov/42150960/).
- Osborne et al. (1993). *Clin Pharmacol Ther*. [Morphine and morphine-6-glucuronide PK in kidney failure](https://pubmed.ncbi.nlm.nih.gov/8354025/).
- Favié et al. (2019). *PLoS One*. [Morphine and glucuronide PK during therapeutic hypothermia in neonatal encephalopathy](https://pubmed.ncbi.nlm.nih.gov/30763356/).
- Rosow et al. (1982). *Anesthesiology*. [Histamine release during morphine and fentanyl anesthesia](https://pubmed.ncbi.nlm.nih.gov/6172999/).
- Philbin et al. (1981). *Anesthesiology*. [H1 and H2 histamine antagonists with morphine anesthesia](https://pubmed.ncbi.nlm.nih.gov/6115596/).
- Yassen et al. (2007b). *Clin Pharmacokinet*. [Naloxone PK and competitive reversal of buprenorphine respiratory depression](https://pubmed.ncbi.nlm.nih.gov/17922561/).
- Ngai et al. (1976). *Anesthesiology*. [Naloxone serum and brain disposition in humans and rats](https://pubmed.ncbi.nlm.nih.gov/1267205/).
- Dowling et al. (2008). *Ther Drug Monit*. [Population PK of intravenous, intramuscular, and intranasal naloxone](https://pubmed.ncbi.nlm.nih.gov/18641540/).
- Moss et al. (2020). *PLoS One*. [Mu-opioid receptor competition modeling of naloxone reversal of fentanyl overdose](https://pubmed.ncbi.nlm.nih.gov/32544184/).
- van Lemmen et al. (2025). *Nat Commun*. [Intramuscular versus intranasal naloxone reversal of fentanyl-induced apnea](https://pubmed.ncbi.nlm.nih.gov/40389500/).
- Benthuysen et al. (1986). *Anesthesiology*. [Physiology of alfentanil-induced rigidity in surgical patients](https://pubmed.ncbi.nlm.nih.gov/3008595/).
- Bennett et al. (1997). *Anesthesiology*. [Vocal cord closure as the primary cause of difficult mask ventilation after sufentanil](https://pubmed.ncbi.nlm.nih.gov/9366458/).

### Midazolam, remimazolam, and etomidate

- Albrecht et al. (1999). *Clin Pharmacol Ther*. [Midazolam PK/PD and age](https://pubmed.ncbi.nlm.nih.gov/10391668/).
- Eleveld et al. (2025). *Br J Anaesth*. [Remimazolam PK/PD model and dosing for anesthesia and sedation](https://pubmed.ncbi.nlm.nih.gov/40312166/).
- Masui et al. (2022). *J Anesth*. [Population pharmacokinetic model of remimazolam with adjusted body weight scaling](https://pubmed.ncbi.nlm.nih.gov/35708787/).
- Kim et al. (2026). *Korean J Anesthesiol*. [Total versus ideal body weight remimazolam dosing for spinal-anesthesia sedation in overweight and obese adults](https://pubmed.ncbi.nlm.nih.gov/42712184/).
- Schüttler et al. (2020). *Anesthesiology*. [Remimazolam and CNS7054 PK and clinical PD during continuous infusion](https://pubmed.ncbi.nlm.nih.gov/31972655/).
- Stöhr et al. (2021). *Br J Anaesth*. [Remimazolam PK in hepatic and renal impairment](https://pubmed.ncbi.nlm.nih.gov/34246461/).
- Doi et al. (2020). *J Anesth*. [Remimazolam versus propofol randomized trial for general anesthesia](https://pubmed.ncbi.nlm.nih.gov/32417976/).
- Chae et al. (2022). *Br J Anaesth*. [Intravenous bolus remimazolam PD for loss of consciousness](https://pubmed.ncbi.nlm.nih.gov/35562226/).
- Shirozu et al. (2022). *J Anesth*. [Processed EEG and BIS indicators during remimazolam general anesthesia](https://pubmed.ncbi.nlm.nih.gov/34999964/).
- Zhou et al. (2024). *Anesth Analg*. [Remimazolam-propofol hypnotic interaction dose-response study](https://pubmed.ncbi.nlm.nih.gov/38412109/).
- Vellinga et al. (2025). *Anesthesiology*. [Remifentanil influence on remimazolam PK and PD in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/40067039/).
- Masui (2023). *J Anesth*. [Reappearance of remimazolam sedation after flumazenil reversal](https://pubmed.ncbi.nlm.nih.gov/36114320/).
- Oh et al. (2023). *J Clin Anesth*. [Remimazolam with flumazenil versus propofol emergence profiles](https://pubmed.ncbi.nlm.nih.gov/37506483/).
- Li et al. (2026). *Br J Anaesth*. [Remimazolam resedation risk after flumazenil reversal in older adults](https://pubmed.ncbi.nlm.nih.gov/43167176/).
- Qiu et al. (2022). *Front Med (Lausanne)*. [Hemodynamic stability of remimazolam versus propofol](https://pubmed.ncbi.nlm.nih.gov/36004376/).
- Fechner et al. (2024). *Anaesthesia*. [SURE-TIVA randomized trial of remimazolam versus propofol post-induction hypotension](https://pubmed.ncbi.nlm.nih.gov/38221513/).
- Min et al. (2025). *Korean J Anesthesiol*. [Remimazolam versus etomidate post-induction hypotension in coronary bypass surgery](https://pubmed.ncbi.nlm.nih.gov/39748752/).
- Kleiman et al. (2020). *Br J Clin Pharmacol*. [Heart-rate and electrocardiographic assessment of intravenous remimazolam](https://pubmed.ncbi.nlm.nih.gov/32144789/).
- Itaya et al. (2026). *Br J Anaesth*. [Asymmetric autonomic cardiovascular regulation under remimazolam](https://pubmed.ncbi.nlm.nih.gov/42995051/).
- Sasaki et al. (2021). *Br J Anaesth*. [Ringer's acetate solution precipitation of remimazolam](https://pubmed.ncbi.nlm.nih.gov/33358048/).
- Hofmann et al. (2024). *BMC Anesthesiol*. [Physical compatibility of remimazolam with intravenous drugs and fluids](https://pubmed.ncbi.nlm.nih.gov/38992570/).
- Huang et al. (2024). *BMC Anesthesiol*. [Remimazolam reduction of sevoflurane MAC for laryngeal mask insertion](https://pubmed.ncbi.nlm.nih.gov/38454342/).
- Oh et al. (2024). *PLoS One*. [Respiratory depression during sedation with remimazolam, propofol, and dexmedetomidine](https://pubmed.ncbi.nlm.nih.gov/38630743/).
- Wei et al. (2023). *BMC Anesthesiol*. [Dexmedetomidine effect on remimazolam ED₅₀ for double-lumen intubation](https://pubmed.ncbi.nlm.nih.gov/37996787/).
- Vuyk et al. (2009). *Anesth Analg*. [Midazolam reduces propofol clearance](https://pubmed.ncbi.nlm.nih.gov/19372331/).
- Lichtenbelt et al. (2010). *Anesth Analg*. [Propofol reduces midazolam distribution and clearance](https://pubmed.ncbi.nlm.nih.gov/20435936/).
- Short et al. (1992). *Br J Anaesth*. [Midazolam-propofol hypnotic synergy](https://pubmed.ncbi.nlm.nih.gov/1389820/).
- Inagaki et al. (1993). *Anesth Analg*. [Midazolam reduction of halothane MAC in humans](https://pubmed.ncbi.nlm.nih.gov/8452276/).
- Wilder-Smith et al. (2001). *Can J Anaesth*. [Midazolam premedication and propofol requirements across multiple anesthetic endpoints](https://pubmed.ncbi.nlm.nih.gov/11394510/).
- Vuyk et al. (2004). *Anesthesiology*. [Bispectral index and responsiveness during propofol-midazolam sedation](https://pubmed.ncbi.nlm.nih.gov/14695741/).
- Marty et al. (1986a). *Anesth Analg*. [Diazepam and midazolam effects on baroreflex control and sympathetic activity](https://pubmed.ncbi.nlm.nih.gov/2935050/).
- Marty et al. (1986b). *Anesthesiology*. [Effects of midazolam on the coronary circulation in coronary artery disease](https://pubmed.ncbi.nlm.nih.gov/2936281/).
- Forster et al. (1980). *Br J Anaesth*. [Intravenous midazolam as an induction agent in volunteers](https://pubmed.ncbi.nlm.nih.gov/6108124/).
- Samuelson et al. (1981). *Anesth Analg*. [Hemodynamic responses to midazolam induction in ischemic heart disease](https://pubmed.ncbi.nlm.nih.gov/7197492/).
- Lebowitz et al. (1982). *Anesth Analg*. [Cardiovascular effects of midazolam versus thiopental in healthy patients](https://pubmed.ncbi.nlm.nih.gov/7201758/).
- Heikkilä et al. (1984). *Acta Anaesthesiol Scand*. [Midazolam added to high-dose fentanyl anesthesia](https://pubmed.ncbi.nlm.nih.gov/6335344/).
- Sunzel et al. (1988). *Br J Clin Pharmacol*. [Respiratory and cardiovascular effects of midazolam plasma concentrations](https://pubmed.ncbi.nlm.nih.gov/3136789/).
- Tzabar et al. (1996). *Anaesthesia*. [Midazolam co-induction with target-controlled propofol infusion](https://pubmed.ncbi.nlm.nih.gov/8694203/).
- Win et al. (2005). *Anesth Analg*. [Hemodynamic and heart-rate variability effects of propofol and midazolam sedation](https://pubmed.ncbi.nlm.nih.gov/15976213/).
- Win et al. (2007). *Anaesthesia*. [Hemodynamics and heart-rate variability during midazolam-propofol co-induction](https://pubmed.ncbi.nlm.nih.gov/17506733/).
- Frölich et al. (2011). *J Clin Anesth*. [Hemodynamic characteristics of midazolam, propofol, and dexmedetomidine in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/21570617/).
- Koh et al. (2017). *Medicine (Baltimore)*. [Remifentanil with or without midazolam pretreatment on propofol ED₉₅](https://pubmed.ncbi.nlm.nih.gov/29245361/).
- Roncari et al. (1986). *Br J Clin Pharmacol*. [Intravenous and oral flumazenil PK in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/3094572/).
- Klotz and Kanto (1988). *Clin Pharmacokinet*. [Clinical pharmacokinetics and pharmacodynamics of flumazenil](https://pubmed.ncbi.nlm.nih.gov/3127102/).
- Arden et al. (1986). *Anesthesiology*. [Etomidate PK/PD and age](https://pubmed.ncbi.nlm.nih.gov/3729056/).
- Van Hamme et al. (1978). *Anesthesiology*. [Etomidate PK](https://pubmed.ncbi.nlm.nih.gov/697083/).
- Kaneda et al. (2011). *J Clin Pharmacol*. [Etomidate PK/PD](https://pubmed.ncbi.nlm.nih.gov/20498288/).
- Valk and Struys (2021). *Clin Pharmacokinet*. [Etomidate pharmacology review](https://pubmed.ncbi.nlm.nih.gov/34060021/).
- Gooding and Corssen (1977). *Anesth Analg*. [Cardiovascular effects of etomidate](https://pubmed.ncbi.nlm.nih.gov/562099/).
- Lindeburg et al. (1982). *Acta Anaesthesiol Scand*. [Cardiovascular effects of etomidate alone and with fentanyl](https://pubmed.ncbi.nlm.nih.gov/7113628/).
- Larsen et al. (1988). *Anaesthesia*. [Cardiovascular dynamics of propofol and etomidate in geriatric patients](https://pubmed.ncbi.nlm.nih.gov/3259092/).
- Stockham et al. (1988). *Anaesth Intensive Care*. [Fentanyl pretreatment and etomidate induction](https://pubmed.ncbi.nlm.nih.gov/3394909/).
- Brüssel et al. (1989). *Anesth Analg*. [Hemodynamic and cardiodynamic effects of propofol and etomidate](https://pubmed.ncbi.nlm.nih.gov/2787130/).
- Boer et al. (1991). *Br J Anaesth*. [Effect of thiopental, etomidate, and propofol on systemic vascular resistance during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/1859763/).
- Weiss-Bloom and Reich (1992). *Can J Anaesth*. [Hemodynamic responses to intubation after etomidate and fentanyl](https://pubmed.ncbi.nlm.nih.gov/1288902/).
- Möller Petrun and Kamenik (2013). *Br J Anaesth*. [BIS-guided induction with etomidate versus propofol in major abdominal surgery](https://pubmed.ncbi.nlm.nih.gov/23166149/).
- Hannam et al. (2019). *Br J Anaesth*. [Hemodynamic profiles of etomidate versus propofol for induction](https://pubmed.ncbi.nlm.nih.gov/30686305/).
- Choi et al. (1985). *Anesthesiology*. [Ventilatory effects of etomidate and methohexital](https://pubmed.ncbi.nlm.nih.gov/3920932/).

### Dexmedetomidine

- Hannivoort et al. (2015). *Anesthesiology*. [Arterial three-compartment dexmedetomidine PK and TCI](https://pubmed.ncbi.nlm.nih.gov/26068206/).
- Morse et al. (2020). *J Clin Med*. [Allometric and fat-free-mass dexmedetomidine PK scaling](https://pubmed.ncbi.nlm.nih.gov/33126702/).
- Dutta et al. (2000). *J Pharm Sci*. [Cardiac output effects on dexmedetomidine clearance](https://pubmed.ncbi.nlm.nih.gov/10737913/).
- De Wolf et al. (2001). *Anesth Analg*. [Dexmedetomidine PK in severe renal impairment](https://pubmed.ncbi.nlm.nih.gov/11682398/).
- Dyck et al. (1993). *Anesthesiology*. [Intravenous and intramuscular dexmedetomidine PK and hemodynamics](https://pubmed.ncbi.nlm.nih.gov/8098190/).
- Weerink et al. (2017). *Clin Pharmacokinet*. [Clinical pharmacokinetics and pharmacodynamics of dexmedetomidine](https://pubmed.ncbi.nlm.nih.gov/28105598/).
- Colin et al. (2017a). *Br J Anaesth*. [Dexmedetomidine BIS, sedation, and reversible stimulation arousal](https://pubmed.ncbi.nlm.nih.gov/28854538/).
- Colin et al. (2017b). *Br J Anaesth*. [Biphasic dexmedetomidine hemodynamic PK/PD](https://pubmed.ncbi.nlm.nih.gov/28854543/).
- Weerink et al. (2019). *Anesthesiology*. [Dexmedetomidine and remifentanil EEG and clinical tolerance interaction](https://pubmed.ncbi.nlm.nih.gov/31425170/).
- Kasuya et al. (2009). *Anesth Analg*. [BIS versus sedation score under dexmedetomidine and propofol](https://pubmed.ncbi.nlm.nih.gov/19923507/).
- Kaskinoro et al. (2011). *Br J Anaesth*. [BIS at loss of consciousness with dexmedetomidine, propofol, and sevoflurane](https://pubmed.ncbi.nlm.nih.gov/21733891/).
- Dutta et al. (2001). *J Pharm Sci*. [Dexmedetomidine propofol sparing in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/11169534/).
- Peden et al. (2001). *Anaesthesia*. [Dexmedetomidine reduction of propofol loss-of-consciousness dose](https://pubmed.ncbi.nlm.nih.gov/11350323/).
- Le Guen et al. (2014). *Anesth Analg*. [Dexmedetomidine propofol sparing during BIS-guided anesthesia](https://pubmed.ncbi.nlm.nih.gov/24722260/).
- Ohtani et al. (2008). *Anesth Analg*. [Recovery profiles and BIS-guided propofol and sevoflurane sparing with dexmedetomidine](https://pubmed.ncbi.nlm.nih.gov/19020132/).
- Kaya et al. (2010). *Can J Anaesth*. [Intravenous dexmedetomidine during bupivacaine spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/20039221/).
- Fragen and Fitzgerald (1999). *J Clin Anesth*. [Dexmedetomidine effect on pure sevoflurane MAC](https://pubmed.ncbi.nlm.nih.gov/10526824/).
- Yuan et al. (2025). *Drug Des Devel Ther*. [Dexmedetomidine reduction of sevoflurane MAC-BAR](https://pubmed.ncbi.nlm.nih.gov/40661827/).
- Ebert et al. (2000). *Anesthesiology*. [Concentration-dependent hemodynamic, baroreflex, and ventilatory effects of dexmedetomidine](https://pubmed.ncbi.nlm.nih.gov/10910487/).
- Bloor et al. (1992). *Anesthesiology*. [Biphasic hemodynamic response to intravenous dexmedetomidine boluses](https://pubmed.ncbi.nlm.nih.gov/1361311/).
- Talke et al. (2003). *Anesthesiology*. [Peripheral alpha-2B vasoconstriction during general anesthesia](https://pubmed.ncbi.nlm.nih.gov/12826844/).
- Talke and Stapelfeldt (2006). *J Clin Monit Comput*. [Dexmedetomidine peripheral vasoconstriction and blood pressure under anesthesia](https://pubmed.ncbi.nlm.nih.gov/16841243/).
- Snapir et al. (2006). *Anesthesiology*. [Low- and high-concentration dexmedetomidine cardiac and vascular hemodynamics](https://pubmed.ncbi.nlm.nih.gov/17065883/).
- Lawrence and De Lange (1997). *Anaesthesia*. [Pre-induction dexmedetomidine intubation blunting and atropine reversal](https://pubmed.ncbi.nlm.nih.gov/9291757/).
- Kunisawa et al. (2009). *J Clin Anesth*. [Dexmedetomidine induction blood-pressure support and intubation blunting](https://pubmed.ncbi.nlm.nih.gov/19464613/).
- Güler et al. (2005). *Acta Anaesthesiol Scand*. [Dexmedetomidine attenuation of emergence coughing and extubation reflexes](https://pubmed.ncbi.nlm.nih.gov/16095449/).
- Belleville et al. (1992). *Anesthesiology*. [Dexmedetomidine sedation, hypercapnic ventilation, and oxygen consumption](https://pubmed.ncbi.nlm.nih.gov/1361310/).
- Hsu et al. (2004). *Anesthesiology*. [Dexmedetomidine versus remifentanil respiratory patterns](https://pubmed.ncbi.nlm.nih.gov/15505441/).
- Lodenius et al. (2016). *Anesthesiology*. [Dexmedetomidine impairment of hypoxic ventilatory control](https://pubmed.ncbi.nlm.nih.gov/27483127/).
- Lodenius et al. (2019). *Anesthesiology*. [Upper-airway collapsibility during dexmedetomidine and propofol sedation](https://pubmed.ncbi.nlm.nih.gov/31403974/).
- Talke et al. (1997). *Anesthesiology*. [Dexmedetomidine vasoconstriction and shivering threshold shifts](https://pubmed.ncbi.nlm.nih.gov/9357885/).
- Drummond et al. (2008). *Anesthesiology*. [Dexmedetomidine cerebral blood flow and metabolic coupling](https://pubmed.ncbi.nlm.nih.gov/18212567/).
- Dallefeld et al. (2020). *Perfusion*. [Dexmedetomidine extraction by ECMO oxygenator circuits](https://pubmed.ncbi.nlm.nih.gov/31431126/).
- Levänen et al. (1995). *Anesthesiology*. [Dexmedetomidine attenuation of ketamine cardiostimulation](https://pubmed.ncbi.nlm.nih.gov/7741286/).
- Jalonen et al. (1997). *Anesthesiology*. [Dexmedetomidine adjunct to fentanyl anesthesia during coronary bypass in beta-blocked patients](https://pubmed.ncbi.nlm.nih.gov/9054252/).
- Leino et al. (2011). *BMC Anesthesiol*. [Renal and diuretic effects of dexmedetomidine during coronary bypass surgery](https://pubmed.ncbi.nlm.nih.gov/21605394/).
- Balkanay et al. (2015). *Interact Cardiovasc Thorac Surg*. [Dose-dependent renal effects of postoperative dexmedetomidine after coronary bypass](https://pubmed.ncbi.nlm.nih.gov/25392341/).
- Villela et al. (2005). *Rev Bras Anestesiol*. [Dexmedetomidine vasopressin suppression and free-water diuresis in dogs](https://pubmed.ncbi.nlm.nih.gov/19468631/).

### Local anesthetics

- Foong et al. (2025). *Pharm Res*. [Lidocaine population PK in surgical patients](https://pubmed.ncbi.nlm.nih.gov/40021547/).
- Tucker and Boas (1971). *Anesthesiology*. [Lidocaine kinetics and intravenous regional anesthesia](https://pubmed.ncbi.nlm.nih.gov/5556244/).
- Rowland et al. (1971). *Ann N Y Acad Sci*. [Lidocaine kinetics in healthy subjects](https://pubmed.ncbi.nlm.nih.gov/5285383/).
- Stenson et al. (1971). *Circulation*. [Hepatic blood flow, cardiac output, and blood lidocaine levels](https://pubmed.ncbi.nlm.nih.gov/5540706/).
- Thomson et al. (1973). *Ann Intern Med*. [Lidocaine PK in heart failure, liver disease, and renal failure](https://pubmed.ncbi.nlm.nih.gov/4694036/).
- Olofsen et al. (2008). *Anesthesiology*. [Population PK/PD of arterial and epidural levobupivacaine and ropivacaine](https://pubmed.ncbi.nlm.nih.gov/18813046/).
- Burm et al. (1987). *Clin Pharmacokinet*. [Simultaneous IV and epidural lidocaine and bupivacaine absorption and disposition](https://pubmed.ncbi.nlm.nih.gov/3665324/).
- Burm et al. (1994). *Br J Clin Pharmacol*. [Enantiomer PK after intravenous racemic bupivacaine](https://pubmed.ncbi.nlm.nih.gov/7981012/).
- Lee et al. (1989). *Anesth Analg*. [Disposition kinetics of intravenous ropivacaine in humans](https://pubmed.ncbi.nlm.nih.gov/2589653/).
- Emanuelsson et al. (1997). *Anesthesiology*. [Arterial and venous absorption and disposition of epidural ropivacaine](https://pubmed.ncbi.nlm.nih.gov/9416714/).
- Jokinen et al. (2007). *Anesthesiology*. [Ropivacaine pharmacokinetics in chronic end-stage liver disease](https://pubmed.ncbi.nlm.nih.gov/17197844/).
- Himes et al. (1977). *Anesthesiology*. [Lidocaine and anesthetic requirement](https://pubmed.ncbi.nlm.nih.gov/911052/).
- Hans et al. (2010). *Br J Anaesth*. [Lidocaine reduces propofol requirements during stimulation](https://pubmed.ncbi.nlm.nih.gov/20650919/).
- Altermatt et al. (2012). *Br J Anaesth*. [Lidocaine during propofol maintenance and recovery](https://pubmed.ncbi.nlm.nih.gov/22490315/).
- Qin et al. (2025). *Indian J Anaesth*. [Meta-analysis of IV lidocaine and the intubation response](https://pubmed.ncbi.nlm.nih.gov/40800699/).
- Qi et al. (2013). *Minerva Anestesiol*. [Meta-analysis of IV lidocaine on the cardiovascular response to intubation](https://pubmed.ncbi.nlm.nih.gov/23839320/).
- Kindler et al. (1996). *J Clin Anesth*. [Intravenous lidocaine and esmolol on hemodynamic responses to intubation](https://pubmed.ncbi.nlm.nih.gov/8872690/).
- Wilson et al. (1991). *Anaesthesia*. [Lidocaine timing and the intubation response](https://pubmed.ncbi.nlm.nih.gov/2014891/).
- Tam et al. (1987). *Anesth Analg*. [Lidocaine timing before intubation](https://pubmed.ncbi.nlm.nih.gov/3631567/).
- Okuda et al. (1990). *J Anesth*. [Lidocaine plasma concentration and timing before intubation](https://pubmed.ncbi.nlm.nih.gov/15236000/).

## Inhaled anesthetics

- Davis and Mapleson (1981). *Br J Anaesth*. [Physiological model of inhaled anesthetics](https://pubmed.ncbi.nlm.nih.gov/7225273/).
- Strum and Eger (1987). *Anesth Analg*. [Sevoflurane blood, saline, and oil partition coefficients](https://pubmed.ncbi.nlm.nih.gov/3605675/).
- Yasuda et al. (1989). *Anesth Analg*. [Human tissue solubilities of sevoflurane, isoflurane, and halothane](https://pubmed.ncbi.nlm.nih.gov/2774233/).
- Shiraishi and Ikeda (1990). *J Clin Anesth*. [Sevoflurane uptake and hepatic biotransformation in humans](https://pubmed.ncbi.nlm.nih.gov/2271202/).
- Conzen et al. (1992). *Anesth Analg*. [Systemic and regional hemodynamics of isoflurane and sevoflurane in rats](https://pubmed.ncbi.nlm.nih.gov/1734802/).
- Summers et al. (1996). *Clin Sci (Lond)*. [Subcutaneous abdominal adipose tissue blood flow and obesity](https://pubmed.ncbi.nlm.nih.gov/8976802/).
- Mapleson (1996). *Br J Anaesth*. [Age-related MAC formula](https://pubmed.ncbi.nlm.nih.gov/8777094/).
- Eger et al. (1997). *Anesthesiology*. [Recovery and kinetic characteristics of desflurane and sevoflurane after 8-h exposure](https://pubmed.ncbi.nlm.nih.gov/9316955/).
- Nickalls and Mapleson (2003). *Br J Anaesth*. [Sevoflurane MAC](https://pubmed.ncbi.nlm.nih.gov/12878613/).
- Eger and Saidman (2005). *Anesth Analg*. [Inhaled anesthetic uptake and intertissue diffusion to and from fat](https://pubmed.ncbi.nlm.nih.gov/15781517/).
- Frayn and Karpe (2014). *Int J Obes (Lond)*. [Regulation of human subcutaneous adipose tissue blood flow](https://pubmed.ncbi.nlm.nih.gov/24166067/).
- Yasuda et al. (1991). *Anesth Analg*. [Sevoflurane and isoflurane uptake and washout](https://pubmed.ncbi.nlm.nih.gov/1994760/).
- Carpenter et al. (1986). *Anesth Analg*. [Inhaled anesthetic kinetics in humans](https://pubmed.ncbi.nlm.nih.gov/3706798/).
- Lockwood et al. (1997). *Br J Anaesth*. [Effect of temperature on volatile anesthetic blood-gas solubility](https://pubmed.ncbi.nlm.nih.gov/9389273/).
- Vitez et al. (1974). *Anesthesiology*. [Effects of hypothermia on halothane and isoflurane MAC in the rat](https://pubmed.ncbi.nlm.nih.gov/4151813/).
- Katoh et al. (1997). *Br J Anaesth*. [Sevoflurane-nitrous oxide interaction at awakening](https://pubmed.ncbi.nlm.nih.gov/9389264/).

## Drug timing and TCI performance

- Hughes et al. (1992). *Anesthesiology*. [Propofol context-sensitive half-time](https://pubmed.ncbi.nlm.nih.gov/1539843/).
- Egan et al. (1993). *Anesthesiology*. [Remifentanil context-sensitive half-time](https://pubmed.ncbi.nlm.nih.gov/7902032/).
- Kapila et al. (1995). *Anesthesiology*. [Remifentanil offset and ventilation recovery](https://pubmed.ncbi.nlm.nih.gov/7486182/).
- Shafer and Gregg (1992). *J Pharmacokinet Biopharm*. [Effect-site and plasma-targeted TCI](https://pubmed.ncbi.nlm.nih.gov/1629794/).

## Anesthetic depth and responsiveness

- Bouillon et al. (2004a). *Anesthesiology*. [Propofol-remifentanil interaction for hypnosis, BIS, and tolerance of laryngoscopy](https://pubmed.ncbi.nlm.nih.gov/15166553/).
- Glass et al. (1997). *Anesthesiology*. [Bispectral analysis of sedation and memory during propofol, midazolam, isoflurane, and alfentanil](https://pubmed.ncbi.nlm.nih.gov/9105228/).
- Morse et al. (2002). *Oral Surg Oral Med Oral Pathol Oral Radiol Endod*. [BIS monitoring during midazolam and midazolam-ketamine conscious sedation for oral surgery](https://pubmed.ncbi.nlm.nih.gov/12374913/).
- Lallemand et al. (2003). *Br J Anaesth*. [Bispectral index changes following etomidate induction and orotracheal intubation](https://pubmed.ncbi.nlm.nih.gov/12925471/).
- Hendrickx et al. (2008). *Anesth Analg*. [Anesthetic interactions producing hypnosis and immobility](https://pubmed.ncbi.nlm.nih.gov/18633028/).
- Mertens et al. (2003). *Anesthesiology*. [Propofol-remifentanil interaction for laryngoscopy, surgery, and awakening](https://pubmed.ncbi.nlm.nih.gov/12883407/).
- Manyam et al. (2006). *Anesthesiology*. [Sevoflurane-remifentanil response surface for sedation and analgesia](https://pubmed.ncbi.nlm.nih.gov/16871060/).
- Hannivoort et al. (2016). *Br J Anaesth*. [Propofol-sevoflurane-remifentanil interaction for laryngoscopy](https://pubmed.ncbi.nlm.nih.gov/27106965/).
- Heyse et al. (2012). *Anesthesiology*. [Sevoflurane-remifentanil interaction for clinical responses](https://pubmed.ncbi.nlm.nih.gov/22222473/).
- Kuizenga et al. (2019). *Anesthesiology*. [Propofol and sevoflurane with remifentanil for clinical responses](https://pubmed.ncbi.nlm.nih.gov/31567365/).
- Schnider et al. (1999). *Anesthesiology*. [Age and propofol Ce₅₀ for loss of consciousness](https://pubmed.ncbi.nlm.nih.gov/10360845/).
- Lysakowski et al. (2009). *Br J Anaesth*. [BIS at propofol loss of consciousness in young and elderly patients](https://pubmed.ncbi.nlm.nih.gov/19542103/).
- Kanazawa et al. (2017). *J Anesth*. [Volatile anesthetics and BIS](https://pubmed.ncbi.nlm.nih.gov/28791477/).
- Ryu et al. (2018). *Anesthesiology*. [BIS and surgical pleth index during stimulation](https://pubmed.ncbi.nlm.nih.gov/29509579/).
- Paraskeva et al. (2005). *J Clin Anesth*. [Sevoflurane and BIS](https://pubmed.ncbi.nlm.nih.gov/16427526/).
- Olofsen and Dahan (1999). *Anesthesiology*. [Dynamic relationship between end-tidal sevoflurane and isoflurane and BIS](https://pubmed.ncbi.nlm.nih.gov/10319783/).
- Ellerkmann et al. (2004). *Anesthesiology*. [Spectral entropy and BIS during sevoflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/15564933/).
- Soehle et al. (2008). *Anesthesiology*. [BIS and patient state index during sevoflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/18946290/).
- Purdon et al. (2015). *Br J Anaesth*. [Age-dependent changes in the EEG during propofol and sevoflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/26174300/).
- Ni et al. (2019). *Br J Anaesth*. [Higher age-adjusted MAC and higher BIS values in older patients](https://pubmed.ncbi.nlm.nih.gov/31279479/).
- Kreuzer et al. (2020). *Anesthesiology*. [Age-related spectral and entropic EEG changes during sevoflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/32108685/).
- Suzuki et al. (1998). *J Clin Monit Comput*. [Effect of ketamine on bispectral index and levels of sedation](https://pubmed.ncbi.nlm.nih.gov/9951765/).
- Sakai et al. (1999). *Acta Anaesthesiol Scand*. [Effect of ketamine on clinical endpoints of hypnosis and EEG variables during propofol infusion](https://pubmed.ncbi.nlm.nih.gov/10027031/).
- Hirota et al. (1999). *Eur J Anaesthesiol*. [Effects of nitrous oxide and ketamine on bispectral index and 95% spectral edge frequency during propofol-fentanyl anesthesia](https://pubmed.ncbi.nlm.nih.gov/10713872/).
- Vereecke et al. (2003). *Anaesthesia*. [Bispectral index and auditory evoked potential index during ketamine-propofol interaction](https://pubmed.ncbi.nlm.nih.gov/12969037/).
- Hans et al. (2005). *Br J Anaesth*. [Ketamine effects on BIS and spectral entropy during sevoflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/15591328/).
- Maksimow et al. (2006). *Clin Neurophysiol*. [High-frequency EEG activity and spectral entropy during S-ketamine anesthesia](https://pubmed.ncbi.nlm.nih.gov/16807101/).
- Hayashi et al. (2007). *Br J Anaesth*. [Ketamine shift of the EEG alpha-spindle bicoherence peak during propofol anesthesia](https://pubmed.ncbi.nlm.nih.gov/17621599/).
- Faraoni et al. (2009). *Br J Anaesth*. [Ketamine effect on bispectral index during stable propofol-remifentanil anesthesia](https://pubmed.ncbi.nlm.nih.gov/19189986/).
- Sengupta et al. (2011). *Middle East J Anaesthesiol*. [Effect of ketamine on bispectral index during propofol-fentanyl anesthesia](https://pubmed.ncbi.nlm.nih.gov/22428494/).
- Pilge et al. (2006). *Anesthesiology*. [Calculation time delay of BIS and EEG depth-of-anesthesia indices](https://pubmed.ncbi.nlm.nih.gov/16508396/).
- Stecker et al. (2001). *Ann Thorac Surg*. [EEG and evoked potentials during deep hypothermic circulatory arrest](https://pubmed.ncbi.nlm.nih.gov/11216734/).

## Stimulation responses

- Albertin et al. (2004). *Anesthesiology*. [Target-controlled remifentanil plasma concentration and sevoflurane MAC-BAR](https://pubmed.ncbi.nlm.nih.gov/14739797/).
- Albertin et al. (2005). *Anesth Analg*. [Remifentanil blunting the hemodynamic response to intubation and incision](https://pubmed.ncbi.nlm.nih.gov/15976218/).
- Kazama et al. (1997). *Anesthesiology*. [Propofol-fentanyl interaction and cardiovascular responses to noxious stimuli](https://pubmed.ncbi.nlm.nih.gov/9286884/).
- Kazama et al. (1998a). *Anesth Analg*. [Propofol concentration and fentanyl interaction for oral airway and tracheal intubation](https://pubmed.ncbi.nlm.nih.gov/9539618/).
- Kazama et al. (1998b). *Anesthesiology*. [Propofol-fentanyl interaction for somatic and hemodynamic responses to incision and retraction](https://pubmed.ncbi.nlm.nih.gov/9778007/).
- Guignard et al. (2000). *Anesth Analg*. [Remifentanil effects on BIS and hemodynamic responses after orotracheal intubation](https://pubmed.ncbi.nlm.nih.gov/10624998/).
- Menigaux et al. (2002). *Br J Anaesth*. [Esmolol attenuation of movement and BIS arousal at tracheal intubation](https://pubmed.ncbi.nlm.nih.gov/12453930/).
- Erhan et al. (2003). *Can J Anaesth*. [Propofol versus thiopental and etomidate with remifentanil for non-paralyzed intubation](https://pubmed.ncbi.nlm.nih.gov/12560298/).
- Woods and Allam (2005). *Br J Anaesth*. [Tracheal intubation without neuromuscular blocking agents](https://pubmed.ncbi.nlm.nih.gov/15516354/).
- Uzun et al. (2007). *J Int Med Res*. [Remifentanil with propofol versus etomidate for laryngeal mask airway insertion](https://pubmed.ncbi.nlm.nih.gov/18035006/).
- Satsumae et al. (2001). *Anesth Analg*. [Preoperative small-dose ketamine prevention of tourniquet-induced arterial pressure rise](https://pubmed.ncbi.nlm.nih.gov/11323363/).
- Bi et al. (2013). *Br J Anaesth*. [Remifentanil-sevoflurane interaction models of circulatory response to laryngoscopy](https://pubmed.ncbi.nlm.nih.gov/23388507/).
- No et al. (2015). *Anesth Pain Med*. [Midazolam pretreatment effect on desflurane MAC-BAR with remifentanil](https://doi.org/10.17085/apm.2015.10.1.27).
- Chen et al. (2021). *J Clin Pharm Ther*. [Low-dose ketamine reduction of sevoflurane MAC-BAR in laparoscopic cholecystectomy](https://pubmed.ncbi.nlm.nih.gov/32981056/).
- Jiang et al. (2023). *BMC Anesthesiol*. [Remifentanil effect-site concentration blunting intubation responses with etomidate](https://pubmed.ncbi.nlm.nih.gov/37380959/).
- Hao et al. (2025). *BMC Anesthesiol*. [Remifentanil effect-site concentration blunting intubation responses with etomidate in older adults](https://pubmed.ncbi.nlm.nih.gov/39948474/).
- Hickey et al. (1990). *Anaesthesia*. [Cardiovascular response to insertion of Brain's laryngeal mask](https://pubmed.ncbi.nlm.nih.gov/2400071/).
- Wilson et al. (1992). *Anaesthesia*. [Cardiovascular responses to insertion of the laryngeal mask](https://pubmed.ncbi.nlm.nih.gov/1519679/).
- Tagaito et al. (1998). *Anesthesiology*. [Upper airway reflexes during propofol and fentanyl anesthesia](https://pubmed.ncbi.nlm.nih.gov/9637637/).
- Tanaka et al. (1999). *Anaesthesia*. [Sevoflurane requirements for cuffed oropharyngeal airway versus laryngeal mask airway insertion](https://pubmed.ncbi.nlm.nih.gov/10594412/).
- Casati et al. (1999). *Anesth Analg*. [Target-controlled propofol concentrations for cuffed oropharyngeal airway versus laryngeal mask airway placement](https://pubmed.ncbi.nlm.nih.gov/10195548/).
- Katoh et al. (1999a). *Anesthesiology*. [Fentanyl reduction of sevoflurane MAC and MAC-BAR](https://pubmed.ncbi.nlm.nih.gov/9952144/).
- Katoh et al. (1999b). *Br J Anaesth*. [Sevoflurane MAC-TI and hemodynamic responses to tracheal intubation with fentanyl](https://pubmed.ncbi.nlm.nih.gov/10472223/).
- Daniel et al. (1998). *Anesthesiology*. [Fentanyl and nitrous oxide effects on volatile MAC-BAR](https://pubmed.ncbi.nlm.nih.gov/9447854/).
- Inomata et al. (1999). *Br J Anaesth*. [End-tidal sevoflurane concentration for smooth tracheal extubation](https://pubmed.ncbi.nlm.nih.gov/10562778/).
- Kimura et al. (1994). *Anesth Analg*. [End-tidal sevoflurane concentration for tracheal intubation](https://pubmed.ncbi.nlm.nih.gov/7639383/).
- Lee et al. (2009a). *Br J Anaesth*. [Remifentanil effect-site concentration for smooth emergence with propofol](https://pubmed.ncbi.nlm.nih.gov/19411668/).
- Minogue et al. (2004). *Anesth Analg*. [Laryngotracheal topicalization with lidocaine and coughing on emergence](https://pubmed.ncbi.nlm.nih.gov/15385385/).
- Lee et al. (2011). *Br J Anaesth*. [Differential effects of lidocaine and remifentanil on tracheal-tube response during emergence](https://pubmed.ncbi.nlm.nih.gov/21205628/).
- James et al. (1989). *Anesth Analg*. [Intravenous magnesium sulfate inhibition of catecholamine release during tracheal intubation](https://pubmed.ncbi.nlm.nih.gov/2735543/).
- Lowrie et al. (1992). *Br J Anaesth*. [Cardiovascular and catecholamine responses at tracheal extubation](https://pubmed.ncbi.nlm.nih.gov/1547048/).
- Shajar et al. (1999). *Br J Anaesth*. [Remifentanil bolus attenuation of the cardiovascular response to tracheal extubation](https://pubmed.ncbi.nlm.nih.gov/10673886/).
- Nishina et al. (1995). *Acta Anaesthesiol Scand*. [Fentanyl attenuation of cardiovascular responses to tracheal extubation](https://pubmed.ncbi.nlm.nih.gov/7725888/).
- Dyson et al. (1990). *Anesth Analg*. [Esmolol attenuation of cardiovascular responses to tracheal extubation](https://pubmed.ncbi.nlm.nih.gov/1978612/).
- Asai et al. (1998). *Br J Anaesth*. [Respiratory complications associated with tracheal intubation and extubation](https://pubmed.ncbi.nlm.nih.gov/9771306/).
- Mathew and Mathew (2015). *Cochrane Database Syst Rev*. [Early versus late removal of the laryngeal mask airway for general anaesthesia](https://pubmed.ncbi.nlm.nih.gov/26258959/).
- Ombaka et al. (2019). *Afr Health Sci*. [Awake versus deep laryngeal mask airway removal in adults](https://pubmed.ncbi.nlm.nih.gov/32127870/).
- Afshan et al. (2002). *Paediatr Anaesth*. [Small-dose propofol for laryngeal spasm in children](https://pubmed.ncbi.nlm.nih.gov/12358660/).
- Nawfal and Baraka (2002). *Anaesthesia*. [Small-dose propofol for extubation laryngospasm](https://pubmed.ncbi.nlm.nih.gov/12358973/).
- Ebert et al. (1995). *Anesthesiology*. [Sympathetic and hemodynamic responses to sevoflurane and intubation](https://pubmed.ncbi.nlm.nih.gov/7605024/).
- Bullington et al. (1989). *Anesth Analg*. [Age and the sympathetic response to intubation](https://pubmed.ncbi.nlm.nih.gov/2541638/).
- Billard et al. (1994). *Anesthesiology*. [Hemodynamic response to induction and intubation with propofol and fentanyl](https://pubmed.ncbi.nlm.nih.gov/7992907/).
- Hayakawa-Fujii et al. (2001). *J Anesth*. [Induction and intubation hemodynamics with propofol, fentanyl, and ketamine](https://pubmed.ncbi.nlm.nih.gov/14569434/).
- Sawano et al. (2013). *J Anesth*. [Fentanyl dose, hemodynamics, and cardiac output during induction and intubation](https://pubmed.ncbi.nlm.nih.gov/23314694/).
- Takahashi et al. (2002b). *Anesth Analg*. [Hemodynamic response timing after laryngoscope versus lightwand intubation](https://pubmed.ncbi.nlm.nih.gov/12145076/).
- Takaki et al. (2024). *Br J Anaesth*. [Hypotension and intubation responses in older adults under remimazolam or propofol with sevoflurane](https://pubmed.ncbi.nlm.nih.gov/38777646/).
- Inada et al. (1997). *Can J Anaesth*. [Hemodynamic responses to surgical incision and steady-state stimulation under sevoflurane and isoflurane](https://pubmed.ncbi.nlm.nih.gov/9043725/).
- Jung et al. (2012). *Int J Med Sci*. [Remifentanil prevention of hyperdynamic blood pressure and heart rate responses during prolonged surgical stimulation under sevoflurane](https://pubmed.ncbi.nlm.nih.gov/22701339/).

## Neuromuscular block

- Kleijn et al. (2011). *Br J Clin Pharmacol*. [Sugammadex PK/PD](https://pubmed.ncbi.nlm.nih.gov/21535448/).
- Pühringer et al. (2008). *Anesthesiology*. [Sugammadex dose finding for immediate reversal of high-dose rocuronium](https://pubmed.ncbi.nlm.nih.gov/18648227/).
- Carroll et al. (1998). *Anaesthesia*. [Train-of-four fade during onset and recovery of rocuronium and other nondepolarizing relaxants](https://pubmed.ncbi.nlm.nih.gov/10193219/).
- Lowry et al. (1998). *Anesth Analg*. [Rocuronium onset and recovery under sevoflurane, isoflurane, and propofol](https://pubmed.ncbi.nlm.nih.gov/9768798/).
- Suzuki et al. (2000). *Br J Anaesth*. [Duration of sevoflurane exposure and neuromuscular blockade potentiation](https://pubmed.ncbi.nlm.nih.gov/11094589/).
- Jeong et al. (2003). *Korean J Anesthesiol*. [First-twitch and post-tetanic recovery from rocuronium under sevoflurane versus propofol](https://doi.org/10.4097/kjae.2003.45.4.442).
- Kim et al. (2012a). *Korean J Anesthesiol*. [Rocuronium twitch-return times under total intravenous anesthesia](https://pubmed.ncbi.nlm.nih.gov/22474550/).
- Lee et al. (2016a). *BMC Anesthesiol*. [Dose-specific rocuronium recovery to train-of-four ratio 0.90 under sevoflurane versus propofol](https://pubmed.ncbi.nlm.nih.gov/27549387/).
- Kawabata et al. (1994). *Anesth Analg*. [Nicardipine potentiation of vecuronium neuromuscular block and neostigmine reversal](https://pubmed.ncbi.nlm.nih.gov/7978442/).
- Lee et al. (2016b). *J Clin Anesth*. [Pre-induction intravenous nicardipine acceleration of rocuronium onset](https://pubmed.ncbi.nlm.nih.gov/27290958/).
- Şahin et al. (2019). *Acta Medica*. [Rocuronium twitch return under sevoflurane in nondiabetic and diabetic surgical patients](https://doi.org/10.32552/2019.ActaMedica.343).
- Schmartz et al. (2021). *BMC Anesthesiol*. [Rocuronium onset and recovery in patients aged 80 years and older](https://pubmed.ncbi.nlm.nih.gov/34517841/).
- Eleveld et al. (2007). *Anesth Analg*. [Temporary rebound of neuromuscular block after low-dose sugammadex](https://pubmed.ncbi.nlm.nih.gov/17312212/).
- Staals et al. (2010). *Br J Anaesth*. [Rocuronium and sugammadex PK in severe to end-stage renal failure](https://pubmed.ncbi.nlm.nih.gov/20007792/).
- Khuenl-Brady and Sparr (1996). *Clin Pharmacokinet*. [Rocuronium clinical PK review](https://pubmed.ncbi.nlm.nih.gov/8877248/).
- Sasakawa et al. (2016). *J Anesth*. [Predictive ability of six rocuronium PK models](https://pubmed.ncbi.nlm.nih.gov/27098255/).
- Varrique et al. (2016). *J Pharm Pharmacol*. [Rocuronium PK/PD in young and elderly patients](https://pubmed.ncbi.nlm.nih.gov/27545305/).
- Magorian et al. (1995). *Anesth Analg*. [Rocuronium PK in liver disease](https://pubmed.ncbi.nlm.nih.gov/7893030/).
- van Miert et al. (1997). *Br J Clin Pharmacol*. [Rocuronium PK/PD in hepatic cirrhosis](https://pubmed.ncbi.nlm.nih.gov/9278198/).
- Meyhoff et al. (2009). *Anesth Analg*. [Ideal versus corrected body weight for rocuronium in obese patients](https://pubmed.ncbi.nlm.nih.gov/19690247/).
- Roy et al. (2002). *Anesthesiology*. [Succinylcholine concentration-effect model](https://pubmed.ncbi.nlm.nih.gov/12411790/).
- Kopman et al. (2003). *Anesthesiology*. [Succinylcholine dose, onset, and twitch recovery](https://pubmed.ncbi.nlm.nih.gov/14576537/).
- Szalados et al. (1990). *Anesth Analg*. [Effect of d-tubocurarine pretreatment on succinylcholine dose-response](https://pubmed.ncbi.nlm.nih.gov/2363529/).
- Kim et al. (2014). *Korean J Anesthesiol*. [Rocuronium pretreatment dose and succinylcholine onset time](https://pubmed.ncbi.nlm.nih.gov/25006369/).
- Martyn and Richtsfeld (2006). *Anesthesiology*. [Succinylcholine-induced hyperkalemia](https://pubmed.ncbi.nlm.nih.gov/16394702/).
- Chung and Rowbottom (1993). *Anaesthesia*. [Small-dose intravenous succinylcholine for laryngospasm](https://pubmed.ncbi.nlm.nih.gov/8460802/).
- Lee (1975). *Br J Anaesth*. [Phase II dual block and train-of-four fade after succinylcholine](https://pubmed.ncbi.nlm.nih.gov/1201162/).
- Dhonneur et al. (1999). *Anesthesiology*. [Succinylcholine and rocuronium at the larynx, diaphragm, and adductor pollicis](https://pubmed.ncbi.nlm.nih.gov/10201662/).
- Cantineau et al. (1994a). *Anesthesiology*. [Rocuronium effects at the diaphragm](https://pubmed.ncbi.nlm.nih.gov/8092503/).
- Plaud et al. (1995). *Clin Pharmacol Ther*. [Rocuronium laryngeal effect-site kinetics](https://pubmed.ncbi.nlm.nih.gov/7648768/).
- Eikermann et al. (2003). *Anesthesiology*. [Respiratory recovery after neuromuscular block](https://pubmed.ncbi.nlm.nih.gov/12766640/).
- Herbstreit et al. (2009). *Anesthesiology*. [Residual block and pharyngeal closing pressure](https://pubmed.ncbi.nlm.nih.gov/19417617/).
- Herbstreit et al. (2010). *Anesthesiology*. [Neostigmine impairment of upper-airway dilator function after recovery from neuromuscular block](https://pubmed.ncbi.nlm.nih.gov/20980910/).
- Eikermann et al. (2008). *Br J Anaesth*. [Neostigmine versus sugammadex upper-airway dilator muscle effects in rats](https://pubmed.ncbi.nlm.nih.gov/18559352/).
- Pratt (1988). *Anaesthesia*. [Bronchospasm after neostigmine](https://pubmed.ncbi.nlm.nih.gov/3364648/).
- Hazizaj and Hatija (2006). *Eur J Anaesthesiol*. [Bronchospasm caused by neostigmine](https://pubmed.ncbi.nlm.nih.gov/16390575/).
- Cronnelly et al. (1979). *Anesthesiology*. [Neostigmine pharmacokinetics in normal and anephric patients](https://pubmed.ncbi.nlm.nih.gov/382915/).
- Sunew and Hicks (1978). *Anesthesiology*. [Neostigmine and pyridostigmine effects on succinylcholine duration and pseudocholinesterase activity](https://pubmed.ncbi.nlm.nih.gov/686441/).
- Bishop and Hornbein (1983). *Anesthesiology*. [Prolonged succinylcholine effect after neostigmine and pyridostigmine in renal failure](https://pubmed.ncbi.nlm.nih.gov/6340560/).
- Fleming et al. (1996). *Br J Anaesth*. [Succinylcholine duration after vecuronium reversal by edrophonium, pyridostigmine, or neostigmine](https://pubmed.ncbi.nlm.nih.gov/8942334/).
- Ryan (1977). *Br J Anaesth*. [Serum cholinesterase and succinylcholine in chronic renal failure](https://pubmed.ncbi.nlm.nih.gov/911595/).
- Donati and Bevan (1985). *Anesth Analg*. [Neostigmine antagonism of Phase II succinylcholine block](https://pubmed.ncbi.nlm.nih.gov/4014742/).
- Kirkegaard et al. (2002). *Anesthesiology*. [Neostigmine reversal time from tactile train-of-four counts](https://pubmed.ncbi.nlm.nih.gov/11753000/).
- Jones et al. (2008). *Anesthesiology*. [Sugammadex versus neostigmine for reversal of profound rocuronium block](https://pubmed.ncbi.nlm.nih.gov/18946293/).
- Blobner et al. (2010). *Eur J Anaesthesiol*. [Sugammadex versus neostigmine for reversal of moderate rocuronium block](https://pubmed.ncbi.nlm.nih.gov/20683334/).
- Schaller et al. (2010). *Anesthesiology*. [Sugammadex and neostigmine dose-finding from a train-of-four ratio of 0.5](https://pubmed.ncbi.nlm.nih.gov/20885293/).
- Kaufhold et al. (2016). *Br J Anaesth*. [Neostigmine and sugammadex dose-response from shallow rocuronium block](https://pubmed.ncbi.nlm.nih.gov/26787792/).
- Thilen et al. (2023). *Anesthesiology*. [ASA guidelines for monitoring and antagonism of neuromuscular block](https://pubmed.ncbi.nlm.nih.gov/36520073/).
- Fiset et al. (1991). *Can J Anaesth*. [Nitrous oxide and neuromuscular block](https://pubmed.ncbi.nlm.nih.gov/1683819/).
- Smeulers et al. (1995). *J Cardiothorac Vasc Anesth*. [Hypothermic cardiopulmonary bypass and rocuronium PK/PD](https://pubmed.ncbi.nlm.nih.gov/8664462/).
- Caldwell et al. (2000). *Anesthesiology*. [Temperature-dependent PK/PD of vecuronium](https://pubmed.ncbi.nlm.nih.gov/10638903/).
- Viby-Mogensen et al. (1981). *Anesthesiology*. [Post-tetanic count for evaluating deep neuromuscular block](https://pubmed.ncbi.nlm.nih.gov/7294384/).
- Fuchs-Buder et al. (2007). *Acta Anaesthesiol Scand*. [Good clinical research practice for neuromuscular block monitoring](https://pubmed.ncbi.nlm.nih.gov/17635389/).
- Fuchs-Buder et al. (1995). *Br J Anaesth*. [Interaction of magnesium sulfate with vecuronium-induced neuromuscular block](https://pubmed.ncbi.nlm.nih.gov/7734259/).
- Fuchs-Buder and Tassonyi (1996). *Br J Anaesth*. [Magnesium sulfate enhancement of residual vecuronium neuromuscular block](https://pubmed.ncbi.nlm.nih.gov/8652332/).
- Kussman et al. (1997). *Br J Anaesth*. [Magnesium sulfate pretreatment and rocuronium onset and duration](https://pubmed.ncbi.nlm.nih.gov/9301400/).
- Czarnetzki et al. (2010). *Acta Anaesthesiol Scand*. [Rocuronium neuromuscular block after magnesium sulfate pretreatment](https://pubmed.ncbi.nlm.nih.gov/19919585/).
- Taguchi et al. (2016). *J Anesth*. [Effect of lung-protective ventilation-induced respiratory acidosis on rocuronium neuromuscular blockade duration](https://pubmed.ncbi.nlm.nih.gov/27562409/).
- Aziz et al. (1994). *Anesth Analg*. [CO₂-induced acid-base changes, muscle relaxant potencies, and neostigmine antagonism in vitro](https://pubmed.ncbi.nlm.nih.gov/8311285/).

## Hemodynamics

### Anesthetic effects

- Su et al. (2023). *Br J Anaesth*. [Mechanistic hemodynamic interaction model](https://pubmed.ncbi.nlm.nih.gov/37355412/).
- Garraza-Obaldia et al. (2024). *Pharmaceutics*. [Propofol-remifentanil hemodynamics and noxious stimulation](https://pubmed.ncbi.nlm.nih.gov/39771593/).
- Fregolent et al. (2025). *IFAC-PapersOnLine*. [Su model calibration in surgical patients](https://doi.org/10.1016/j.ifacol.2025.07.125).
- Jeleazcov et al. (2015). *Br J Anaesth*. [Propofol arterial pressure effect sites in volunteers](https://pubmed.ncbi.nlm.nih.gov/25627394/).
- Kazama et al. (1999). *Anesthesiology*. [Propofol equilibration for SBP and BIS by age](https://pubmed.ncbi.nlm.nih.gov/10360846/).
- Claeys et al. (1988). *Br J Anaesth*. [Hemodynamic changes during anesthesia induced and maintained with propofol](https://pubmed.ncbi.nlm.nih.gov/3257393/).
- Oh et al. (2025). *Drug Des Devel Ther*. [Blood pressure during propofol TCI induction in patients aged 65 and over](https://pubmed.ncbi.nlm.nih.gov/41180601/).
- Reich et al. (2005). *Anesth Analg*. [Predictors of hypotension after induction of general anesthesia](https://pubmed.ncbi.nlm.nih.gov/16115962/).
- Schonberger et al. (2022). *J Clin Anesth*. [Propofol dosing, etomidate, and post-induction hypotension in older adults](https://pubmed.ncbi.nlm.nih.gov/35489305/).
- Kouz et al. (2023). *Br J Anaesth*. [Intraoperative hypotension endotypes](https://pubmed.ncbi.nlm.nih.gov/36526483/).
- Sjøen et al. (2024). *Acta Anaesthesiol Scand*. [Remifentanil dose and hemodynamics during propofol induction](https://pubmed.ncbi.nlm.nih.gov/38400761/).
- Sjøen et al. (2023). *Acta Anaesthesiol Scand*. [Propofol dose and hemodynamics during remifentanil-propofol induction](https://pubmed.ncbi.nlm.nih.gov/37291731/).
- Poterman et al. (2017). *Eur J Anaesthesiol*. [Atropine before propofol and high-dose remifentanil induction](https://pubmed.ncbi.nlm.nih.gov/28403018/).
- de Wit et al. (2016). *Br J Anaesth*. [Propofol, stressed volume, and resistance to venous return](https://pubmed.ncbi.nlm.nih.gov/27199311/).
- Zucker et al. (2022). *BMC Anesthesiol*. [Mean systemic filling pressure during propofol induction](https://pubmed.ncbi.nlm.nih.gov/35869445/).
- Fairfield et al. (1991). *Br J Anaesth*. [Echocardiographic hemodynamics after propofol 2.5 mg/kg](https://pubmed.ncbi.nlm.nih.gov/1751277/).
- Dalla et al. (2019). *Cardiovasc Ultrasound*. [General anesthesia and positive-pressure ventilation effects on ventricular myocardial shortening](https://pubmed.ncbi.nlm.nih.gov/31400770/).
- Morley et al. (2010). *Anesth Analg*. [Fasting, baseline pressure, and hypotension during propofol induction](https://pubmed.ncbi.nlm.nih.gov/20861421/).
- Malan et al. (1995). *Anesthesiology*. [Sevoflurane cardiac output and vascular resistance in volunteers](https://pubmed.ncbi.nlm.nih.gov/7486177/).
- Ebert and Kampine (1989). *Anesth Analg*. [Nitrous oxide augmentation of sympathetic outflow in humans](https://pubmed.ncbi.nlm.nih.gov/2782644/).
- Ebert (1990). *Anesthesiology*. [Nitrous oxide effects on baroreflex control of heart rate and sympathetic nerve activity](https://pubmed.ncbi.nlm.nih.gov/2297118/).
- Thwaites et al. (1997). *Br J Anaesth*. [Inhalation induction with sevoflurane versus intravenous propofol](https://pubmed.ncbi.nlm.nih.gov/9135350/).
- Kirkbride et al. (2001). *Anesth Analg*. [Induction of anesthesia in the elderly with sevoflurane versus propofol](https://pubmed.ncbi.nlm.nih.gov/11682393/).
- Rooke et al. (1996). *Anesth Analg*. [Hemodynamic effects of sevoflurane and isoflurane in patients with coronary artery disease and chronic hypertension](https://pubmed.ncbi.nlm.nih.gov/8638784/).
- Beck et al. (2001). *Br J Anaesth*. [Effects of sevoflurane and propofol on pulmonary shunt fraction and hemodynamics during thoracic surgery](https://pubmed.ncbi.nlm.nih.gov/11575407/).
- Xu et al. (2014). *Int J Clin Exp Pathol*. [Effects of sevoflurane and propofol on right ventricular function and systemic vascular resistance during esophagectomy](https://pubmed.ncbi.nlm.nih.gov/24427348/).
- van Limmen et al. (2020). *BMC Anesthesiol*. [Propofol versus sevoflurane hemodynamics, vasopressor need, and hepatic blood flow](https://pubmed.ncbi.nlm.nih.gov/32962657/).
- Robinson et al. (1997). *Anesthesiology*. [Sympathoinhibition and direct vasodilation during propofol infusion in humans](https://pubmed.ncbi.nlm.nih.gov/9009941/).
- Hoka et al. (1998). *Anesthesiology*. [Propofol-induced increase in vascular capacitance via sympathetic inhibition](https://pubmed.ncbi.nlm.nih.gov/9856725/).
- Stanley and Webster (1978). *Anesth Analg*. [Anesthetic requirements and cardiovascular effects of fentanyl-oxygen anesthesia](https://pubmed.ncbi.nlm.nih.gov/568401/).
- Komatsu et al. (2007). *Anaesthesia*. [Remifentanil versus other short-acting opioids in general anesthesia](https://pubmed.ncbi.nlm.nih.gov/17991265/).
- Vettorello et al. (2008). *Acta Anaesthesiol Scand*. [Effect of low-dose fentanyl on heart rate variability during spontaneous and paced breathing](https://pubmed.ncbi.nlm.nih.gov/18840105/).
- Bolliger et al. (2011). *Br J Anaesth*. [Remifentanil effect on left ventricular systolic and diastolic function in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/21273230/).
- Sitsen et al. (2021). *Eur J Anaesthesiol*. [Stepped propofol TCI with or without epidural block on MAP, cardiac output, and BIS](https://pubmed.ncbi.nlm.nih.gov/33876784/).

### Reflexes and age

- Ebert et al. (1985). *Anesthesiology*. [Halothane anesthesia attenuation of cardiopulmonary baroreflex resistance responses in humans](https://pubmed.ncbi.nlm.nih.gov/4061921/).
- Ebert et al. (1988). *Anesth Analg*. [Preserved cardiopulmonary baroreflex vasoconstriction during fentanyl-diazepam anesthesia with or without nitrous oxide](https://pubmed.ncbi.nlm.nih.gov/3377209/).
- Ebert et al. (1992). *Anesthesiology*. [Sympathetic responses and baroreflexes during propofol induction](https://pubmed.ncbi.nlm.nih.gov/1575340/).
- Ebert and Muzi (1994). *Anesth Analg*. [Propofol and baroreflex sensitivity](https://pubmed.ncbi.nlm.nih.gov/8311293/).
- Ebert (2005). *Anesthesiology*. [Sympathetic and hemodynamic effects of moderate and deep sedation with propofol in humans](https://pubmed.ncbi.nlm.nih.gov/15983452/).
- Cullen and Eger (1974). *Anesthesiology*. [Cardiovascular effects of carbon dioxide in man](https://pubmed.ncbi.nlm.nih.gov/4412334/).
- Kontos et al. (1967). *J Appl Physiol*. [Circulatory responses to systemic hypoxia in humans and unanesthetized dogs](https://pubmed.ncbi.nlm.nih.gov/6069083/).
- Somers et al. (1989). *J Appl Physiol*. [Hypoxia and hypercapnia effects on ventilation and sympathetic nerve activity in humans](https://pubmed.ncbi.nlm.nih.gov/2513316/).
- Rowell et al. (1989). *J Appl Physiol*. [Hypoxemia and muscle sympathetic nerve activity in resting humans](https://pubmed.ncbi.nlm.nih.gov/2732164/).
- Sato et al. (2005). *Br J Anaesth*. [Baroreflex during propofol infusion](https://pubmed.ncbi.nlm.nih.gov/15722386/).
- Sellgren et al. (1994). *Anesthesiology*. [Sympathetic nerve activity and baroreflexes during propofol anesthesia](https://pubmed.ncbi.nlm.nih.gov/8141450/).
- Umehara et al. (2006). *Anesth Analg*. [Sevoflurane and baroreflex sensitivity](https://pubmed.ncbi.nlm.nih.gov/16368802/).
- Laitinen et al. (2004). *J Appl Physiol*. [Age and autonomic responses to head-up tilt](https://pubmed.ncbi.nlm.nih.gov/14766788/).
- Monahan (2007). *Am J Physiol Regul Integr Comp Physiol*. [Aging and baroreflex function](https://pubmed.ncbi.nlm.nih.gov/17442786/).
- Kardos et al. (2001). *Hypertension*. [Spontaneous baroreflex sensitivity by age in 1134 adults](https://pubmed.ncbi.nlm.nih.gov/11244017/).
- Leenen et al. (2005). *Am J Physiol Heart Circ Physiol*. [Aging and cardiac responses to epinephrine](https://pubmed.ncbi.nlm.nih.gov/15626690/).

### Blood loss and shock

- Johnson et al. (2014). *J Appl Physiol*. [Hemodynamic responses to graded blood loss in awake humans](https://pubmed.ncbi.nlm.nih.gov/24876357/).
- Kungys et al. (2009). *Anesth Analg*. [Hemodynamic and stroke-volume variation responses to acute blood withdrawal under sevoflurane](https://pubmed.ncbi.nlm.nih.gov/19923509/).
- Pizov et al. (2012). *Br J Anaesth*. [Pulse-pressure variation and absence of tachycardia during graded blood loss under general anesthesia](https://pubmed.ncbi.nlm.nih.gov/22910975/).
- Xiang et al. (2018). *Am J Physiol Regul Integr Comp Physiol*. [Time course of compensatory responses to central hypovolemia in humans](https://pubmed.ncbi.nlm.nih.gov/29668322/).
- Reisner et al. (2018). *Injury*. [Tachycardic and non-tachycardic heart-rate responses in hemorrhagic trauma](https://pubmed.ncbi.nlm.nih.gov/29729820/).
- Ickx et al. (2000). *Anesthesiology*. [Cardiovascular response to acute normovolemic anemia under anesthesia](https://pubmed.ncbi.nlm.nih.gov/11020756/).
- Martin et al. (1990). *Acta Anaesthesiol Scand*. [Vascular resistance in septic shock](https://pubmed.ncbi.nlm.nih.gov/2389659/).
- Bellissant and Annane (2000). *Clin Pharmacol Ther*. [Pressor hyporesponsiveness in septic shock](https://pubmed.ncbi.nlm.nih.gov/11014411/).
- Margarson and Soni (2002). *J Appl Physiol*. [Albumin leakage in septic shock](https://pubmed.ncbi.nlm.nih.gov/11960967/).
- Fisher (1977). *Br J Anaesth*. [Blood volume replacement in acute anaphylactic cardiovascular collapse](https://pubmed.ncbi.nlm.nih.gov/921866/).
- Fisher (1986). *Anaesth Intensive Care*. [Plasma escape during anaphylaxis](https://pubmed.ncbi.nlm.nih.gov/2869715/).
- Moss et al. (1981). *Circulation*. [Hormonal and hemodynamic profile of human anaphylaxis](https://pubmed.ncbi.nlm.nih.gov/7002360/).
- Nicolas et al. (1984). *Crit Care Med*. [Hemodynamic pattern and preload collapse in anaphylactic shock](https://pubmed.ncbi.nlm.nih.gov/6697733/).
- Levy (1989). *J Clin Anesth*. [Anaphylactic and anaphylactoid hemodynamic reactions during cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/2624750/).
- Dewachter et al. (2009). *Anesthesiology*. [Perioperative anaphylaxis pathophysiology and management](https://pubmed.ncbi.nlm.nih.gov/19858877/).
- Harper et al. (2018). *Br J Anaesth*. [Epidemiology and clinical features of perioperative anaphylaxis in NAP6](https://pubmed.ncbi.nlm.nih.gov/29935567/).
- Brown et al. (2004). *Emerg Med J*. [IV epinephrine and rapid saline for sting anaphylaxis](https://pubmed.ncbi.nlm.nih.gov/14988337/).
- Bautista et al. (2002). *Int Arch Allergy Immunol*. [Bolus epinephrine hemodynamics in canine anaphylactic shock](https://pubmed.ncbi.nlm.nih.gov/12065916/).
- Mink et al. (2004). *Clin Exp Allergy*. [Continuous infusion versus bolus epinephrine in canine anaphylactic shock](https://pubmed.ncbi.nlm.nih.gov/15544604/).
- Schotola et al. (2012). *Crit Care*. [Acidosis and the adrenergic response of human failing myocardium](https://pubmed.ncbi.nlm.nih.gov/22889236/).
- Teplinsky et al. (1990). *Am J Physiol*. [Canine left ventricular mechanics and hemodynamics during lactic acidosis](https://pubmed.ncbi.nlm.nih.gov/2331007/).
- McGillivray-Anderson and Faber (1990). *Circ Res*. [Acidosis effects on microvascular alpha-1 and alpha-2 vasoconstriction](https://pubmed.ncbi.nlm.nih.gov/1971536/).
- Meybohm et al. (2007). *J Trauma*. [Norepinephrine and vasopressin during severe hemorrhage](https://pubmed.ncbi.nlm.nih.gov/17414341/).
- Maas et al. (2013). *Crit Care Med*. [Preload dependence of norepinephrine cardiac output responses](https://pubmed.ncbi.nlm.nih.gov/23128382/).
- Appleton et al. (1985). *J Pharmacol Exp Ther*. [Alpha-1 adrenergic control of the venous circulation in intact dogs](https://pubmed.ncbi.nlm.nih.gov/2861278/).

### Pulmonary circulation

- Segeroth et al. (2023). *Eur Heart J Cardiovasc Imaging*. [Pulmonary transit time](https://pubmed.ncbi.nlm.nih.gov/36662127/).
- Koganov et al. (1997). *Crit Care Med*. [PEEP raises pulmonary vascular resistance](https://pubmed.ncbi.nlm.nih.gov/9187594/).
- Carlsson et al. (1985). *Acta Anaesthesiol Scand*. [Hypoxic pulmonary vasoconstriction](https://pubmed.ncbi.nlm.nih.gov/3993324/).
- Lumb and Slinger (2015). *Anesthesiology*. [Hypoxic pulmonary vasoconstriction: physiology and anesthetic implications](https://pubmed.ncbi.nlm.nih.gov/25587641/).
- Kellow et al. (1995). *Br J Anaesth*. [Propofol versus isoflurane effects on right ventricular function and shunt during thoracic surgery](https://pubmed.ncbi.nlm.nih.gov/7577284/).
- Pruszkowski et al. (2007). *Br J Anaesth*. [Propofol versus sevoflurane on arterial oxygenation during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/17347180/).
- Schulte-Sasse et al. (1982). *Anesthesiology*. [Pulmonary vascular responses to nitrous oxide in normal and elevated pulmonary vascular resistance](https://pubmed.ncbi.nlm.nih.gov/7091732/).
- Kiely et al. (1996). *Chest*. [Hemodynamic and pulmonary vascular effects of hypercapnia in humans](https://pubmed.ncbi.nlm.nih.gov/8625670/).
- Balanos et al. (2003). *J Appl Physiol*. [Human pulmonary vascular response to hypercapnia and hypocapnia](https://pubmed.ncbi.nlm.nih.gov/12482766/).
- Currigan et al. (2014). *Anesthesiology*. [Vasoconstrictor responses to vasopressors in human pulmonary and radial arteries](https://pubmed.ncbi.nlm.nih.gov/25198173/).
- Jardin et al. (1985b). *Crit Care Med*. [Hemodynamic effects of dobutamine in massive pulmonary embolism](https://pubmed.ncbi.nlm.nih.gov/4064710/).
- Ghignone et al. (1984). *Anesthesiology*. [Volume expansion versus norepinephrine in canine acute right ventricular afterload elevation](https://pubmed.ncbi.nlm.nih.gov/6198941/).
- Vlahakes et al. (1981). *Circulation*. [Right ventricular ischemia and failure in canine acute right ventricular hypertension](https://pubmed.ncbi.nlm.nih.gov/7438411/).
- Brooks et al. (1971). *J Clin Invest*. [Right ventricular performance and right coronary flow under acute afterload stress in dogs](https://pubmed.ncbi.nlm.nih.gov/5116207/).
- Teboul et al. (1989). *Anesthesiology*. [Pulmonary artery occlusion pressure and left ventricular end-diastolic pressure during PEEP in severe ARDS](https://pubmed.ncbi.nlm.nih.gov/2643895/).
- Bellemare et al. (2007). *Intensive Care Med*. [Pulmonary artery occlusion pressure variations and pleural pressure changes](https://pubmed.ncbi.nlm.nih.gov/17762930/).

## Cardiovascular drugs

### Norepinephrine

- Li et al. (2024). *Clin Pharmacokinet*. [Norepinephrine PK with propofol interaction](https://pubmed.ncbi.nlm.nih.gov/39465453/).
- de Keijzer et al. (2026). *Eur J Anaesthesiol*. [Norepinephrine response under general anesthesia](https://pubmed.ncbi.nlm.nih.gov/41481868/).
- Joachim et al. (2024). *Br J Clin Pharmacol*. [Peripheral norepinephrine bolus PK/PD during general anesthesia](https://pubmed.ncbi.nlm.nih.gov/39039779/).
- Kindermans et al. (2023). *BMC Anesthesiol*. [Bolus versus continuous norepinephrine for anesthesia-induced hypotension](https://pubmed.ncbi.nlm.nih.gov/37974084/).
- Persichini et al. (2012). *Crit Care Med*. [Norepinephrine and mean systemic pressure](https://pubmed.ncbi.nlm.nih.gov/22926333/).
- Hamzaoui et al. (2010). *Crit Care*. [Early norepinephrine, preload, and cardiac output in septic shock](https://pubmed.ncbi.nlm.nih.gov/20670424/).
- Carelli et al. (2026). *J Anesth Analg Crit Care*. [Norepinephrine and ventricular systolic function in septic shock](https://pubmed.ncbi.nlm.nih.gov/41699713/).

### Epinephrine

- Ensinger et al. (1992a). *Eur J Anaesthesiol*. [Arterial epinephrine clearance](https://pubmed.ncbi.nlm.nih.gov/1425612/).
- Ensinger et al. (1992b). *Eur J Clin Pharmacol*. [Arterial and peripheral venous catecholamine concentrations](https://pubmed.ncbi.nlm.nih.gov/1425886/).
- Esler et al. (1995). *J Clin Endocrinol Metab*. [Aging and arterial epinephrine clearance](https://pubmed.ncbi.nlm.nih.gov/7852502/).
- Marker et al. (1998). *Am J Physiol*. [Epinephrine clearance and infusion responses in older adults](https://pubmed.ncbi.nlm.nih.gov/9814995/).
- Clutter et al. (1980). *J Clin Invest*. [Epinephrine cardiovascular effects](https://pubmed.ncbi.nlm.nih.gov/6995479/).
- Stratton et al. (1985). *J Appl Physiol*. [Epinephrine infusion hemodynamics](https://pubmed.ncbi.nlm.nih.gov/3988675/).
- Freyschuss et al. (1986). *Clin Sci (Lond)*. [Arterial epinephrine concentrations and hemodynamics](https://pubmed.ncbi.nlm.nih.gov/3956110/).
- Pan et al. (1986). *J Pharmacol Exp Ther*. [Aging and beta-adrenergic vascular relaxation](https://pubmed.ncbi.nlm.nih.gov/3025419/).
- Hogikyan and Supiano (1994). *Am J Physiol*. [Aging and arterial alpha-adrenergic responsiveness](https://pubmed.ncbi.nlm.nih.gov/8203510/).
- Takahashi et al. (2002a). *Anesth Analg*. [IV epinephrine bolus response](https://pubmed.ncbi.nlm.nih.gov/11867404/).
- Guinard et al. (1995). *Reg Anesth*. [Age and HR after IV epinephrine test doses](https://pubmed.ncbi.nlm.nih.gov/7547654/).

### Phenylephrine and ephedrine

- US Food and Drug Administration (2012). [Clinical pharmacology review of phenylephrine, NDA 203826](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2012/203826Orig1s000ClinPharmR.pdf).
- Hengstmann and Goronzy (1982). *Eur J Clin Pharmacol*. [Pharmacokinetics of ³H-phenylephrine in man](https://pubmed.ncbi.nlm.nih.gov/7056280/).
- Martinsson et al. (1986). *Eur J Clin Pharmacol*. [Phenylephrine plasma concentrations and concentration-effect relationship](https://pubmed.ncbi.nlm.nih.gov/3743618/).
- Rebet et al. (2016). *Eur J Anaesthesiol*. [Preload-dependent phenylephrine cardiac-output responses](https://pubmed.ncbi.nlm.nih.gov/27164015/).
- Vallée et al. (2017). *Acta Anaesthesiol Scand*. [Arterial compliance and hemodynamics with norepinephrine versus phenylephrine](https://pubmed.ncbi.nlm.nih.gov/28543052/).
- Kalmar et al. (2018). *J Clin Monit Comput*. [Preload recruitment and cardiac output after phenylephrine bolus in preload-dependent patients](https://pubmed.ncbi.nlm.nih.gov/29569112/).
- Højlund et al. (2024). *J Clin Monit Comput*. [Phenylephrine infusion and cardiac output in preload-dependent surgical patients](https://pubmed.ncbi.nlm.nih.gov/38907106/).
- Ko et al. (2020). *Medicine (Baltimore)*. [Phenylephrine infusion doses before beach-chair positioning](https://pubmed.ncbi.nlm.nih.gov/32664094/).
- Poterman et al. (2015). *Eur J Anaesthesiol*. [Phenylephrine versus norepinephrine infusion for propofol-remifentanil hypotension](https://pubmed.ncbi.nlm.nih.gov/25760679/).
- Ngan Kee (2017). *Anesthesiology*. [Relative potency of norepinephrine and phenylephrine boluses during spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/28872480/).
- Ngan Kee et al. (2004). *Anesth Analg*. [Prophylactic phenylephrine infusion for preventing hypotension during cesarean spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/14980943/).
- Stewart et al. (2010). *Anesth Analg*. [Dose-dependent effects of phenylephrine during cesarean delivery under spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/20841418/).
- Qian et al. (2022). *Front Pharmacol*. [Relative potency of norepinephrine and phenylephrine infusions during combined spinal-epidural anesthesia](https://pubmed.ncbi.nlm.nih.gov/35910385/).
- Meng et al. (2011). *Br J Anaesth*. [Phenylephrine and ephedrine boluses under propofol-remifentanil anesthesia](https://pubmed.ncbi.nlm.nih.gov/21642644/).
- Kanaya et al. (2002). *Anesth Analg*. [Propofol anesthesia enhances the pressor response to intravenous ephedrine](https://pubmed.ncbi.nlm.nih.gov/11973191/).
- Persky et al. (2004). *Br J Clin Pharmacol*. [Oral ephedrine PK and cardiovascular tolerance](https://pubmed.ncbi.nlm.nih.gov/15089807/).
- Ngan Kee et al. (2000). *Anesth Analg*. [Dose-response study of prophylactic intravenous ephedrine during cesarean spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/10825326/).
- Dings et al. (2026). *Pharmaceutics*. [Pharmacometric analysis of cafedrine/theodrenaline versus ephedrine during cesarean section](https://pubmed.ncbi.nlm.nih.gov/41900782/).
- Michelsen et al. (1998). *Anesth Analg*. [Prophylactic ephedrine during propofol induction](https://pubmed.ncbi.nlm.nih.gov/9495396/).
- Rådström et al. (1995). *Acta Anaesthesiol Scand*. [Ephedrine effects on oxygen consumption and cardiac output](https://pubmed.ncbi.nlm.nih.gov/8607315/).
- Uemura et al. (2023). *BMC Anesthesiol*. [Hemodynamic impact of ephedrine during general anesthesia in middle-aged and older patients](https://pubmed.ncbi.nlm.nih.gov/37608253/).
- Sjøen et al. (2026). *Acta Anaesthesiol Scand*. [Vasopressor boluses during propofol-remifentanil induction](https://pubmed.ncbi.nlm.nih.gov/41144827/) and [correction](https://pubmed.ncbi.nlm.nih.gov/41326972/).

### Other vasoactive drugs

- DailyMed (2025). [Vasopressin injection prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=971f9b1c-6094-4f80-920b-cb5d7e62950a).
- Bauer et al. (2022). *Crit Care Explor*. [Arterial pH and hemodynamic response to vasopressin in septic shock](https://pubmed.ncbi.nlm.nih.gov/35156051/).
- Ebert et al. (1986). *J Clin Invest*. [Vasopressin cardiac and cardiopulmonary baroreflex responses in humans](https://pubmed.ncbi.nlm.nih.gov/3514673/).
- Tsuneyoshi et al. (2001). *Crit Care Med*. [Low-dose vasopressin in catecholamine-resistant septic shock](https://pubmed.ncbi.nlm.nih.gov/11373409/).
- Patel et al. (2002). *Anesthesiology*. [Vasopressin versus norepinephrine in septic shock](https://pubmed.ncbi.nlm.nih.gov/11873030/).
- Levy et al. (1997). *Intensive Care Med*. [Norepinephrine plus dobutamine versus epinephrine in septic shock](https://pubmed.ncbi.nlm.nih.gov/9083230/).
- Kates and Leier (1978). *Clin Pharmacol Ther*. [Dobutamine PK in heart failure](https://pubmed.ncbi.nlm.nih.gov/699477/).
- Daly et al. (1997). *Am J Cardiol*. [Dobutamine dose-concentration relationship](https://pubmed.ncbi.nlm.nih.gov/9165162/).
- Magnani et al. (1977). *J Int Med Res*. [Dobutamine dose response](https://pubmed.ncbi.nlm.nih.gov/838109/).
- Hernández et al. (2013). *Intensive Care Med*. [Dobutamine hemodynamics and perfusion in septic shock](https://pubmed.ncbi.nlm.nih.gov/23740284/).
- Baim et al. (1983). *N Engl J Med*. [Milrinone hemodynamics](https://pubmed.ncbi.nlm.nih.gov/6888453/).
- Feneck (1992). *J Cardiothorac Vasc Anesth*. [Intravenous milrinone hemodynamics and pulmonary vascular resistance after cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/1421066/).
- DailyMed (2026). [Milrinone injection prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=88f78780-399f-4780-be19-205739db1682).
- Sum et al. (1983). *Clin Pharmacol Ther*. [Esmolol PK and beta blockade](https://pubmed.ncbi.nlm.nih.gov/6617063/).
- Reilly et al. (1985). *Clin Pharmacol Ther*. [Ultra-short-acting beta-blockade with esmolol compared with propranolol](https://pubmed.ncbi.nlm.nih.gov/2865029/).
- de Bruijn et al. (1987). *Anesthesiology*. [Esmolol pharmacokinetics in anesthetized surgical patients](https://pubmed.ncbi.nlm.nih.gov/2881504/).
- Gray et al. (1987). *Am J Cardiol*. [Esmolol versus nitroprusside for acute post-cardiac surgical hypertension](https://pubmed.ncbi.nlm.nih.gov/2881481/).
- Flaherty et al. (1989). *Clin Pharmacol Ther*. [Esmolol clearance and half-life in healthy subjects and renal failure](https://pubmed.ncbi.nlm.nih.gov/2563962/).
- Gold et al. (1989). *Anesth Analg*. [Esmolol for intraoperative sinus tachycardia](https://pubmed.ncbi.nlm.nih.gov/2563314/).
- Oxorn et al. (1990). *Can J Anaesth*. [Bolus esmolol for perioperative hypertension and tachycardia](https://pubmed.ncbi.nlm.nih.gov/1968784/).
- Miller et al. (1991). *Can J Anaesth*. [Bolus esmolol for hemodynamic responses to tracheal intubation](https://pubmed.ncbi.nlm.nih.gov/1683818/).
- Hiatt et al. (1985). *Clin Pharmacol Ther*. [Beta-2 adrenergic blockade with epinephrine after selective and nonselective beta-blockers](https://pubmed.ncbi.nlm.nih.gov/2856902/).
- Wiest (1995). *Clin Pharmacokinet*. [Esmolol pharmacokinetics and sampling-site effects](https://pubmed.ncbi.nlm.nih.gov/7758250/).
- Wiest and Haney (2012). *Clin Pharmacokinet*. [Esmolol pharmacology review](https://pubmed.ncbi.nlm.nih.gov/22515557/).
- Daneshmend and Roberts (1982). *Br J Clin Pharmacol*. [Oral and intravenous labetalol pharmacokinetics and supine hemodynamic effects](https://pubmed.ncbi.nlm.nih.gov/7104169/).
- McNeil and Louis (1984). *Clin Pharmacokinet*. [Clinical pharmacokinetics and concentration-response of labetalol](https://pubmed.ncbi.nlm.nih.gov/6370541/).
- Abernethy et al. (1987). *Am J Cardiol*. [Labetalol PK/PD and age](https://pubmed.ncbi.nlm.nih.gov/3661438/).
- Richards et al. (1977). *Br Heart J*. [Antihypertensive pharmacology of IV labetalol](https://pubmed.ncbi.nlm.nih.gov/12778/).
- Hafsa et al. (2022). *Pharmaceutics*. [Labetalol physiologically based PK](https://pubmed.ncbi.nlm.nih.gov/36365181/).

### Antimuscarinics

- Weissler et al. (1957). *J Clin Invest*. [Posture, atropine, and cardiac output](https://pubmed.ncbi.nlm.nih.gov/13491696/).
- Berry et al. (1959). *Am Heart J*. [Cardiac output, stroke volume, and central venous pressure after atropine](https://pubmed.ncbi.nlm.nih.gov/13670093/).
- Ross et al. (1965). *Circulation*. [Right atrial pacing at rest, during exercise, and with isoproterenol](https://pubmed.ncbi.nlm.nih.gov/5825546/).
- Hinderling et al. (1985). *J Pharm Sci*. [Atropine PK](https://pubmed.ncbi.nlm.nih.gov/4032240/) and [peripheral-compartment PD](https://pubmed.ncbi.nlm.nih.gov/4032241/).
- Yamaguchi et al. (1988). *Can J Anaesth*. [Atropine HR response during anesthesia](https://pubmed.ncbi.nlm.nih.gov/3168130/).
- Horiguchi and Nishikawa (2002). *Anesth Analg*. [Atropine dose-response awake and during propofol anesthesia](https://pubmed.ncbi.nlm.nih.gov/12145057/).
- Kimura et al. (2002). *J Anesth*. [Heart-rate responses to neostigmine and atropine under propofol versus isoflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/14566492/).
- Kanaya et al. (2003). *Anesthesiology*. [Differential effects of propofol and sevoflurane on heart rate variability](https://pubmed.ncbi.nlm.nih.gov/12502976/).
- Ali-Melkkilä et al. (1993). *Acta Anaesthesiol Scand*. [Anticholinergic PK/PD review](https://pubmed.ncbi.nlm.nih.gov/8249551/).
- Jose and Collison (1970). *Cardiovasc Res*. [Normal range and age dependence of intrinsic HR](https://pubmed.ncbi.nlm.nih.gov/4192616/).
- Dauchot and Gravenstein (1971). *Clin Pharmacol Ther*. [Age dependence of ECG and HR responses to atropine](https://pubmed.ncbi.nlm.nih.gov/5554942/).
- Du et al. (2025). *J Drug Deliv Sci Technol*. [Glycopyrrolate population PK](https://doi.org/10.1016/j.jddst.2025.106692).
- Mirakhur et al. (1977). *Br J Anaesth*. [Heart-rate effects of glycopyrrolate and atropine with neostigmine](https://pubmed.ncbi.nlm.nih.gov/329848/).
- Ostheimer (1977). *Anesth Analg*. [Heart-rate time course of glycopyrrolate and atropine with neostigmine](https://pubmed.ncbi.nlm.nih.gov/322545/).
- Cozanitis et al. (1980). *Br J Anaesth*. [Cardiovascular effects of glycopyrrolate and neostigmine in 641 surgical patients](https://pubmed.ncbi.nlm.nih.gov/6990948/).
- Mirakhur et al. (1981). *Anaesthesia*. [Dose-response heart-rate effects of intravenous glycopyrrolate and atropine](https://pubmed.ncbi.nlm.nih.gov/7224118/).

### Ketamine

- Kamp et al. (2020). *Anesthesiology*. [Ketamine PK meta-analysis and three-compartment model](https://pubmed.ncbi.nlm.nih.gov/32997732/).
- Kamp et al. (2021). *Br J Anaesth*. [Stereoselective ketamine effects on cardiac output](https://pubmed.ncbi.nlm.nih.gov/33896589/).
- Idvall et al. (1979). *Br J Anaesth*. [Ketamine anesthesia and hemodynamics](https://pubmed.ncbi.nlm.nih.gov/526385/).
- Tweed et al. (1972). *Anesthesiology*. [Circulatory responses to ketamine](https://pubmed.ncbi.nlm.nih.gov/4652778/).
- Bovill and Dundee (1972). *Anaesthesia*. [Ketamine cardiovascular responses after atropine and adrenergic blockade](https://pubmed.ncbi.nlm.nih.gov/5041076/).
- Traber and Wilson (1969). *Anesth Analg*. [Involvement of the sympathetic nervous system in the pressor response to ketamine](https://pubmed.ncbi.nlm.nih.gov/5251279/).
- Chodoff (1972). *Anesth Analg*. [Evidence for central adrenergic action of ketamine](https://pubmed.ncbi.nlm.nih.gov/5062127/).
- Stanley (1973). *Anesthesiology*. [Blood-pressure and pulse-rate responses to ketamine during general anesthesia](https://pubmed.ncbi.nlm.nih.gov/4761024/).
- Bidwai et al. (1975). *Anesth Analg*. [Cardiovascular effects of ketamine during halothane and enflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/1237245/).
- Guit et al. (1991). *Anaesthesia*. [Ketamine with propofol for total intravenous anesthesia](https://pubmed.ncbi.nlm.nih.gov/1996747/).
- Hui et al. (1995). *Anesthesiology*. [Additive interactions between propofol and ketamine for anesthesia induction](https://pubmed.ncbi.nlm.nih.gov/7879932/).
- Bålfors et al. (1983). *Anesth Analg*. [Droperidol and central hemodynamics after ketamine in atherosclerotic disease](https://pubmed.ncbi.nlm.nih.gov/6829922/).
- Spotoft et al. (1979). *Can Anaesth Soc J*. [Cardiovascular effects of ketamine induction in valvular heart disease](https://pubmed.ncbi.nlm.nih.gov/526869/).
- Waxman et al. (1980). *Anesth Analg*. [Cardiovascular effects of ketamine induction in critically ill patients](https://pubmed.ncbi.nlm.nih.gov/7189381/).
- Akine et al. (2001). *Auton Neurosci*. [Ketamine and propofol depress baroreflex sensitivity](https://pubmed.ncbi.nlm.nih.gov/11476280/).
- Huang et al. (2020). *J Physiol*. [Low-dose ketamine and sympathetic responses to central hypovolemia](https://pubmed.ncbi.nlm.nih.gov/33084081/).
- Bourke et al. (1987). *Anesthesiology*. [Ketamine and CO₂ response](https://pubmed.ncbi.nlm.nih.gov/3101549/).

### Amiodarone

- Korth-Bradley et al. (1996). *J Clin Pharmacol*. [Population PK of IV amiodarone in refractory VT/VF](https://pubmed.ncbi.nlm.nih.gov/8877675/).
- Kosinski et al. (1984). *J Am Coll Cardiol*. [Hemodynamic effects of IV amiodarone](https://pubmed.ncbi.nlm.nih.gov/6470338/).
- Munoz et al. (1988). *Eur Heart J*. [IV amiodarone with and without Tween 80](https://pubmed.ncbi.nlm.nih.gov/3280316/).

### Direct vasodilators (nitroglycerin, nicardipine, and clevidipine)

- McNiff et al. (1981). *J Pharm Sci*. [Nitroglycerin pharmacokinetics after intravenous infusion in normal subjects](https://pubmed.ncbi.nlm.nih.gov/6101155/).
- Noonan et al. (1985). *J Pharmacokinet Biopharm*. [Dose dependent pharmacokinetics of nitroglycerin after multiple intravenous infusions in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/3932639/).
- Armstrong et al. (1982a). *Circulation*. [Arterial-venous nitroglycerin gradient during intravenous infusion in man](https://pubmed.ncbi.nlm.nih.gov/6814785/).
- Armstrong et al. (1983). *Br J Clin Pharmacol*. [Steady state pharmacokinetic haemodynamic studies of intravenous nitroglycerin in congestive cardiac failure](https://pubmed.ncbi.nlm.nih.gov/6414501/).
- Imhof et al. (1980). *Eur J Clin Pharmacol*. [Difference in nitroglycerin dose-response in the venous and arterial beds](https://pubmed.ncbi.nlm.nih.gov/6780368/).
- Miller et al. (1976). *Circ Res*. [Left ventricular unloading and differential vascular effects of nitroprusside, phentolamine, and nitroglycerin in heart failure](https://pubmed.ncbi.nlm.nih.gov/819179/).
- Kaplan et al. (1976). *Anesthesiology*. [Nitroglycerin infusion during coronary-artery surgery](https://pubmed.ncbi.nlm.nih.gov/820217/).
- Flaherty et al. (1982). *Circulation*. [Intravenous nitroglycerin versus sodium nitroprusside for post-CABG hypertension](https://pubmed.ncbi.nlm.nih.gov/6804108/).
- Brown et al. (1981). *Circulation*. [Stenosis vasodilatation as a major component of nitroglycerin action](https://pubmed.ncbi.nlm.nih.gov/6794931/).
- Chiariello et al. (1976). *Circulation*. [Nitroprusside versus nitroglycerin on ischemic injury in acute myocardial infarction and canine coronary occlusion](https://pubmed.ncbi.nlm.nih.gov/824065/).
- Mann et al. (1978). *Circulation*. [Nitroprusside versus nitroglycerin effects on regional myocardial blood flow in coronary artery disease](https://pubmed.ncbi.nlm.nih.gov/415825/).
- Levy et al. (2007). *Ann Emerg Med*. [High-dose intravenous nitroglycerin in severe decompensated heart failure](https://pubmed.ncbi.nlm.nih.gov/17509731/).
- Anjou-Lindskog et al. (1982). *Acta Anaesthesiol Scand*. [Nitroglycerin effects on central hemodynamics and V/Q distribution after coronary bypass](https://pubmed.ncbi.nlm.nih.gov/6815975/).
- Anjou-Lindskog et al. (1984). *Acta Anaesthesiol Scand*. [Nitroglycerin effects on central hemodynamics and V/Q distribution during FiO₂ 1.0 after coronary bypass](https://pubmed.ncbi.nlm.nih.gov/6424390/).
- Casthely et al. (1982). *Anesth Analg*. [Intrapulmonary shunting during induced hypotension](https://pubmed.ncbi.nlm.nih.gov/6802027/).
- Cottrell et al. (1980). *J Neurosurg*. [Intracranial pressure during nitroglycerin-induced hypotension](https://pubmed.ncbi.nlm.nih.gov/6775054/).
- Ghani et al. (1983). *J Neurosurg*. [Effects of intravenous nitroglycerin on intracranial pressure and volume pressure response](https://pubmed.ncbi.nlm.nih.gov/6402569/).
- Elkayam et al. (1987). *Circulation*. [Early hemodynamic tolerance to continuous intravenous nitroglycerin in heart failure](https://pubmed.ncbi.nlm.nih.gov/3113764/).
- Packer et al. (1987). *N Engl J Med*. [Prevention and reversal of nitrate tolerance in congestive heart failure](https://pubmed.ncbi.nlm.nih.gov/3114637/).
- Zimrin et al. (1988). *Circulation*. [Antianginal effects of continuous intravenous nitroglycerin over 24 hours](https://pubmed.ncbi.nlm.nih.gov/3131041/).
- Cook et al. (1990). *Clin Pharmacol Ther*. [Pharmacokinetics, pharmacodynamics, and minimum effective clinical dose of intravenous nicardipine](https://pubmed.ncbi.nlm.nih.gov/2357865/).
- Cheung et al. (1990). *Am Heart J*. [Acute pharmacokinetic and hemodynamic effects of intravenous bolus nicardipine](https://pubmed.ncbi.nlm.nih.gov/2301242/).
- Cheung et al. (1999). *Anesth Analg*. [Nicardipine intravenous bolus dosing during general anesthesia for cardiac operations](https://pubmed.ncbi.nlm.nih.gov/10553821/).
- Razak et al. (1990). *Clin Pharmacol Ther*. [Effect of hepatic cirrhosis on pharmacokinetics and blood pressure response to nicardipine](https://pubmed.ncbi.nlm.nih.gov/2328554/).
- Ahmed et al. (1991). *Br J Clin Pharmacol*. [Inhibitory effect of uraemia on hepatic clearance and metabolism of nicardipine](https://pubmed.ncbi.nlm.nih.gov/1888642/).
- Wallin et al. (1989). *Arch Intern Med*. [Intravenous nicardipine for severe hypertension](https://pubmed.ncbi.nlm.nih.gov/2688586/).
- Halpern et al. (1992). *Crit Care Med*. [Multicenter comparison of intravenous nicardipine and sodium nitroprusside for postoperative hypertension](https://pubmed.ncbi.nlm.nih.gov/1458938/).
- Bernard et al. (1991). *Anesth Analg*. [Deliberate hypotension with nicardipine or nitroprusside during total hip arthroplasty](https://pubmed.ncbi.nlm.nih.gov/1867428/).
- Bernard et al. (1992). *Anesth Analg*. [Long-term hypotensive technique with nicardipine and nitroprusside during isoflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/1632531/).
- Aroney et al. (1989). *J Am Coll Cardiol*. [Inotropic effect of nicardipine in patients with heart failure](https://pubmed.ncbi.nlm.nih.gov/2808990/).
- van Wezel et al. (1989). *Am J Cardiol*. [Antihypertensive and anti-ischemic effects of nicardipine and nitroprusside during CABG](https://pubmed.ncbi.nlm.nih.gov/2679035/).
- Lambert et al. (1985). *Am J Cardiol*. [Coronary and systemic hemodynamic effects of nicardipine](https://pubmed.ncbi.nlm.nih.gov/3976506/).
- Lambert et al. (1987). *Am J Cardiol*. [Nicardipine effects on exercise- and pacing-induced myocardial ischemia in angina pectoris](https://pubmed.ncbi.nlm.nih.gov/3630928/).
- Thomassen et al. (1987). *Am J Cardiol*. [Metabolic and hemodynamic effects of nicardipine during pacing-induced angina pectoris](https://pubmed.ncbi.nlm.nih.gov/3812268/).
- Rousseau et al. (1984). *J Cardiovasc Pharmacol*. [Hemodynamic and cardiac effects of nicardipine in coronary artery disease](https://pubmed.ncbi.nlm.nih.gov/6209488/).
- Vincent et al. (1997). *J Cardiothorac Vasc Anesth*. [Intravenous nicardipine for postoperative arterial hypertension](https://pubmed.ncbi.nlm.nih.gov/9105985/).
- Nishiyama et al. (2000). *Can J Anaesth*. [Continuous nicardipine infusion after evacuation of acute cerebral hemorrhage](https://pubmed.ncbi.nlm.nih.gov/11132741/).
- Suard et al. (2025). *Clin Pharmacol Ther*. [Oxygenation effects of nicardipine versus urapidil in intensive care](https://pubmed.ncbi.nlm.nih.gov/39604146/).
- Ericsson et al. (1999a). *Eur J Pharm Sci*. [In vitro whole-blood esterase hydrolysis and protein binding of clevidipine](https://pubmed.ncbi.nlm.nih.gov/10072476/).
- Ericsson et al. (1999b). *Eur J Clin Pharmacol*. [Clevidipine PK and PD in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/10206087/).
- Ericsson et al. (2000). *Anesthesiology*. [Short- and long-term infusion clevidipine PK and arteriovenous differences](https://pubmed.ncbi.nlm.nih.gov/10754618/).
- Bailey et al. (2002). *Anesthesiology*. [Clevidipine dose-finding PK/PD study in adult cardiac surgical patients](https://pubmed.ncbi.nlm.nih.gov/11981147/).
- Vuylsteke et al. (2000). *Br J Anaesth*. [Clevidipine PK and pulmonary extraction during hypothermic cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/11094580/).
- Kieler-Jensen et al. (2000). *Acta Anaesthesiol Scand*. [Coronary and systemic hemodynamics of clevidipine after coronary artery surgery](https://pubmed.ncbi.nlm.nih.gov/10695913/).
- Powroznyk et al. (2003). *Eur J Anaesthesiol*. [Clevidipine versus sodium nitroprusside after coronary artery surgery](https://pubmed.ncbi.nlm.nih.gov/12974590/).
- Lemkuil et al. (2016). *J Neurosurg Anesthesiol*. [Clevidipine effects on cerebral blood flow velocity and CO₂ reactivity in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/26447497/).

### Adenosine

- Möser et al. (1989). *Am J Physiol*. [Turnover of adenosine in plasma of human and dog blood](https://pubmed.ncbi.nlm.nih.gov/2539728/).
- Klabunde (1983). *Am J Physiol*. [Effects of dipyridamole on postischemic vasodilation and extracellular adenosine](https://pubmed.ncbi.nlm.nih.gov/6824094/).
- McIntosh-Yellin et al. (1993). *J Am Coll Cardiol*. [Safety and efficacy of central intravenous bolus adenosine for supraventricular tachycardia](https://pubmed.ncbi.nlm.nih.gov/8354807/).
- DiMarco et al. (1983). *Circulation*. [Electrophysiologic effects and therapeutic use of adenosine for paroxysmal supraventricular tachycardia](https://pubmed.ncbi.nlm.nih.gov/6640877/).
- DiMarco et al. (1985). *J Am Coll Cardiol*. [Diagnostic and therapeutic use of adenosine in supraventricular tachyarrhythmias](https://pubmed.ncbi.nlm.nih.gov/4019929/).
- DiMarco et al. (1990). *Ann Intern Med*. [Adenosine dose ranging and comparison with verapamil for paroxysmal supraventricular tachycardia](https://pubmed.ncbi.nlm.nih.gov/2193560/).
- Rankin et al. (1989). *Br Heart J*. [Value and limitations of adenosine in narrow and broad complex tachycardias](https://pubmed.ncbi.nlm.nih.gov/2789911/).
- Favale et al. (1985). *J Am Coll Cardiol*. [Adenosine and ATP effects on atrioventricular conduction in humans](https://pubmed.ncbi.nlm.nih.gov/3989134/).
- Glatter et al. (1999). *Circulation*. [Electrophysiologic effects of adenosine in supraventricular tachycardia](https://pubmed.ncbi.nlm.nih.gov/10051297/).
- Lai et al. (1996). *Am Heart J*. [Propranolol and verapamil effects on adenosine-induced atrioventricular nodal conduction block](https://pubmed.ncbi.nlm.nih.gov/8831364/).
- Lauer et al. (1994). *Am J Cardiol*. [Effect of beta-adrenergic stimulation on minimal adenosine dose for supraventricular tachycardia termination](https://pubmed.ncbi.nlm.nih.gov/8279375/).
- Belardinelli et al. (1989). *Prog Cardiovasc Dis*. [The cardiac effects of adenosine](https://pubmed.ncbi.nlm.nih.gov/2664879/).
- Sollevi et al. (1984). *Anesthesiology*. [Controlled hypotension with adenosine in cerebral aneurysm surgery](https://pubmed.ncbi.nlm.nih.gov/6486502/).
- Biaggioni et al. (1987). *Circ Res*. [Cardiovascular and respiratory effects of adenosine in conscious man](https://pubmed.ncbi.nlm.nih.gov/3677336/).
- Wilson et al. (1990). *Circulation*. [Effects of adenosine on human coronary arterial circulation](https://pubmed.ncbi.nlm.nih.gov/2225364/).
- Ogilby et al. (1992). *Circulation*. [Intravenous adenosine effects on coronary stenosis caliber, myocardial perfusion, and ischemia](https://pubmed.ncbi.nlm.nih.gov/1516201/).
- Takeishi et al. (1994). *Am Heart J*. [Adenosine-induced heterogeneous perfusion and ischemia in multivessel coronary artery disease](https://pubmed.ncbi.nlm.nih.gov/8172054/).
- Fullerton et al. (1996). *Chest*. [Adenosine as a selective pulmonary vasodilator in cardiac surgical patients](https://pubmed.ncbi.nlm.nih.gov/8549214/).
- Cushley et al. (1983). *Br J Clin Pharmacol*. [Inhaled adenosine and guanosine on airway resistance in normal and asthmatic subjects](https://pubmed.ncbi.nlm.nih.gov/6303374/).
- Burki et al. (2005). *J Appl Physiol*. [Intravenous adenosine and dyspnea in humans](https://pubmed.ncbi.nlm.nih.gov/15377651/).

## Heart and brain oxygen supply

- Gobel et al. (1978). *Circulation*. [Rate-pressure product and myocardial oxygen consumption in angina](https://pubmed.ncbi.nlm.nih.gov/624164/).
- Wilson et al. (1987). *Circulation*. [Coronary lesion geometry and flow reserve](https://pubmed.ncbi.nlm.nih.gov/3829334/).
- Aarnoudse et al. (2004). *Circulation*. [Epicardial stenosis severity and invariance of minimal microcirculatory resistance](https://pubmed.ncbi.nlm.nih.gov/15466646/).
- Arthurs et al. (2016). *Am J Physiol Heart Circ Physiol*. [Coronary blood-flow control and myocardial oxygen balance](https://pubmed.ncbi.nlm.nih.gov/26945076/).
- Harasawa et al. (1992). *Circ Res*. [Basal metabolism and unloaded myocardial oxygen consumption](https://pubmed.ncbi.nlm.nih.gov/1628397/).
- Chitwood et al. (1979). *Ann Surg*. [Hypothermia, myocardial oxygen consumption, and coronary blood flow in potassium-arrested canine hearts](https://pubmed.ncbi.nlm.nih.gov/464672/).
- Buckberg and Hottenrott (1975). *Ann Thorac Surg*. [Ventricular fibrillation effects on myocardial flow, distribution, and performance](https://pubmed.ncbi.nlm.nih.gov/803060/).
- Hottenrott et al. (1974). *J Thorac Cardiovasc Surg*. [Mechanisms of myocardial ischemia during ventricular fibrillation](https://pubmed.ncbi.nlm.nih.gov/4278292/).
- Bellamy (1978). *Circ Res*. [Diastolic coronary artery pressure-flow relations in dogs](https://pubmed.ncbi.nlm.nih.gov/657462/).
- Klocke et al. (1981). *J Clin Invest*. [Canine coronary zero-flow pressures during prolonged diastoles before and during maximum vasodilation](https://pubmed.ncbi.nlm.nih.gov/7287909/).
- Jeremy et al. (1986). *Cardiovasc Res*. [Diastolic ventricular pressure and the coronary pressure-flow relation](https://pubmed.ncbi.nlm.nih.gov/3802128/).
- Nanto et al. (2001). *Jpn Circ J*. [Coronary zero-flow pressure in humans](https://pubmed.ncbi.nlm.nih.gov/11548878/).
- Heyndrickx et al. (1975). *J Clin Invest*. [Post-ischemic regional myocardial stunning after brief coronary occlusion in conscious dogs](https://pubmed.ncbi.nlm.nih.gov/1159098/).
- Nebout et al. (2013). *Ann Fr Anesth Reanim*. [BIS for early detection of cerebral hypoperfusion](https://pubmed.ncbi.nlm.nih.gov/23953319/).
- Astrup et al. (1981). *Stroke*. [Cerebral ischemia thresholds and the ischemic penumbra](https://pubmed.ncbi.nlm.nih.gov/6272455/).
- Jones et al. (1981). *J Neurosurg*. [Thresholds of focal cerebral ischemia in awake monkeys](https://pubmed.ncbi.nlm.nih.gov/7241187/).
- Jørgensen and Malchow-Møller (1981). *Resuscitation*. [Postanoxic EEG and neurological recovery (Part I)](https://pubmed.ncbi.nlm.nih.gov/6454948/) and [persistent postanoxic coma (Part II)](https://pubmed.ncbi.nlm.nih.gov/7255953/).
- Hofmeijer et al. (2015). *Neurology*. [Early EEG and outcome prediction in postanoxic coma](https://pubmed.ncbi.nlm.nih.gov/26070341/).
- O'Keefe et al. (2025). *Resuscitation*. [Time to bystander CPR and neurological survival in witnessed out-of-hospital cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/40015622/).
- Vaghadia (1986). *Anesthesiology*. [Atropine resistance in brain-dead organ donors](https://pubmed.ncbi.nlm.nih.gov/3789457/).
- Hüttemann et al. (2000). *Intensive Care Med*. [Negative atropine test and posterior-fossa circulatory arrest in brain death](https://pubmed.ncbi.nlm.nih.gov/10872134/).
- Conci et al. (2001). *J Neurol Neurosurg Psychiatry*. [Loss of baroreflex sensitivity and blood pressure variability after brain death](https://pubmed.ncbi.nlm.nih.gov/11606674/).
- Wetzel et al. (1985). *Anesth Analg*. [Hemodynamic responses to surgical incision in brain-dead organ donors](https://pubmed.ncbi.nlm.nih.gov/3882020/).
- Pennefather et al. (1993). *Anaesthesia*. [Hemodynamic and catecholamine responses during organ retrieval in brain-dead donors](https://pubmed.ncbi.nlm.nih.gov/8285321/).
- Pennefather et al. (1995). *Transplantation*. [Low-dose arginine vasopressin hemodynamics in brain-dead organ donors](https://pubmed.ncbi.nlm.nih.gov/7839429/).
- Meyfroidt et al. (2019). *Intensive Care Med*. [Management of the brain-dead donor in the ICU](https://pubmed.ncbi.nlm.nih.gov/30741327/).
- de Vries et al. (1998). *Anesth Analg*. [Cerebral oxygen uptake and EEG during defibrillation threshold testing](https://pubmed.ncbi.nlm.nih.gov/9661538/).
- Brian (1998). *Anesthesiology*. [CO₂ and the cerebral circulation](https://pubmed.ncbi.nlm.nih.gov/9605698/).
- Battisti-Charbonney et al. (2011). *J Physiol*. [Cerebrovascular response to CO₂ in humans](https://pubmed.ncbi.nlm.nih.gov/21521758/).
- Willie et al. (2015). *J Cereb Blood Flow Metab*. [Brain blood flow and oxygen delivery in breath-hold divers](https://pubmed.ncbi.nlm.nih.gov/25370857/).
- Kaisti et al. (2003). *Anesthesiology*. [Regional cerebral blood flow and oxygen consumption under sevoflurane and propofol](https://pubmed.ncbi.nlm.nih.gov/12960544/).
- McCullough et al. (1999). *Ann Thorac Surg*. [Cerebral metabolic suppression during hypothermic circulatory arrest in adults](https://pubmed.ncbi.nlm.nih.gov/10391334/).
- Westlake et al. (1955). *Q J Med*. [CO₂ narcosis in emphysema](https://pubmed.ncbi.nlm.nih.gov/14395425/).
- Sieker and Hickam (1956). *Medicine (Baltimore)*. [Clinical syndrome of CO₂ intoxication](https://pubmed.ncbi.nlm.nih.gov/13407339/).
- Turnbull et al. (2008). *Anaesthesia*. [End-tidal CO₂ and BIS](https://pubmed.ncbi.nlm.nih.gov/18412642/).

## Cardiac arrest and resuscitation

- Koster et al. (2008). *Resuscitation*. [Recurrent VF during advanced life support](https://pubmed.ncbi.nlm.nih.gov/18556106/).
- van Alem et al. (2003). *Resuscitation*. [VF recurrence and patient outcome](https://pubmed.ncbi.nlm.nih.gov/14625108/).
- Stiell et al. (2007). *Circulation*. [Fixed versus escalating biphasic energy in cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/17353443/).
- Pierce et al. (2015). *Resuscitation*. [Post-shock rhythms and pulselessness in cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/25597505/).
- Dhanani et al. (2021). *N Engl J Med*. [Resumption of cardiac activity after withdrawal of life-sustaining measures](https://pubmed.ncbi.nlm.nih.gov/33503343/).
- Somberg et al. (2002). *Am J Cardiol*. [IV lidocaine versus amiodarone for incessant VT](https://pubmed.ncbi.nlm.nih.gov/12372573/).
- Scheinman et al. (1995). *Circulation*. [Dose-ranging IV amiodarone in life-threatening ventricular tachyarrhythmias](https://pubmed.ncbi.nlm.nih.gov/7586313/).
- Kudenchuk et al. (2016). *N Engl J Med*. [Amiodarone, lidocaine, or placebo in cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/27043165/).
- Salcido et al. (2018). *Resuscitation*. [Antiarrhythmic administration and rearrest in ALPS](https://pubmed.ncbi.nlm.nih.gov/29803703/).
- Nordrehaug (1985). *Am J Cardiol*. [Malignant ventricular arrhythmia and serum potassium in acute myocardial infarction](https://pubmed.ncbi.nlm.nih.gov/4036815/).
- Goyal et al. (2012). *JAMA*. [Serum potassium levels and mortality in acute myocardial infarction](https://pubmed.ncbi.nlm.nih.gov/22235086/).
- Clark et al. (1997). *J Am Coll Cardiol*. [Atrial fibrillation and cardiac output](https://pubmed.ncbi.nlm.nih.gov/9316536/).
- Hardman et al. (1998). *Cardiovasc Res*. [Atrial fibrillation and stroke volume](https://pubmed.ncbi.nlm.nih.gov/9683909/).
- Kerr et al. (1998). *Am J Cardiol*. [Stroke-volume variability in atrial fibrillation](https://pubmed.ncbi.nlm.nih.gov/9874054/).
- Corino et al. (2015). *J Cardiovasc Electrophysiol*. [R-R variability in atrial fibrillation](https://pubmed.ncbi.nlm.nih.gov/25367150/).
- Hogue et al. (1996). *Anesthesiology*. [Post-induction bradycardia and atrial pacing](https://pubmed.ncbi.nlm.nih.gov/8694384/).
- Zoll et al. (1985). *Circulation*. [External noninvasive temporary cardiac pacing clinical trials](https://pubmed.ncbi.nlm.nih.gov/3886190/).
- Hughes et al. (1975). *J Thorac Cardiovasc Surg*. [Metabolic acidosis and alkalosis effects on myocardial pacing threshold](https://pubmed.ncbi.nlm.nih.gov/1127972/).
- Greenberg et al. (1979). *Am Heart J*. [Role of atrial systole in left ventricular stroke volume across filling pressures](https://pubmed.ncbi.nlm.nih.gov/495426/).
- Kudlicka et al. (2015). *J Transl Med*. [Ventricular effective refractory period during mild hypothermia in swine](https://pubmed.ncbi.nlm.nih.gov/25886318/).
- Dietrichs et al. (2020). *Cardiovasc Res*. [Hypothermia effects on action potential duration and electrophysiology in rabbit hearts](https://pubmed.ncbi.nlm.nih.gov/32031595/).
- Reade (2007). *Anaesthesia*. [Temporary epicardial pacing after cardiac surgery (Part 1)](https://pubmed.ncbi.nlm.nih.gov/17300304/) and [Part 2](https://pubmed.ncbi.nlm.nih.gov/17381573/).
- Crossley et al. (2011). *Heart Rhythm*. [HRS/ASA expert consensus statement on perioperative management of cardiac implantable electronic devices](https://pubmed.ncbi.nlm.nih.gov/21722856/).
- Mittal et al. (1999). *J Am Coll Cardiol*. [Rectilinear biphasic versus monophasic waveform defibrillation of ventricular fibrillation](https://pubmed.ncbi.nlm.nih.gov/10551711/).
- Mittal et al. (2000). *Circulation*. [Rectilinear biphasic versus monophasic cardioversion of atrial fibrillation](https://pubmed.ncbi.nlm.nih.gov/10725288/).
- Glover et al. (2008). *Heart*. [Biphasic escalating shock energy for atrial fibrillation cardioversion](https://pubmed.ncbi.nlm.nih.gov/17591649/).
- Stec et al. (2011). *Cardiol J*. [Biphasic energy requirements for cardioversion of supraventricular tachycardias](https://pubmed.ncbi.nlm.nih.gov/21305483/).
- Schmidt et al. (2020). *Eur Heart J*. [Maximum-fixed versus escalating-energy biphasic cardioversion of atrial fibrillation](https://pubmed.ncbi.nlm.nih.gov/31504412/).
- Gallagher et al. (2008). *Int J Cardiol*. [Shock-energy dependence of arrhythmic complications during external cardioversion](https://pubmed.ncbi.nlm.nih.gov/17395302/).
- Feneley et al. (1988). *Circulation*. [Influence of compression rate on initial success of resuscitation in dogs](https://pubmed.ncbi.nlm.nih.gov/3335070/).
- Yannopoulos et al. (2005). *Resuscitation*. [Incomplete chest wall decompression impairs hemodynamics and perfusion during CPR](https://pubmed.ncbi.nlm.nih.gov/15733767/).
- Zuercher et al. (2010). *Crit Care Med*. [Leaning during chest compressions impairs cardiac output and myocardial blood flow](https://pubmed.ncbi.nlm.nih.gov/20081529/).
- Sheak et al. (2015). *Resuscitation*. [Quantitative relationship between end-tidal CO₂ and CPR quality during cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/25643651/).
- Mort (2004a). *J Clin Anesth*. [Hypoxemia and intubation-related cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/15590254/).
- Weisfeldt and Becker (2002). *JAMA*. [Three-phase time-sensitive model of resuscitation after cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/12479769/).
- Paradis et al. (1990). *JAMA*. [Coronary perfusion pressure and return of spontaneous circulation in human CPR](https://pubmed.ncbi.nlm.nih.gov/2386557/).
- Paradis et al. (1992). *Chest*. [Aortic pressure and pseudo-electromechanical dissociation during human cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/1729058/).
- Paradis et al. (2012). *Resuscitation*. [Coronary perfusion pressure during synchronized versus diastolic chest compression in porcine pseudo-EMD](https://pubmed.ncbi.nlm.nih.gov/22366351/).
- Xu et al. (2016). *PLoS One*. [Chest compression effects on circulation during peri-cardiac arrest in swine](https://pubmed.ncbi.nlm.nih.gov/27168071/).
- Marill et al. (2026). *Prehosp Emerg Care*. [Synchronized versus unsynchronized chest compressions in a porcine pseudo-PEA model](https://pubmed.ncbi.nlm.nih.gov/39919220/).
- Meaney et al. (2013). *Circulation*. [CPR quality](https://pubmed.ncbi.nlm.nih.gov/23801105/).
- Michael et al. (1984). *Circulation*. [Epinephrine augmentation of cerebral and myocardial perfusion during CPR](https://pubmed.ncbi.nlm.nih.gov/6697465/).
- Emerman et al. (1988). *Crit Care Med*. [Injection site and circulation times during canine cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/3273155/).
- Cantineau et al. (1994b). *Am J Emerg Med*. [Epinephrine and end-tidal CO₂ during prehospital CPR](https://pubmed.ncbi.nlm.nih.gov/8179728/).
- Kim et al. (2025). *Resuscitation*. [Real-time arterial pressure responses to epinephrine during CPR](https://pubmed.ncbi.nlm.nih.gov/40250548/).
- Deakin et al. (2007). *Resuscitation*. [Passive ventilation during compression-only CPR](https://pubmed.ncbi.nlm.nih.gov/17507138/).
- Cordioli et al. (2016). *J Appl Physiol*. [Ventilation strategies and lung volume during chest compressions](https://pubmed.ncbi.nlm.nih.gov/26586906/).
- Duchatelet et al. (2018). *Resuscitation*. [Reversed airflow from chest compressions during ventilation](https://pubmed.ncbi.nlm.nih.gov/29604395/).
- Grieco et al. (2019a). *Am J Respir Crit Care Med*. [Intrathoracic airway closure, CO₂ oscillations, and ventilation during CPR](https://pubmed.ncbi.nlm.nih.gov/30257100/).
- Neumamm et al. (2021). *Am J Emerg Med*. [Mechanical ventilation modes and triggering during simulated CPR](https://pubmed.ncbi.nlm.nih.gov/34265507/).
- Orlob et al. (2021). *Scand J Trauma Resusc Emerg Med*. [Mechanical ventilation reliability and net tidal volume during continuous chest compressions](https://pubmed.ncbi.nlm.nih.gov/34321068/).
- Lesimple et al. (2022). *Crit Care*. [Capnogram patterns of airway closure and thoracic distension during CPR](https://pubmed.ncbi.nlm.nih.gov/36151559/).
- Leturiondo et al. (2018). *Resuscitation*. [Chest compression artifact and capnogram-based ventilation detection during CPR](https://pubmed.ncbi.nlm.nih.gov/29246741/).
- Aufderheide et al. (2004). *Circulation*. [Hyperventilation-induced hypotension during cardiopulmonary resuscitation](https://pubmed.ncbi.nlm.nih.gov/15066941/).
- Tan et al. (2017). *PLoS One*. [Ventilator inspiratory triggering and hyperventilation during porcine CPR](https://pubmed.ncbi.nlm.nih.gov/28187154/).
- Ido et al. (1982). *Anesth Analg*. [Positive end-expiratory pressure and carotid blood flow during closed-chest CPR in dogs](https://pubmed.ncbi.nlm.nih.gov/7046513/).
- Voelckel et al. (2001). *Anesth Analg*. [Positive end-expiratory pressure during active compression-decompression CPR in pigs](https://pubmed.ncbi.nlm.nih.gov/11273935/).
- Kleinsasser et al. (2002). *Circulation*. [Decompression-triggered positive-pressure ventilation versus CPAP and IPPV during porcine CPR](https://pubmed.ncbi.nlm.nih.gov/12119256/).
- Speer et al. (2017). *Adv Ther*. [Manual chest compression effects on ventilator triggering and airway pressure in a resuscitation manikin](https://pubmed.ncbi.nlm.nih.gov/28983829/).
- Park et al. (1994). *Pacing Clin Electrophysiol*. [Systolic arterial pressure recovery after ventricular fibrillation in humans](https://pubmed.ncbi.nlm.nih.gov/7521035/).
- Tokano et al. (1998). *J Cardiovasc Electrophysiol*. [Ventricular shock strength and cardiac hemodynamics](https://pubmed.ncbi.nlm.nih.gov/9727657/).
- Laurent et al. (2002). *J Am Coll Cardiol*. [Reversible myocardial dysfunction in survivors of out-of-hospital cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/12505221/).
- ZOLL (2023). [R Series operator's guide](https://www.zoll.com/-/media/product-materials/product-manuals/r-series/05/9650-0912-05-sf_r.ashx).

## Local anesthetic toxicity and methemoglobinemia

- Foldes et al. (1960). *J Am Med Assoc*. [Intravenous local anesthetic toxicity in man](https://pubmed.ncbi.nlm.nih.gov/13823696/).
- Jorfeldt et al. (1968). *Acta Anaesthesiol Scand*. [Central circulation and respiration during local anesthetic infusion](https://pubmed.ncbi.nlm.nih.gov/4896937/).
- Armstrong et al. (1988). *Ther Drug Monit*. [Clinical response and plasma concentrations after lidocaine overdose](https://pubmed.ncbi.nlm.nih.gov/3201537/).
- Knudsen et al. (1997). *Br J Anaesth*. [Central nervous and cardiovascular effects of IV ropivacaine and bupivacaine in volunteers](https://pubmed.ncbi.nlm.nih.gov/9175963/).
- Clarkson and Hondeghem (1985). *Anesthesiology*. [Fast block and slow diastolic recovery of cardiac sodium channels by bupivacaine](https://pubmed.ncbi.nlm.nih.gov/2580463/).
- Feldman et al. (1989). *Anesth Analg*. [Comparative systemic toxicity of IV ropivacaine, bupivacaine, and lidocaine in conscious dogs](https://pubmed.ncbi.nlm.nih.gov/2511782/).
- Reiz et al. (1989). *Acta Anaesthesiol Scand*. [Intracoronary cardiotoxicity of S-ropivacaine, bupivacaine, and lidocaine in pigs](https://pubmed.ncbi.nlm.nih.gov/2922986/).
- Morishima et al. (1985). *Anesthesiology*. [Bupivacaine toxicity in pregnant and nonpregnant ewes](https://pubmed.ncbi.nlm.nih.gov/4025863/).
- Santos et al. (1995). *Anesthesiology*. [Blinded comparison of ropivacaine and bupivacaine toxicity in pregnant and nonpregnant ewes](https://pubmed.ncbi.nlm.nih.gov/7879941/).
- Wulf et al. (1991). *Acta Anaesthesiol Scand*. [Plasma protein binding and unbound fraction of bupivacaine in term pregnancy](https://pubmed.ncbi.nlm.nih.gov/2024561/).
- Routledge et al. (1980). *Clin Pharmacol Ther*. [Lidocaine plasma protein binding](https://pubmed.ncbi.nlm.nih.gov/7357791/).
- McNamara et al. (1981). *Anesth Analg*. [Human serum protein binding and pH effects on lidocaine free fraction](https://pubmed.ncbi.nlm.nih.gov/6165258/).
- Denson et al. (1984). *Clin Pharmacol Ther*. [Alpha-1-acid glycoprotein and albumin binding of bupivacaine in human serum](https://pubmed.ncbi.nlm.nih.gov/6697648/).
- Coyle et al. (1984). *Anesthesiology*. [Lactic acidemia and concentration-dependent human serum binding of bupivacaine](https://pubmed.ncbi.nlm.nih.gov/6431850/).
- Mazoit et al. (1996). *J Pharmacol Exp Ther*. [Bupivacaine binding to human serum, albumin, and alpha-1-acid glycoprotein](https://pubmed.ncbi.nlm.nih.gov/8558418/).
- Taheri et al. (2003). *J Pharmacol Exp Ther*. [Hydrophobic and ionization determinants of local anesthetic binding to human alpha-1-acid glycoprotein](https://pubmed.ncbi.nlm.nih.gov/12490577/).
- Mazoit et al. (2009). *Anesthesiology*. [In vitro binding of bupivacaine, levobupivacaine, and ropivacaine to lipid emulsions and pH effects](https://pubmed.ncbi.nlm.nih.gov/19194164/).
- Ruan et al. (2012). *Anesthesiology*. [Whole-serum local anesthetic lipid extraction at normal and acidemic pH](https://pubmed.ncbi.nlm.nih.gov/22273855/).
- Weinberg et al. (2006). *Reg Anesth Pain Med*. [Lipid infusion accelerates bupivacaine removal and recovery in isolated rat hearts](https://pubmed.ncbi.nlm.nih.gov/16857549/).
- Zausig et al. (2009). *Anesth Analg*. [Lipid emulsion recovery after bupivacaine, ropivacaine, and mepivacaine arrest in isolated rat hearts](https://pubmed.ncbi.nlm.nih.gov/19762764/).
- Litonius et al. (2012a). *Anaesthesia*. [Effect of intravenous lipid emulsion on bupivacaine plasma concentrations in volunteers](https://pubmed.ncbi.nlm.nih.gov/22352703/).
- Litonius et al. (2012b). *Anesth Analg*. [Intravenous lipid emulsion hemodynamics and plasma bupivacaine distribution in pigs](https://pubmed.ncbi.nlm.nih.gov/22025489/).
- Heinonen et al. (2015). *Basic Clin Pharmacol Toxicol*. [Lipid emulsion and lidocaine toxicity in volunteers](https://pubmed.ncbi.nlm.nih.gov/25207682/).
- Heinonen et al. (2017). *Hum Exp Toxicol*. [Intravenous lipid emulsion vascular recovery and myocardial mitochondrial respiration in porcine bupivacaine toxicity](https://pubmed.ncbi.nlm.nih.gov/27222493/).
- Dureau et al. (2016). *Anesthesiology*. [Intralipid effects on tolerated doses and peak concentrations of ropivacaine and levobupivacaine in volunteers](https://pubmed.ncbi.nlm.nih.gov/27404223/).
- Kuo and Akpa (2013). *Anesthesiology*. [Human PBPK modeling of lipid emulsion partitioning in bupivacaine overdose](https://pubmed.ncbi.nlm.nih.gov/23459217/).
- French et al. (2011). *Clin Toxicol (Phila)*. [Partition constant and volume of distribution as predictors of lipid rescue efficacy](https://pubmed.ncbi.nlm.nih.gov/21981684/).
- Fettiplace et al. (2014). *Anesthesiology*. [Cardiotonic effect of lipid emulsion in cardiac toxicity](https://pubmed.ncbi.nlm.nih.gov/24496123/).
- Hiller et al. (2009). *Anesthesiology*. [Epinephrine threshold effect during lipid resuscitation from bupivacaine overdose](https://pubmed.ncbi.nlm.nih.gov/19704251/).
- Di Gregorio et al. (2009). *Crit Care Med*. [Lipid emulsion versus vasopressin and epinephrine in rat bupivacaine cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/19237909/).
- Zaballos et al. (2019). *Anesth Analg*. [Sodium bicarbonate versus lipid emulsion for bupivacaine cardiotoxicity in swine](https://pubmed.ncbi.nlm.nih.gov/31210652/).
- Neal et al. (2018). *Reg Anesth Pain Med*. [Third ASRA practice advisory on local anesthetic systemic toxicity](https://pubmed.ncbi.nlm.nih.gov/29356773/).
- Neal et al. (2021). *Reg Anesth Pain Med*. [ASRA 2020 LAST checklist](https://pubmed.ncbi.nlm.nih.gov/33148630/).
- Gitman and Barrington (2018). *Reg Anesth Pain Med*. [Review of recent LAST case reports and clinical registries](https://pubmed.ncbi.nlm.nih.gov/29303925/).
- Guay (2009). *Anesth Analg*. [Local anesthetic-related methemoglobinemia and methylene blue therapy](https://pubmed.ncbi.nlm.nih.gov/19224791/).
- Whitwam et al. (1979). *Anaesthesia*. [Modest methemoglobinemia after high-dose intravenous methylene blue in an adult](https://pubmed.ncbi.nlm.nih.gov/443515/).
- Goluboff and Wheaton (1961). *J Pediatr*. [High-dose methylene blue dye cyanosis and delayed hemolysis without methemoglobinemia in infants](https://pubmed.ncbi.nlm.nih.gov/13706758/).
- Clifton and Leikin (2003). *Am J Ther*. [Clinical pharmacology and dose-dependent toxicity of methylene blue](https://pubmed.ncbi.nlm.nih.gov/12845393/).
- Barker et al. (1989). *Anesthesiology*. [Effect of methemoglobinemia on two-wavelength pulse oximetry in dogs](https://pubmed.ncbi.nlm.nih.gov/2912291/).
- Kessler et al. (1986). *Anesthesiology*. [Spurious pulse oximeter desaturation with intravenous methylene blue](https://pubmed.ncbi.nlm.nih.gov/3767045/).
- Rong et al. (2019). *Anesth Analg*. [Rapid pulse oximetry drop after intraoperative methylene blue administration](https://pubmed.ncbi.nlm.nih.gov/31397700/).
- Peter et al. (2000). *Eur J Clin Pharmacol*. [Pharmacokinetics and organ distribution of intravenous and oral methylene blue](https://pubmed.ncbi.nlm.nih.gov/10952480/).
- Licker et al. (2008). *Anaesthesia*. [Effects of methylene blue on propofol requirement during anesthesia induction and surgery](https://pubmed.ncbi.nlm.nih.gov/18336484/).
- Kirov et al. (2001). *Crit Care Med*. [Infusion of methylene blue in human septic shock](https://pubmed.ncbi.nlm.nih.gov/11588440/).
- Gruetter et al. (1981). *Can J Physiol Pharmacol*. [Methylene blue inhibition of nitroglycerin relaxation and soluble guanylate cyclase in bovine coronary artery](https://pubmed.ncbi.nlm.nih.gov/6112057/).
- Lecker et al. (2012). *J Clin Invest*. [Tranexamic acid competitive glycine-receptor inhibition and reversal by general anesthetics](https://pubmed.ncbi.nlm.nih.gov/23187124/).

## Fluids

- Reid et al. (2003). *Clin Sci (Lond)*. [Urine after 2 L saline or Hartmann's](https://pubmed.ncbi.nlm.nih.gov/12519083/).
- Chowdhury et al. (2012). *Ann Surg*. [Renal perfusion and excretion after 2 L saline versus Plasma-Lyte 148](https://pubmed.ncbi.nlm.nih.gov/22580944/).
- Ewaldsson and Hahn (2001). *Br J Anaesth*. [Ringer's volume kinetics during spinal and general anesthesia induction](https://pubmed.ncbi.nlm.nih.gov/11517124/).
- Ewaldsson and Hahn (2005). *Anesthesiology*. [Acetated Ringer's kinetics during isoflurane or propofol anesthesia](https://pubmed.ncbi.nlm.nih.gov/16129968/).
- Hahn (1992). *Acta Anaesthesiol Scand*. [Hemoglobin dilution from epidural hypotension with and without fluid loading](https://pubmed.ncbi.nlm.nih.gov/1574972/).
- Damén et al. (2016). *Acta Anaesthesiol Scand*. [Pressure-dependent hematocrit and plasma volume changes during anesthesia](https://pubmed.ncbi.nlm.nih.gov/26792419/).
- Damén et al. (2021). *Acta Anaesthesiol Scand*. [MAP targets, plasma volume, ANP, and endothelial glycocalyx during induction](https://pubmed.ncbi.nlm.nih.gov/32965691/).
- Kaneko et al. (2020). *Acta Anaesthesiol Scand*. [Anesthesia-induced hypotension, phenylephrine, and HES plasma expansion](https://pubmed.ncbi.nlm.nih.gov/31950482/).
- Dull and Hahn (2021). *J Trauma Acute Care Surg*. [Transcapillary refill physiology underlying fluid reabsorption](https://pubmed.ncbi.nlm.nih.gov/33491937/).
- Hahn (2017). *Anesth Analg*. [Arterial pressure, age, and crystalloid elimination](https://pubmed.ncbi.nlm.nih.gov/28452823/).
- Hahn (2021). *Perioper Med (Lond)*. [Crystalloid distribution during anesthesia-induced hypotension](https://pubmed.ncbi.nlm.nih.gov/34629113/).
- Drobin and Hahn (1999). *Anesthesiology*. [Volume kinetics of Ringer's solution in hypovolemic volunteers](https://pubmed.ncbi.nlm.nih.gov/9915316/).
- Vane et al. (2004). *Anesthesiology*. [Crystalloid volume kinetics during adrenergic stimulation](https://pubmed.ncbi.nlm.nih.gov/15505449/).
- Li et al. (2012). *Crit Care*. [Diuretic effects of esmolol and phenylephrine during intravenous anesthesia](https://pubmed.ncbi.nlm.nih.gov/22289281/).
- Philbin and Coggins (1978). *Anesthesiology*. [Antidiuretic hormone during anesthesia and cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/686433/).
- Scheingraber et al. (1999). *Anesthesiology*. [Hyperchloremic acidosis after rapid saline infusion](https://pubmed.ncbi.nlm.nih.gov/10319771/).
- Hadimioglu et al. (2008). *Anesth Analg*. [Crystalloid solutions and acid-base balance during kidney transplantation](https://pubmed.ncbi.nlm.nih.gov/18635497/).
- Davies et al. (2011). *Crit Care*. [Plasma acetate and gluconate profiles during Plasma-Lyte 148 cardiopulmonary bypass priming](https://pubmed.ncbi.nlm.nih.gov/21235742/).
- Weinberg et al. (2015). *Minerva Anestesiol*. [Plasma-Lyte 148 versus Hartmann's solution during major liver resection](https://pubmed.ncbi.nlm.nih.gov/25407026/).
- Weinberg et al. (2018). *Perfusion*. [Plasma-Lyte 148 versus Hartmann's solution for cardiopulmonary bypass pump prime](https://pubmed.ncbi.nlm.nih.gov/29144182/).
- Liskaser et al. (2000). *Anesthesiology*. [Cardiopulmonary bypass pump prime and strong-ion acidosis](https://pubmed.ncbi.nlm.nih.gov/11046201/).
- Liskaser et al. (2009). *Anaesth Intensive Care*. [Serial strong-ion-difference and base-excess equilibration after chloride or lactated CPB prime](https://pubmed.ncbi.nlm.nih.gov/19775041/).
- Chaussard et al. (2020). *J Appl Physiol*. [Ringer's lactate versus Plasma-Lyte resuscitation in critically ill burn patients](https://pubmed.ncbi.nlm.nih.gov/32027547/).
- Kveim and Nesbakken (1979). *Scand J Clin Lab Invest*. [Exogenous acetate utilization during canine hemorrhagic shock](https://pubmed.ncbi.nlm.nih.gov/43582/).
- Kahn et al. (1979). *Anesth Analg*. [Ionized calcium, citrate, and pH during massive transfusion](https://pubmed.ncbi.nlm.nih.gov/36816/).
- Kramer et al. (2003). *Crit Care Med*. [Citrate PK in critically ill patients](https://pubmed.ncbi.nlm.nih.gov/14530750/).
- Ludbrook and Wynn (1958). *Br Med J*. [Citrate intoxication during hypothermia](https://pubmed.ncbi.nlm.nih.gov/13572825/).
- Rabcuka et al. (2025). *Transfusion*. [Acid-base and metabolite changes in stored red cell concentrates](https://pubmed.ncbi.nlm.nih.gov/41122829/).
- Ewalenko et al. (1986). *Crit Care Med*. [Electrolyte, acid-base, and protein composition of fresh frozen plasma](https://pubmed.ncbi.nlm.nih.gov/3943320/).
- Dzik and Kirkley (1988). *Transfus Med Rev*. [Citrate toxicity during massive blood transfusion](https://pubmed.ncbi.nlm.nih.gov/2980082/).
- Giancarelli et al. (2016). *J Surg Res*. [Hypocalcemia in trauma patients receiving massive transfusion](https://pubmed.ncbi.nlm.nih.gov/27083965/).
- Byerly et al. (2020). *World J Surg*. [Transfusion-related hypocalcemia after trauma](https://pubmed.ncbi.nlm.nih.gov/32734451/).
- Thode et al. (1983). *Scand J Clin Lab Invest Suppl*. [Relation between pH and ionized calcium in vitro and in vivo](https://pubmed.ncbi.nlm.nih.gov/6578581/).
- Bolan et al. (2001). *Transfusion*. [Citrate, ionized calcium, and PTH during plateletpheresis](https://pubmed.ncbi.nlm.nih.gov/11552076/).
- Ansari et al. (2025). *Anesthesiology*. [IV calcium PK during cesarean delivery](https://pubmed.ncbi.nlm.nih.gov/39361822/).
- Denlinger et al. (1975). *Anesthesiology*. [Cardiovascular responses to IV calcium during halothane anesthesia](https://pubmed.ncbi.nlm.nih.gov/1119707/).
- Lang et al. (1988). *Ann Intern Med*. [Left ventricular contractility and blood ionized calcium](https://pubmed.ncbi.nlm.nih.gov/3248127/).
- González et al. (2018). *Kidney Int Rep*. [Secondary response to chronic respiratory acidosis](https://pubmed.ncbi.nlm.nih.gov/30197983/).
- Krapf et al. (1991). *N Engl J Med*. [Renal response to chronic respiratory alkalosis](https://pubmed.ncbi.nlm.nih.gov/1902283/).
- Waki et al. (1991). *Am J Physiol*. [Extracellular and intracellular fluid distribution in obesity](https://pubmed.ncbi.nlm.nih.gov/1872382/).
- Adrogué and Madias (1981). *Am J Med*. [Plasma potassium changes during acute acid-base disturbances](https://pubmed.ncbi.nlm.nih.gov/7025622/).
- Orringer et al. (1977). *N Engl J Med*. [Lactic acidosis and plasma potassium after generalized seizures](https://pubmed.ncbi.nlm.nih.gov/19702/).
- Oster et al. (1978). *Am J Physiol*. [Blood pH and potassium changes during mineral versus organic metabolic acidosis in dogs](https://pubmed.ncbi.nlm.nih.gov/29495/).
- Allon et al. (1993). *Am J Med*. [Extrarenal disposal of an acute potassium load in end-stage renal disease](https://pubmed.ncbi.nlm.nih.gov/8498392/).
- Allon and Shanklin (1991). *Kidney Int*. [Adrenergic modulation of extrarenal potassium disposal in end-stage renal disease](https://pubmed.ncbi.nlm.nih.gov/1662320/).
- Lipworth et al. (1989). *Br J Clin Pharmacol*. [Beta-adrenoceptor blockade of inhaled salbutamol hypokalemic and chronotropic effects](https://pubmed.ncbi.nlm.nih.gov/2558701/).
- Smith et al. (2008). *Anesth Analg*. [Intraoperative hyperkalemic cardiac arrest during red blood cell transfusion](https://pubmed.ncbi.nlm.nih.gov/18349174/).
- Koht et al. (1983). *Intensive Care Med*. [Serum potassium decline during prolonged hypothermia and rewarming rebound](https://pubmed.ncbi.nlm.nih.gov/6619395/).
- Mirzoyev et al. (2010). *Resuscitation*. [Hypokalemia during therapeutic hypothermia cooling and arrhythmia risk](https://pubmed.ncbi.nlm.nih.gov/20828913/).
- Langdon and Kingsley (1964). *J Clin Pathol*. [Serum and urinary potassium changes during profound hypothermia in humans](https://pubmed.ncbi.nlm.nih.gov/14159454/).
- Sjöstrand et al. (2001). *Br J Anaesth*. [Volume kinetics of intravenous glucose solutions](https://pubmed.ncbi.nlm.nih.gov/11878683/).
- Sjöstrand and Hahn (2004). *Br J Anaesth*. [Volume kinetics of 2.5% glucose during laparoscopic surgery](https://pubmed.ncbi.nlm.nih.gov/14977794/).
- Hillier et al. (1999). *Am J Med*. [Experimental hyperglycemia correction factor for serum sodium](https://pubmed.ncbi.nlm.nih.gov/10225241/).
- Singer et al. (1955). *Medicine (Baltimore)*. [Acid-base balance and distribution after intravenous sodium bicarbonate](https://pubmed.ncbi.nlm.nih.gov/14355369/).
- Cooper et al. (1990). *Ann Intern Med*. [Bicarbonate does not improve hemodynamics in critically ill patients with lactic acidosis](https://pubmed.ncbi.nlm.nih.gov/2156475/).
- Mark et al. (1993). *Crit Care Med*. [Intraoperative acid-base and hemodynamic effects of intravenous sodium bicarbonate](https://pubmed.ncbi.nlm.nih.gov/8386997/).
- Kaplan et al. (1975). *Anesthesiology*. [Cardiovascular effects of sodium bicarbonate during halothane anesthesia](https://pubmed.ncbi.nlm.nih.gov/236705/).
- Huseby and Gumprecht (1981). *Chest*. [Hemodynamic effects of rapid bolus hypertonic sodium bicarbonate in dogs](https://pubmed.ncbi.nlm.nih.gov/7226933/).
- Blumberg et al. (1988). *Am J Med*. [Effects of antihyperkalemic therapies including sodium bicarbonate in renal failure](https://pubmed.ncbi.nlm.nih.gov/3052050/).
- Lu and Nightingale (2000). *Clin Pharmacokinet*. [Magnesium sulfate PK and toxicity thresholds in preeclampsia](https://pubmed.ncbi.nlm.nih.gov/10803454/).
- Brookfield et al. (2016). *Am J Obstet Gynecol*. [Population pharmacokinetics of magnesium sulfate in pregnant women with and without preeclampsia](https://pubmed.ncbi.nlm.nih.gov/26767791/).
- Du et al. (2019). *J Clin Pharmacol*. [Two-compartment population pharmacokinetics of magnesium sulfate in preeclampsia](https://pubmed.ncbi.nlm.nih.gov/30422321/).
- Hammarlund et al. (1984). *Eur J Clin Pharmacol*. [Pharmacokinetics of intravenous and oral furosemide in humans](https://pubmed.ncbi.nlm.nih.gov/6723758/).
- Hammarlund et al. (1985). *J Pharmacol Exp Ther*. [Acute tolerance to furosemide diuresis and PK/PD modeling in humans](https://pubmed.ncbi.nlm.nih.gov/3999028/).
- Van Wart et al. (2014). *Biopharm Drug Dispos*. [Population-based meta-analysis of furosemide pharmacokinetics](https://pubmed.ncbi.nlm.nih.gov/24151207/).
- Andreasen et al. (1983). *Br J Clin Pharmacol*. [Age dependence of furosemide pharmacokinetics](https://pubmed.ncbi.nlm.nih.gov/6626433/).
- Kerremans et al. (1983). *Clin Pharmacol Ther*. [Furosemide kinetics and dynamics in aged patients](https://pubmed.ncbi.nlm.nih.gov/6872412/).
- Mühlberg et al. (1986). *Arch Gerontol Geriatr*. [Pharmacokinetics and pharmacodynamics of furosemide in geriatric patients](https://pubmed.ncbi.nlm.nih.gov/3800492/).
- Beermann et al. (1977). *Clin Pharmacol Ther*. [Elimination of furosemide in healthy subjects and renal failure](https://pubmed.ncbi.nlm.nih.gov/872498/).
- Brater (1981). *Drugs*. [Pharmacological mechanisms of diuretic resistance](https://pubmed.ncbi.nlm.nih.gov/7032875/).
- Brater et al. (1986). *Clin Pharmacol Ther*. [Response to furosemide in chronic renal insufficiency](https://pubmed.ncbi.nlm.nih.gov/3731676/).
- Brater (1998). *N Engl J Med*. [Diuretic therapy](https://pubmed.ncbi.nlm.nih.gov/9691107/).
- Chawla et al. (2013). *Crit Care*. [Standardization of the furosemide stress test in acute kidney injury](https://pubmed.ncbi.nlm.nih.gov/24053972/).
- Dikshit et al. (1973). *N Engl J Med*. [Renal and extrarenal hemodynamic effects of furosemide after acute myocardial infarction](https://pubmed.ncbi.nlm.nih.gov/4697939/).
- Pickkers et al. (1997). *Circulation*. [Direct prostaglandin-mediated venodilator effects of furosemide in humans](https://pubmed.ncbi.nlm.nih.gov/9323071/).
- Jhund et al. (2000). *Br J Clin Pharmacol*. [Acute vascular effects of furosemide in heart failure](https://pubmed.ncbi.nlm.nih.gov/10886111/).
- Biddle and Yu (1979). *Am J Cardiol*. [Furosemide effects on hemodynamics and lung water in acute pulmonary edema](https://pubmed.ncbi.nlm.nih.gov/758775/).
- Baylis and De Beer (1981). *Eur J Clin Pharmacol*. [Plasma vasopressin and blood-volume responses to intravenous loop diuretics in humans](https://pubmed.ncbi.nlm.nih.gov/7286044/).
- Schuster et al. (1984). *Am J Med*. [Blood volume following furosemide-induced diuresis](https://pubmed.ncbi.nlm.nih.gov/6711572/).
- Perhonen et al. (2001). *Circulation*. [Plasma volume contraction and left ventricular performance after intravenous furosemide](https://pubmed.ncbi.nlm.nih.gov/11294802/).
- Marenzi et al. (2001). *J Am Coll Cardiol*. [Plasma refill rate and circulatory response during ultrafiltration in congestive heart failure](https://pubmed.ncbi.nlm.nih.gov/11583865/).
- Zdolsek et al. (2012). *Anesth Analg*. [Furosemide dehydration blood-volume partitioning and crystalloid volume kinetics](https://pubmed.ncbi.nlm.nih.gov/22763905/).
- Ogawa et al. (2013). *J Appl Physiol*. [Plasma volume contraction and CVP drop after intravenous furosemide](https://pubmed.ncbi.nlm.nih.gov/23195631/).
- Miller and Mullan (2014). *JACC Heart Fail*. [Intravascular and interstitial volume partitioning during decompensated heart failure diuresis](https://pubmed.ncbi.nlm.nih.gov/24952698/).
- Miller et al. (2021). *J Card Fail*. [Interstitial compartment decongestion with minimal plasma volume loss in acute heart failure](https://pubmed.ncbi.nlm.nih.gov/33347996/).
- Aronson (2022). *Front Cardiovasc Med*. [Interstitial compliance, Starling refill, and lymphatic drainage in heart failure](https://pubmed.ncbi.nlm.nih.gov/36061549/).
- Noddeland et al. (2025). *J Clin Monit Comput*. [Plasma and interstitial volume partitioning during isotonic furosemide hypovolemia in healthy adults](https://pubmed.ncbi.nlm.nih.gov/39630397/).
- Wickerts et al. (1991). *Acta Anaesthesiol Scand*. [Furosemide and PEEP acceleration of extravascular lung water clearance in canine hydrostatic pulmonary edema](https://pubmed.ncbi.nlm.nih.gov/1763601/).

## Glucose and insulin

- Sherwin et al. (1974). *J Clin Invest*. [Three-compartment model of insulin kinetics in humans](https://pubmed.ncbi.nlm.nih.gov/4856884/).
- Insel et al. (1975). *J Clin Invest*. [Kinetic analysis of insulin control of glucose metabolism](https://pubmed.ncbi.nlm.nih.gov/15959962/).
- Rizza et al. (1979). *J Clin Invest*. [Glucagon and catecholamines in human glucose counterregulation](https://pubmed.ncbi.nlm.nih.gov/36413/).
- Meyer et al. (1999). *Diabetes*. [Role of the human kidney in glucose counterregulation](https://pubmed.ncbi.nlm.nih.gov/10331396/).
- Woerle et al. (2003). *Diabetes*. [Renal compensation for impaired hepatic glucose release during hypoglycemia](https://pubmed.ncbi.nlm.nih.gov/12765948/).
- Rizza et al. (1981). *Am J Physiol*. [Insulin dose-response curves for glucose production and utilization](https://pubmed.ncbi.nlm.nih.gov/7018254/).
- Kolterman et al. (1981). *J Clin Invest*. [Hepatic and peripheral insulin resistance in type 2 diabetes](https://pubmed.ncbi.nlm.nih.gov/7287908/).
- Rabkin et al. (1970). *N Engl J Med*. [Renal uptake and excretion of insulin in renal disease](https://pubmed.ncbi.nlm.nih.gov/5409813/).
- Letiexhe et al. (1993). *J Clin Endocrinol Metab*. [Insulin secretion, clearance, and action in cirrhosis](https://pubmed.ncbi.nlm.nih.gov/8077319/).
- Polonsky et al. (1988). *J Clin Invest*. [Insulin secretion and clearance in lean and obese humans](https://pubmed.ncbi.nlm.nih.gov/3276729/).
- Catalano et al. (1991). *Am J Obstet Gynecol*. [Longitudinal insulin release and peripheral insulin resistance in normal human pregnancy](https://pubmed.ncbi.nlm.nih.gov/1750458/).
- Catalano et al. (1992). *Am J Obstet Gynecol*. [Longitudinal basal hepatic glucose production and clamp suppression in normal pregnancy](https://pubmed.ncbi.nlm.nih.gov/1415425/).
- Catalano et al. (1998). *Diabetes Care*. [Longitudinal pancreatic beta-cell function and insulin clearance across human pregnancy](https://pubmed.ncbi.nlm.nih.gov/9540023/).
- Porte et al. (1966). *J Clin Invest*. [Epinephrine suppression of insulin secretion in humans](https://pubmed.ncbi.nlm.nih.gov/5901508/).
- DeFronzo et al. (1980). *Am J Physiol*. [Graded insulin doses and splanchnic and peripheral potassium uptake](https://pubmed.ncbi.nlm.nih.gov/6990783/).
- Alvestrand et al. (1984). *Am J Physiol*. [Preserved insulin-mediated potassium uptake in chronic uremia](https://pubmed.ncbi.nlm.nih.gov/6364842/).
- Allon and Copkney (1990). *Kidney Int*. [Albuterol and insulin with dextrose for hyperkalemia in hemodialysis patients](https://pubmed.ncbi.nlm.nih.gov/2266671/).
- Chothia et al. (2014). *Nephron Physiol*. [Bolus glucose with or without insulin for hyperkalemia](https://pubmed.ncbi.nlm.nih.gov/24576893/).
- Moore and Woollard (2005). *Emerg Med J*. [Randomized trial of 10% versus 50% dextrose for prehospital hypoglycemia](https://pubmed.ncbi.nlm.nih.gov/15983093/).
- DeFronzo et al. (2013). *Diabetes Care*. [Renal glucose reabsorption and TmG in healthy and type 2 diabetic adults](https://pubmed.ncbi.nlm.nih.gov/23735727/).
- Mitrakou et al. (1991). *Am J Physiol*. [Hierarchy of glycemic thresholds for counterregulation, symptoms, and cerebral dysfunction](https://pubmed.ncbi.nlm.nih.gov/1987794/).
- Pramming et al. (1988). *Br Med J (Clin Res Ed)*. [Glycemic threshold for EEG slowing during hypoglycemia in type 1 diabetes](https://pubmed.ncbi.nlm.nih.gov/3128361/).
- Diltoer and Camu (1988). *Anesthesiology*. [Glucose homeostasis and insulin secretion during isoflurane anesthesia in humans](https://pubmed.ncbi.nlm.nih.gov/3288006/).
- Tanaka et al. (2005). *J Anesth*. [Impaired insulin secretion and glucose utilization under sevoflurane and isoflurane](https://pubmed.ncbi.nlm.nih.gov/16261463/).
- Cok et al. (2011). *Minerva Anestesiol*. [Glucose response during craniotomy under propofol-remifentanil versus isoflurane-remifentanil](https://pubmed.ncbi.nlm.nih.gov/21602751/).
- Schricker et al. (2001). *J Appl Physiol*. [Integrated protein and glucose metabolism during surgery under remifentanil anesthesia](https://pubmed.ncbi.nlm.nih.gov/11717214/).
- Lattermann et al. (2002). *Anesthesiology*. [Epidural blockade attenuation of perioperative endogenous glucose production](https://pubmed.ncbi.nlm.nih.gov/12151927/).
- Schricker et al. (2004). *JPEN J Parenter Enteral Nutr*. [Glucose metabolism during intravenous dextrose infusion and surgery](https://pubmed.ncbi.nlm.nih.gov/15141406/).
- Kuntschen et al. (1985). *J Thorac Cardiovasc Surg*. [Insulin and glucose metabolism during normothermic cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/3880848/).
- Kuntschen et al. (1986). *J Thorac Cardiovasc Surg*. [Glucose-insulin interactions during hypothermic versus normothermic cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/3512920/).
- Lehot et al. (1992). *Chest*. [Glucose and insulin homeostasis during hypothermic and normothermic CPB](https://pubmed.ncbi.nlm.nih.gov/1623737/).

## Respiratory control

- Bellemare and Grassino (1982). *J Appl Physiol Respir Environ Exerc Physiol*. [Pressure, duty cycle, and diaphragm endurance](https://pubmed.ncbi.nlm.nih.gov/7174413/).
- Aubier et al. (1981). *J Appl Physiol Respir Environ Exerc Physiol*. [High- and low-frequency diaphragmatic fatigue and recovery](https://pubmed.ncbi.nlm.nih.gov/7251445/).
- Laghi et al. (1995). *J Appl Physiol*. [Recovery from diaphragmatic fatigue over 24 hours](https://pubmed.ncbi.nlm.nih.gov/7592215/).
- Travaline et al. (1997). *Am J Respir Crit Care Med*. [Recovery of twitch and maximal transdiaphragmatic pressure after fatigue](https://pubmed.ncbi.nlm.nih.gov/9372676/).
- Rohrbach et al. (2003). *Eur J Appl Physiol*. [Repeat inspiratory endurance and twitch pressure after 15-minute rest](https://pubmed.ncbi.nlm.nih.gov/12827367/).
- Peterson et al. (1981). *Am Rev Respir Dis*. [Aging and ventilatory and occlusion-pressure responses to hypoxia and hypercapnia](https://pubmed.ncbi.nlm.nih.gov/7294501/).
- Poulin et al. (1993). *J Appl Physiol*. [Ventilatory sensitivity to CO₂ in hyperoxia and hypoxia in older humans](https://pubmed.ncbi.nlm.nih.gov/8307881/).
- García-Río et al. (2007). *Respir Med*. [Age, maximal inspiratory pressure, and hypoxic and hypercapnic inspiratory drive](https://pubmed.ncbi.nlm.nih.gov/17643972/).
- Evans and Whitelaw (2009). *Respir Care*. [Adult reference equations for maximal inspiratory and expiratory mouth pressures](https://pubmed.ncbi.nlm.nih.gov/19796415/).
- Lista-Paz et al. (2023). *Arch Bronconeumol*. [Multicenter reference equations and weakness cutoffs for maximal respiratory pressures](https://pubmed.ncbi.nlm.nih.gov/37839949/).
- Hughes et al. (1999). *Am J Respir Crit Care Med*. [Diaphragm strength and maximal inspiratory pressure in chronic heart failure](https://pubmed.ncbi.nlm.nih.gov/10430724/).
- Lhuissier et al. (2012). *J Physiol*. [Aging and cardiorespiratory response to hypoxia](https://pubmed.ncbi.nlm.nih.gov/22907053/).
- Bouillon et al. (2004b). *Anesthesiology*. [Dynamic propofol ventilatory depression](https://pubmed.ncbi.nlm.nih.gov/14739795/).
- Olofsen et al. (2010). *Anesthesiology*. [Dynamic remifentanil respiratory effects in awake and propofol-sedated volunteers](https://pubmed.ncbi.nlm.nih.gov/20461001/).
- Babenco et al. (2000). *Anesthesiology*. [Remifentanil bolus ventilatory control](https://pubmed.ncbi.nlm.nih.gov/10691225/).
- Gelberg et al. (2012). *Br J Anaesth*. [Equidepressant intravenous fentanyl and remifentanil boluses in awake volunteers](https://pubmed.ncbi.nlm.nih.gov/22440314/).
- Yassen et al. (2007a). *Clin Pharmacol Ther*. [Fentanyl respiratory pharmacodynamics in healthy volunteers](https://pubmed.ncbi.nlm.nih.gov/17185999/).
- Naguib et al. (2005). *Anesthesiology*. [Succinylcholine dosage and apnea-induced hemoglobin desaturation in patients](https://pubmed.ncbi.nlm.nih.gov/15618784/).
- Rolly and Versichelen (1985). *Anaesthesia*. [Comparison of propofol and thiopentone for induction of anaesthesia in premedicated patients](https://pubmed.ncbi.nlm.nih.gov/3877474/).
- Taylor et al. (1986). *Anaesthesia*. [Ventilatory effects of propofol during induction of anaesthesia](https://pubmed.ncbi.nlm.nih.gov/3489422/).
- Goodman et al. (1987). *Br J Anaesth*. [Some ventilatory effects of propofol as sole anaesthetic agent](https://pubmed.ncbi.nlm.nih.gov/3122806/).
- Blouin et al. (1991). *Anesthesiology*. [Time course of ventilatory depression following induction doses of propofol and thiopental](https://pubmed.ncbi.nlm.nih.gov/1741514/).
- Ferguson and Drummond (2006). *Br J Anaesth*. [Fentanyl effects on breathing timing and tidal volume under sevoflurane](https://pubmed.ncbi.nlm.nih.gov/16449234/).
- Dahan et al. (2001). *Anesthesiology*. [Interaction of subanesthetic sevoflurane and alfentanil on ventilatory control](https://pubmed.ncbi.nlm.nih.gov/11465624/).
- Egan et al. (2004). *Br J Anaesth*. [Remifentanil bolus pharmacokinetics, respiratory safety, and age sensitivity](https://pubmed.ncbi.nlm.nih.gov/14970134/).
- Blouin et al. (1993). *Anesthesiology*. [Propofol depresses hypoxic ventilatory response](https://pubmed.ncbi.nlm.nih.gov/8267192/).
- Nieuwenhuijs et al. (2000). *Anesthesiology*. [Acute and sustained hypoxic responses during propofol sedation](https://pubmed.ncbi.nlm.nih.gov/10638898/).
- Easton et al. (1988). *J Appl Physiol*. [Normoxic and hyperoxic recovery of the hypoxic ventilatory response in normal adults](https://pubmed.ncbi.nlm.nih.gov/3372409/).
- Weil et al. (1975). *N Engl J Med*. [Diminished hypoxic and hypercapnic ventilatory responses after morphine](https://pubmed.ncbi.nlm.nih.gov/1128555/).
- Bailey et al. (1990). *Anesthesiology*. [Hypoxemia and apnea after sedation with midazolam and fentanyl](https://pubmed.ncbi.nlm.nih.gov/2122773/).
- Dahan et al. (1998). *Anesthesiology*. [Morphine effects on ventilatory control in men and women](https://pubmed.ncbi.nlm.nih.gov/9579498/).
- Knill and Gelb (1978). *Anesthesiology*. [Hypoxic and hypercapnic ventilatory responses during halothane](https://pubmed.ncbi.nlm.nih.gov/697078/).
- Yacoub et al. (1976). *Anesthesiology*. [Depression of hypoxic ventilatory response by nitrous oxide](https://pubmed.ncbi.nlm.nih.gov/973689/).
- Knill and Clement (1982). *Can Anaesth Soc J*. [Variable effects of anesthetics including nitrous oxide on hypoxic ventilatory response](https://pubmed.ncbi.nlm.nih.gov/6802469/).
- Dahan and Ward (1994). *Br J Anaesth*. [Effects of 20% nitrous oxide on hypercapnic and sustained hypoxic ventilatory responses](https://pubmed.ncbi.nlm.nih.gov/8110542/).
- Sarton et al. (1996). *Anesthesiology*. [Sevoflurane, stimulation, and hypoxic ventilatory response](https://pubmed.ncbi.nlm.nih.gov/8712445/).
- Eger et al. (1972). *Anesthesiology*. [Surgical stimulation antagonism of isoflurane respiratory depression](https://pubmed.ncbi.nlm.nih.gov/5033777/).
- Borgbjerg et al. (1996). *Pain*. [Experimental pain stimulation of ventilation and attenuation of morphine depression](https://pubmed.ncbi.nlm.nih.gov/8867254/).
- Sarton et al. (1997). *Anesthesiology*. [Acute cutaneous pain and chemoreflex-independent tonic ventilatory drive](https://pubmed.ncbi.nlm.nih.gov/9286893/).
- Nieuwenhuijs et al. (2001). *Anesthesiology*. [Propofol effects on ventilatory control](https://pubmed.ncbi.nlm.nih.gov/11605929/).
- Pandit et al. (1999). *Br J Anaesth*. [Sevoflurane and hypercapnic ventilatory response](https://pubmed.ncbi.nlm.nih.gov/10618930/).
- Doi and Ikeda (1987). *Anesth Analg*. [Sevoflurane and CO₂ response](https://pubmed.ncbi.nlm.nih.gov/3826666/).
- Hickey et al. (1971). *Anesthesiology*. [Apneic threshold under anesthesia](https://pubmed.ncbi.nlm.nih.gov/4932620/).
- Clark and von Euler (1972). *J Physiol*. [Volume feedback on inspiratory duration](https://pubmed.ncbi.nlm.nih.gov/5033464/).
- Polacheck et al. (1980). *J Appl Physiol Respir Environ Exerc Physiol*. [Vagal inflation feedback under anesthesia](https://pubmed.ncbi.nlm.nih.gov/7440275/).
- Tobin et al. (1983). *Chest*. [Breathing pattern of normal subjects](https://pubmed.ncbi.nlm.nih.gov/6872603/).
- Leung et al. (1997). *Am J Respir Crit Care Med*. [SIMV and pressure-support effort unloading](https://pubmed.ncbi.nlm.nih.gov/9196100/).
- Brochard et al. (1989). *Am Rev Respir Dis*. [Inspiratory pressure support and diaphragmatic unloading during weaning](https://pubmed.ncbi.nlm.nih.gov/2643905/).
- Jubran et al. (1995). *Am J Respir Crit Care Med*. [Patient-ventilator interaction and intrinsic PEEP during pressure support in COPD](https://pubmed.ncbi.nlm.nih.gov/7599811/).
- Graves et al. (1986). *Am J Physiol*. [Patient-ventilator synchronization under anesthesia](https://pubmed.ncbi.nlm.nih.gov/3706575/).
- Javaheri et al. (1982). *Chest*. [Compensatory hypoventilation in metabolic alkalosis](https://pubmed.ncbi.nlm.nih.gov/6799256/).

## Gas exchange and blood chemistry

- Ronco et al. (1993). *JAMA*. [Critical oxygen delivery and extraction in septic and nonseptic humans](https://pubmed.ncbi.nlm.nih.gov/8411504/).
- Mifflin et al. (1990). *Am J Clin Nutr*. [Predictive equation for resting energy expenditure in healthy adults](https://pubmed.ncbi.nlm.nih.gov/2305711/).
- Frankenfield et al. (2005). *J Am Diet Assoc*. [Systematic review of resting metabolic rate equations in non-obese and obese adults](https://pubmed.ncbi.nlm.nih.gov/15883556/).
- Henry (2005). *Public Health Nutr*. [Basal metabolic rate studies in humans and Oxford predictive equations](https://pubmed.ncbi.nlm.nih.gov/16277825/).
- Weijs (2008). *Am J Clin Nutr*. [Validity of resting energy expenditure equations in overweight and obese US and Dutch adults](https://pubmed.ncbi.nlm.nih.gov/18842782/).
- Frankenfield (2013). *Clin Nutr*. [Bias and accuracy of resting metabolic rate equations in non-obese and obese adults](https://pubmed.ncbi.nlm.nih.gov/23631843/).
- Cioffi et al. (2021). *Clin Nutr*. [Systematic review of resting energy expenditure prediction in healthy older adults](https://pubmed.ncbi.nlm.nih.gov/33288302/).
- Pontzer et al. (2021). *Science*. [Daily energy expenditure through the human life course](https://pubmed.ncbi.nlm.nih.gov/34385400/).
- Jakobsson et al. (2019). *Acta Anaesthesiol Scand*. [Effects of general anesthesia on whole-body oxygen consumption](https://pubmed.ncbi.nlm.nih.gov/30238445/).
- Jakobsson et al. (2021). *Eur J Anaesthesiol*. [Perioperative oxygen consumption in elderly patients undergoing major abdominal surgery](https://pubmed.ncbi.nlm.nih.gov/32858583/).
- Loer et al. (1997). *Anesthesiology*. [Oxygen consumption of the human lung](https://pubmed.ncbi.nlm.nih.gov/9066318/).
- Dunham et al. (1991). *Crit Care Med*. [Oxygen debt, lactate, and base deficit during canine hemorrhagic shock](https://pubmed.ncbi.nlm.nih.gov/1989759/).
- Ward et al. (2010). *Resuscitation*. [Oxygen transport, lactate, and base excess during simulated hemorrhage in humans](https://pubmed.ncbi.nlm.nih.gov/20418009/).
- Revelly et al. (2005). *Crit Care Med*. [Lactate production and clearance in severe sepsis and cardiogenic shock](https://pubmed.ncbi.nlm.nih.gov/16215376/).
- Levraut et al. (1998). *Am J Respir Crit Care Med*. [Lactate distribution and impaired clearance in stable septic patients](https://pubmed.ncbi.nlm.nih.gov/9563714/).
- Grip et al. (2015). *Clin Sci (Lond)*. [Whole-body and muscle lactate kinetics during epinephrine infusion](https://pubmed.ncbi.nlm.nih.gov/25828264/).
- Zitek et al. (2018). *J Emerg Med*. [Serum lactate after 30 mL/kg of lactated Ringer's](https://pubmed.ncbi.nlm.nih.gov/30037514/).
- Chioléro et al. (1993). *Am J Clin Nutr*. [Energy expenditure and substrate oxidation during sodium lactate infusion](https://pubmed.ncbi.nlm.nih.gov/8237864/).
- Dash et al. (2016). *Eur J Appl Physiol*. [Hemoglobin dissociation curves across oxygen tension, temperature, pH, and PCO₂](https://pubmed.ncbi.nlm.nih.gov/26298270/).
- Refsum et al. (1997). *Crit Care Med*. [Human hemoglobin oxygen dissociation and Bohr shift saturation in extreme acidemia](https://pubmed.ncbi.nlm.nih.gov/9295823/).
- Rees et al. (2010). *Eur J Appl Physiol*. [Plasma and red-cell acid-base chemistry with oxygen-dependent buffering](https://pubmed.ncbi.nlm.nih.gov/19841930/).
- Figge et al. (2018). *J Crit Care*. [Albumin and phosphate charge in plasma acid-base chemistry](https://pubmed.ncbi.nlm.nih.gov/29080515/).
- O'Neill and Robbins (2017). *J Appl Physiol*. [Blood CO₂ transport and the magnitude of the Haldane effect](https://pubmed.ncbi.nlm.nih.gov/27881667/).
- Wooten (2003). *J Appl Physiol*. [Acid-base balance in multicompartment blood systems](https://pubmed.ncbi.nlm.nih.gov/12923118/).
- Wooten (2010). *J Clin Monit Comput*. [Interstitial-blood acid-base balance and extracellular base excess](https://pubmed.ncbi.nlm.nih.gov/20354772/).
- Brackett et al. (1965). *N Engl J Med*. [Whole-body acute hypercapnic buffering](https://pubmed.ncbi.nlm.nih.gov/14219220/).
- Arbus et al. (1969). *N Engl J Med*. [Human acute respiratory alkalosis ranges](https://pubmed.ncbi.nlm.nih.gov/5782512/).
- Crapo et al. (1999). *Am J Respir Crit Care Med*. [Arterial blood gas and A-a gradient reference values](https://pubmed.ncbi.nlm.nih.gov/10556115/).
- Nunn et al. (1959). *J Appl Physiol*. [Anatomical subdivisions of respiratory dead space and effect of jaw position](https://pubmed.ncbi.nlm.nih.gov/13641137/).
- Nunn and Hill (1960). *J Appl Physiol*. [Respiratory dead space and arterial-to-end-tidal CO₂ difference during anesthesia](https://pubmed.ncbi.nlm.nih.gov/14427915/).
- Le Bourdellès et al. (1996). *Chest*. [Heat and moisture exchangers versus heated humidifiers during mechanical ventilation weaning](https://pubmed.ncbi.nlm.nih.gov/8915237/).
- Prat et al. (2003). *Intensive Care Med*. [Influence of humidification device dead space on arterial CO₂ in ARDS](https://pubmed.ncbi.nlm.nih.gov/12904858/).
- Morán et al. (2006). *Intensive Care Med*. [Heat and moisture exchangers versus heated humidifiers in acute lung injury and ARDS](https://pubmed.ncbi.nlm.nih.gov/16498531/).
- Fletcher et al. (1981). *Br J Anaesth*. [Single-breath CO₂ test and physiological dead space subdivisions](https://pubmed.ncbi.nlm.nih.gov/6779846/).
- Fletcher and Jonson (1984). *Br J Anaesth*. [Alveolar dead space and age dependence during controlled ventilation](https://pubmed.ncbi.nlm.nih.gov/6419753/).
- Askrog (1966). *J Appl Physiol*. [Arterial-to-alveolar CO₂ difference and pulmonary artery pressure in anesthetized humans](https://pubmed.ncbi.nlm.nih.gov/5916666/).
- Robinson et al. (1983). *J Appl Physiol Respir Environ Exerc Physiol*. [Ventilation-perfusion relationships after canine hemorrhage and resuscitation](https://pubmed.ncbi.nlm.nih.gov/6303995/).
- Magor-Elliott et al. (2021). *J Appl Physiol*. [Tissue gas storage and circulation delays](https://pubmed.ncbi.nlm.nih.gov/33475459/).
- Lyons et al. (2024). *Anaesthesia*. [Arterial CO₂ accumulation during apnea with and without high-flow oxygen](https://pubmed.ncbi.nlm.nih.gov/38100148/).
- Gentz et al. (1998). *J Clin Anesth*. [Apneic CO₂ accumulation after brief hypocapnia](https://pubmed.ncbi.nlm.nih.gov/9603587/).
- Eger and Severinghaus (1961). *Anesthesiology*. [Apneic CO₂ rise after sustained hyperventilation](https://pubmed.ncbi.nlm.nih.gov/13725901/).
- Frumin et al. (1959). *Anesthesiology*. [Prolonged apneic oxygenation](https://pubmed.ncbi.nlm.nih.gov/13825447/).
- Henneberg et al. (1987). *Crit Care Med*. [CO₂ production and tissue-store equilibration during mechanical ventilation](https://pubmed.ncbi.nlm.nih.gov/3098501/).
- Taskar et al. (1995). *Chest*. [CO₂ elimination after ventilation changes](https://pubmed.ncbi.nlm.nih.gov/7606958/).
- Sasse et al. (1996). *Chest*. [Arterial blood gas changes during room-air breath-holding from FRC](https://pubmed.ncbi.nlm.nih.gov/8874252/).
- Weil et al. (1986). *N Engl J Med*. [Arterial and mixed venous acid-base differences during CPR](https://pubmed.ncbi.nlm.nih.gov/3088448/).
- Benumof et al. (1997). *Anesthesiology*. [Desaturation after preoxygenation](https://pubmed.ncbi.nlm.nih.gov/9357902/).
- Hardman et al. (2000). *Anesth Analg*. [Hypoxemia during apnea](https://pubmed.ncbi.nlm.nih.gov/10702447/).
- Laviola et al. (2020). *Br J Anaesth*. [Oxygen fraction during passive airway rescue](https://pubmed.ncbi.nlm.nih.gov/32008701/).
- Stock et al. (1989). *J Clin Anesth*. [Blood gases during airway obstruction](https://pubmed.ncbi.nlm.nih.gov/2516732/).

## Lung aeration and airway patency

- Gunnarsson et al. (1991). *Br J Anaesth*. [Age, low V/Q, and atelectasis during anesthesia](https://pubmed.ncbi.nlm.nih.gov/2025468/).
- Hedenstierna and McCarthy (1980). *Acta Anaesthesiol Scand*. [Airway closure and closing pressure during mechanical ventilation](https://pubmed.ncbi.nlm.nih.gov/7468117/).
- Bergman and Tien (1983). *Anesthesiology*. [Contribution of pulmonary unit closure to impaired oxygenation during anesthesia](https://pubmed.ncbi.nlm.nih.gov/6356992/).
- Dantzker et al. (1975). *J Appl Physiol*. [Instability of lung units with low V/Q ratios during oxygen breathing](https://doi.org/10.1152/jappl.1975.38.5.886).
- Lundh and Hedenstierna (1984). *Acta Anaesthesiol Scand*. [Ventilation-perfusion relationships and inspired oxygen during halothane anesthesia](https://pubmed.ncbi.nlm.nih.gov/6428137/).
- Hedenstierna and Edmark (2015). *Best Pract Res Clin Anaesthesiol*. [FRC, airway closure, atelectasis, and gas exchange under anesthesia](https://pubmed.ncbi.nlm.nih.gov/26643094/).
- Hedenstierna et al. (2020). *Br J Anaesth*. [Age, BMI, and CT atelectasis during general anesthesia](https://pubmed.ncbi.nlm.nih.gov/31918847/).
- Rothen et al. (1998). *Br J Anaesth*. [Airway closure, atelectasis, and gas exchange during general anesthesia](https://pubmed.ncbi.nlm.nih.gov/10193276/).
- Tusman et al. (1999). *Br J Anaesth*. [Alveolar recruitment strategy and arterial oxygenation during general anesthesia](https://pubmed.ncbi.nlm.nih.gov/10325828/).
- Weingarten et al. (2010). *Br J Anaesth*. [Open-lung versus conventional ventilation in elderly patients undergoing major abdominal surgery](https://pubmed.ncbi.nlm.nih.gov/19933173/).
- Tokics et al. (1996). *J Appl Physiol*. [Atelectasis and shunt during anesthesia](https://pubmed.ncbi.nlm.nih.gov/8904605/).
- Ballester et al. (1989). *Thorax*. [V/Q distributions and oxygen response in acute severe asthma](https://pubmed.ncbi.nlm.nih.gov/2763227/).
- Rodríguez-Roisin et al. (1989). *Am Rev Respir Dis*. [Gas exchange and hyperoxic absorption shunt in mechanically ventilated status asthmaticus](https://pubmed.ncbi.nlm.nih.gov/2923373/).
- Elliott et al. (2020). *Physiol Rep*. [Ventilation-perfusion heterogeneity and oxygen-induced shunt response in COPD](https://pubmed.ncbi.nlm.nih.gov/32638530/).
- Edmark et al. (2003). *Anesthesiology*. [Inspired O₂ during induction, atelectasis, and apnea time](https://pubmed.ncbi.nlm.nih.gov/12502975/).
- Edmark et al. (2011). *Acta Anaesthesiol Scand*. [Inspired oxygen concentration and progressive atelectasis during anesthesia](https://pubmed.ncbi.nlm.nih.gov/21039356/).
- Neumann et al. (1999). *Acta Anaesthesiol Scand*. [PEEP prevention of atelectasis during high inspired oxygen anesthesia](https://pubmed.ncbi.nlm.nih.gov/10081535/).
- Akça et al. (1999). *Anesthesiology*. [Postoperative atelectasis after 30% versus 80% inspired oxygen during colon resection](https://pubmed.ncbi.nlm.nih.gov/10519502/).
- Rothen et al. (1993). *Br J Anaesth*. [Inflation pressure and CT atelectasis](https://pubmed.ncbi.nlm.nih.gov/8280539/).
- Rothen et al. (1995). *Anesthesiology*. [Oxygen concentration and recurrent atelectasis](https://pubmed.ncbi.nlm.nih.gov/7717553/).
- Rothen et al. (1999). *Br J Anaesth*. [Time course of recruitment](https://pubmed.ncbi.nlm.nih.gov/10472221/).
- Bates and Irvin (2002). *J Appl Physiol*. [Recruitment and derecruitment dynamics](https://pubmed.ncbi.nlm.nih.gov/12133882/).
- Brismar et al. (1985). *Anesthesiology*. [Pulmonary densities during anesthesia with muscular relaxation](https://pubmed.ncbi.nlm.nih.gov/3885791/).
- Pelosi et al. (1999). *Anesthesiology*. [PEEP and respiratory function in obese versus normal subjects during anesthesia](https://pubmed.ncbi.nlm.nih.gov/10551570/).
- Maisch et al. (2008). *Anesth Analg*. [Compliance and dead space fraction for optimal PEEP after recruitment](https://pubmed.ncbi.nlm.nih.gov/18165575/).
- Santesson (1976). *Acta Anaesthesiol Scand*. [Oxygen transport and venous admixture in extreme obesity with and without PEEP](https://pubmed.ncbi.nlm.nih.gov/793287/).
- Reinius et al. (2009). *Anesthesiology*. [Prevention of atelectasis in morbidly obese patients during general anesthesia](https://pubmed.ncbi.nlm.nih.gov/19809292/).
- Talab et al. (2009). *Anesth Analg*. [Intraoperative ventilatory strategies for preventing atelectasis in obese laparoscopic bariatric surgery](https://pubmed.ncbi.nlm.nih.gov/19843790/).
- Nestler et al. (2017). *Br J Anaesth*. [Individualized PEEP in obese patients during general anesthesia using electrical impedance tomography](https://pubmed.ncbi.nlm.nih.gov/29045567/).
- Bluth et al. (2019). *JAMA*. [PROBESE trial of intraoperative high PEEP with recruitment maneuvers versus low PEEP in obese patients](https://pubmed.ncbi.nlm.nih.gov/31157366/).
- Ora et al. (2009). *Am J Respir Crit Care Med*. [Combined effects of obesity and COPD on lung volumes and mechanics](https://pubmed.ncbi.nlm.nih.gov/19897773/).
- Malo et al. (1984). *J Appl Physiol Respir Environ Exerc Physiol*. [PEEP and shunt in pulmonary edema](https://pubmed.ncbi.nlm.nih.gov/6389451/).
- Benoît et al. (2002). *Anesth Analg*. [Inspired O₂ before extubation and postoperative atelectasis](https://pubmed.ncbi.nlm.nih.gov/12456458/).
- Wahba et al. (1975). *Can Anaesth Soc J*. [Lung volumes after upper abdominal surgery](https://pubmed.ncbi.nlm.nih.gov/1095163/).
- Lindberg et al. (1992). *Acta Anaesthesiol Scand*. [Atelectasis and A-a gradient after lower abdominal surgery](https://pubmed.ncbi.nlm.nih.gov/1514340/).
- Putensen-Himmer et al. (1992). *Anesthesiology*. [FRC and blood gases after open and laparoscopic cholecystectomy](https://pubmed.ncbi.nlm.nih.gov/1416164/).
- Strandberg et al. (1986). *Acta Anaesthesiol Scand*. [Atelectasis during anesthesia and in the postoperative period](https://pubmed.ncbi.nlm.nih.gov/3705902/).
- Eichenberger et al. (2002). *Anesth Analg*. [Morbid obesity and postoperative atelectasis](https://pubmed.ncbi.nlm.nih.gov/12456460/).
- Östberg et al. (2018). *Anesthesiology*. [PEEP prevention of atelectasis during nonabdominal surgery](https://pubmed.ncbi.nlm.nih.gov/29462011/).
- Östberg et al. (2019). *Anesthesiology*. [PEEP during emergence and postoperative atelectasis](https://pubmed.ncbi.nlm.nih.gov/31107276/).
- Eastwood et al. (2005). *Anesthesiology*. [Propofol and airway closing pressure](https://pubmed.ncbi.nlm.nih.gov/16129969/).
- Hillman et al. (2009). *Anesthesiology*. [Airway collapse at loss of consciousness](https://pubmed.ncbi.nlm.nih.gov/19512872/).
- Isono et al. (2002). *Anesthesiology*. [Lateral position and passive pharyngeal collapsibility in obstructive sleep apnea](https://pubmed.ncbi.nlm.nih.gov/12357140/).
- Hoshino et al. (2009). *Respir Physiol Neurobiol*. [Compensatory responses to upper airway obstruction under propofol anesthesia](https://pubmed.ncbi.nlm.nih.gov/19444926/).
- Im Hof et al. (1986). *J Appl Physiol*. [Steady-state response to inspiratory resistive load](https://pubmed.ncbi.nlm.nih.gov/3710967/).
- Hey et al. (1966). *Respir Physiol*. [Depth and frequency of breathing under respiratory stimuli](https://pubmed.ncbi.nlm.nih.gov/5911881/).
- Joffe et al. (2010). *Anesthesiology*. [One-handed versus two-handed facemask ventilation in apneic adults](https://pubmed.ncbi.nlm.nih.gov/20808210/).
- Bouvet et al. (2014). *Anesthesiology*. [Inspiratory pressure and gastric insufflation during facemask ventilation](https://pubmed.ncbi.nlm.nih.gov/24317204/).
- Larsson et al. (1985). *J Allergy Clin Immunol*. [Epinephrine relief of bronchoconstriction](https://pubmed.ncbi.nlm.nih.gov/3989143/).
- Goff et al. (2000). *Anesthesiology*. [Absence of bronchodilation during desflurane anesthesia compared with sevoflurane and thiopental](https://pubmed.ncbi.nlm.nih.gov/10910489/).
- Dhand et al. (1996). *Am J Respir Crit Care Med*. [Dose-response to metered-dose inhaler bronchodilator in ventilator-supported patients](https://pubmed.ncbi.nlm.nih.gov/8756811/).
- Duarte et al. (1996). *Am J Respir Crit Care Med*. [Serum albuterol levels after metered-dose inhaler administration in ventilated patients and volunteers](https://pubmed.ncbi.nlm.nih.gov/8970351/).
- Silverman et al. (2002). *Chest*. [Intravenous magnesium sulfate for acute severe asthma](https://pubmed.ncbi.nlm.nih.gov/12171821/).
- Mead et al. (1967). *J Appl Physiol*. [Maximal expiratory flow](https://pubmed.ncbi.nlm.nih.gov/6017658/).

## Temperature

- Sessler (2000). *Anesthesiology*. [Perioperative heat balance](https://pubmed.ncbi.nlm.nih.gov/10691247/).
- Matsukawa et al. (1995a). *Anesthesiology*. [Heat redistribution after induction](https://pubmed.ncbi.nlm.nih.gov/7879935/).
- Matsukawa et al. (1995b). *Anesthesiology*. [Heat flow and redistribution during epidural anesthesia](https://pubmed.ncbi.nlm.nih.gov/7486181/).
- Ozaki et al. (1994). *Anesthesiology*. [Thermoregulatory thresholds during epidural and spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/8053576/).
- Kurz et al. (1993). *Anesth Analg*. [Thermoregulatory response thresholds during spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/8214655/).
- Vassilieff et al. (1995). *Anesthesiology*. [Reduced shivering threshold during spinal anesthesia in elderly patients](https://pubmed.ncbi.nlm.nih.gov/8533907/).
- Frank et al. (1997). *JAMA*. [Perioperative thermoregulation](https://pubmed.ncbi.nlm.nih.gov/9087467/).
- Kurz et al. (1995a). *Anesth Analg*. [Morphometric influences on intraoperative core temperature](https://pubmed.ncbi.nlm.nih.gov/7864426/).
- Kurz et al. (1995b). *Anesth Analg*. [Midazolam and thermoregulatory control](https://pubmed.ncbi.nlm.nih.gov/7618734/).
- Lee et al. (2022b). *Medicina (Kaunas)*. [Core body temperature under remimazolam versus propofol anesthesia](https://pubmed.ncbi.nlm.nih.gov/35630107/).
- Choi et al. (2025). *Clin Interv Aging*. [Core body temperature under remimazolam versus sevoflurane in older adults](https://pubmed.ncbi.nlm.nih.gov/41170298/).
- Yarimizu et al. (2026). *J Anesth*. [Perioperative oxygen supply-demand balance under remimazolam versus propofol](https://pubmed.ncbi.nlm.nih.gov/41117856/).
- Kurz et al. (1995c). *Anesthesiology*. [Alfentanil effects on sweating, vasoconstriction, and shivering thresholds](https://pubmed.ncbi.nlm.nih.gov/7631951/).
- Ozaki et al. (1997). *Anesth Analg*. [Age and vasoconstriction threshold during sevoflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/9141926/).
- Ikeda et al. (2001). *Anesth Analg*. [Ketamine induction reduces redistribution hypothermia](https://pubmed.ncbi.nlm.nih.gov/11574360/).
- Ralley et al. (1988). *Can J Anaesth*. [Shivering, oxygen consumption, and CO₂ production during rewarming](https://pubmed.ncbi.nlm.nih.gov/3135952/).
- Giesbrecht et al. (1994). *Anesthesiology*. [Forced-air patient warming heat transfer](https://pubmed.ncbi.nlm.nih.gov/8141463/).
- Hynson and Sessler (1992). *J Clin Anesth*. [Comparison of three intraoperative warming devices](https://pubmed.ncbi.nlm.nih.gov/1610573/).
- Just et al. (1993). *Anesthesiology*. [Prevention of intraoperative hypothermia by preoperative skin-surface warming](https://pubmed.ncbi.nlm.nih.gov/8251019/).
- Brown et al. (2012). *N Engl J Med*. [Accidental hypothermia physiology and management](https://pubmed.ncbi.nlm.nih.gov/23150960/).
- Schriger and Baraff (1988). *Ann Emerg Med*. [Variation of normal capillary refill time with age, sex, and cold exposure](https://pubmed.ncbi.nlm.nih.gov/3415066/).
- Anderson et al. (2008). *Am J Emerg Med*. [Patient and environmental temperature effects on adult capillary refill time](https://pubmed.ncbi.nlm.nih.gov/18082783/).
- Fox et al. (1982). *J Thorac Cardiovasc Surg*. [Whole-body oxygen consumption and perfusion flow during 20 °C hypothermic CPB](https://pubmed.ncbi.nlm.nih.gov/6977073/).
- Lenhardt et al. (1999). *Anesthesiology*. [Pyrogen effects on sweating and vasoconstriction thresholds during desflurane anesthesia](https://pubmed.ncbi.nlm.nih.gov/10360856/).
- Karjalainen and Viitasalo (1986). *Arch Intern Med*. [Fever and heart rate relationship](https://pubmed.ncbi.nlm.nih.gov/2424378/).
- Rowell et al. (1969). *J Appl Physiol*. [Cardiovascular responses to sustained heat stress in resting men](https://pubmed.ncbi.nlm.nih.gov/5360442/).
- Crandall and González-Alonso (2010). *Acta Physiol (Oxf)*. [Cardiovascular function in heat-stressed humans](https://pubmed.ncbi.nlm.nih.gov/20345414/).

## Malignant hyperthermia

- DailyMed (2024). [Ryanodex (dantrolene) prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=8f7b3ac0-604d-4c78-b545-5e0f8ea3d698).
- Flewellen et al. (1983). *Anesthesiology*. [Dantrolene dose response in awake man](https://pubmed.ncbi.nlm.nih.gov/6614536/).
- Visoiu et al. (2014). *Anesth Analg*. [Anesthetic drugs and onset of malignant hyperthermia](https://pubmed.ncbi.nlm.nih.gov/24445637/).
- Larach et al. (2010). *Anesth Analg*. [Clinical presentation, treatment, and complications of malignant hyperthermia in North America](https://pubmed.ncbi.nlm.nih.gov/20081135/).
- Saltzman et al. (1984). *Anesth Analg*. [Hyperkalemia and cardiovascular collapse after verapamil and dantrolene in swine](https://pubmed.ncbi.nlm.nih.gov/6711841/).
- Rubin and Zablocki (1987). *Anesthesiology*. [Hyperkalemia and cardiac depression with verapamil versus nifedipine and dantrolene](https://pubmed.ncbi.nlm.nih.gov/3813090/).
- Migita et al. (2012). *J Anesth*. [Calcium channel blocker-induced Ca²⁺ release in human malignant-hyperthermia-susceptible myotubes](https://pubmed.ncbi.nlm.nih.gov/22349750/).

## Ventilator waveforms

- GE Healthcare. [Avance Carestation 8.X participant guide](https://www.gehealthcare.com/-/jssmedia/60148736cbc34131bbebbec747b696af.pdf).
- Lee et al. (2022a). *Sci Data*. [VitalDB waveforms and numerics](https://pubmed.ncbi.nlm.nih.gov/35676300/).
- Jonson et al. (1993). *J Appl Physiol*. [Human tissue viscoelasticity](https://pubmed.ncbi.nlm.nih.gov/8376259/).
- D'Angelo et al. (1991). *J Appl Physiol*. [Pulmonary and chest-wall mechanics in anesthetized paralyzed humans](https://pubmed.ncbi.nlm.nih.gov/1885455/).
- Eissa et al. (1991). *J Appl Physiol*. [Viscoelastic behavior of the respiratory system in adult respiratory distress syndrome](https://pubmed.ncbi.nlm.nih.gov/1885468/).
- Pelosi et al. (1998). *Anesth Analg*. [Body mass index, FRC, and compliance under anesthesia](https://pubmed.ncbi.nlm.nih.gov/9728848/).
- Behazin et al. (2010). *J Appl Physiol*. [Respiratory restriction and pleural pressures in morbid obesity](https://pubmed.ncbi.nlm.nih.gov/19910329/).
- Lourens et al. (2000). *Intensive Care Med*. [Expiratory time constants in mechanically ventilated COPD patients](https://pubmed.ncbi.nlm.nih.gov/11193266/).
- Wright et al. (1989). *Am Rev Respir Dis*. [In vitro versus in vivo endotracheal tube airflow resistance](https://pubmed.ncbi.nlm.nih.gov/2751156/).
- Guttmann et al. (1993). *Anesthesiology*. [Intratracheal pressure and endotracheal tube resistance in intubated patients](https://pubmed.ncbi.nlm.nih.gov/8363076/).
- Guttmann et al. (1995). *Eur Respir J*. [Time-constant and volume relationship of passive expiration in ventilated ARDS patients](https://pubmed.ncbi.nlm.nih.gov/7744177/).
- Berry et al. (1999). *Anesthesiology*. [Pulmonary airway resistance with the endotracheal tube versus laryngeal mask airway](https://pubmed.ncbi.nlm.nih.gov/9952143/).
- Jardin et al. (1985a). *Chest*. [Airway-to-pleural pressure transmission and lung and chest-wall compliance](https://pubmed.ncbi.nlm.nih.gov/3902386/).
- Dräger. [Evita 4 SW 4.n instructions for use](https://www.draeger.com/Content/Documents/Content/IfU_Evita_4_SW_4.n_EN_9039485.pdf).
- Szpisjak et al. (2008). *Anesth Analg*. [Pneumatic anesthesia ventilator drive-gas consumption from backup oxygen cylinders](https://pubmed.ncbi.nlm.nih.gov/19020137/).

## Monitors

- Mahdi et al. (2017). *Physiol Meas*. [Synthetic arterial pressure waveform](https://pubmed.ncbi.nlm.nih.gov/28176674/).
- Franklin et al. (1997). *Circulation*. [Pulse pressure by age in the Framingham Heart Study](https://pubmed.ncbi.nlm.nih.gov/9236450/).
- Chemla et al. (1998). *Am J Physiol*. [Total arterial compliance from stroke volume to aortic pulse pressure ratio in humans](https://pubmed.ncbi.nlm.nih.gov/9486253/).
- Mitchell et al. (2004). *Hypertension*. [Arterial stiffness and wave reflection with advancing age in the Framingham Heart Study](https://pubmed.ncbi.nlm.nih.gov/15123572/).
- McEniery et al. (2005). *J Am Coll Cardiol*. [Normal vascular aging, peripheral pulse amplification, and wave reflection](https://pubmed.ncbi.nlm.nih.gov/16256881/).
- Langewouters et al. (1984). *J Biomech*. [Pressure dependence of human aortic compliance](https://pubmed.ncbi.nlm.nih.gov/6480618/).
- Zebekakis et al. (2005). *J Hypertens*. [Obesity and large-artery stiffness across vascular territories](https://pubmed.ncbi.nlm.nih.gov/16148607/).
- Reference Values for Arterial Stiffness' Collaboration (2010). *Eur Heart J*. [Reference values for aortic pulse wave velocity across age and blood pressure](https://pubmed.ncbi.nlm.nih.gov/20530030/).
- Piccioli et al. (2023). *Front Cardiovasc Med*. [Contractility and pulse pressure during dobutamine](https://pubmed.ncbi.nlm.nih.gov/37424904/).
- Bennett et al. (2010). *J Heart Lung Transplant*. [Blood pressure measurement reliability in continuous-flow left ventricular assist devices](https://pubmed.ncbi.nlm.nih.gov/20060321/).
- Yaron et al. (1996). *Ann Emerg Med*. [Capnographic slope and airway obstruction in asthma](https://pubmed.ncbi.nlm.nih.gov/8839525/).
- DuBois et al. (1952). *J Appl Physiol*. [Alveolar CO₂ during the respiratory cycle](https://pubmed.ncbi.nlm.nih.gov/14907569/).
- Bhavani-Shankar et al. (1992). *Can J Anaesth*. [Capnometry and anaesthesia](https://pubmed.ncbi.nlm.nih.gov/1643689/).
- Verscheure et al. (2016). *Crit Care*. [Volumetric capnography: lessons from the past and current clinical applications](https://pubmed.ncbi.nlm.nih.gov/27334879/).
- Blanch et al. (1999). *Eur Respir J*. [Volumetric capnography and Phase III slope in acute lung injury](https://pubmed.ncbi.nlm.nih.gov/10414403/).
- Tusman et al. (2009). *Respir Physiol Neurobiol*. [Pulmonary blood flow generation of cardiogenic oscillations](https://pubmed.ncbi.nlm.nih.gov/19439200/).
- MacLeod et al. (2005). *Anaesthesia*. [Finger pulse-oximeter desaturation delay during mild hypothermia](https://pubmed.ncbi.nlm.nih.gov/15601275/).
- Lima et al. (2002). *Crit Care Med*. [Peripheral perfusion index from the pulse oximetry signal](https://pubmed.ncbi.nlm.nih.gov/12072670/).
- Xu et al. (2021). *Resuscitation*. [Pulse oximetry plethysmography during cardiopulmonary resuscitation and return of spontaneous circulation](https://pubmed.ncbi.nlm.nih.gov/34624410/).
- Bruhn et al. (2000). *J Clin Monit Comput*. [Bispectral index and burst suppression](https://pubmed.ncbi.nlm.nih.gov/12580235/).
- Vivien et al. (2003). *Anesthesiology*. [Bispectral index overestimation and EMG power drop after neuromuscular block in sedated ICU patients](https://pubmed.ncbi.nlm.nih.gov/12826836/).
- Panousis et al. (2007). *Anaesthesia*. [Electromyographic activity effects on Bispectral Index versus Narcotrend during anesthesia](https://pubmed.ncbi.nlm.nih.gov/17697211/).
- Schuller et al. (2015). *Br J Anaesth*. [Bispectral index and EMG response to neuromuscular block in awake volunteers](https://pubmed.ncbi.nlm.nih.gov/26174308/).
- Jin et al. (2021). *PLoS One*. [Neuromuscular blockade effects on Bispectral Index and EMG power during anesthesia](https://pubmed.ncbi.nlm.nih.gov/34520506/).
- Surawicz et al. (1957). *Circulation*. [Quantitative electrocardiographic pattern of hypokalemia](https://pubmed.ncbi.nlm.nih.gov/13473047/).
- Surawicz (1967). *Am Heart J*. [Relationship between the electrocardiogram and serum electrolytes](https://pubmed.ncbi.nlm.nih.gov/5338052/).
- Laspina et al. (2002). *Transfusion*. [QTc prolongation during citrate plateletpheresis in healthy donors](https://pubmed.ncbi.nlm.nih.gov/12375663/).
- Sandau et al. (2017). *Circulation*. [AHA practice standards for electrocardiographic monitoring in hospital settings](https://pubmed.ncbi.nlm.nih.gov/28974521/).
- Wesselink et al. (2018). *Br J Anaesth*. [Intraoperative hypotension and postoperative outcomes: systematic review](https://pubmed.ncbi.nlm.nih.gov/30236233/).

## Extracorporeal support

### ECMO and cardiopulmonary bypass

- Joyce et al. (2018). *Intensive Care Med Exp*. [Mathematical model of CO₂, O₂, and N₂ exchange during venovenous ECMO](https://pubmed.ncbi.nlm.nih.gov/30094654/).
- Schmidt et al. (2013). *Intensive Care Med*. [Blood oxygenation and decarboxylation determinants during adult venovenous ECMO](https://pubmed.ncbi.nlm.nih.gov/23291732/).
- Karagiannidis et al. (2017). *Intensive Care Med Exp*. [Membrane surface area and blood flow in extracorporeal CO₂ removal in swine](https://pubmed.ncbi.nlm.nih.gov/28766276/).
- Strassmann et al. (2019). *Intensive Care Med Exp*. [Sweep gas and blood-flow limits on extracorporeal CO₂ removal in swine](https://pubmed.ncbi.nlm.nih.gov/30911910/).
- Zakhary et al. (2020). *Perfusion*. [Ex vivo human bank-blood analysis of CO₂ clearance in a Quadrox-iD oxygenator](https://pubmed.ncbi.nlm.nih.gov/32397880/).
- Sun et al. (2018). *Perfusion*. [Bovine single-pass bench characterization of membrane-lung CO₂ clearance](https://pubmed.ncbi.nlm.nih.gov/29090614/).
- Palmér et al. (2016). *ASAIO J*. [Cannula design and recirculation during venovenous ECMO](https://pubmed.ncbi.nlm.nih.gov/27660904/).
- Mauri et al. (2016). *Anesthesiology*. [Control of respiratory drive and effort during ECMO in severe ARDS](https://pubmed.ncbi.nlm.nih.gov/26999639/).
- Burkhoff et al. (2015). *J Am Coll Cardiol*. [Hemodynamics of mechanical circulatory support](https://pubmed.ncbi.nlm.nih.gov/26670067/).
- Donker et al. (2019). *ASAIO J*. [Left ventricular unloading during venoarterial ECMO](https://pubmed.ncbi.nlm.nih.gov/29517515/).
- Dickstein (2018). *ASAIO J*. [Starling relationship, steady-state flow balance, and LV distension during venoarterial ECMO](https://pubmed.ncbi.nlm.nih.gov/29076945/).
- Ostadal et al. (2015). *J Transl Med*. [Increasing venoarterial ECMO flow and left ventricular performance in porcine cardiogenic shock](https://pubmed.ncbi.nlm.nih.gov/26275717/).
- Aissaoui et al. (2012). *J Am Soc Echocardiogr*. [Left ventricular loading changes across venoarterial ECMO flow weaning](https://pubmed.ncbi.nlm.nih.gov/22421027/).
- Stevens et al. (2017). *J Biomech*. [Aortic flow mixing during peripheral venoarterial ECMO](https://pubmed.ncbi.nlm.nih.gov/28262284/).
- Magder and De Varennes (1998). *Crit Care Med*. [Human stressed vascular volume from passive CPB venous drainage](https://pubmed.ncbi.nlm.nih.gov/9635656/).
- Gordon et al. (1975). *J Thorac Cardiovasc Surg*. [Arterial pressure, viscosity, and vascular resistance during CPB](https://pubmed.ncbi.nlm.nih.gov/1117744/).
- Eckmann et al. (2000). *Anesth Analg*. [Hematocrit, diluent, temperature, and shear effects on blood viscosity](https://pubmed.ncbi.nlm.nih.gov/10960372/).
- Rajek et al. (1998). *Anesthesiology*. [Tissue heat content and distribution during and after hypothermic CPB](https://pubmed.ncbi.nlm.nih.gov/9637645/).
- Rajek et al. (2000). *Anesthesiology*. [Methods for reducing postbypass core temperature afterdrop](https://pubmed.ncbi.nlm.nih.gov/10691232/).
- Nissinen et al. (2009). *Perfusion*. [Safe aortic cross-clamp and cardiopulmonary bypass time limits in adult cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/20007817/).
- Al-Sarraf et al. (2011). *Int J Surg*. [Aortic cross-clamp duration and postoperative low cardiac output in cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/20965288/).
- Buckberg (1995). *Ann Thorac Surg*. [Update on current techniques of myocardial protection](https://pubmed.ncbi.nlm.nih.gov/7677538/).
- Ikonomidis et al. (1994). *J Thorac Cardiovasc Surg*. [Safety and efficacy of retrograde warm blood cardioplegia](https://pubmed.ncbi.nlm.nih.gov/8302071/).
- Partington et al. (1989). *J Thorac Cardiovasc Surg*. [Regional myocardial distribution of antegrade versus retrograde cardioplegia](https://pubmed.ncbi.nlm.nih.gov/2927164/).
- Allen et al. (1995). *J Thorac Cardiovasc Surg*. [Right ventricular perfusion and protection limits of retrograde cardioplegia](https://pubmed.ncbi.nlm.nih.gov/7776676/).
- Matte and del Nido (2012). *J Extra Corpor Technol*. [History and use of del Nido cardioplegia solution at Boston Children's Hospital](https://pubmed.ncbi.nlm.nih.gov/23198389/).
- Ad et al. (2018). *J Thorac Cardiovasc Surg*. [Randomized trial of del Nido versus whole-blood cardioplegia in adults](https://pubmed.ncbi.nlm.nih.gov/29246552/).
- Mick et al. (2015). *J Thorac Cardiovasc Surg*. [del Nido versus Buckberg cardioplegia in adult isolated valve surgery](https://pubmed.ncbi.nlm.nih.gov/25483897/).
- Murkin et al. (1987). *Anesth Analg*. [Cerebral autoregulation and flow-metabolism coupling during CPB](https://pubmed.ncbi.nlm.nih.gov/3113288/).
- Hiraoka et al. (2004). *Clin Pharmacol Ther*. [Unbound propofol concentrations during CPB hemodilution](https://pubmed.ncbi.nlm.nih.gov/15060510/).
- Dawson et al. (1997). *J Cardiothorac Vasc Anesth*. [Total and unbound propofol and midazolam concentrations during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/9263084/).
- Michelsen et al. (2001). *Anesth Analg*. [Remifentanil pharmacokinetics during hypothermic CPB](https://pubmed.ncbi.nlm.nih.gov/11682375/).
- Mathew et al. (2001). *J Clin Anesth*. [Hypothermia and BIS during CPB](https://pubmed.ncbi.nlm.nih.gov/11435056/).
- Wiesenack et al. (2002). *Anesthesiology*. [In vivo isoflurane uptake and elimination across membrane oxygenators during CPB](https://pubmed.ncbi.nlm.nih.gov/12131114/).
- Philipp et al. (2002). *Perfusion*. [Isoflurane transfer limitations across plasma-tight diffusion membrane oxygenators during CPB](https://pubmed.ncbi.nlm.nih.gov/12017384/).
- Prasser et al. (2008). *Eur J Anaesthesiol*. [Sevoflurane elimination across plasma-tight versus conventional oxygenators](https://pubmed.ncbi.nlm.nih.gov/17655810/).
- Nitzschke et al. (2013). *Br J Anaesth*. [Sevoflurane plasma concentration during oxygenator delivery on CPB](https://pubmed.ncbi.nlm.nih.gov/23462192/).
- Rand et al. (2018). *J Artif Organs*. [Inhalative isoflurane sedation with small tidal volumes during venovenous ECMO](https://pubmed.ncbi.nlm.nih.gov/29508167/).
- Scherer et al. (2020). *Crit Care Explor*. [Isoflurane sedation during venoarterial ECMO for cardiogenic shock](https://pubmed.ncbi.nlm.nih.gov/32259109/).
- Morales Castro et al. (2026). *Eur J Drug Metab Pharmacokinet*. [Ex vivo sevoflurane kinetics across extracorporeal membrane oxygenators](https://pubmed.ncbi.nlm.nih.gov/42096041/).
- Shekar et al. (2012). *Crit Care*. [Drug sequestration in whole-blood ECMO circuits](https://pubmed.ncbi.nlm.nih.gov/23068416/).
- Khurana et al. (2023). *J Extra Corpor Technol*. [Saturable propofol adsorption during direct and continuous dosing in ex vivo ECMO circuits](https://pubmed.ncbi.nlm.nih.gov/38099634/).
- Morales Castro et al. (2025). *Ann Am Thorac Soc*. [Propofol and fentanyl PK/PD during venovenous ECMO](https://pubmed.ncbi.nlm.nih.gov/39383576/).
- Nørholt et al. (2026). *ASAIO J*. [Ex vivo ECMO circuit sequestration of remimazolam versus midazolam](https://pubmed.ncbi.nlm.nih.gov/40554619/).
- Inoue et al. (2026). *J Cardiothorac Vasc Anesth*. [Total and unbound remimazolam concentrations during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/41708364/).
- Dasta et al. (1983). *Crit Care Med*. [Nitroglycerin loss to polyurethane bubble-oxygenator cardiopulmonary bypass circuits](https://pubmed.ncbi.nlm.nih.gov/6401237/).
- Booth et al. (1991). *Anesth Analg*. [Nitroglycerin sequestration across bubble versus polypropylene membrane oxygenators](https://pubmed.ncbi.nlm.nih.gov/1900982/).
- Lee et al. (2015). *Clin Toxicol (Phila)*. [Lipid emulsion agglutination and circuit thrombosis during extracorporeal life support](https://pubmed.ncbi.nlm.nih.gov/25634667/).
- Richardson et al. (2021). *ASAIO J*. [ELSO interim guideline consensus statement on adult extracorporeal cardiopulmonary resuscitation](https://pubmed.ncbi.nlm.nih.gov/33627592/).
- Bělohlávek et al. (2012). *Crit Care*. [Coronary and carotid perfusion during venoarterial ECMO in porcine cardiac arrest](https://pubmed.ncbi.nlm.nih.gov/22424292/).
- Engelman et al. (2015). *Ann Thorac Surg*. [STS/SCA/AmSECT guidelines for temperature management during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/26234862/).
- Argenziano et al. (1998). *J Thorac Cardiovasc Surg*. [Predisposing factors and vasopressin treatment for vasodilatory shock after cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/9832689/).
- Hajjar et al. (2017). *Anesthesiology*. [Vasopressin versus norepinephrine in vasoplegic shock after cardiac surgery (VANCS)](https://pubmed.ncbi.nlm.nih.gov/27841822/).
- Leyh et al. (2003). *J Thorac Cardiovasc Surg*. [Methylene blue for norepinephrine-refractory vasoplegia after cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/12830064/).
- Levin et al. (2004). *Ann Thorac Surg*. [Methylene blue for vasoplegic syndrome after cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/14759425/).

### Heparin, protamine, and hemostasis

- Bull et al. (1975). *J Thorac Cardiovasc Surg*. [Individualized heparin and protamine dose-response curve using ACT](https://pubmed.ncbi.nlm.nih.gov/1127967/).
- Shore-Lesserson et al. (2018). *Anesth Analg*. [STS/SCA/AmSECT clinical practice guidelines for anticoagulation during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/29346209/).
- Baugh et al. (1992). *Anesth Analg*. [Heparinase ACT monitoring of heparin-independent coagulopathy during CPB](https://pubmed.ncbi.nlm.nih.gov/1731538/).
- Huyzen et al. (1996). *Ann Thorac Surg*. [In vitro hemodilution effects on celite ACT during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/8694618/).
- Delavenne et al. (2017). *Br J Anaesth*. [Unfractionated heparin PK/PD model during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/28510738/).
- Bjornsson et al. (1982). *Clin Pharmacol Ther*. [Dose-dependent heparin pharmacokinetics by three assay methods](https://pubmed.ncbi.nlm.nih.gov/7053298/).
- Cohen et al. (1977). *Anesth Analg*. [Plasma heparin activity during hypothermic cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/560145/).
- Butterworth et al. (2002). *Ann Thorac Surg*. [Rapid disappearance of protamine in adults after CPB](https://pubmed.ncbi.nlm.nih.gov/12440613/).
- Teoh et al. (2004). *J Thorac Cardiovasc Surg*. [Postoperative protamine infusion and heparin rebound after CPB](https://pubmed.ncbi.nlm.nih.gov/15282457/).
- Mochizuki et al. (1998). *Anesth Analg*. [Excess protamine effects on platelet aggregation and ACT](https://pubmed.ncbi.nlm.nih.gov/9768770/).
- Boer et al. (2018). *Br J Anaesth*. [Anticoagulant and side-effects of protamine in cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/29661409/).
- Hanke et al. (2021). *Asian Cardiovasc Thorac Ann*. [In vitro ROTEM effects of protamine overdose and re-heparinization](https://pubmed.ncbi.nlm.nih.gov/32854516/).
- Horrow (1985). *Anesth Analg*. [Review of protamine toxicity and hemodynamic reactions](https://pubmed.ncbi.nlm.nih.gov/3883848/).
- Lowenstein et al. (1983). *Anesthesiology*. [Catastrophic pulmonary vasoconstriction during protamine reversal](https://pubmed.ncbi.nlm.nih.gov/6638558/).
- Aster (1966). *J Clin Invest*. [Pooling of platelets in the spleen: role in the pathogenesis of "hypersplenic" thrombocytopenia](https://pubmed.ncbi.nlm.nih.gov/5327481/).
- Hiippala et al. (1995). *Anesth Analg*. [Hemostatic factors and replacement of major blood loss with plasma-poor red cell concentrates](https://pubmed.ncbi.nlm.nih.gov/7542432/).
- Chowdhury et al. (2004). *Br J Haematol*. [Coagulation factor increments after standard and 30 mL/kg fresh frozen plasma](https://pubmed.ncbi.nlm.nih.gov/15015971/).
- Ruttmann et al. (2002). *Br J Anaesth*. [Crystalloid and colloid hemodilution effects on coagulation in vascular surgery](https://pubmed.ncbi.nlm.nih.gov/12378657/).
- Mittermayr et al. (2007). *Anesth Analg*. [Hemostatic changes after crystalloid or colloid loading in spine surgery](https://pubmed.ncbi.nlm.nih.gov/17898365/).
- Rippe and Haraldsson (1994). *Physiol Rev*. [Two-pore theory of macromolecular transport across microvascular walls](https://pubmed.ncbi.nlm.nih.gov/8295933/).
- Martini et al. (2005). *J Trauma*. [Independent and combined effects of acidosis and hypothermia on coagulation and bleeding in swine](https://pubmed.ncbi.nlm.nih.gov/15920416/).
- Meng et al. (2003). *J Trauma*. [Effects of temperature and pH on coagulation factor activity and thrombin generation](https://pubmed.ncbi.nlm.nih.gov/14608161/).
- Ternström et al. (2010). *Thromb Res*. [Plasma coagulation factors and platelet counts during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/20580414/).
- Harker et al. (1980). *Blood*. [Mechanism of abnormal bleeding in patients undergoing cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/6448643/).
- Schöchl et al. (2010). *Crit Care*. [ROTEM-guided fibrinogen concentrate and prothrombin complex concentrate in major trauma](https://pubmed.ncbi.nlm.nih.gov/20374650/).
- Haas et al. (2012). *Br J Anaesth*. [Comparison of ROTEM with standard coagulation tests in pediatric surgery](https://pubmed.ncbi.nlm.nih.gov/22086509/).
- Weber et al. (2012). *Anesthesiology*. [Randomized trial of point-of-care ROTEM guidance in coagulopathic cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/22914710/).
- Whiting and DiNardo (2014). *Am J Hematol*. [TEG and ROTEM viscoelastic hemostatic technology and clinical applications](https://pubmed.ncbi.nlm.nih.gov/24123050/).
- Mittermayr et al. (2005). *Br J Anaesth*. [Differentiating heparin and protamine effects by ROTEM in vitro](https://pubmed.ncbi.nlm.nih.gov/16024582/).
- Mittermayr et al. (2009). *Anesth Analg*. [ROTEM detection of residual heparin and excess protamine after cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/19224778/).
- Gertler et al. (2011). *J Cardiothorac Vasc Anesth*. [ROTEM and Multiplate validity at high heparin concentrations and protamine reversal in vitro](https://pubmed.ncbi.nlm.nih.gov/21315618/).
- Baksaas-Aasen et al. (2021). *Intensive Care Med*. [Viscoelastic hemostatic assay augmented protocols in major trauma hemorrhage (ITACTIC)](https://pubmed.ncbi.nlm.nih.gov/33048195/).
- Dirkmann et al. (2008). *Anesth Analg*. [Synergistic hypothermia and acidosis impairment of human whole-blood ROTEM coagulation](https://pubmed.ncbi.nlm.nih.gov/18499589/).
- Dirkmann et al. (2013). *J Trauma Acute Care Surg*. [Acidosis, hypothermia, and tranexamic acid effects on tPA-evoked ROTEM hyperfibrinolysis](https://pubmed.ncbi.nlm.nih.gov/23354242/).
- Dowd et al. (2002). *Anesthesiology*. [Pharmacokinetics of tranexamic acid during cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/12151929/).
- Grassin-Delyle et al. (2013). *Br J Anaesth*. [Population pharmacokinetics of tranexamic acid during adult cardiopulmonary bypass](https://pubmed.ncbi.nlm.nih.gov/23880099/).
- Picetti et al. (2019). *Blood Coagul Fibrinolysis*. [Tranexamic acid concentration needed to inhibit fibrinolysis](https://pubmed.ncbi.nlm.nih.gov/30585835/).
- Zufferey et al. (2021). *Anesthesiology*. [Model-based meta-analysis of tranexamic acid exposure, blood loss, and seizures in cardiac surgery](https://pubmed.ncbi.nlm.nih.gov/33316069/).
- Schöchl et al. (2009). *J Trauma*. [Hyperfibrinolysis after major trauma and thrombelastometry lysis patterns](https://pubmed.ncbi.nlm.nih.gov/19590321/).
- O'Leary et al. (2019). *Gastroenterology*. [AGA clinical practice update on coagulation in cirrhosis](https://pubmed.ncbi.nlm.nih.gov/30986390/).
- Bedreli et al. (2017). *Liver Int*. [Rotational thromboelastometry detection of coagulopathy and factor XIII deficiency in cirrhosis](https://pubmed.ncbi.nlm.nih.gov/27634287/).
- Adam et al. (2020). *World J Gastroenterol*. [Assessment of hemostatic profile in mild to advanced liver cirrhosis](https://pubmed.ncbi.nlm.nih.gov/32536777/).

## Airway, thoracic, and embolic crises

- Apfelbaum et al. (2022). *Anesthesiology*. [ASA practice guidelines for management of the difficult airway](https://pubmed.ncbi.nlm.nih.gov/34762729/).
- Ahmad et al. (2026). *Br J Anaesth*. [Difficult Airway Society 2025 guidelines for unanticipated difficult tracheal intubation](https://pubmed.ncbi.nlm.nih.gov/41203471/).
- Mort (2004b). *Anesth Analg*. [Emergency tracheal intubation complications with repeated laryngoscopic attempts](https://pubmed.ncbi.nlm.nih.gov/15271750/).
- Ma et al. (2025). *Can J Anaesth*. [Perioperative anaphylaxis pathophysiology, diagnosis, and management](https://pubmed.ncbi.nlm.nih.gov/40244358/).
- Chrimes et al. (2022). *Anaesthesia*. [PUMA consensus guideline for preventing unrecognized esophageal intubation](https://pubmed.ncbi.nlm.nih.gov/35977431/).
- Linko et al. (1983). *Acta Anaesthesiol Scand*. [Capnography for detection of accidental esophageal intubation](https://pubmed.ncbi.nlm.nih.gov/6410667/).
- Sum-Ping et al. (1989). *Anesth Analg*. [Expired volume, CO₂, and temperature for detecting esophageal intubation](https://pubmed.ncbi.nlm.nih.gov/2508509/).
- Roberts et al. (2015). *Ann Surg*. [Clinical presentation of tension pneumothorax during spontaneous versus assisted ventilation](https://pubmed.ncbi.nlm.nih.gov/25563887/).
- Nelson et al. (2013). *J Surg Res*. [Hemodynamic collapse and decompression of tension pneumothorax in ventilated swine](https://pubmed.ncbi.nlm.nih.gov/23764307/).
- Eger and Saidman (1965). *Anesthesiology*. [Nitrous oxide expansion of closed canine pneumothorax](https://pubmed.ncbi.nlm.nih.gov/14257336/).
- McIntyre and Sasahara (1971). *Am J Cardiol*. [Hemodynamic response to acute pulmonary embolism without prior cardiopulmonary disease](https://pubmed.ncbi.nlm.nih.gov/5155756/).
- Eriksson et al. (1989). *Chest*. [Alveolar dead space and arterial-to-end-tidal CO₂ gradient in pulmonary embolism](https://pubmed.ncbi.nlm.nih.gov/2752819/).
- Marti et al. (2015). *Eur Heart J*. [Systemic thrombolytic therapy and major bleeding in acute pulmonary embolism](https://pubmed.ncbi.nlm.nih.gov/24917641/).
- Dalla-Volta et al. (1992). *J Am Coll Cardiol*. [PAIMS 2: alteplase combined with heparin versus heparin in acute pulmonary embolism](https://pubmed.ncbi.nlm.nih.gov/1512328/).
- Meneveau et al. (1998). *J Am Coll Cardiol*. [Two-hour streptokinase versus alteplase in acute massive pulmonary embolism](https://pubmed.ncbi.nlm.nih.gov/9562007/).
- Mirski et al. (2007). *Anesthesiology*. [Diagnosis and treatment of vascular air embolism](https://pubmed.ncbi.nlm.nih.gov/17197859/).
- Iwabuchi et al. (1986). *Am J Physiol*. [Dural sinus pressure and sitting jugular collapse in human neurosurgery](https://pubmed.ncbi.nlm.nih.gov/3513626/).
- Giebler et al. (1998). *Br J Anaesth*. [PEEP effects on venous air embolism and hemodynamics during sitting neurosurgery](https://pubmed.ncbi.nlm.nih.gov/9505774/).
- Toung et al. (2000). *J Appl Physiol*. [PEEP and cerebral venous pressure during head-elevated positioning in dogs](https://pubmed.ncbi.nlm.nih.gov/10658034/).
- Munson and Merrick (1966). *Anesthesiology*. [Nitrous oxide effect on lethal venous air embolism in rabbits](https://pubmed.ncbi.nlm.nih.gov/5924551/).
- Owen and Cheney (1987). *Anesthesiology*. [Endobronchial intubation: a preventable complication](https://pubmed.ncbi.nlm.nih.gov/3605754/).
- Sitzwohl et al. (2010). *BMJ*. [Endobronchial intubation detected by insertion depth, bilateral auscultation, or chest movement](https://pubmed.ncbi.nlm.nih.gov/21062875/).
- Lobato et al. (1998). *Anesth Analg*. [Pneumoperitoneum as a risk factor for endobronchial intubation during laparoscopic surgery](https://pubmed.ncbi.nlm.nih.gov/9459238/).
- Kim et al. (2007b). *Acta Anaesthesiol Scand*. [Tracheal shortening during laparoscopic gynecologic surgery](https://pubmed.ncbi.nlm.nih.gov/17181537/).
- Chang et al. (2010). *Eur J Anaesthesiol*. [Endotracheal tube displacement during robot-assisted radical prostatectomy](https://pubmed.ncbi.nlm.nih.gov/19918180/).
- Ezri et al. (2006). *J Clin Anesth*. [Chest auscultation versus Rapiscope for accidental bronchial intubation during laparoscopy](https://pubmed.ncbi.nlm.nih.gov/16563329/).
- Benumof et al. (1987). *Anesthesiology*. [Margin of safety in positioning modern double-lumen endotracheal tubes](https://pubmed.ncbi.nlm.nih.gov/3674473/).
- Spaeth et al. (2016). *J Cardiothorac Vasc Anesth*. [Characteristics of double-lumen tubes and bronchial airway pressure](https://pubmed.ncbi.nlm.nih.gov/27521966/).
- Szegedi et al. (1997). *Anesth Analg*. [Airway pressure changes during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/9141927/).
- Slinger and Lesiuk (1998). *J Cardiothorac Vasc Anesth*. [Flow resistances of disposable double-lumen, single-lumen, and Univent tubes](https://pubmed.ncbi.nlm.nih.gov/9583542/).
- Kaneko et al. (1966). *J Appl Physiol*. [Regional distribution of ventilation and perfusion as a function of body position](https://pubmed.ncbi.nlm.nih.gov/5912746/).
- Szegedi et al. (2010). *Acta Anaesthesiol Scand*. [Gravity as a determinant of oxygenation during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/20397977/).
- Klingstedt et al. (1990). *Acta Anaesthesiol Scand*. [Ventilation-perfusion relationships and atelectasis in supine and lateral positions](https://pubmed.ncbi.nlm.nih.gov/2239113/).
- Ko et al. (2009). *Anesth Analg*. [Air in the inspired gas mixture delays non-ventilated lung collapse during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/19299766/).
- Pfitzner et al. (2001). *Anaesthesia*. [Speed of non-ventilated lung collapse with nitrous oxide in sheep](https://pubmed.ncbi.nlm.nih.gov/11576094/).
- Marshall and Marshall (1983). *J Appl Physiol Respir Environ Exerc Physiol*. [Site and sensitivity for stimulation of hypoxic pulmonary vasoconstriction](https://pubmed.ncbi.nlm.nih.gov/6629907/).
- Talbot et al. (2005). *J Appl Physiol*. [Two temporal components of the human pulmonary vascular response to isocapnic hypoxia](https://pubmed.ncbi.nlm.nih.gov/15542574/).
- Cho et al. (2017). *BMC Anesthesiol*. [Desflurane-remifentanil versus propofol-remifentanil oxygenation during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/28100177/).
- Schorer et al. (2023). *Br J Anaesth*. [Component network meta-analysis of pharmacological effects on shunt during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/36939497/).
- Domino and Pinsky (1990). *Am J Physiol*. [Effect of positive end-expiratory pressure on hypoxic pulmonary vasoconstriction in dogs](https://pubmed.ncbi.nlm.nih.gov/2204276/).
- Fujiwara et al. (2001). *J Clin Anesth*. [PEEP and CPAP effects on oxygenation and shunt during propofol one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/11704442/).
- Slinger et al. (2001). *Anesthesiology*. [Static compliance curve, PEEP, and oxygenation during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/11684977/).
- Michelet et al. (2005). *Br J Anaesth*. [Effects of PEEP on oxygenation and respiratory mechanics during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/15980044/).
- Spadaro et al. (2018). *Anesthesiology*. [Ventilation-perfusion mismatch and mechanics across PEEP during protective one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/29215365/).
- Alfery et al. (1981). *Anesthesiology*. [Nonventilated-lung CPAP and blood flow restriction during canine one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/7027828/).
- Hogue (1994). *Anesth Analg*. [Low-level nonventilated-lung CPAP during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/7639380/).
- Karzai and Schwarzkopf (2009). *Anesthesiology*. [Hypoxemia during one-lung ventilation: prediction, prevention, and treatment](https://pubmed.ncbi.nlm.nih.gov/19417615/).
- Kim et al. (2012b). *Korean J Anesthesiol*. [Incremental non-dependent CPAP effects on oxygenation and shunt during one-lung ventilation](https://pubmed.ncbi.nlm.nih.gov/22474553/).
- Holt et al. (1960). *Circ Res*. [Pericardial and ventricular pressure in dogs](https://pubmed.ncbi.nlm.nih.gov/13715537/).
- Freeman and LeWinter (1984). *Circ Res*. [Pericardial adaptations during chronic cardiac dilation in dogs](https://pubmed.ncbi.nlm.nih.gov/6230171/).
- Freeman and Little (1986). *Am J Physiol*. [In situ and in vitro pericardial pressure-volume relation in dogs](https://pubmed.ncbi.nlm.nih.gov/3740294/).
- Shabetai (2004). *Heart*. [Pericardial effusion hemodynamic spectrum](https://pubmed.ncbi.nlm.nih.gov/14966038/).
- Möller et al. (1979). *Br J Anaesth*. [Hemodynamics of baboon cardiac tamponade during spontaneous and positive-pressure ventilation](https://pubmed.ncbi.nlm.nih.gov/109108/).
- Kingma et al. (1987). *Ann Biomed Eng*. [Pericardial, pleural, and esophageal pressures during PEEP and volume loading in dogs](https://pubmed.ncbi.nlm.nih.gov/3310760/).
- Smiseth et al. (1996). *J Am Coll Cardiol*. [Intraoperative human pericardial pressure transmission during PEEP ventilation](https://pubmed.ncbi.nlm.nih.gov/8522690/).
- Reddy et al. (1978). *Circulation*. [Hemodynamic observations in human cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/668074/).
- Reddy et al. (1990). *Am J Cardiol*. [Spectrum of hemodynamic changes in cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/2251997/).
- Boltwood (1987). *Circulation*. [Ventricular performance related to transmural filling pressure in clinical cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/3568311/).
- Fowler et al. (1988). *J Am Coll Cardiol*. [Right versus left heart compression in experimental cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/3379203/).
- Cogswell et al. (1986). *Am J Physiol*. [Adrenergic and angiotensin roles in peripheral resistance during canine cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/3022609/).
- Curtiss et al. (1988). *Am Heart J*. [Pulsus paradoxus definition and relation to cardiac tamponade severity](https://pubmed.ncbi.nlm.nih.gov/3341174/).
- Massumi et al. (1973). *N Engl J Med*. [Reversed pulsus paradoxus under positive-pressure ventilation](https://pubmed.ncbi.nlm.nih.gov/4584188/).
- Faehnrich et al. (2003). *J Cardiothorac Vasc Anesth*. [Positive-pressure ventilation effects on transmitral Doppler variation in cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/12635060/).
- Armstrong et al. (1982b). *Circulation*. [Echocardiographic right ventricular diastolic collapse in cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/7074806/).
- Gillam et al. (1983). *Circulation*. [Echocardiographic right atrial systolic collapse in cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/6861307/).
- Appleton et al. (1988). *J Am Coll Cardiol*. [Respiratory variation in transvalvular Doppler velocities in cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/3281990/).
- Himelman et al. (1988). *J Am Coll Cardiol*. [Inferior vena cava plethora with blunted respiratory response in cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/3192844/).
- Sagristà-Sauleda et al. (2008). *Circulation*. [Hemodynamic effects of volume expansion in patients with cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/18332261/).
- Hoit et al. (1990). *J Am Coll Cardiol*. [Saline and dobutamine hemodynamics in experimental canine cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/2254561/).
- Millard et al. (1983). *J Am Coll Cardiol*. [Dextran, hydralazine, isoproterenol, and amrinone in experimental canine tamponade](https://pubmed.ncbi.nlm.nih.gov/6189872/).
- Koller et al. (1983). *Anesth Analg*. [Effects of hypo-, normo-, and hypercarbia in dogs with acute cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/6402955/).
- Madhivathanan et al. (2020). *BJA Educ*. [Perioperative implications of pericardial effusions and cardiac tamponade](https://pubmed.ncbi.nlm.nih.gov/33456955/).

## Laparoscopic pneumoperitoneum

- Joris et al. (1993). *Anesth Analg*. [Hemodynamic changes during laparoscopic cholecystectomy](https://pubmed.ncbi.nlm.nih.gov/8484509/).
- Joris et al. (1998). *J Am Coll Cardiol*. [Laparoscopic hemodynamic and endocrine responses and effects of clonidine](https://pubmed.ncbi.nlm.nih.gov/9809953/).
- Melville et al. (1985). *Br J Surg*. [Peritoneal and visceral stimuli for vasopressin release during intra-abdominal surgery](https://pubmed.ncbi.nlm.nih.gov/4084755/).
- Fahy et al. (1995). *Anesth Analg*. [Respiratory mechanics during laparoscopic CO₂ pneumoperitoneum](https://pubmed.ncbi.nlm.nih.gov/7574004/).
- Sprung et al. (2002). *Anesth Analg*. [Respiratory mechanics during pneumoperitoneum in normal-weight and morbidly obese patients](https://pubmed.ncbi.nlm.nih.gov/11973218/).
- Nguyen et al. (2004). *Surg Endosc*. [Effects of pneumoperitoneum on intraoperative pulmonary mechanics and gas exchange during laparoscopic gastric bypass](https://pubmed.ncbi.nlm.nih.gov/14625752/).
- Kazama et al. (1996). *Br J Anaesth*. [Carbon dioxide output in laparoscopic cholecystectomy](https://pubmed.ncbi.nlm.nih.gov/8652326/).
- Valenza et al. (2007). *Anesthesiology*. [Beach-chair position, PEEP, and pneumoperitoneum effects on respiratory mechanics in morbid obesity](https://pubmed.ncbi.nlm.nih.gov/18073547/).
- Loring et al. (2014). *J Appl Physiol*. [Chest-wall versus lung elastance during pneumoperitoneum in obese adults](https://pubmed.ncbi.nlm.nih.gov/25213641/).
- Mazzinari et al. (2020). *Anesthesiology*. [Intra-abdominal pressure targeted PEEP during laparoscopic surgery](https://pubmed.ncbi.nlm.nih.gov/32011334/).
- Andersson et al. (2005). *Anesthesiology*. [Carbon dioxide pneumoperitoneum and atelectasis on spiral computed tomography](https://pubmed.ncbi.nlm.nih.gov/15681942/).
- Tan et al. (1992). *Can J Anaesth*. [CO₂ absorption and gas exchange during pelvic laparoscopy](https://pubmed.ncbi.nlm.nih.gov/1394755/).
- Mullett et al. (1993). *Anesth Analg*. [Pulmonary CO₂ elimination during intraperitoneal and extraperitoneal insufflation](https://pubmed.ncbi.nlm.nih.gov/8452278/).
- Odeberg et al. (1994). *Acta Anaesthesiol Scand*. [Hemodynamic effects of pneumoperitoneum and posture during propofol anesthesia](https://pubmed.ncbi.nlm.nih.gov/8023669/).
- Hirvonen et al. (2000). *Surg Endosc*. [Hemodynamic effects of anesthesia, head-up tilt, and carbon dioxide pneumoperitoneum](https://pubmed.ncbi.nlm.nih.gov/10741448/).
- Kashtan et al. (1981). *J Surg Res*. [Hemodynamic effects of increased abdominal pressure in dogs](https://pubmed.ncbi.nlm.nih.gov/7230773/).
- Takata et al. (1990). *J Appl Physiol*. [Effects of abdominal pressure on venous return and abdominal vascular zone conditions in dogs](https://pubmed.ncbi.nlm.nih.gov/2076989/).
- Demyttenaere et al. (2007). *Surg Endosc*. [Effect of pneumoperitoneum on renal perfusion and function](https://pubmed.ncbi.nlm.nih.gov/17160650/).

## Surgical positioning

- Sibbald et al. (1979). *Crit Care Med*. [Hemodynamic effects of the Trendelenburg position in hypotensive and normotensive patients](https://pubmed.ncbi.nlm.nih.gov/467083/).
- Terai et al. (1995). *Am J Emerg Med*. [Mild Trendelenburg effects on central hemodynamics and internal jugular vein flow](https://pubmed.ncbi.nlm.nih.gov/7755812/).
- Geerts et al. (2012). *J Clin Anesth*. [Review of Trendelenburg position versus passive leg raising](https://pubmed.ncbi.nlm.nih.gov/23228872/).
- Kalmar et al. (2010). *Br J Anaesth*. [Cardiovascular, cerebrovascular, and respiratory homeostasis during steep Trendelenburg and pneumoperitoneum](https://pubmed.ncbi.nlm.nih.gov/20167583/).
- Lestar et al. (2011). *Anesth Analg*. [Hemodynamic perturbations during 45-degree Trendelenburg robotic prostatectomy](https://pubmed.ncbi.nlm.nih.gov/21233502/).
- Cinnella et al. (2013). *Anesthesiology*. [Recruitment maneuver and PEEP effects on respiratory mechanics during laparoscopic surgery](https://pubmed.ncbi.nlm.nih.gov/23196259/).
- Fahy et al. (1996). *J Clin Anesth*. [Trendelenburg and reverse Trendelenburg posture effects on lung and chest-wall mechanics](https://pubmed.ncbi.nlm.nih.gov/8703461/).
- Brandão et al. (2019). *Anesth Analg*. [Global and regional respiratory mechanics during robotic-assisted laparoscopic Trendelenburg surgery](https://pubmed.ncbi.nlm.nih.gov/31743177/).
- Grieco et al. (2019b). *Anesthesiology*. [Complete airway closure during Trendelenburg pneumoperitoneum in obese patients](https://pubmed.ncbi.nlm.nih.gov/30882475/).
- Shono et al. (2020). *Anesthesiology*. [PEEP and ventilation distribution during pneumoperitoneum with steep Trendelenburg](https://pubmed.ncbi.nlm.nih.gov/31770148/).
- Tharp et al. (2020). *Anesthesiology*. [Body habitus, pneumoperitoneum, and Trendelenburg effects on pulmonary mechanics](https://pubmed.ncbi.nlm.nih.gov/32675698/).
- Covotta et al. (2024). *J Clin Anesth*. [Recruitment-to-inflation ratio and airway opening pressure during non-obese Trendelenburg laparoscopy](https://pubmed.ncbi.nlm.nih.gov/39106592/).
- Ukere et al. (2016). *Br J Anaesth*. [Electrical impedance tomography assessment of regional ventilation across body positions](https://pubmed.ncbi.nlm.nih.gov/27440635/).
- Schramm et al. (2014). *Anaesthesia*. [Time course of cerebrovascular autoregulation during extreme Trendelenburg positioning](https://pubmed.ncbi.nlm.nih.gov/24256501/).
- Robba et al. (2016). *Br J Anaesth*. [Non-invasive intracranial pressure assessment during pneumoperitoneum and Trendelenburg positioning](https://pubmed.ncbi.nlm.nih.gov/27956677/).
- Mavrocordatos et al. (2000). *J Neurosurg Anesthesiol*. [Neck position and head elevation effects on intracranial pressure in anesthetized patients](https://pubmed.ncbi.nlm.nih.gov/10636614/).
- Gannedahl et al. (1996). *Acta Anaesthesiol Scand*. [Posture and pneumoperitoneum effects on left ventricular filling during propofol anesthesia](https://pubmed.ncbi.nlm.nih.gov/8848913/).
- Feldman et al. (1992). *J Neurosurg*. [Head elevation effects on intracranial pressure, cerebral perfusion pressure, and cerebral blood flow](https://pubmed.ncbi.nlm.nih.gov/1730949/).
- Tankisi and Cold (2007). *J Neurosurg*. [Reverse Trendelenburg position and intracranial pressure during craniotomy](https://pubmed.ncbi.nlm.nih.gov/17410706/).
- Ramos et al. (2024). *Neurocrit Care*. [Head elevation effects on intracranial pressure and cerebral perfusion pressure meta-analysis](https://pubmed.ncbi.nlm.nih.gov/38886326/).
- Perilli et al. (2000). *Anesth Analg*. [Reverse Trendelenburg respiratory mechanics and gas exchange in morbid obesity](https://pubmed.ncbi.nlm.nih.gov/11094011/).
- Boyce et al. (2003). *Obes Surg*. [Reverse Trendelenburg positioning and safe apnea time in morbid obesity](https://pubmed.ncbi.nlm.nih.gov/12630606/).
- Pelosi et al. (1995). *Anesth Analg*. [Prone positioning respiratory mechanics, FRC, and oxygenation during general anesthesia](https://pubmed.ncbi.nlm.nih.gov/7726438/).
- Palmon et al. (1998). *Anesth Analg*. [Frame dependence of pulmonary mechanics in the prone position](https://pubmed.ncbi.nlm.nih.gov/9806704/).
- Kumaresan et al. (2018). *Anesthesiology*. [Prone positioning effects on transpulmonary pressures and end-expiratory lung volume](https://pubmed.ncbi.nlm.nih.gov/29521672/).
- Nyrén et al. (2010). *Anesthesiology*. [Regional lung ventilation and perfusion in prone versus supine ventilated humans](https://pubmed.ncbi.nlm.nih.gov/20179506/).
- Henderson et al. (2013). *J Appl Physiol*. [Gravitational ventilation-perfusion uniformity in prone versus supine human lungs](https://pubmed.ncbi.nlm.nih.gov/23620488/).
- Guérin et al. (2013). *N Engl J Med*. [Prone positioning in severe ARDS (PROSEVA)](https://pubmed.ncbi.nlm.nih.gov/23688302/).
- Vieillard-Baron et al. (2007). *Chest*. [Prone positioning unloading of the right ventricle in severe ARDS](https://pubmed.ncbi.nlm.nih.gov/17925425/).
- McNulty et al. (1992). *J Clin Anesth*. [Prone positioning effects on inferior vena cava pressure and surgical bleeding](https://pubmed.ncbi.nlm.nih.gov/1610579/).
- Toyota and Amaki (1998). *J Clin Anesth*. [Transesophageal echocardiographic hemodynamics of the prone position](https://pubmed.ncbi.nlm.nih.gov/9526935/).
- Sudheer et al. (2006). *Anaesthesia*. [Prone hemodynamic responses under propofol TIVA versus inhalation anesthesia](https://pubmed.ncbi.nlm.nih.gov/16430566/).
- Xia et al. (2016). *J Clin Anesth*. [Enhanced ephedrine pressor response in the prone versus supine position](https://pubmed.ncbi.nlm.nih.gov/27185685/).
- Nekludov et al. (2006). *Acta Anaesthesiol Scand*. [Prone positioning effects on oxygenation and intracranial pressure](https://pubmed.ncbi.nlm.nih.gov/16923086/).
- Roth et al. (2014). *Neurocrit Care*. [Intracranial pressure during prone positioning in acute brain injury](https://pubmed.ncbi.nlm.nih.gov/24985500/).
- Mazer et al. (2003). *Resuscitation*. [Pilot study of reverse cardiopulmonary resuscitation in the prone position](https://pubmed.ncbi.nlm.nih.gov/12804805/).
- Douma et al. (2020). *Resuscitation*. [Prone cardiopulmonary resuscitation scoping review](https://pubmed.ncbi.nlm.nih.gov/32707142/).
- Ibañez and Raurich (1982). *Intensive Care Med*. [Normal functional residual capacity in sitting versus supine adults](https://pubmed.ncbi.nlm.nih.gov/7119270/).
- van Lieshout et al. (2005). *Acta Anaesthesiol Scand*. [Stroke volume and thoracic fluid content during head-up and head-down tilt in humans](https://pubmed.ncbi.nlm.nih.gov/16146465/).
- Bundgaard-Nielsen et al. (2009). *Acta Anaesthesiol Scand*. [Stroke volume, cardiac output, and cardiac filling across graded head-up and head-down tilt](https://pubmed.ncbi.nlm.nih.gov/19650800/).
- Dalrymple et al. (1979). *Br J Anaesth*. [Cardiorespiratory effects of the sitting position in neurosurgery](https://pubmed.ncbi.nlm.nih.gov/518805/).
- Buhre et al. (2000). *Br J Anaesth*. [Intrathoracic blood volume redistribution in the sitting position](https://pubmed.ncbi.nlm.nih.gov/10793596/).
- Larsen et al. (2014). *Front Physiol*. [Cardiovascular responses to beach-chair versus supine induction of anesthesia](https://pubmed.ncbi.nlm.nih.gov/24904427/).
- Trentman et al. (2011). *Can J Anaesth*. [Preoperative antihypertensive therapy and hypotension during beach-chair shoulder surgery](https://pubmed.ncbi.nlm.nih.gov/21863352/).
- Drummond (2019). *Anesth Analg*. [Hydrostatic arterial pressure gradient and cerebral perfusion pressure in upright postures](https://pubmed.ncbi.nlm.nih.gov/30883421/).
- Valdueza et al. (2000). *Lancet*. [Postural collapse of internal jugular venous outflow](https://pubmed.ncbi.nlm.nih.gov/10675123/).
- Gisolf et al. (2004). *J Physiol*. [Cerebral venous outflow partitioning across posture and central venous pressure](https://pubmed.ncbi.nlm.nih.gov/15284348/).
- Pohl and Cullen (2005). *J Clin Anesth*. [Cerebral ischemia during upright beach-chair shoulder surgery](https://pubmed.ncbi.nlm.nih.gov/16171668/).
- McCulloch et al. (2010). *Anaesth Intensive Care*. [Beach-chair relative hypotension and middle cerebral artery blood velocity](https://pubmed.ncbi.nlm.nih.gov/20514957/).
- Liguori et al. (1998). *Anesth Analg*. [Hypotensive-bradycardic events during sitting shoulder arthroscopy](https://pubmed.ncbi.nlm.nih.gov/9842820/).
- Sia et al. (2003). *Anesth Analg*. [Exogenous epinephrine and hypotensive-bradycardic events in the sitting position](https://pubmed.ncbi.nlm.nih.gov/12873958/).
- Tantry et al. (2020). *Indian J Anaesth*. [Systematic review of adverse heart-rate responses in the beach-chair position](https://pubmed.ncbi.nlm.nih.gov/32934399/).
- Black et al. (1988). *Anesthesiology*. [Venous air embolism and outcome in sitting versus horizontal posterior fossa craniectomy](https://pubmed.ncbi.nlm.nih.gov/3389566/).

## Neuraxial anesthesia

- Veering et al. (1988). *Br J Anaesth*. [Age and spinal spread of hyperbaric bupivacaine](https://pubmed.ncbi.nlm.nih.gov/3345280/).
- Sinclair et al. (1982). *Br J Anaesth*. [Trendelenburg position effects on hyperbaric bupivacaine spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/7073918/).
- Alston (1988). *Br J Anaesth*. [Plain versus hyperbaric spinal bupivacaine administered to seated patients](https://pubmed.ncbi.nlm.nih.gov/3190969/).
- Hajian et al. (2017). *Anesth Pain Med*. [Sitting duration after hyperbaric bupivacaine spinal anesthesia for cesarean delivery](https://pubmed.ncbi.nlm.nih.gov/28920051/).
- Loke et al. (2002). *Anaesthesia*. [Head-up tilt effects on hyperbaric bupivacaine subarachnoid spread](https://pubmed.ncbi.nlm.nih.gov/11871954/).
- Kim et al. (2007a). *Br J Anaesth*. [Early Trendelenburg rescue tilt for hyperbaric bupivacaine spinal spread](https://pubmed.ncbi.nlm.nih.gov/17283005/).
- Ariyama et al. (2009). *J Clin Anesth*. [Time-dependent gravitational spread and fixation of spinal bupivacaine](https://pubmed.ncbi.nlm.nih.gov/19833273/).
- Norris (1990). *Anesthesiology*. [Height, weight, and vertebral length in hyperbaric bupivacaine spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/2310028/).
- Schnider et al. (1996). *Anesthesiology*. [Population pharmacodynamics and height and weight covariates for plain bupivacaine spinal block](https://pubmed.ncbi.nlm.nih.gov/8853080/).
- Freund et al. (1967). *Anesthesiology*. [Ventilatory reserve and sensory-motor dissociation during high spinal and epidural anesthesia](https://pubmed.ncbi.nlm.nih.gov/6035013/).
- COMET Study Group UK (2001). *Lancet*. [Low-dose mobile versus traditional epidural analgesia and motor block](https://pubmed.ncbi.nlm.nih.gov/11454372/).
- Ward et al. (1965). *JAMA*. [Hemodynamics of spinal, plain epidural, and epinephrine-containing epidural anesthesia](https://pubmed.ncbi.nlm.nih.gov/5899742/).
- Rooke et al. (1997). *Anesth Analg*. [Spinal anesthesia hemodynamics and organ blood volume shifts in elderly men](https://pubmed.ncbi.nlm.nih.gov/9212130/).
- Caplan et al. (1988). *Anesthesiology*. [Unexpected cardiac arrest during spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/3337390/).
- Pollard (2001). *Anesth Analg*. [Cardiac arrest during spinal anesthesia and Bezold-Jarisch reflex mechanisms](https://pubmed.ncbi.nlm.nih.gov/11133639/).
- Kinsella and Tuckey (2001). *Br J Anaesth*. [Perioperative bradycardia, vasovagal syncope, and the Bezold-Jarisch reflex](https://pubmed.ncbi.nlm.nih.gov/11573596/).
- Campagna and Carter (2003). *Anesthesiology*. [Clinical relevance of the Bezold-Jarisch reflex](https://pubmed.ncbi.nlm.nih.gov/12717149/).
- Seow et al. (1982). *Anesthesiology*. [Lidocaine and bupivacaine mixtures for lumbar epidural blockade](https://pubmed.ncbi.nlm.nih.gov/7036799/).
- Burm et al. (1986). *Anesth Analg*. [Effects of epinephrine on plasma concentration profiles during epidural lidocaine and bupivacaine anesthesia](https://pubmed.ncbi.nlm.nih.gov/3777457/).
- Abboud et al. (1989). *Reg Anesth*. [Bupivacaine, butorphanol, and epinephrine for obstetric epidural anesthesia](https://pubmed.ncbi.nlm.nih.gov/2486646/).
- Allam et al. (2008). *Anaesthesia*. [Epidural lidocaine-bicarbonate-adrenaline versus levobupivacaine top-up for emergency cesarean section](https://pubmed.ncbi.nlm.nih.gov/18289229/).
- Badheka et al. (2017). *Indian J Anaesth*. [Fractionated versus single-bolus hyperbaric bupivacaine spinal anesthesia for cesarean section](https://pubmed.ncbi.nlm.nih.gov/28216705/).
- Fagraeus et al. (1983). *Anesthesiology*. [Spread of epidural lidocaine analgesia in early pregnancy](https://pubmed.ncbi.nlm.nih.gov/6824173/).
- Hirabayashi et al. (1995). *Br J Anaesth*. [Subarachnoid hyperbaric amethocaine spread across pregnancy trimesters](https://pubmed.ncbi.nlm.nih.gov/7734254/).
- Lee et al. (2009b). *J Clin Anesth*. [Second-trimester hyperbaric bupivacaine spinal sensory spread in pregnancy](https://pubmed.ncbi.nlm.nih.gov/20006255/).
- Kopp et al. (2026). *Reg Anesth Pain Med*. [ASRA 5th edition guidelines for regional anesthesia during antithrombotic or thrombolytic therapy](https://pubmed.ncbi.nlm.nih.gov/39880411/).
- Liu et al. (1996). *Anesthesiology*. [Dose-response characteristics of spinal bupivacaine in volunteers](https://pubmed.ncbi.nlm.nih.gov/8873542/).
- Abdallah et al. (2013). *Anesth Analg*. [Meta-analysis of intravenous dexmedetomidine prolongation of spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/23632057/).
- Lee et al. (2014). *Korean J Anesthesiol*. [Single-dose intravenous dexmedetomidine prolongation of bupivacaine spinal anesthesia](https://pubmed.ncbi.nlm.nih.gov/25368783/).
- Langesæter et al. (2008). *Anesthesiology*. [Continuous invasive blood pressure and cardiac output monitoring during cesarean delivery](https://pubmed.ncbi.nlm.nih.gov/18946298/).
- Dyer et al. (2009). *Anesthesiology*. [Ephedrine, phenylephrine, and oxytocin hemodynamics during spinal anesthesia for cesarean delivery](https://pubmed.ncbi.nlm.nih.gov/19741494/).
- Ngan Kee et al. (2015). *Anesthesiology*. [Norepinephrine versus phenylephrine during spinal anesthesia for cesarean delivery](https://pubmed.ncbi.nlm.nih.gov/25635593/).

## Scenario guidance

- Stanford Anesthesia Cognitive Aid Program (2022). [Emergency Manual v4.4](https://web.stanford.edu/dept/anesthesia/em/epic-manual.pdf).
- American Heart Association (2025). [Adult cardiac arrest algorithm](https://cpr.heart.org/-/media/CPR-Files/CPR-Guidelines-Files/2025-Algorithms/Algorithm-ACLS-CA-250527.pdf).
- Merck (2026). [Bridion (sugammadex) prescribing information](https://www.merck.com/product/usa/pi_circulars/b/bridion/bridion_pi.pdf).
- Blink Device Company (2024). [TwitchView operating manual](https://www.blinkdc.com/hubfs/PN00211%20TwitchView%20IFU%20Rev%20N.pdf).
- ANZAAG and ANZCA (2022). [Immediate management of perioperative anaphylaxis in adults](https://www.anzca.edu.au/getContentAsset/d38d29ae-74f0-4136-8372-1d342c594e11/80feb437-d24d-46b8-a858-4a2a28b9b970/Anaphylaxis-Card-1-Adult-Immediate-Management-2022.pdf?language=en).
- Prescott et al. (2026). *Crit Care Med*. [Surviving Sepsis Campaign guidelines for sepsis and septic shock](https://pubmed.ncbi.nlm.nih.gov/41869847/).
- Kietaibl et al. (2023). *Eur J Anaesthesiol*. [ESAIC guidelines for severe perioperative bleeding](https://pubmed.ncbi.nlm.nih.gov/36855941/).
- Xing et al. (2018). *Pain Med*. [Lidocaine pretreatment for propofol injection pain](https://pubmed.ncbi.nlm.nih.gov/28525614/).
- Anesthesia Patient Safety Foundation (2019). [Nitrogen contamination of an operating room oxygen pipeline](https://www.apsf.org/article/nitrogen-contamination-of-operating-room-oxygen-pipeline/).
- Malignant Hyperthermia Association of the United States. [Managing a crisis](https://www.mhaus.org/healthcare-professionals/managing-a-crisis/).
- Glahn et al. (2025). *Br J Anaesth*. [European Malignant Hyperthermia Group guidelines for malignant hyperthermia crisis](https://pubmed.ncbi.nlm.nih.gov/39482150/).
