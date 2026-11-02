# MedCaseReasoning (test split): inspection

Columns: Unnamed: 0, pmcid, title, journal, article_link, publication_date, text, case_prompt, diagnostic_reasoning, final_diagnosis

Cases: 897. Distinct final diagnoses: 783.

Sentences per presentation: median 11 (10th to 90th percentile 7 to 17; range 1 to 28). Characters: median 1462.

Cases with at least k sentences: 4: 895, 6: 877, 8: 796, 10: 635, 15: 198

Diagnosis string appears verbatim in the presentation: 59 cases (6.6%). Every content word of the diagnosis appears: 92 (10.3%).

Reasoning names alternatives (differential, ruled out, considered, less likely and similar): 767 (85.5%).

Most common diagnoses: sarcoidosis (11); tuberculosis (6); acute disseminated encephalomyelitis (5); eosinophilic myocarditis (5); leiomyosarcoma (4); igg4 related disease (4); hemophagocytic lymphohistiocytosis (4); dress syndrome (3); multiple sclerosis (3); solitary fibrous tumor (3); diabetic myonecrosis (3); germinoma (3); rosai dorfman disease (3); histoplasmosis (3); constrictive pericarditis (3)


## Examples

### Case 192 (11 sentences)

**Presentation:**

1. A 16-year-old adolescent presented with an extensive, pruritic rash that began abruptly 1 week earlier.
2. The lesions were annular, arciform, or polycyclic, erythematous with an edematous peripheral border and a pale or ecchymotic center, distributed on the trunk, limbs, and face, with sparing of the palms and soles.
3. Individual lesions were labile, resolving entirely within 24 hours, and dermographism was present.
4. There was no edema of the extremities.
5. There were no ulcerations of the oral or genital mucosa, and no target lesions.
6. The throat was mildly erythematous.
7. He was in good general condition and reported a 10-day history of cough and rhinorrhea.
8. He had no significant past medical history, no known allergies, no recent medications, and no recent vaccinations.
9. Laboratory studies revealed a C-reactive protein level of 50 mg/L (normal <5 mg/L) and a normal leukocyte count.
10. Viral serologies for EBV, CMV, parvovirus, and hepatitis were negative, as was the antinuclear factor.
11. A SARS-CoV-2 PCR test was also negative.

**Final diagnosis:** urticaria multiforme

**Reasoning (first 1,500 characters):**

1. Considered erythema multiforme — “There is no ulceration of the oral or genital mucosa, nor are there any target lesions.” 2. Considered acute hemorrhagic edema of infants — “The extremities are not edematous.” 3. Considered pseudo‐serum sickness — “the pruritic and migratory nature of the lesions, as well as the presence of dermographism and the absence of residual pigmentation, are clinical criteria in favor of urticaria multiforme.”

Other fields: {"Unnamed: 0": "2898", "pmcid": "PMC9440340", "title": "Urticaria multiforme in an adolescent: A rare benign rash not to be ignored", "journal": "Clinical Case Reports", "article_link": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9440340/", "publication_date": "2022-09-02", "text": "1 INTRODUCTION Urticaria multiforme, first described in 1997, also known as acute annular urticaria, is a clinical variant of acute urticaria, which mainly affects children aged from 4\u00a0months to 4\u2009yea"}

### Case 384 (14 sentences)

**Presentation:**

1. A previously healthy 7-year-old girl with no personal or family history of bleeding presented to the pediatric emergency department with recurrent self-limiting epistaxis.
2. Examination by otolaryngology showed a bleeding varicose vessel on the nasal septum, and oral tranexamic acid was prescribed.
3. One week later, she was readmitted with frequent episodes of epistaxis and new-onset fatigue.
4. Blood tests showed microcytic anemia (hemoglobin 7.9 g/dL; MCV 59.4 fl), a normal platelet count (320 × 10^9/L), and an isolated prolonged activated partial thromboplastin time (aPTT) of 116 seconds.
5. Iron supplementation was started, and she was discharged.
6. A few days later, she was admitted to the pediatric hematology–oncology service.
7. Hemoglobin level had increased with reticulocytosis.
8. The aPTT of 116 seconds persisted and did not correct on a 1:1 mixing study after two hours of incubation at 37 °C.
9. Assay of clotting factors revealed a factor VIII activity of 0.7%, with normal levels of other clotting factors and a normal lupus anticoagulant screen.
10. Tests for immunoglobulins, autoantibodies, antimycoplasma antibodies, and thyroid function were all negative.
11. Antistreptolysin O titer was elevated at 1002 U/mL, with a negative throat swab for group A Streptococcus.
12. One week later, she returned with an acute, painful swelling of the left thigh, associated with severe anemia (hemoglobin 5 g/dL) and tachycardia requiring red-cell transfusion.
13. On examination there was a large hematoma extending from the left hip to the knee, causing difficulty with ambulation.
14. Repeat coagulation studies showed an aPTT of 117 seconds, factor VIII activity of 0%, and a factor VIII inhibitor titer of 8.9 Bethesda units.

**Final diagnosis:** Acquired hemophilia A

**Reasoning (first 1,500 characters):**

1. Confirmation of an inhibitor-mediated process — “Subsequent finding of extremely low or absent factor VIII levels together with the presence of its inhibitor remains necessary in order to confirm the diagnosis.” 2. Diagnosis of acquired hemophilia A — “Clinical, anamnestic, and laboratory diagnostic criteria confirmed acquired hemophilia.”

Other fields: {"Unnamed: 0": "5792", "pmcid": "PMC7869384", "title": "Acquired hemophilia in a 7\u2010year\u2010old girl successfully treated with recombinant FVIIA and steroids: A case report", "journal": "Clinical Case Reports", "article_link": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7869384/", "publication_date": "2020-12-03", "text": "1 INTRODUCTION Despite articles regarding acquired hemophilia A in adult population, there is lack of experience in management of pediatric patients. We report a case of AHA in a 7\u2010year\u2010old girl, rece"}

### Case 606 (12 sentences)

**Presentation:**

1. A 28-year-old woman, gravida 1 para 1, with a history of a loop electrosurgical excision procedure two years earlier for cervical intraepithelial neoplasia 3 and adenocarcinoma in situ, was found on routine prenatal Pap smear to have atypical squamous cells of undetermined significance with positive HPV co-testing.
2. Postpartum colposcopic cervical biopsies revealed necrosis and hyalinization, and endocervical curettage demonstrated atypical trophoblastic cells of the chorionic intermediate trophoblastic type.
3. A transvaginal ultrasound showed no retained products of conception.
4. She underwent hysteroscopy with dilation and curettage: both endometrial and endocervical specimens displayed a similar atypical trophoblastic proliferation.
5. Serum beta-human chorionic gonadotropin and human placental lactogen were both undetectable.
6. Pelvic magnetic resonance imaging showed no evidence of gestational trophoblastic disease.
7. Desiring future fertility, she elected close surveillance.
8. Four months later, a repeat dilation and curettage showed no trophoblastic disease.
9. Six months after that, Pap smear and endocervical curettage were again negative.
10. Approximately six months later, endocervical curettage once more demonstrated atypical trophoblastic disease.
11. Computed tomography of the chest, abdomen, and pelvis and repeat pelvic MRI revealed no evidence of malignancy or metastasis, and β-hCG remained below 1 mIU/mL.
12. Given these persistent atypical findings and negative systemic evaluation, she opted for definitive surgical management.

**Final diagnosis:** epithelioid trophoblastic tumor

**Reasoning (first 1,500 characters):**

1. Retained products of conception were excluded by imaging — “no evidence of retained products of conception.” 2. Choriocarcinoma was unlikely given very low β-hCG levels compared with typical choriocarcinoma — “the elevation [of β-hCG] tends to be much lower than levels measured in patients with choriocarcinoma.” 3. Placental site trophoblastic tumor was deemed unlikely in view of negative human placental lactogen staining — “she had a negative beta-human chorionic gonadotropin (b-hCG) and human placental lactogen (hPL).”

Other fields: {"Unnamed: 0": "9813", "pmcid": "PMC9092518", "title": "Persistent trophoblastic atypia on endocervical curettage found to be an epithelioid trophoblastic Tumor: A case report and review of the literature", "journal": "Gynecologic Oncology Reports", "article_link": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9092518/", "publication_date": "2022-05-05", "text": "1 Clinical presentation This is a 28-year-old female with a history of a loop electrosurgical excision procedure (LEEP) for cervical intraepithelial neoplasia (CIN) 3 and adenocarcinoma in situ two ye"}

### Case 734 (11 sentences)

**Presentation:**

1. A 23-year-old previously healthy Caucasian man presented with a 4-day history of confusion, extreme restlessness, and diffuse cognitive deficits.
2. He developed aggressive self-harming behavior, paranoia, suicidal thoughts, and motor restlessness.
3. He had no history of substance use or psychiatric illness and no recent infection or vaccination.
4. On examination he was afebrile (37.1°C), with normal vital signs.
5. Neurologic exam revealed decreased motor function of the right lower extremity and an ataxic gait; there were no signs of myopathy.
6. Mental status testing showed agnosia, inability to recognize his mother or girlfriend, unreal and irrelevant thoughts, and increased latency when answering.
7. Initial laboratory studies showed normal hematology, electrolytes, infection markers, and thyroid tests (including thyroid antibodies).
8. Cerebrospinal fluid analysis revealed 5 mononuclear leukocytes, lactate 1.6 mmol/L, protein 0.56 g/L, glucose 3.6 mmol/L, normal IgG levels, and negative oligoclonal bands; PCR for herpesviruses and Borrelia was negative, and CMV IgG was negative.
9. CT of the head showed multiple low-density lesions without hemorrhage, ischemia, or mass effect.
10. MRI of the brain demonstrated multiple fulminant contrast-enhancing ovoid lesions—both nodular and ring-enhancing—in both cerebral hemispheres (including the callososeptal interface) and in the left pons and medulla oblongata, raising suspicion for acute demyelination (eg, ADEM or MS), malignancy, or neuroinfection.
11. MRI of the cervicothoracic spine showed no lesions.

**Final diagnosis:** Multiple sclerosis

**Reasoning (first 1,500 characters):**

1. ADEM considered and excluded — “ADEM seems less likely due to involvement of callososeptal interface and lack of previous infection or vaccination in anamnesis.” 2. Neuroinfection considered and excluded — “Intrathecal Herpes simplex virus, Varicella zoster, and Borrelia PCRs were negative.”

Other fields: {"Unnamed: 0": "11997", "pmcid": "PMC7250979", "title": "A case report revealing acute onset psychosis and cognitive impairment as primary manifestation in relapsing\u2010remitting multiple sclerosis", "journal": "Clinical Case Reports", "article_link": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7250979/", "publication_date": "2020-03-04", "text": "1 INTRODUCTION Multiple sclerosis (MS) is a demyelinating disorder of the central nervous system. Neuropsychiatric symptoms have previously been reported as a rare manifestation of MS, 1 yet onset of "}

### Case 646 (11 sentences)

**Presentation:**

1. A 28-year-old woman was referred for evaluation of pingueculae in both eyes.
2. She reported a 5-year history of progressively enlarging bilateral conjunctival growths with mild foreign-body sensation in the left eye.
3. She denied trauma, prior ocular surgery, allergies, or significant environmental exposure.
4. Her past medical history was unremarkable, and there was no family history of cancer.
5. Visual acuity was 20/20 in each eye.
6. Slit-lamp examination revealed well-circumscribed, white, gelatinous, non-inflamed subepithelial nodules at the nasal and temporal limbus bilaterally (1.5–3.5 mm), without feeder vessels, along with peripheral corneal vascularization and prominent corneal nerves.
7. The remainder of the ocular examination was unremarkable.
8. Excision and cryotherapy were performed on the largest left nasal limbal lesion.
9. Histopathology showed a circumscribed unencapsulated subepithelial lesion composed of enlarged neural bundles with equal proportions of neurofilament-positive axons and S100-positive Schwann cells, consistent with a conjunctival neuroma.
10. Subsequent examination of the oral mucosa revealed similar gelatinous nodules on the tongue.
11. Further systemic examination showed no Marfanoid habitus or facial dysmorphism.

**Final diagnosis:** Mucosal neuroma syndrome

**Reasoning (first 1,500 characters):**

1. Pingueculae were considered because of the clinical appearance of conjunctival nodules but were excluded since “The abruptly elevated shape of the nodules is not typical of pingueculae.” 2. Epibulbar dermoids were considered in the differential of limbal nodules but were excluded because “The acquired nature of the lesions and bilateral nasal and temporal location are not typical of epibulbar dermoids.” 3. Other ocular surface lesions, including ocular surface squamous neoplasia, lymphoproliferative lesions, conjunctival nevi, and melanoma, were considered but can be differentiated as “features that are not seen in ocular surface squamous neoplasia, pinguecula, lymphoproliferative lesions, conjunctival nevi, and melanoma.” 4. Physiologic anatomic variation was considered for the prominent corneal nerves since “The differential diagnosis for enlarged corneal nerves includes anatomic variation…” 5. Corneal dystrophies and degenerations such as Fuchs corneal endothelial dystrophy and keratoconus were considered because “The differential diagnosis for enlarged corneal nerves includes … dystrophies and degenerations, such as Fuchs corneal endothelial dystrophy and keratoconus…”

Other fields: {"Unnamed: 0": "10657", "pmcid": "PMC10214301", "title": "Conjunctival and Lingual mucosal neuromas without multiple endocrine neoplasia type 2B", "journal": "American Journal of Ophthalmology Case Reports", "article_link": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10214301/", "publication_date": "2023-03-08", "text": "1 Introduction Multiple endocrine neoplasia 2B (MEN2B, MIM 164761) is a hereditary cancer predisposition syndrome, characterized by medullary thyroid carcinoma, pheochromocytoma, parathyroid hyperplas"}

### Case 661 (12 sentences)

**Presentation:**

1. A 55-year-old man presented with a 3-month history of right-sided abdominal pain.
2. MRI of the abdomen revealed a 9.7 × 9.2 × 8.0 cm right renal mass invading the hepatic lobe.
3. Chest CT demonstrated multiple small bilateral pulmonary nodules.
4. He underwent cytoreductive right nephrectomy with partial hepatic resection.
5. Pathology showed 10 cm clear-cell RCC, Fuhrman grade 4 with sarcomatoid differentiation, lymphovascular invasion, direct liver capsule invasion, negative margins, and pT4 N0 M1 stage.
6. Six weeks postoperatively, CT showed progression of pulmonary metastases.
7. He was intermediate risk by the IMDC model and started sunitinib.
8. After two cycles, he developed severe right upper-quadrant pain.
9. CT at 12 weeks showed increased bilateral lung nodules, an 8 × 5 cm recurrence at the nephrectomy bed, multiple new liver lesions, and a 3.4 cm heterogeneous filling defect in the right ventricle.
10. Transthoracic echocardiography revealed a 5.6 × 3.0 cm echogenic mass extending from the RV inflow to outflow tract with mobile components, and a separate 4.0 × 2.2 cm mass in the RV apex; right and left ventricular size and systolic function were normal, ejection fraction 50%, inferior vena cava and pulmonary valve uninvolved.
11. Cardiac MRI at 1.5 Tesla showed a large RV lesion invading 47 mm of the interventricular septum and extending into the RV outflow tract with no IVC involvement.
12. Further tissue characterization revealed: (a) isointense signal on cine, low intensity on pre-contrast T1-weighted images; (b) high T2 signal intensity with absent first-pass perfusion; and (c) heterogeneous enhancement after contrast.

**Final diagnosis:** Intracardiac metastasis

**Reasoning (first 1,500 characters):**

1. Tumor thrombus — “location of the intracardiac lesions in the right ventricular outflow tract and right ventricular apex were highly suggestive of metastases rather than thrombus.” 2. Primary cardiac tumor — “CMR signal intensity can provide essential tissue characterisation that is needed to differentiate between intracardiac metastases and other possible differential diagnoses such as tumour thrombus, myxoma, sarcoma or other primary tumours.” 3. Intracardiac metastasis — “Given the pattern and timing of metastatic spread during sunitinib treatment and the radiological characteristics of the intracardiac lesion, we concluded that the findings were in keeping with intracardiac metastasis.”

Other fields: {"Unnamed: 0": "10873", "pmcid": "PMC6341359", "title": "Rare Case of Intracardiac Renal Cell Carcinoma Metastasis with Response to Nivolumab: Case Report and Literature Review", "journal": "Case Reports in Oncology", "article_link": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6341359/", "publication_date": "2018-12-20", "text": "Introduction Renal cell carcinoma (RCC) is the 13th most common cancer in the world, with 338,000 new cases diagnosed in 2012 . Annually, there are approximately 65,000 new cases and almost 15,000 dea"}

