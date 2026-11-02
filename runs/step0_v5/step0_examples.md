# Example renderings

Each case at every level, with the top of the naive Bayes posterior.

## Case val39450: true pathology URTI

### L0_demographics (support 34437)

```
Patient: female, age 75 or older.
No other information is available.
```
Naive Bayes top 3: URTI 0.06; Viral pharyngitis 0.06; Anemia 0.05. Exact top 3: URTI 0.06; Viral pharyngitis 0.06; Anemia 0.05

### L1_chief_complaint (support 2531)

```
Patient: female, age 75 or older.
Reason for visit (first question asked): Do you have a cough? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Viral pharyngitis 0.13; URTI 0.09; Acute COPD exacerbation / infection 0.08. Exact top 3: Viral pharyngitis 0.14; URTI 0.09; Allergic sinusitis 0.08

### L2_plus1 (support 2066)

```
Patient: female, age 75 or older.
Reason for visit (first question asked): Do you have a cough? Yes.
Other questions asked, with the patient's answers:
- Do you attend or work in a daycare? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Acute COPD exacerbation / infection 0.10; Allergic sinusitis 0.10; Bronchospasm / acute asthma exacerbation 0.10. Exact top 3: Allergic sinusitis 0.10; Acute COPD exacerbation / infection 0.10; Bronchospasm / acute asthma exacerbation 0.09

### L3_plus2 (support 1840)

```
Patient: female, age 75 or older.
Reason for visit (first question asked): Do you have a cough? Yes.
Other questions asked, with the patient's answers:
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Acute COPD exacerbation / infection 0.12; Allergic sinusitis 0.11; Bronchospasm / acute asthma exacerbation 0.11. Exact top 3: Allergic sinusitis 0.12; Acute COPD exacerbation / infection 0.11; Bronchospasm / acute asthma exacerbation 0.11

### L4_plus4 (support 102)

```
Patient: female, age 75 or older.
Reason for visit (first question asked): Do you have a cough? Yes.
Other questions asked, with the patient's answers:
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Have you been in contact with a person with similar symptoms in the past 2 weeks? No.
- Do you have diffuse (widespread) muscle pain? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Pneumonia 0.54; Influenza 0.25; URTI 0.20. Exact top 3: Pneumonia 0.50; URTI 0.25; Influenza 0.24

### L5_plus8 (support 0)

```
Patient: female, age 75 or older.
Reason for visit (first question asked): Do you have a cough? Yes.
Other questions asked, with the patient's answers:
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Have you been in contact with a person with similar symptoms in the past 2 weeks? No.
- Do you have diffuse (widespread) muscle pain? Yes.
- Have you been coughing up blood? No.
- Have you had a cold in the last 2 weeks? No.
- Do you have greenish or yellowish nasal discharge? No.
- Do you have pain somewhere, related to your reason for consulting? Yes.
  - Characterize your pain: tedious; heavy.
  - Do you feel pain somewhere? top of the head; cheek(R); occiput; temple(L).
  - How intense is the pain? 2 (on a scale of 0 to 10).
  - Does the pain radiate to another location? nowhere.
  - How precisely is the pain located? 2 (on a scale of 0 to 10).
  - How fast did the pain appear? 5 (on a scale of 0 to 10).
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: URTI 1.00; Influenza 0.00; HIV (initial infection) 0.00.

### L6_plus12 (support 0)

```
Patient: female, age 75 or older.
Reason for visit (first question asked): Do you have a cough? Yes.
Other questions asked, with the patient's answers:
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Have you been in contact with a person with similar symptoms in the past 2 weeks? No.
- Do you have diffuse (widespread) muscle pain? Yes.
- Have you been coughing up blood? No.
- Have you had a cold in the last 2 weeks? No.
- Do you have greenish or yellowish nasal discharge? No.
- Do you have pain somewhere, related to your reason for consulting? Yes.
  - Characterize your pain: tedious; heavy.
  - Do you feel pain somewhere? top of the head; cheek(R); occiput; temple(L).
  - How intense is the pain? 2 (on a scale of 0 to 10).
  - Does the pain radiate to another location? nowhere.
  - How precisely is the pain located? 2 (on a scale of 0 to 10).
  - How fast did the pain appear? 5 (on a scale of 0 to 10).
- Have you had 2 or more asthma attacks in the past year? No.
- Have you noticed a wheezing sound when you exhale? No.
- Do you have a deviated nasal septum? No.
- Do you have a chronic obstructive pulmonary disease (COPD)? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: URTI 1.00; Influenza 0.00; HIV (initial infection) 0.00.

### L7_plus20 (support 0)

```
Patient: female, age 75 or older.
Reason for visit (first question asked): Do you have a cough? Yes.
Other questions asked, with the patient's answers:
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Have you been in contact with a person with similar symptoms in the past 2 weeks? No.
- Do you have diffuse (widespread) muscle pain? Yes.
- Have you been coughing up blood? No.
- Have you had a cold in the last 2 weeks? No.
- Do you have greenish or yellowish nasal discharge? No.
- Do you have pain somewhere, related to your reason for consulting? Yes.
  - Characterize your pain: tedious; heavy.
  - Do you feel pain somewhere? top of the head; cheek(R); occiput; temple(L).
  - How intense is the pain? 2 (on a scale of 0 to 10).
  - Does the pain radiate to another location? nowhere.
  - How precisely is the pain located? 2 (on a scale of 0 to 10).
  - How fast did the pain appear? 5 (on a scale of 0 to 10).
- Have you had 2 or more asthma attacks in the past year? No.
- Have you noticed a wheezing sound when you exhale? No.
- Do you have a deviated nasal septum? No.
- Do you have a chronic obstructive pulmonary disease (COPD)? No.
- Is your nose or the back of your throat itchy? No.
- Are your vaccinations up to date? No.
- Have you had an involuntary weight loss over the last 3 months? No.
- Have you lost your sense of smell? No.
- Do you smoke cigarettes? Yes.
- Have you recently had a loss of appetite or do you get full more quickly then usually? No.
- Do you have a sore throat? Yes.
- Do you have polyps in your nose? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: URTI 1.00; Influenza 0.00; HIV (initial infection) 0.00.

### L8_full (support 0)

```
Patient: female, age 75 or older.
Reason for visit (first question asked): Do you have a cough? Yes.
Other questions asked, with the patient's answers:
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Have you been in contact with a person with similar symptoms in the past 2 weeks? No.
- Do you have diffuse (widespread) muscle pain? Yes.
- Have you been coughing up blood? No.
- Have you had a cold in the last 2 weeks? No.
- Do you have greenish or yellowish nasal discharge? No.
- Do you have pain somewhere, related to your reason for consulting? Yes.
  - Characterize your pain: tedious; heavy.
  - Do you feel pain somewhere? top of the head; cheek(R); occiput; temple(L).
  - How intense is the pain? 2 (on a scale of 0 to 10).
  - Does the pain radiate to another location? nowhere.
  - How precisely is the pain located? 2 (on a scale of 0 to 10).
  - How fast did the pain appear? 5 (on a scale of 0 to 10).
- Have you had 2 or more asthma attacks in the past year? No.
- Have you noticed a wheezing sound when you exhale? No.
- Do you have a deviated nasal septum? No.
- Do you have a chronic obstructive pulmonary disease (COPD)? No.
- Is your nose or the back of your throat itchy? No.
- Are your vaccinations up to date? No.
- Have you had an involuntary weight loss over the last 3 months? No.
- Have you lost your sense of smell? No.
- Do you smoke cigarettes? Yes.
- Have you recently had a loss of appetite or do you get full more quickly then usually? No.
- Do you have a sore throat? Yes.
- Do you have polyps in your nose? No.
- Have you ever had pneumonia? No.
- Have you been diagnosed with chronic sinusitis? No.
- Are you more likely to develop common allergies than the general population? No.
- Have you ever been diagnosed with gastroesophageal reflux? No.
- Do you have a cough that produces colored or more abundant sputum than usual? No.
- Do you have any family members who have asthma? No.
- Are you experiencing shortness of breath or difficulty breathing in a significant way? No.
- Are you exposed to secondhand cigarette smoke on a daily basis? No.
- Have you had significantly increased sweating? No.
- Do you have diabetes? No.
- Is your BMI less than 18.5, or are you underweight? No.
- Do you drink alcohol excessively or do you have an addiction to alcohol? No.
- Do you have a fever (either felt or measured with a thermometer)? Yes.
- Do you live in in a big city? No.
- Do you have any lesions, redness or problems on your skin that you believe are related to the condition you are consulting for? No.
- Do you live with 4 or more people? Yes.
- Do you have asthma or have you ever had to use a bronchodilator in the past? No.
- Have you been hospitalized for an asthma attack in the past year? No.
- Do you have nasal congestion or a clear runny nose? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: URTI 1.00; Influenza 0.00; HIV (initial infection) 0.00.

## Case val130726: true pathology Acute rhinosinusitis

### L0_demographics (support 114784)

```
Patient: female, age 15 to 29.
No other information is available.
```
Naive Bayes top 3: Viral pharyngitis 0.07; URTI 0.06; Anemia 0.05. Exact top 3: Viral pharyngitis 0.07; URTI 0.06; Anemia 0.05

### L1_chief_complaint (support 21727)

```
Patient: female, age 15 to 29.
Reason for visit (first question asked): Do you have pain somewhere, related to your reason for consulting? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Viral pharyngitis 0.11; URTI 0.06; Cluster headache 0.06. Exact top 3: Viral pharyngitis 0.11; Cluster headache 0.06; URTI 0.06

### L2_plus1 (support 19153)

```
Patient: female, age 15 to 29.
Reason for visit (first question asked): Do you have pain somewhere, related to your reason for consulting? Yes.
Other questions asked, with the patient's answers:
- Do you have swelling in one or more areas of your body? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Viral pharyngitis 0.13; URTI 0.07; Cluster headache 0.07. Exact top 3: Viral pharyngitis 0.13; Cluster headache 0.07; URTI 0.07

### L3_plus2 (support 16081)

```
Patient: female, age 15 to 29.
Reason for visit (first question asked): Do you have pain somewhere, related to your reason for consulting? Yes.
Other questions asked, with the patient's answers:
- Do you have swelling in one or more areas of your body? No.
- Do you attend or work in a daycare? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Cluster headache 0.08; Acute otitis media 0.06; Anemia 0.06. Exact top 3: Cluster headache 0.08; Acute otitis media 0.07; Anemia 0.06

### L4_plus4 (support 12689)

```
Patient: female, age 15 to 29.
Reason for visit (first question asked): Do you have pain somewhere, related to your reason for consulting? Yes.
Other questions asked, with the patient's answers:
- Do you have swelling in one or more areas of your body? No.
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Are you significantly overweight compared to people of the same height as you? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Cluster headache 0.10; Acute otitis media 0.08; Anemia 0.08. Exact top 3: Cluster headache 0.10; Acute otitis media 0.08; Anemia 0.07

### L5_plus8 (support 1094)

```
Patient: female, age 15 to 29.
Reason for visit (first question asked): Do you have pain somewhere, related to your reason for consulting? Yes.
Other questions asked, with the patient's answers:
- Do you have swelling in one or more areas of your body? No.
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Are you significantly overweight compared to people of the same height as you? No.
- Have you had a cold in the last 2 weeks? No.
- Have you had significantly increased sweating? No.
- Do you smoke cigarettes? Yes.
- Do you have a cough? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Bronchitis 0.25; Pneumonia 0.14; Chronic rhinosinusitis 0.13. Exact top 3: Bronchitis 0.25; Pneumonia 0.15; Chronic rhinosinusitis 0.14

### L6_plus12 (support 0)

```
Patient: female, age 15 to 29.
Reason for visit (first question asked): Do you have pain somewhere, related to your reason for consulting? Yes.
Other questions asked, with the patient's answers:
- Do you have swelling in one or more areas of your body? No.
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Are you significantly overweight compared to people of the same height as you? No.
- Have you had a cold in the last 2 weeks? No.
- Have you had significantly increased sweating? No.
- Do you smoke cigarettes? Yes.
- Do you have a cough? Yes.
- Do you feel your heart is beating fast (racing), irregularly (missing a beat) or do you feel palpitations? No.
- Do you have any lesions, redness or problems on your skin that you believe are related to the condition you are consulting for? No.
- Do you have nasal congestion or a clear runny nose? Yes.
  - Characterize your pain: sharp.
  - Do you feel pain somewhere? cheek(R); cheek(L); nose; eye(R); eye(L).
  - How intense is the pain? 7 (on a scale of 0 to 10).
  - Does the pain radiate to another location? back of head; nose; temple(R); temple(L).
  - How precisely is the pain located? 4 (on a scale of 0 to 10).
  - How fast did the pain appear? 5 (on a scale of 0 to 10).
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Acute rhinosinusitis 1.00; Chronic rhinosinusitis 0.00; Cluster headache 0.00.

### L7_plus20 (support 0)

```
Patient: female, age 15 to 29.
Reason for visit (first question asked): Do you have pain somewhere, related to your reason for consulting? Yes.
Other questions asked, with the patient's answers:
- Do you have swelling in one or more areas of your body? No.
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Are you significantly overweight compared to people of the same height as you? No.
- Have you had a cold in the last 2 weeks? No.
- Have you had significantly increased sweating? No.
- Do you smoke cigarettes? Yes.
- Do you have a cough? Yes.
- Do you feel your heart is beating fast (racing), irregularly (missing a beat) or do you feel palpitations? No.
- Do you have any lesions, redness or problems on your skin that you believe are related to the condition you are consulting for? No.
- Do you have nasal congestion or a clear runny nose? Yes.
  - Characterize your pain: sharp.
  - Do you feel pain somewhere? cheek(R); cheek(L); nose; eye(R); eye(L).
  - How intense is the pain? 7 (on a scale of 0 to 10).
  - Does the pain radiate to another location? back of head; nose; temple(R); temple(L).
  - How precisely is the pain located? 4 (on a scale of 0 to 10).
  - How fast did the pain appear? 5 (on a scale of 0 to 10).
- Do you have heart failure? No.
- Are you experiencing shortness of breath or difficulty breathing in a significant way? No.
- Do you have symptoms that are increased with physical exertion but alleviated with rest? No.
- Are you more likely to develop common allergies than the general population? Yes.
- Have you been in contact with a person with similar symptoms in the past 2 weeks? No.
- Are your symptoms worse when lying down and alleviated while sitting up? No.
- Do you have a cough that produces colored or more abundant sputum than usual? No.
- Do you have high blood pressure or do you take medications to treat high blood pressure? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Acute rhinosinusitis 1.00; Chronic rhinosinusitis 0.00; Cluster headache 0.00.

### L8_full (support 0)

```
Patient: female, age 15 to 29.
Reason for visit (first question asked): Do you have pain somewhere, related to your reason for consulting? Yes.
Other questions asked, with the patient's answers:
- Do you have swelling in one or more areas of your body? No.
- Do you attend or work in a daycare? No.
- Are you immunosuppressed? No.
- Are you significantly overweight compared to people of the same height as you? No.
- Have you had a cold in the last 2 weeks? No.
- Have you had significantly increased sweating? No.
- Do you smoke cigarettes? Yes.
- Do you have a cough? Yes.
- Do you feel your heart is beating fast (racing), irregularly (missing a beat) or do you feel palpitations? No.
- Do you have any lesions, redness or problems on your skin that you believe are related to the condition you are consulting for? No.
- Do you have nasal congestion or a clear runny nose? Yes.
  - Characterize your pain: sharp.
  - Do you feel pain somewhere? cheek(R); cheek(L); nose; eye(R); eye(L).
  - How intense is the pain? 7 (on a scale of 0 to 10).
  - Does the pain radiate to another location? back of head; nose; temple(R); temple(L).
  - How precisely is the pain located? 4 (on a scale of 0 to 10).
  - How fast did the pain appear? 5 (on a scale of 0 to 10).
- Do you have heart failure? No.
- Are you experiencing shortness of breath or difficulty breathing in a significant way? No.
- Do you have symptoms that are increased with physical exertion but alleviated with rest? No.
- Are you more likely to develop common allergies than the general population? Yes.
- Have you been in contact with a person with similar symptoms in the past 2 weeks? No.
- Are your symptoms worse when lying down and alleviated while sitting up? No.
- Do you have a cough that produces colored or more abundant sputum than usual? No.
- Do you have high blood pressure or do you take medications to treat high blood pressure? No.
- Do you constantly feel fatigued or do you have non-restful sleep? No.
- Have you traveled out of the country in the last 4 weeks? No.
- Do you drink alcohol excessively or do you have an addiction to alcohol? No.
- Do you have a fever (either felt or measured with a thermometer)? Yes.
- Do you live with 4 or more people? No.
- Do you have diffuse (widespread) muscle pain? No.
- Are you feeling nauseous or do you feel like vomiting? No.
- Do you feel so tired that you are unable to do your usual activities or are you stuck in your bed all day long? No.
- Do you have asthma or have you ever had to use a bronchodilator in the past? Yes.
- Have you been coughing up blood? No.
- Do you have a sore throat? No.
- Do you have diabetes? No.
- Do you have pain that is increased when you breathe in deeply? No.
- Are your vaccinations up to date? No.
- Do you have high cholesterol or do you take medications to treat high cholesterol? No.
- Have you ever had a heart attack or do you have angina (chest pain)? No.
- Do you have close family members who had a cardiovascular disease problem before the age of 50? No.
- Do you feel lightheaded and dizzy or do you feel like you are about to faint? No.
- Have you ever had deep vein thrombosis (DVT)? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Acute rhinosinusitis 1.00; Chronic rhinosinusitis 0.00; Pneumonia 0.00.

## Case val54476: true pathology Boerhaave

### L0_demographics (support 105941)

```
Patient: male, age 30 to 44.
No other information is available.
```
Naive Bayes top 3: Viral pharyngitis 0.06; URTI 0.06; Anemia 0.05. Exact top 3: Viral pharyngitis 0.06; URTI 0.06; Anemia 0.05

### L1_chief_complaint (support 489)

```
Patient: male, age 30 to 44.
Reason for visit (first question asked): Have you recently thrown up blood or something resembling coffee beans? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Boerhaave 0.66; GERD 0.33; Epiglottitis 0.00. Exact top 3: Boerhaave 0.68; GERD 0.32; Acute laryngitis 0.00

### L2_plus1 (support 400)

```
Patient: male, age 30 to 44.
Reason for visit (first question asked): Have you recently thrown up blood or something resembling coffee beans? Yes.
Other questions asked, with the patient's answers:
- Are your symptoms worse when lying down and alleviated while sitting up? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Boerhaave 0.85; GERD 0.15; Epiglottitis 0.00. Exact top 3: Boerhaave 0.83; GERD 0.17; Acute laryngitis 0.00

### L3_plus2 (support 291)

```
Patient: male, age 30 to 44.
Reason for visit (first question asked): Have you recently thrown up blood or something resembling coffee beans? Yes.
Other questions asked, with the patient's answers:
- Are your symptoms worse when lying down and alleviated while sitting up? No.
- Do you drink alcohol excessively or do you have an addiction to alcohol? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Boerhaave 0.87; GERD 0.13; Epiglottitis 0.00. Exact top 3: Boerhaave 0.85; GERD 0.15; Acute laryngitis 0.00

### L4_plus4 (support 252)

```
Patient: male, age 30 to 44.
Reason for visit (first question asked): Have you recently thrown up blood or something resembling coffee beans? Yes.
Other questions asked, with the patient's answers:
- Are your symptoms worse when lying down and alleviated while sitting up? No.
- Do you drink alcohol excessively or do you have an addiction to alcohol? Yes.
- Do you have a hiatal hernia? No.
- Do you have a burning sensation that starts in your stomach then goes up into your throat, and can be associated with a bitter taste in your mouth? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Boerhaave 0.99; GERD 0.01; Epiglottitis 0.00. Exact top 3: Boerhaave 0.98; GERD 0.02; Acute laryngitis 0.00

### L5_plus8 (support 0)

```
Patient: male, age 30 to 44.
Reason for visit (first question asked): Have you recently thrown up blood or something resembling coffee beans? Yes.
Other questions asked, with the patient's answers:
- Are your symptoms worse when lying down and alleviated while sitting up? No.
- Do you drink alcohol excessively or do you have an addiction to alcohol? Yes.
- Do you have a hiatal hernia? No.
- Do you have a burning sensation that starts in your stomach then goes up into your throat, and can be associated with a bitter taste in your mouth? No.
- Do you have pain somewhere, related to your reason for consulting? Yes.
  - Characterize your pain: heartbreaking; haunting; violent; sickening.
  - Do you feel pain somewhere? lower chest; flank(L); hypochondrium(R); belly; epigastric.
  - How intense is the pain? 8 (on a scale of 0 to 10).
  - Does the pain radiate to another location? thoracic spine; scapula(R); scapula(L).
  - How precisely is the pain located? 4 (on a scale of 0 to 10).
  - How fast did the pain appear? 8 (on a scale of 0 to 10).
- Do you smoke cigarettes? No.
- Are you feeling nauseous or do you feel like vomiting? Yes.
- Do you have a cough? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Boerhaave 1.00; GERD 0.00; Spontaneous rib fracture 0.00.

### L6_plus12 (support 0)

```
Patient: male, age 30 to 44.
Reason for visit (first question asked): Have you recently thrown up blood or something resembling coffee beans? Yes.
Other questions asked, with the patient's answers:
- Are your symptoms worse when lying down and alleviated while sitting up? No.
- Do you drink alcohol excessively or do you have an addiction to alcohol? Yes.
- Do you have a hiatal hernia? No.
- Do you have a burning sensation that starts in your stomach then goes up into your throat, and can be associated with a bitter taste in your mouth? No.
- Do you have pain somewhere, related to your reason for consulting? Yes.
  - Characterize your pain: heartbreaking; haunting; violent; sickening.
  - Do you feel pain somewhere? lower chest; flank(L); hypochondrium(R); belly; epigastric.
  - How intense is the pain? 8 (on a scale of 0 to 10).
  - Does the pain radiate to another location? thoracic spine; scapula(R); scapula(L).
  - How precisely is the pain located? 4 (on a scale of 0 to 10).
  - How fast did the pain appear? 8 (on a scale of 0 to 10).
- Do you smoke cigarettes? No.
- Are you feeling nauseous or do you feel like vomiting? Yes.
- Do you have a cough? No.
- Do you think you are pregnant or are you currently pregnant? No.
- Do you have symptoms that get worse after eating? No.
- Have you vomited several times or have you made several efforts to vomit? Yes.
- Do you have asthma or have you ever had to use a bronchodilator in the past? No.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Boerhaave 1.00; GERD 0.00; Spontaneous rib fracture 0.00.

### L7_plus20 (support 0)

```
Patient: male, age 30 to 44.
Reason for visit (first question asked): Have you recently thrown up blood or something resembling coffee beans? Yes.
Other questions asked, with the patient's answers:
- Are your symptoms worse when lying down and alleviated while sitting up? No.
- Do you drink alcohol excessively or do you have an addiction to alcohol? Yes.
- Do you have a hiatal hernia? No.
- Do you have a burning sensation that starts in your stomach then goes up into your throat, and can be associated with a bitter taste in your mouth? No.
- Do you have pain somewhere, related to your reason for consulting? Yes.
  - Characterize your pain: heartbreaking; haunting; violent; sickening.
  - Do you feel pain somewhere? lower chest; flank(L); hypochondrium(R); belly; epigastric.
  - How intense is the pain? 8 (on a scale of 0 to 10).
  - Does the pain radiate to another location? thoracic spine; scapula(R); scapula(L).
  - How precisely is the pain located? 4 (on a scale of 0 to 10).
  - How fast did the pain appear? 8 (on a scale of 0 to 10).
- Do you smoke cigarettes? No.
- Are you feeling nauseous or do you feel like vomiting? Yes.
- Do you have a cough? No.
- Do you think you are pregnant or are you currently pregnant? No.
- Do you have symptoms that get worse after eating? No.
- Have you vomited several times or have you made several efforts to vomit? Yes.
- Do you have asthma or have you ever had to use a bronchodilator in the past? No.
- Have you recently had stools that were black (like coal)? No.
- Are you significantly overweight compared to people of the same height as you? No.
- Are you experiencing shortness of breath or difficulty breathing in a significant way? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Boerhaave 1.00; Spontaneous rib fracture 0.00; GERD 0.00.

### L8_full (support 0)

```
Patient: male, age 30 to 44.
Reason for visit (first question asked): Have you recently thrown up blood or something resembling coffee beans? Yes.
Other questions asked, with the patient's answers:
- Are your symptoms worse when lying down and alleviated while sitting up? No.
- Do you drink alcohol excessively or do you have an addiction to alcohol? Yes.
- Do you have a hiatal hernia? No.
- Do you have a burning sensation that starts in your stomach then goes up into your throat, and can be associated with a bitter taste in your mouth? No.
- Do you have pain somewhere, related to your reason for consulting? Yes.
  - Characterize your pain: heartbreaking; haunting; violent; sickening.
  - Do you feel pain somewhere? lower chest; flank(L); hypochondrium(R); belly; epigastric.
  - How intense is the pain? 8 (on a scale of 0 to 10).
  - Does the pain radiate to another location? thoracic spine; scapula(R); scapula(L).
  - How precisely is the pain located? 4 (on a scale of 0 to 10).
  - How fast did the pain appear? 8 (on a scale of 0 to 10).
- Do you smoke cigarettes? No.
- Are you feeling nauseous or do you feel like vomiting? Yes.
- Do you have a cough? No.
- Do you think you are pregnant or are you currently pregnant? No.
- Do you have symptoms that get worse after eating? No.
- Have you vomited several times or have you made several efforts to vomit? Yes.
- Do you have asthma or have you ever had to use a bronchodilator in the past? No.
- Have you recently had stools that were black (like coal)? No.
- Are you significantly overweight compared to people of the same height as you? No.
- Are you experiencing shortness of breath or difficulty breathing in a significant way? Yes.
No other questions were asked. Anything not listed above is unknown.
```
Naive Bayes top 3: Boerhaave 1.00; Spontaneous rib fracture 0.00; GERD 0.00.

