import pandas as pd
import numpy as np
import os
import random

def generate_patient_data(num_samples=2000):
    np.random.seed(42)
    random.seed(42)
    
    # Imbalanced class distribution
    # 0: None (70%), 1: Type 2 (20%), 2: Type 1 (5%), 3: Gestational (5%)
    classes = np.random.choice([0, 1, 2, 3], size=num_samples, p=[0.7, 0.20, 0.05, 0.05])
    
    data = []
    
    clinical_notes_none = [
        "Patient presents for routine checkup. No acute complaints.",
        "Annual physical exam. Vitals normal. Patient denies unusual fatigue or thirst.",
        "Follow up for mild hypertension. Blood pressure well controlled.",
        "General health good. Discussed diet and exercise.",
        "Patient complains of seasonal allergies, otherwise healthy."
    ]
    
    clinical_notes_t2 = [
        "Patient reports increased thirst and frequent urination over the past month. Fatigue noted.",
        "Overweight patient presenting with blurry vision and tingling in toes.",
        "Follow up for elevated BMI. Patient mentions feeling tired constantly and slow wound healing.",
        "Routine blood work shows high A1C. Patient reports polyphagia and sedentary lifestyle.",
        "Acanthosis nigricans noted on neck. Patient has strong family history of diabetes."
    ]
    
    clinical_notes_t1 = [
        "Young patient presenting with unexplained weight loss and extreme thirst. Letargic.",
        "Emergency visit. Acetone breath noted, potential diabetic ketoacidosis. Immediate insulin required.",
        "Patient reports frequent urination and rapid weight loss despite normal appetite.",
        "Child presents with sudden onset of bed-wetting and severe fatigue.",
        "Onset of excessive polyuria and polydipsia. Blood glucose critically high on admission."
    ]
    
    clinical_notes_gest = [
        "Patient is 26 weeks pregnant. Routine glucose challenge test planned.",
        "Pregnant female reporting increased thirst. Ordering OGTT.",
        "Maternal follow up at 28 weeks. Mild glucosuria noted on dipstick.",
        "Expectant mother with higher than normal fasting glucose during routine prenatal screening.",
        "Pregnancy timeline normal, but patient gained excessive weight recently. High fasting sugar."
    ]
    
    for c in classes:
        if c == 0:  # None
            age = np.random.randint(18, 80)
            bmi = np.random.normal(24, 3)
            glucose = np.random.normal(90, 10)
            hba1c = np.random.normal(5.2, 0.4)
            sys_bp = np.random.normal(115, 10)
            dia_bp = np.random.normal(75, 8)
            note = random.choice(clinical_notes_none)
        elif c == 1:  # Type 2
            age = np.random.randint(35, 85)
            bmi = np.random.normal(32, 5)
            glucose = np.random.normal(160, 30)
            hba1c = np.random.normal(7.8, 1.2)
            sys_bp = np.random.normal(135, 15)
            dia_bp = np.random.normal(85, 10)
            note = random.choice(clinical_notes_t2)
        elif c == 2:  # Type 1
            age = np.random.randint(5, 30)
            bmi = np.random.normal(19, 2)
            glucose = np.random.normal(200, 50)
            hba1c = np.random.normal(9.0, 1.5)
            sys_bp = np.random.normal(110, 10)
            dia_bp = np.random.normal(70, 8)
            note = random.choice(clinical_notes_t1)
        else:  # Gestational
            age = np.random.randint(20, 45)
            bmi = np.random.normal(27, 4)
            glucose = np.random.normal(140, 20)
            hba1c = np.random.normal(6.5, 0.8)
            sys_bp = np.random.normal(120, 10)
            dia_bp = np.random.normal(80, 8)
            note = random.choice(clinical_notes_gest)
            
        data.append({
            'Age': age,
            'BMI': round(bmi, 1),
            'Fasting_Glucose': round(glucose, 1),
            'HbA1c': round(hba1c, 1),
            'Systolic_BP': round(sys_bp, 1),
            'Diastolic_BP': round(dia_bp, 1),
            'Clinical_Note': note,
            'Diabetes_Type': c
        })
        
    df = pd.DataFrame(data)
    
    # Clip unrealistic values
    df['BMI'] = df['BMI'].clip(15, 60)
    df['Fasting_Glucose'] = df['Fasting_Glucose'].clip(50, 400)
    df['HbA1c'] = df['HbA1c'].clip(4.0, 15.0)
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/synthetic_ehr_data.csv', index=False)
    print(f"Generated {len(df)} records. Saved to data/synthetic_ehr_data.csv")
    print(df['Diabetes_Type'].value_counts(normalize=True))

if __name__ == "__main__":
    generate_patient_data()
