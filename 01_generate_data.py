"""Step 1: Generate a messy SYNTHETIC hospital dataset (2,500 rows, costs in INR). One row = one admission."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N_TOTAL, N_DUP = 2500, 60
N = N_TOTAL - N_DUP

# diagnosis: (department, mean cost, mean stay in days, base readmission probability, popularity)
dx = {
 "Heart Failure":("Cardiology",145000,6,.21,7), "Coronary Artery Disease":("Cardiology",230000,5,.11,6),
 "Hypertension":("Cardiology",40000,2,.06,6), "COPD":("Pulmonology",85000,6,.20,6),
 "Pneumonia":("Pulmonology",70000,5,.12,8), "Asthma":("Pulmonology",35000,3,.08,5),
 "Type 2 Diabetes":("General Medicine",55000,4,.17,9), "Dengue":("General Medicine",42000,4,.04,8),
 "Gastroenteritis":("General Medicine",28000,2,.05,7), "Stroke":("Neurology",190000,8,.15,4),
 "Epilepsy":("Neurology",60000,3,.09,3), "Fracture":("Orthopedics",95000,4,.05,8),
 "Knee Osteoarthritis":("Orthopedics",250000,5,.06,5), "Chronic Kidney Disease":("Nephrology",120000,6,.22,5),
 "Kidney Stones":("Nephrology",65000,2,.06,5)}
names = list(dx)
w = np.array([dx[n][4] for n in names], float)
diag = rng.choice(names, N, p=w / w.sum())
dept = np.array([dx[d][0] for d in diag])

days = pd.date_range("2024-01-01", "2025-12-31")
mw = {1:1.15,2:1.0,3:.9,4:.85,5:.85,6:.95,7:1.15,8:1.35,9:1.3,10:1.1,11:1.0,12:1.1}
p = np.array([mw[d.month] * (1.12 if d.year == 2025 else 1) for d in days])
adm = pd.to_datetime(np.sort(rng.choice(days, N, p=p / p.sum())))

chronic = np.isin(diag, ["Heart Failure","Coronary Artery Disease","Hypertension","COPD",
                         "Type 2 Diabetes","Stroke","Knee Osteoarthritis","Chronic Kidney Disease"])
age = np.clip(np.where(chronic, rng.normal(61,13,N), rng.normal(38,17,N)), 1, 95).astype(int)
gender = rng.choice(["Male","Female"], N, p=[.53,.47])
adm_type = rng.choice(["Emergency","Urgent","Elective"], N, p=[.46,.24,.30])
adm_type = np.where((diag == "Knee Osteoarthritis") & (rng.random(N) < .85), "Elective", adm_type)

los = rng.poisson(np.array([dx[d][2] for d in diag]) * np.where(adm_type == "Emergency", 1.18, 1.0)
                  * np.where(age >= 65, 1.15, 1.0))
los = np.maximum(los, 1)
cost = (np.array([dx[d][1] for d in diag]) * rng.lognormal(0,.25,N)
        * (1 + .04 * (los - np.array([dx[d][2] for d in diag])))
        * np.where(adm_type == "Emergency", 1.15, np.where(adm_type == "Urgent", 1.05, 1.0)))
cost = np.round(np.maximum(cost, 8000), 2)

insured = rng.random(N) < .72
covered = np.where(insured, np.round(cost * rng.uniform(.45,.95,N), 2), 0)
meds = np.clip(rng.poisson(4 + los * .45 + (age >= 60) * 1.5), 1, 20)
p_re = (np.array([dx[d][3] for d in diag]) + np.where(~insured, .08, 0)
        + np.where(age >= 65, .03, 0) + np.where(los >= 8, .05, 0))
readm = np.where(rng.random(N) < p_re, "Yes", "No")
sat = np.clip(np.round(rng.normal(4.0,.8,N) - (los >= 8)*.5 - (readm == "Yes")*.4), 1, 5)
pool = {d:[f"DOC-{i*7+j+1:03d}" for j in range(7)] for i, d in enumerate(sorted(set(dept)))}
doctor = [rng.choice(pool[d], p=[.25,.2,.17,.14,.1,.08,.06]) for d in dept]

df = pd.DataFrame({"Patient_ID":[f"PAT-{i:05d}" for i in range(1,N+1)],
 "Admission_Date":adm.strftime("%Y-%m-%d"),
 "Discharge_Date":(adm + pd.to_timedelta(los, unit="D")).strftime("%Y-%m-%d"),
 "Age":age.astype(float), "Gender":gender, "Department":dept, "Diagnosis":diag, "Admission_Type":adm_type,
 "Treatment_Cost":cost, "Insurance_Covered":covered, "Medication_Count":meds.astype(float),
 "Satisfaction_Score":sat, "Doctor_ID":doctor, "Readmitted_30_Days":readm})

# ---------- Inject messiness ----------
def pick(f): return rng.choice(N, int(N * f), replace=False)
for col, f in {"Age":.02,"Gender":.012,"Discharge_Date":.015,"Treatment_Cost":.015,"Insurance_Covered":.02,
               "Medication_Count":.015,"Satisfaction_Score":.04,"Readmitted_30_Days":.008}.items():
    df.loc[pick(f), col] = np.nan
df.loc[pick(.006), "Treatment_Cost"] = 0
i = pick(.006); df.loc[i, "Treatment_Cost"] = -df.loc[i, "Treatment_Cost"].abs()
df.loc[pick(.005), "Age"] = -5
df.loc[pick(.003), "Age"] = 180
df.loc[pick(.004), "Medication_Count"] = -1
i = pick(.006)                                   # discharge recorded before admission
df.loc[i, "Discharge_Date"] = (pd.to_datetime(df.loc[i, "Admission_Date"]) - pd.Timedelta(days=2)).dt.strftime("%Y-%m-%d")
for col in ["Department","Gender","Admission_Type"]:
    i = pick(.03); df.loc[i, col] = df.loc[i, col].str.upper()
    i = pick(.03); df.loc[i, col] = "  " + df.loc[i, col].str.lower() + " "
i = pick(.05)                                    # second date format
df.loc[i, "Admission_Date"] = pd.to_datetime(df.loc[i, "Admission_Date"]).dt.strftime("%d-%b-%Y")

df = pd.concat([df, df.sample(N_DUP, random_state=7)]).sample(frac=1, random_state=11)
Path("data").mkdir(exist_ok=True)
df.to_csv("data/healthcare_patient_data.csv", index=False)
print("Raw shape:", df.shape, "| duplicates:", df.duplicated().sum())
