# Healthcare project in one file. Requires: pandas numpy matplotlib seaborn

# ========== 01_generate_data.py ==========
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

# ========== 02_clean_feature_engineering.py ==========
"""Step 2: Clean the data and engineer features."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/healthcare_patient_data.csv")

# 1. Standardise text, then remove duplicates
for c in ["Patient_ID","Gender","Department","Diagnosis","Admission_Type","Doctor_ID","Readmitted_30_Days"]:
    df[c] = df[c].str.strip()
for c in ["Gender","Department","Admission_Type"]:
    df[c] = df[c].str.title()
before = len(df)
df = df.drop_duplicates().drop_duplicates(subset="Patient_ID")
print("Duplicates removed:", before - len(df))

# 2. Dates (two formats, parsed explicitly)
def parse(s):
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce").fillna(
           pd.to_datetime(s, format="%d-%b-%Y", errors="coerce"))
df["Admission_Date"] = parse(df["Admission_Date"])
df["Discharge_Date"] = parse(df["Discharge_Date"])
assert df["Admission_Date"].notna().all()

# 3. Invalid values become missing
df.loc[~df["Age"].between(0, 110), "Age"] = np.nan
df.loc[df["Treatment_Cost"] <= 0, "Treatment_Cost"] = np.nan
df.loc[df["Medication_Count"] < 0, "Medication_Count"] = np.nan
df.loc[df["Discharge_Date"] < df["Admission_Date"], "Discharge_Date"] = pd.NaT

# 4. Impute, and flag what was imputed
df["Cost_Imputed"] = df["Treatment_Cost"].isna().astype(int)
df["Discharge_Imputed"] = df["Discharge_Date"].isna().astype(int)

def by_group(col, key):
    return df[col].fillna(df.groupby(key)[col].transform("median"))

df["Age"] = by_group("Age","Diagnosis").round().astype(int)
df["Treatment_Cost"] = by_group("Treatment_Cost","Diagnosis").round(2)
df["Medication_Count"] = by_group("Medication_Count","Diagnosis").round().astype(int)
df["Satisfaction_Score"] = by_group("Satisfaction_Score","Department").round().astype(int)
df["Gender"] = df["Gender"].fillna("Unknown")

stay = (df["Discharge_Date"] - df["Admission_Date"]).dt.days
typical = stay.groupby(df["Diagnosis"]).transform("median").round()
df["Discharge_Date"] = df["Discharge_Date"].fillna(df["Admission_Date"] + pd.to_timedelta(typical, unit="D"))

# Outcome and insurance are NOT guessed: guessing them would bias the main comparisons
df["Readmitted_30_Days"] = df["Readmitted_30_Days"].fillna("Unknown")
df["Insurance_Status"] = np.select(
    [df["Insurance_Covered"].isna(), df["Insurance_Covered"] > 0], ["Unknown","Insured"], "Uninsured")
# Cap coverage at the bill (matters when an invalid cost was replaced); blanks stay blank
df["Insurance_Covered"] = df["Insurance_Covered"].clip(upper=df["Treatment_Cost"])

# 5. Feature engineering
df["Length_of_Stay_Days"] = (df["Discharge_Date"] - df["Admission_Date"]).dt.days
df["Out_of_Pocket_Cost"] = (df["Treatment_Cost"] - df["Insurance_Covered"]).round(2)
df["Admission_Year_Month"] = df["Admission_Date"].dt.strftime("%Y-%m")
df["Age_Group"] = pd.cut(df["Age"], [-1,17,39,59,74,120], labels=["0-17","18-39","40-59","60-74","75+"])
df["Cost_Category"] = pd.cut(df["Treatment_Cost"], [0,50000,100000,200000,np.inf],
                             labels=["Low","Medium","High","Very High"])
# Readmission flag: 1 / 0 / blank when unknown (blank is ignored by averages)
df["Readmit_Flag"] = df["Readmitted_30_Days"].map({"Yes":1, "No":0})

assert df["Patient_ID"].is_unique and (df["Length_of_Stay_Days"] >= 0).all()
assert (df["Treatment_Cost"] > 0).all()
df.sort_values(["Admission_Date","Patient_ID"]).to_csv(
    "data/healthcare_clean.csv", index=False, date_format="%Y-%m-%d")
print("Clean shape:", df.shape)

# ========== 03_eda_visualizations.py ==========
"""Step 3: Six healthcare charts. Findings are written below each chart's code."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("data/healthcare_clean.csv")
Path("charts").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"charts/{name}.png", dpi=150); plt.close(fig)

# ---------- Chart 1: Monthly admissions and cost ----------
m = df.groupby("Admission_Year_Month").agg(Admissions=("Patient_ID","count"), Cost=("Treatment_Cost","sum"))
fig, ax = plt.subplots(2, 1, figsize=(11,6.5), sharex=True)
ax[0].plot(m.index, m["Admissions"], marker="o"); ax[0].set_title("Monthly Admissions")
ax[1].bar(m.index, m["Cost"]/1e5, color="#0d9488"); ax[1].set_title("Monthly Treatment Cost (₹ lakh)")
ax[1].tick_params(axis="x", rotation=60)
save(fig, "01_monthly_trend")
# FINDINGS AND OPERATIONAL INSIGHTS (Monthly Admissions & Cost Trend, seed 42 data):
# - Admissions rose 8.9% from 1,168 (2024) to 1,272 (2025); treatment cost rose 7.2%.
# - July to September account for 30.2% of admissions. August 2024 was the peak (137
#   admissions, ₹1.64 crore).
# - The lowest volume was April 2024 (74 admissions).
# - Operational insight: plan beds and staff rosters ahead of the July-September surge, with
#   a smaller January rise.

# ---------- Chart 2: Department average cost and ESTIMATED margin ----------
# The dataset has no hospital expense column. These cost-to-serve ratios are ASSUMPTIONS for
# illustration only. Replace them with Finance data before drawing any conclusion on margin.
COST_RATIO = {"Cardiology":.78,"Pulmonology":.84,"General Medicine":.86,
              "Neurology":.82,"Orthopedics":.72,"Nephrology":.85}
d = df.groupby("Department")["Treatment_Cost"].agg(["mean","sum"]).sort_values("mean", ascending=False)
d["est_margin"] = d["sum"] * (1 - d.index.map(COST_RATIO).to_numpy())
fig, ax = plt.subplots(1, 2, figsize=(12,4.8), sharey=True)
ax[0].barh(d.index, d["mean"]/1000); ax[0].set_title("Average Treatment Cost (₹ thousand)")
ax[1].barh(d.index, d["est_margin"]/1e5, color="#a855f7"); ax[1].set_title("ESTIMATED Margin, assumed ratios (₹ lakh)")
ax[0].invert_yaxis()
save(fig, "02_department_cost_margin")
# FINDINGS AND OPERATIONAL INSIGHTS (Department Average Cost & Estimated Margin, seed 42 data):
# - Orthopedics (₹1,70,105) and Cardiology (₹1,62,753) have the highest average cost;
#   General Medicine the lowest (₹50,347).
# - Cardiology has the largest total billing (₹8.54 crore).
# - Under the ASSUMED cost-to-serve ratios, estimated margin is highest in Cardiology (₹1.88
#   crore) and Orthopedics (₹1.71 crore).
# - The margin view is illustrative only: the data has no hospital expense field, so Finance
#   data is needed before acting on it.

# ---------- Chart 3: Length of stay vs readmission ----------
df["Stay_Band"] = pd.cut(df["Length_of_Stay_Days"], [-1,2,4,7,10,100], labels=["0-2","3-4","5-7","8-10","11+"])
s = df.groupby("Stay_Band", observed=False)["Readmit_Flag"].agg(["mean","count"])
fig, ax = plt.subplots(figsize=(9,4.8))
bars = ax.bar(s.index.astype(str), s["mean"]*100, color="#f59e0b")
ax.bar_label(bars, labels=[f"{r*100:.1f}% (n={n})" for r, n in zip(s["mean"], s["count"])])
ax.set(title="30-Day Readmission Rate by Length of Stay", xlabel="Days", ylabel="%")
save(fig, "03_los_readmission")
# FINDINGS AND OPERATIONAL INSIGHTS (Length of Stay vs. Readmission, seed 42 data):
# - Stays of up to 7 days show readmission rates of about 12-13%; stays of 8-10 days show
#   24.9%.
# - The 11+ day group is 18.7%, but it has only 91 patients, so the estimate is less
#   precise.
# - Longer stays may reflect more severe illness; this does not show that a longer stay
#   causes readmission.
# - Operational insight: flag stays of 8 days or more for structured discharge planning.

# ---------- Chart 4: Age group and diagnosis ----------
h = pd.crosstab(df["Diagnosis"], df["Age_Group"])[["0-17","18-39","40-59","60-74","75+"]]
fig, ax = plt.subplots(figsize=(9,6.5))
sns.heatmap(h, annot=True, fmt="d", cmap="Blues", ax=ax); ax.set_title("Admissions by Diagnosis and Age Group")
save(fig, "04_age_diagnosis")
# FINDINGS AND OPERATIONAL INSIGHTS (Age Group & Diagnosis Breakdown, seed 42 data):
# - Ages 40-59 form the largest group (917 patients); 60 and above account for 804 (33.0%).
# - Type 2 Diabetes is the most common diagnosis (260 patients), followed by Fracture (220).
# - Heart disease, COPD, chronic kidney disease and stroke concentrate above age 40; Dengue,
#   Pneumonia and Fracture peak at 18-39.
# - Readmission rises with age, from 11.1% (18-39) to 20.3% (75+).

# ---------- Chart 5: Admission type cost ----------
order = ["Emergency","Urgent","Elective"]
fig, ax = plt.subplots(figsize=(9,4.8))
sns.boxplot(data=df, x="Admission_Type", y="Treatment_Cost", order=order, ax=ax, color="#93c5fd")
ax.set(title="Treatment Cost by Admission Type", ylabel="₹", xlabel=""); ax.ticklabel_format(axis="y", style="plain")
save(fig, "05_admission_type_cost")
# FINDINGS AND OPERATIONAL INSIGHTS (Admission Type Cost Comparison, seed 42 data):
# - Average cost: Elective ₹1,14,055, Emergency ₹1,10,123, Urgent ₹99,854.
# - Medians are much lower (about ₹74,000-83,000), showing a few very expensive cases pull
#   averages up.
# - Elective cost is influenced by diagnosis mix (planned knee cases), so types should be
#   compared within a diagnosis.
# - Emergency patients stay longest on average (5.23 days).

# ---------- Chart 6: Readmission by department and insurance ----------
k = df[df["Insurance_Status"] != "Unknown"]
fig, ax = plt.subplots(figsize=(11,5))
sns.barplot(data=k, x="Department", y="Readmit_Flag", hue="Insurance_Status", errorbar=None, ax=ax)
ax.set(title="30-Day Readmission Rate by Department and Insurance", ylabel="Rate", xlabel="")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
save(fig, "06_readmission_dept_insurance")
# FINDINGS AND OPERATIONAL INSIGHTS (Readmission by Department & Insurance, seed 42 data):
# - Uninsured patients are readmitted more often than insured patients: 19.7% vs 12.4%.
# - The gap appears in all six departments and is widest in Cardiology (25.5% vs 11.5%).
# - Neurology (18.5%) and Nephrology (18.2%) have the highest overall rates; Orthopedics the
#   lowest (9.0%).
# - Operational insight: add financial counselling and follow-up for uninsured patients.
#   Patients with unknown insurance are excluded.
print("6 charts saved")

from pathlib import Path
Path("sql").mkdir(exist_ok=True)
Path("sql/healthcare_queries.sql").write_text(r"""-- SQLite 3.25+. Table: admissions (from healthcare_clean.csv). AVG ignores unknown (NULL) readmission flags.

-- Q1. Top 10 high-cost diagnoses
WITH d AS (
  SELECT Diagnosis, Department, COUNT(*) AS patients, AVG(Treatment_Cost) AS avg_cost, SUM(Treatment_Cost) AS total_cost
  FROM admissions GROUP BY Diagnosis, Department)
SELECT RANK() OVER (ORDER BY avg_cost DESC) AS cost_rank, Diagnosis, Department, patients,
       ROUND(avg_cost,0) AS avg_cost, ROUND(total_cost,0) AS total_cost
FROM d ORDER BY cost_rank LIMIT 10;

-- Q2. Departments ranked by 30-day readmission rate
WITH d AS (
  SELECT Department, COUNT(Readmit_Flag) AS known_outcomes, SUM(Readmit_Flag) AS readmits,
         AVG(Readmit_Flag) AS rate, AVG(Length_of_Stay_Days) AS alos
  FROM admissions GROUP BY Department),
o AS (SELECT AVG(Readmit_Flag) AS overall FROM admissions)
SELECT DENSE_RANK() OVER (ORDER BY rate DESC) AS risk_rank, Department, known_outcomes, readmits,
       ROUND(100*rate,2) AS readmit_pct, ROUND(alos,2) AS avg_los,
       CASE WHEN rate > overall THEN 'Above average' ELSE 'At or below average' END AS status
FROM d CROSS JOIN o ORDER BY risk_rank;

-- Q3. Month-over-month patient volume growth
WITH m AS (SELECT Admission_Year_Month AS ym, COUNT(*) AS patients FROM admissions GROUP BY ym),
l AS (SELECT *, LAG(patients) OVER (ORDER BY ym) AS prev FROM m)
SELECT ym, patients, ROUND(100.0*(patients-prev)/prev,2) AS mom_growth_pct,
       CASE WHEN prev IS NULL THEN 'Baseline' WHEN patients > prev THEN 'Up'
            WHEN patients < prev THEN 'Down' ELSE 'Flat' END AS trend
FROM l ORDER BY ym;

-- Q4. Doctor workload and readmission: Pearson correlation across doctors
WITH doc AS (
  SELECT Doctor_ID, COUNT(*) AS workload, AVG(Readmit_Flag) AS rate FROM admissions GROUP BY Doctor_ID),
a AS (SELECT AVG(workload) AS mw, AVG(rate) AS mr FROM doc),
s AS (
  SELECT COUNT(*) AS doctors, SUM((workload-mw)*(rate-mr)) AS cov,
         SUM((workload-mw)*(workload-mw)) AS vw, SUM((rate-mr)*(rate-mr)) AS vr
  FROM doc CROSS JOIN a)
SELECT doctors, ROUND(cov / SQRT(vw*vr), 3) AS pearson_r FROM s;

-- Q5. Insurance coverage gaps by diagnosis
WITH g AS (
  SELECT Diagnosis, COUNT(*) AS patients,
         AVG(CASE WHEN Insurance_Status='Uninsured' THEN 1.0 ELSE 0 END) AS uninsured_share,
         SUM(Out_of_Pocket_Cost) AS oop, SUM(Treatment_Cost) AS cost
  FROM admissions WHERE Insurance_Status <> 'Unknown' GROUP BY Diagnosis)
SELECT RANK() OVER (ORDER BY oop DESC) AS gap_rank, Diagnosis, patients,
       ROUND(100*uninsured_share,1) AS uninsured_pct, ROUND(oop,0) AS out_of_pocket,
       ROUND(100.0*oop/cost,1) AS oop_share_pct
FROM g ORDER BY gap_rank LIMIT 10;

-- Q6. Highest-risk diagnosis in each department, split by insurance status
WITH g AS (
  SELECT Department, Diagnosis, Insurance_Status, COUNT(Readmit_Flag) AS n, AVG(Readmit_Flag) AS rate
  FROM admissions WHERE Insurance_Status <> 'Unknown'
  GROUP BY Department, Diagnosis, Insurance_Status HAVING COUNT(Readmit_Flag) >= 20),
r AS (SELECT *, DENSE_RANK() OVER (PARTITION BY Department ORDER BY rate DESC) AS rnk FROM g)
SELECT Department, Diagnosis, Insurance_Status, n, ROUND(100*rate,1) AS readmit_pct
FROM r WHERE rnk = 1 ORDER BY readmit_pct DESC;
""", encoding="utf-8")

# ========== 04_run_sql.py ==========
"""Step 4: Run every SQL query in SQLite and save the results."""
import math
import re
import sqlite3
from pathlib import Path
import pandas as pd

con = sqlite3.connect("data/healthcare.db")
con.create_function("SQRT", 1, math.sqrt)   # some SQLite builds lack SQRT
pd.read_csv("data/healthcare_clean.csv").to_sql("admissions", con, if_exists="replace", index=False)
Path("outputs").mkdir(exist_ok=True)
script = Path("sql/healthcare_queries.sql").read_text(encoding="utf-8")
for part in re.split(r"(?m)^(?=-- Q\d)", script)[1:]:
    title, query = part.split("\n", 1)
    res = pd.read_sql_query(query, con)
    res.to_csv(f"outputs/{title[3:5]}_result.csv", index=False)
    print("\n" + title[3:]); print(res.to_string(index=False))
con.close()
