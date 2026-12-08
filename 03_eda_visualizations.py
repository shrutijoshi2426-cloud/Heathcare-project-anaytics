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
