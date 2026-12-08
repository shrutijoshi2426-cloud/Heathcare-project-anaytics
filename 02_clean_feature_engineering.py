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
