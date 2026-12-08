# Power BI Dashboard Blueprint: Hospital Operations (1 page, 1280 × 720)

## Setup
1. Get Data > Text/CSV > `data/healthcare_clean.csv`; rename the table to **adm**.
2. Set types: Admission_Date and Discharge_Date = Date; costs = Decimal; Readmit_Flag and Length_of_Stay_Days = Whole Number.
3. New table, mark as date table, then relate DimDate[Date] (1) to adm[Admission_Date] (many):
```DAX
DimDate = ADDCOLUMNS ( CALENDAR ( DATE(2024,1,1), DATE(2025,12,31) ),
    "Year", YEAR([Date]), "Year Month", FORMAT([Date], "YYYY-MM") )
```
4. Sort column for age groups (set Age_Group to sort by it):
```DAX
Age_Group_Sort = SWITCH ( adm[Age_Group], "0-17",1, "18-39",2, "40-59",3, "60-74",4, 5 )
```

## DAX measures
```DAX
Total Patients = DISTINCTCOUNT ( adm[Patient_ID] )
Total Treatment Cost = SUM ( adm[Treatment_Cost] )
Avg Length of Stay = AVERAGE ( adm[Length_of_Stay_Days] )
30-Day Readmission Rate % =
DIVIDE (
    CALCULATE ( COUNTROWS ( adm ), adm[Readmitted_30_Days] = "Yes" ),
    CALCULATE ( COUNTROWS ( adm ), adm[Readmitted_30_Days] IN { "Yes", "No" } )
)
Total Out of Pocket = SUM ( adm[Out_of_Pocket_Cost] )
Avg Satisfaction = AVERAGE ( adm[Satisfaction_Score] )
```
Format the readmission measure as Percentage.

## Layout (x, y, width, height)
| Item | Visual | X-axis / Rows | Y-axis / Values | Position |
|---|---|---|---|---|
| Title | Text box "Hospital Operations Overview" | - | - | 20,10,500,55 |
| Slicers | Year, Department, Admission_Type, Insurance_Status (dropdowns) | - | - | 530,10 onward, each 175×55, 10 px gap |
| KPI 1-4 | Cards: the four required measures | - | one per card | y=75, x=20/335/650/965, 295×90 |
| C1 | Line and clustered column | DimDate[Year Month] | Column: Total Patients; line (secondary): Total Treatment Cost | 20,180,780,250 |
| C2 | Clustered column | adm[Length_of_Stay_Days] grouped into bins | 30-Day Readmission Rate % | 815,180,445,250 |
| C3 | Clustered bar | Y: adm[Department] | X: average of Treatment_Cost | 20,445,400,260 |
| C4 | Clustered column, legend Insurance_Status | adm[Department] | 30-Day Readmission Rate % | 435,445,470,260 |
| C5 | Matrix with color scale | Rows: Diagnosis; Columns: Age_Group | Total Patients | 920,445,340,260 |

Interactions: use cross-filtering from C3 and C4. For C2, right-click Length_of_Stay_Days > New group > bin size 2.

## Validation (no filters)
Patients 2,440 | Cost ≈ ₹26.61 crore | Avg stay ≈ 4.85 days | Readmission ≈ 14.54%
