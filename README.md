# Hospital Readmission, Treatment Cost & Length-of-Stay Analysis

> **Data note:** synthetic data generated with seed 42. Patterns such as higher readmission for uninsured patients were built into the generator. Nothing here is clinical evidence.

## Objective
Find where readmissions, long stays and patient costs concentrate, using Python, SQL and a Power BI design.

## Headline results (2024-2025)
| KPI | Value |
|---|---|
| Admissions | 2,440 |
| Total treatment cost | ₹26.61 crore |
| Average length of stay | 4.85 days |
| 30-day readmission rate | 14.5% |
| Readmission: uninsured vs insured | 19.7% vs 12.4% |

## Structure
`01`–`04` Python scripts, `run_all.py` (everything in one file), `sql/`, `data/`, `charts/`, `outputs/`, `powerbi_dashboard_blueprint.md`, `Healthcare_Analytics_Report.docx`

## Run
```bash
pip install -r requirements.txt
python run_all.py
```

## Notes
Department margin uses assumed cost-to-serve ratios and is illustrative only.
