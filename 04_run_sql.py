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
