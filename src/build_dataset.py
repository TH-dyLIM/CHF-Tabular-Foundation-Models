"""Build data/chf_tube_nrc.csv from the public NEA/NRC CSV (zhouzhouwen GitHub mirror),
attach source names recovered from the NRC PDF attachment (ML22264A009), add derived columns."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import chf_lib as C
R = C.ROOT / "data"
raw = pd.read_csv(R / "raw_zhou" / "chf_public.csv", skiprows=2, header=None).iloc[:, :10]
raw.columns = ["No", "ref_id", "D", "L", "P", "G", "X", "DHin", "Tin", "CHF"]
df = raw.apply(pd.to_numeric, errors="coerce")
print("rows", len(df), "NaN rows", int(df.isna().any(axis=1).sum()), "ref ids", df.ref_id.nunique())
# source names: order of first appearance of '*Name' in the PDF text
names = []
for line in open(R / "raw_nrc" / "ML22264A009.txt", encoding="utf-8", errors="ignore"):
    m = re.search(r"\*\s*(.+?)\s*$", line)
    if m and (not names or names[-1] != m.group(1)):
        names.append(m.group(1))
runs = [n for i, n in enumerate(names) if i == 0 or n != names[i - 1]]
uniq = list(dict.fromkeys(runs))
print("pdf name runs", len(runs), "unique", len(uniq))
pd.Series(uniq).to_csv(R / "nrc_pdf_source_names.csv", index=False, header=["name"])
df["source"] = "ref" + df.ref_id.astype(int).astype(str).str.zfill(2)
df = C.add_derived(df)
df["dX"] = df.X - df.x_hb  # tabulated outlet quality minus heat-balance value
df.to_csv(R / "chf_tube_nrc.csv", index=False)
print(df.describe().T[["min", "50%", "max"]].round(4))
print("x_in>0:", int((df.x_in > 0).sum()), " DHin<0:", int((df.DHin < 0).sum()), " DHin==0:", int((df.DHin == 0).sum()))
print("|X - x_heatbalance| > 0.05:", int((df.dX.abs() > 0.05).sum()))
g = df.groupby("source").agg(n=("CHF", "size"), n_pos=("x_in", lambda s: int((s > 0).sum())), LDmin=("LD", "min"),
                             Pmin=("P", "min"), Pmax=("P", "max"), Dmin=("D", "min"), Dmax=("D", "max"))
print(g[g.n_pos > 0].sort_values("n_pos", ascending=False))
print("sizes of sources:", g.n.sort_values(ascending=False).head(8).to_dict())
