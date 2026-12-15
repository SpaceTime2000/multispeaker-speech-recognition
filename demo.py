"""Offline overlap example and summary comparison. No audio or API key needed."""
import csv
from pathlib import Path
from pipeline import Turn, overlap_seconds

assert overlap_seconds([Turn("A",0,2),Turn("A",1,3)]) == 0
assert overlap_seconds([Turn("A",0,2),Turn("B",2,3)]) == 0
turns = [Turn("A",0,3), Turn("B",1,4), Turn("C",2,3)]
assert overlap_seconds(turns) == 2
print("Distinct-speaker overlap (s):", overlap_seconds(turns))
with (Path(__file__).parent / "results/results_summary.csv").open() as f:
    scores = {r["pipeline"]:float(r["pooled_cpWER_pct"]) for r in csv.DictReader(f)
              if r["scope"]=="development12" and r["normalization"]=="without_parenthesized_text"}
for name,value in scores.items():
    print(f"{name}: {value:.2f}%")
print("Reduction in percentage points:",round(scores["Community1 + Saaras"]-scores["Selective SepFormer + Saaras"],2))
