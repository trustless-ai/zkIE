#!/usr/bin/env python3
"""Cross-check materialized LUT vs separately-run grid simulation and split identity."""
import csv,json,hashlib,sys
from pathlib import Path

def records(p,chosen):
 with (p/"records.csv").open() as f:return {(r["case"],r["layer"],r["head"],r["config"]):r for r in csv.DictReader(f) if r["config"] in chosen}
base=Path(sys.argv[1]);long=Path(sys.argv[2]);root=Path(sys.argv[3]);cal=Path(sys.argv[4]);short=Path(sys.argv[5]);longcap=Path(sys.argv[6])
frozen=json.loads((cal/"frozen-selection.json").read_text()); chosen={"-".join(map(str,v["config"])) for v in frozen["chosen"].values()}
for material,emulated in ((base,short),(long,root)):
 a=records(material,chosen);b=records(emulated,chosen);assert a==b,(len(a),len(b));assert not json.loads((material/"failures.json").read_text());assert not json.loads((emulated/"failures.json").read_text());print(material.name,"matched head/config records",len(a),"all fields")
paths=[Path(sys.argv[7]),Path(sys.argv[8]),longcap]
sets=[{tuple(c["tokens"]) for c in json.loads((p/"manifest.json").read_text())["cases"] if c["split"]==split} for p,split in zip(paths,["calibration","validation","validation"]) ]
# Prior capture includes calibration and validation; existing holdout is compared against all of it.
assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
print("full token sequences pairwise disjoint",*[len(s) for s in sets])
