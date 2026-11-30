"""Convert the COMSOL batch output of gen_capacitor.py / gen_ferro.py into the dataset files of
notebooks/05_dielectrics. Usage:

    python convert_dielectrics.py <out_dir> <run_dir>

<run_dir> holds the batch logs (CapU.out, CapD.out, CapL.out + CapL2.out, CapV.out, Fe.out + Fe2.out) and the case lists
(capU.json ... fe.json) one level up. Writes cap_uniform.csv, cap_debye.csv, cap_layers.csv, cap_void.csv,
fe_cases.csv and fe_loops.npz.
"""
import os, sys, json
from collections import defaultdict
import numpy as np
import pandas as pd

COLS = {"U": ["eps", "sig"], "D": ["einf", "de", "tau", "sig"], "L": ["d1", "eps1", "sig1", "eps2", "sig2"],
        "V": ["rv", "hv", "eps", "sig"]}


def parse(paths):
    """Dict key -> cid -> list of rows (floats) for every output line type, plus solve times (several logs)."""
    d = defaultdict(lambda: defaultdict(list)); solve = {}
    lines = [l for p in paths if os.path.exists(p) for l in open(p, encoding="utf-8", errors="ignore")]
    for line in lines:
        p = line.strip().split(",")
        if len(p) < 3:
            continue
        if p[0] == "SOLVETIME":
            solve[p[1]] = float(p[2])
        elif p[0] in ("GY", "LQ", "AV1", "AV2", "MX1", "PE"):
            d[p[0]][p[1]].append([float(v) for v in p[2:]])
    return d, solve


def capacitor(out_dir, run_dir, classes, spec, name):
    d, solve = parse([os.path.join(run_dir, c + ".out") for c in classes])
    rows = []
    for c in spec["cases"]:
        cid = c["cid"]
        if cid not in d["GY"]:
            continue
        gy = np.array(d["GY"][cid]); lq = np.array(d["LQ"][cid])
        extra = {k: np.array(d[k][cid]) for k in ("AV1", "AV2", "MX1") if cid in d[k]}
        for i, row in enumerate(gy):
            r = {"cid": cid, **{k: c[k] for k in COLS[c["kind"]]}, "f": row[0], "ReY": row[1], "ImY": row[2],
                 "P_glass": lq[i, -1], "solve_s": solve.get(cid, np.nan)}
            for k, v in extra.items():
                r[{"AV1": "E1_avg", "AV2": "E2_avg", "MX1": "E1_max"}[k]] = v[i, -1]
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, name), index=False, float_format="%.6g")
    print(name, len(df), "rows,", df.cid.nunique() if len(df) else 0, "cases")


def ferro(out_dir, run_dir, spec):
    d, solve = parse([os.path.join(run_dir, c + ".out") for c in ("Fe", "Fe2")])
    cases, E, P = [], [], []
    n = max(len(v) for v in d["PE"].values())                  # complete runs only (non-converged runs are shorter)
    for c in spec["cases"]:
        if c["cid"] not in d["PE"] or len(d["PE"][c["cid"]]) < n or c["cid"] not in solve:
            continue
        a = np.array(d["PE"][c["cid"]])
        E.append(a[:, -2]); P.append(a[:, -1])
        cases.append({**c, "solve_s": solve.get(c["cid"], np.nan)})
    print("ferroelectric: skipped", len(spec["cases"]) - len(cases), "runs without a complete solution")
    pd.DataFrame(cases).to_csv(os.path.join(out_dir, "fe_cases.csv"), index=False, float_format="%.6g")
    t = np.arange(n) * 0.005
    np.savez_compressed(os.path.join(out_dir, "fe_loops.npz"), t=t, E=np.array([e[:n] for e in E], np.float32),
                        P=np.array([p[:n] for p in P], np.float32), cid=np.array([c["cid"] for c in cases]))
    print("fe_loops.npz", len(cases), "cases,", n, "steps")


if __name__ == "__main__":
    out_dir, run_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    up = os.path.dirname(os.path.abspath(run_dir))
    def load(names):
        specs = [json.load(open(os.path.join(up, n))) for n in names if os.path.exists(os.path.join(up, n))]
        return {**specs[0], "cases": sum((s["cases"] for s in specs), [])}
    for classes, js, name in [(["CapU"], ["capU.json"], "cap_uniform.csv"), (["CapD"], ["capD.json"], "cap_debye.csv"),
                              (["CapL", "CapL2"], ["capL.json", "capL2.json"], "cap_layers.csv"),
                              (["CapV"], ["capV.json"], "cap_void.csv")]:
        if os.path.exists(os.path.join(run_dir, classes[0] + ".out")):
            capacitor(out_dir, run_dir, classes, load(js), name)
    if os.path.exists(os.path.join(run_dir, "Fe.out")):
        ferro(out_dir, run_dir, load(["fe.json", "fe2.json"]))
