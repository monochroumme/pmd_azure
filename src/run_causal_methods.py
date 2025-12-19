import json
import time
from pathlib import Path
import warnings
import re
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests
from tigramite.data_processing import DataFrame as TigDataFrame
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI
from causalnex.structure.dynotears import from_pandas_dynamic
import lingam

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MACHINES_DIR = PROJECT_ROOT / "preprocessed" / "machines"
RESULTS_DIR = PROJECT_ROOT / "results" / "method_runs"

TAU_MAX = 7
ALPHA = 0.05
MIN_EVENT_RATE = 0.002282844424152494 # ~20 events / 8761 hours
TELEMETRY_COLS = ["volt", "rotate", "pressure", "vibration"]

def zscore(df):
    mu = df.mean()
    sigma = df.std(ddof=0).replace(0, np.nan)
    out = (df - mu) / sigma
    return out.dropna(axis=1)

def split_dyn_node(s: str):
    m = re.match(r"^(.*)_lag(\d+)$", str(s))
    if not m:
        return str(s), None
    return m.group(1), int(m.group(2))

def dyn_lag(src_lag, dst_lag):
    if src_lag is None or dst_lag is None:
        return None
    return int(src_lag - dst_lag)

def build_input(df, include_events):
    # Drop non-signal columns
    drop_cols = [c for c in ["datetime", "machineID", "model", "age"] if c in df.columns]
    X = df.drop(columns=drop_cols, errors="ignore")

    # Keep numeric only
    X = X.select_dtypes(include=[np.number]).copy()

    if include_events:
        # Keep everything, but remove VERY rare event columns (per-machine)
        event_cols = [c for c in X.columns if c.startswith(("error_", "maint_", "failure_"))]
        if event_cols:
            rates = (X[event_cols] != 0).mean()
            keep = rates[rates >= MIN_EVENT_RATE].index.tolist()
            drop = [c for c in event_cols if c not in keep]
            X = X.drop(columns=drop, errors="ignore")
    else:
        # Telemetry-only
        keep = [c for c in TELEMETRY_COLS if c in X.columns]
        X = X[keep].copy()

    # Drop constant columns
    X = X.loc[:, X.nunique(dropna=True) > 1]

    return X

def save_result(machine_id, method, edges, meta):
    out_dir = RESULTS_DIR / f"machine_{machine_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(edges).to_csv(out_dir / f"{method}.csv", index=False)
    (out_dir / f"{method}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

def run_pcmci(Z):
    data = Z.values
    names = list(Z.columns)

    tig_df = TigDataFrame(data=data, var_names=names)
    pcmci = PCMCI(dataframe=tig_df, cond_ind_test=ParCorr())
    res = pcmci.run_pcmci(tau_max=TAU_MAX, pc_alpha=ALPHA)

    graph = res["graph"]
    pmat = res["p_matrix"]

    edges = []
    n = len(names)
    for j in range(n):
        for i in range(n):
            for lag in range(1, TAU_MAX + 1):
                if graph[i, j, lag] == "-->":
                    edges.append(
                        {
                            "src": names[i],
                            "dst": names[j],
                            "lag": lag,
                            "p_value": float(pmat[i, j, lag]),
                        }
                    )
    return edges

def run_varlingam(Z):
    model = lingam.VARLiNGAM(lags=TAU_MAX)
    model.fit(Z.values)

    cols = list(Z.columns)
    edges = []
    for lag, B in enumerate(model.adjacency_matrices_):
        for src_i in range(B.shape[1]):
            for dst_j in range(B.shape[0]):
                w = float(B[dst_j, src_i])
                if abs(w) > 1e-6:
                    edges.append(
                        {
                            "src": cols[src_i],
                            "dst": cols[dst_j],
                            "lag": lag,
                            "weight": w,
                        }
                    )
    return edges

def run_dynotears(Z):
    sm = from_pandas_dynamic(Z, p=TAU_MAX)
    edges = []
    for u, v, data in sm.edges(data=True):
        u = str(u)
        v = str(v)

        src_var, src_lag = split_dyn_node(u)
        dst_var, dst_lag = split_dyn_node(v)
        lag = dyn_lag(src_lag, dst_lag)

        edges.append(
            {
                "src": src_var,
                "dst": dst_var,
                "lag": lag,
                "weight": float(data.get("weight", 0.0)),
            }
        )

    return edges

def run_granger(Z):
    cols = list(Z.columns)
    edges = []

    for dst in cols:
        for src in cols:
            if src == dst:
                continue

            pair = Z[[dst, src]].copy()
            tests = grangercausalitytests(pair, maxlag=TAU_MAX, verbose=False)

            best_lag = None
            best_p = None
            for lag, res in tests.items():
                p = float(res[0]["ssr_ftest"][1])
                if best_p is None or p < best_p:
                    best_p = p
                    best_lag = lag

            if best_p is not None and best_p < ALPHA:
                edges.append({"src": src, "dst": dst, "lag": int(best_lag), "p_value": float(best_p)})

    return edges

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # false -> telemetry-only; true -> telemetry+events
    include_events = False

    files = sorted(MACHINES_DIR.glob("machine_*.csv"))
    for f in files:
        machine_id = int(f.stem.split("_")[1])
        df = pd.read_csv(f)

        X = build_input(df, include_events=include_events)
        Z = zscore(X)

        common_meta = {
            "machine_id": machine_id,
            "include_events": include_events,
            "tau_max": TAU_MAX,
            "alpha": ALPHA,
            "n_rows": int(Z.shape[0]),
            "n_cols": int(Z.shape[1]),
            "columns": list(Z.columns),
        }

        methods = [
            ("pcmci", run_pcmci),
            ("varlingam", run_varlingam),
            ("dynotears", run_dynotears),
            ("granger", run_granger),
        ]

        for name, fn in methods:
            t0 = time.time()
            try:
                edges = fn(Z)
                meta = dict(common_meta)
                meta["n_edges"] = int(len(edges))
                meta["runtime_sec"] = float(time.time() - t0)
                save_result(machine_id, name, edges, meta)
                print(f"[machine {machine_id}] {name}: edges={len(edges)} time={meta['runtime_sec']:.2f}s")
            except Exception as e:
                meta = dict(common_meta)
                meta["runtime_sec"] = float(time.time() - t0)
                print(f"[machine {machine_id}] {name}: ERROR {type(e).__name__}: {e}")

    print("All method-runs done", RESULTS_DIR)

if __name__ == "__main__":
    main()
