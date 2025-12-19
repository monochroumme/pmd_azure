import json
import re
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
METHODS_DIR = RESULTS_DIR / "method_runs"

USE_LAG_IN_EDGE_ID = True
ONLY_TELEMETRY = True
TELEMETRY_VARS = {"volt", "rotate", "pressure", "vibration"}
TOP_K_EDGES = 10

def base_var(name: str):
    s = str(name).strip().strip('"').strip("'")

    m = re.match(r"^(.*)_lag\d+$", s)
    if m:
        return m.group(1)

    s = re.sub(r"_t-\d+$", "", s)
    s = re.sub(r"_t\+\d+$", "", s)
    return s

def edge_set_from_csv(path):
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return set()

    edges = set()

    for _, r in df.iterrows():
        src = base_var(r["src"])
        dst = base_var(r["dst"])

        lag = 0
        if "lag" in df.columns and pd.notna(r.get("lag")):
            lag = int(r["lag"])

        # drop ONLY instantaneous self-edge (t -> t)
        if src == dst and lag == 0:
            continue

        if ONLY_TELEMETRY and (src not in TELEMETRY_VARS or dst not in TELEMETRY_VARS):
            continue

        if USE_LAG_IN_EDGE_ID:
            edges.add((src, dst, lag))
        else:
            edges.add((src, dst))

    return edges

def jaccard(a: set, b: set):
    if not a and not b:
        return 1.0
    u = a | b
    if not u:
        return 0.0
    return len(a & b) / len(u)

def load_meta(meta_path):
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))

def main():
    out_dir = RESULTS_DIR / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    machine_dirs = sorted([p for p in METHODS_DIR.glob("machine_*") if p.is_dir()])

    # machine_id -> method -> edge_set
    edges_by_machine = {}
    summary_rows = []

    for mdir in machine_dirs:
        mid = int(mdir.name.split("_")[1])
        per_method = {}

        for csv_path in sorted(mdir.glob("*.csv")):
            method = csv_path.stem

            print(csv_path)
            edges = edge_set_from_csv(csv_path)
            per_method[method] = edges

            meta = load_meta(mdir / f"{method}.meta.json")
            runtime = meta.get("runtime_sec", np.nan)

            summary_rows.append(
                {
                    "machine_id": mid,
                    "method": method,
                    "n_edges": int(len(edges)),
                    "runtime_sec": float(runtime) if runtime is not None else np.nan,
                    "n_rows": meta.get("n_rows", np.nan),
                    "n_cols": meta.get("n_cols", np.nan),
                }
            )

        edges_by_machine[mid] = per_method

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary_per_machine.csv", index=False)

    # Edge frequency across machines (per method)
    freq_rows = []
    methods = sorted(summary_df["method"].unique().tolist())

    machines_with_method = defaultdict(set)
    edge_counts = {m: Counter() for m in methods}

    for mid, per_method in edges_by_machine.items():
        for method, edges in per_method.items():
            machines_with_method[method].add(mid)
            edge_counts[method].update(edges)

    for method in methods:
        denom = len(machines_with_method[method])
        for edge, cnt in edge_counts[method].items():
            if USE_LAG_IN_EDGE_ID:
                src, dst, lag = edge
                edge_label = f"{src} -> {dst} (lag {lag})"
                freq_rows.append({
                    "method": method,
                    "src": src,
                    "dst": dst,
                    "lag": int(lag),
                    "count": int(cnt),
                    "freq": float(cnt / denom) if denom else np.nan,
                    "edge": edge_label,
                    "machines_with_method": int(denom),
                })
            else:
                src, dst = edge
                edge_label = f"{src} -> {dst}"
                freq_rows.append({
                    "method": method,
                    "src": src,
                    "dst": dst,
                    "count": int(cnt),
                    "freq": float(cnt / denom) if denom else np.nan,
                    "edge": edge_label,
                    "machines_with_method": int(denom),
                })

    freq_df = pd.DataFrame(freq_rows)
    if not freq_df.empty:
        freq_df = freq_df.sort_values(["method", "freq", "count", "edge"], ascending=[True, False, False, True])
    freq_df.to_csv(out_dir / "edge_frequency_by_method.csv", index=False)

    # Jaccard agreement between methods
    pair_rows = []
    mean_matrix = pd.DataFrame(index=methods, columns=methods, dtype=float)

    # collect per-pair scores
    scores_by_pair = defaultdict(list)

    for mid, per_method in edges_by_machine.items():
        available = [m for m in methods if m in per_method]
        for i in range(len(available)):
            for j in range(i + 1, len(available)):
                a, b = available[i], available[j]
                s = jaccard(per_method[a], per_method[b])
                scores_by_pair[(a, b)].append(s)
                pair_rows.append({"machine_id": mid, "method_a": a, "method_b": b, "jaccard": float(s)})

    pd.DataFrame(pair_rows).to_csv(out_dir / "jaccard_pairs.csv", index=False)

    for a in methods:
        for b in methods:
            if a == b:
                mean_matrix.loc[a, b] = 1.0
            else:
                key = (a, b) if (a, b) in scores_by_pair else (b, a)
                vals = scores_by_pair.get(key, [])
                mean_matrix.loc[a, b] = float(np.mean(vals)) if vals else np.nan

    mean_matrix.to_csv(out_dir / "jaccard_mean_matrix.csv", index=True)

    # Plots

    # 1) Edges per method
    plt.figure()
    data = []
    labels = []
    for m in methods:
        vals = summary_df.loc[summary_df["method"] == m, "n_edges"].dropna().tolist()
        if vals:
            data.append(vals)
            labels.append(m)
    if data:
        plt.boxplot(data, tick_labels=labels, showfliers=False)
        plt.title("Number of edges per machine (by method)")
        plt.ylabel("# edges")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / "edges_per_machine_boxplot.png", dpi=200)
    plt.close()

    # 2) Runtime per method
    plt.figure()
    data = []
    labels = []
    for m in methods:
        vals = summary_df.loc[summary_df["method"] == m, "runtime_sec"].dropna().tolist()
        if vals:
            data.append(vals)
            labels.append(m)
    if data:
        plt.boxplot(data, tick_labels=labels, showfliers=False)
        plt.title("Runtime per machine (by method)")
        plt.ylabel("seconds")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / "runtime_per_machine_boxplot.png", dpi=200)
    plt.close()

    # 3) Mean Jaccard heatmap (method agreement)
    mat = mean_matrix.values.astype(float)
    plt.figure()
    plt.imshow(mat, aspect="auto", vmin=0, vmax=1)
    plt.title("Mean Jaccard overlap between methods (across machines)")
    plt.xticks(range(len(methods)), methods, rotation=30, ha="right")
    plt.yticks(range(len(methods)), methods)
    plt.colorbar(label="mean Jaccard")
    plt.tight_layout()
    plt.savefig(out_dir / "jaccard_mean_heatmap.png", dpi=200)
    plt.close()

    # 4) Top stable edges per method
    if not freq_df.empty:
        for method in methods:
            sub = freq_df[freq_df["method"] == method].copy()
            if sub.empty:
                continue
            sub = sub.sort_values(["freq", "count", "edge"], ascending=[False, False, True]).head(TOP_K_EDGES)

            plt.figure()
            plt.barh(sub["edge"][::-1], sub["freq"][::-1])
            plt.title(f"Top {TOP_K_EDGES} most frequent edges — {method}")
            plt.xlabel("fraction of machines")
            plt.tight_layout()
            plt.savefig(out_dir / f"top_edges_{method}.png", dpi=200)
            plt.close()

    print("Plots done", out_dir)

if __name__ == "__main__":
    main()
