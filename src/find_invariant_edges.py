from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

MIN_METHODS = 2 # at least 2 methods agree
MIN_FREQ = 0.05 # appears in at least 5% of machines
ONLY_TELEMETRY = True
TELEMETRY_VARS = {"volt", "rotate", "pressure", "vibration"}
KEEP_SELF_EDGES = False
TOP_CANDIDATES = 50

def find_freq_file():
    freq_file = PLOTS_DIR / "edge_frequency_by_method.csv"
    if freq_file.exists():
        return freq_file
    raise FileNotFoundError(f"Can't find frequency CSV in {PLOTS_DIR}, run analyze_methods.py first")

def main():
    freq_path = find_freq_file()
    df = pd.read_csv(freq_path)

    if ONLY_TELEMETRY:
        df = df[df["src"].isin(TELEMETRY_VARS) & df["dst"].isin(TELEMETRY_VARS)].copy()

    if not KEEP_SELF_EDGES:
        df = df[df["src"] != df["dst"]].copy()

    methods = sorted(df["method"].unique().tolist())

    rows = []
    for (src, dst, lag), g in df.groupby(["src", "dst", "lag"]):
        freq_by_method = {r.method: float(r.freq) for r in g.itertuples(index=False)}

        present = [(m, f) for m, f in freq_by_method.items() if f >= MIN_FREQ]
        present.sort(key=lambda t: (-t[1], t[0]))

        n_methods = len(present)
        freq_vals = [f for _, f in present]

        mean_all = sum(freq_by_method.get(m, 0.0) for m in methods) / len(methods) if methods else 0.0

        rows.append(
            {
                "src": src,
                "dst": dst,
                "lag": int(lag),
                "n_methods": int(n_methods),
                "freq_min": min(freq_vals) if freq_vals else 0.0,
                "freq_mean_present": sum(freq_vals) / n_methods if n_methods else 0.0,
                "freq_mean_all_methods": float(mean_all),
                "methods": ", ".join([m for m, _ in present]),
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["n_methods", "freq_min", "freq_mean_present", "freq_mean_all_methods", "src", "dst", "lag"],
        ascending=[False, False, False, False, True, True, True],
    )

    invariants = out[(out["n_methods"] >= MIN_METHODS) & (out["freq_min"] >= MIN_FREQ)].copy()

    invariants_path = PLOTS_DIR / "invariant_edges.csv"

    invariants.to_csv(invariants_path, index=False)

    print("Wrote:")
    print(" -", invariants_path)
    print(f"Invariants found: {len(invariants)}")
    if len(invariants) == 0:
        print("MIN_FREQ probably too high")

if __name__ == "__main__":
    main()
