from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLOTS = PROJECT_ROOT / "results" / "plots"

def main():
    print("Method summary (edges)")
    summary = pd.read_csv(PLOTS / "summary_per_machine.csv")
    g = summary.groupby("method").agg(
        machines=("machine_id", "nunique"),
        mean_edges=("n_edges", "mean"),
        median_edges=("n_edges", "median"),
    ).reset_index()
    print(g.to_string(index=False))

    print("\nStability counts per method")
    freq = pd.read_csv(PLOTS / "edge_frequency_by_method.csv")
    rows = []
    for method, sub in freq.groupby("method"):
        rows.append({
            "method": method,
            "unique_edges": len(sub),
            "freq>=0.05": int((sub["freq"] >= 0.05).sum()),
            "freq>=0.10": int((sub["freq"] >= 0.10).sum()),
            "freq>=0.20": int((sub["freq"] >= 0.20).sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    inv_path = PLOTS / "invariant_edges.csv"
    inv = pd.read_csv(inv_path)
    print(f"\nInvariant edges (count:{len(inv)})")
    cols = [c for c in ["src","dst","lag","n_methods","freq_min","methods"] if c in inv.columns]
    print(inv[cols].head(10).to_string(index=False))

if __name__ == "__main__":
    main()
