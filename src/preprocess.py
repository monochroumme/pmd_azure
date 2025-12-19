import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ACF_MAX_LAG_HOURS = 24
ACF_THRESHOLDS = [0.10, 0.15, 0.20]
ACF_CONSECUTIVE_BELOW = 3
MIN_EVENT_COUNTS = [10, 20, 50]
GAP_RECOMMEND_PCTL = 95
GAP_CONSERVATIVE_PCTL = 90
GAP_CLIP_MAX_HOURS = 24

def load_raw(data_dir):
    return {
        "telemetry": pd.read_csv(data_dir / "PdM_telemetry.csv", parse_dates=["datetime"]),
        "errors": pd.read_csv(data_dir / "PdM_errors.csv", parse_dates=["datetime"]),
        "failures": pd.read_csv(data_dir / "PdM_failures.csv", parse_dates=["datetime"]),
        "maint": pd.read_csv(data_dir / "PdM_maint.csv", parse_dates=["datetime"]),
        "machines": pd.read_csv(data_dir / "PdM_machines.csv"),
    }

def gap_lengths_hours(timestamps):
    ts = pd.to_datetime(timestamps).dropna().drop_duplicates().sort_values()
    if len(ts) < 2:
        return []
    diffs = ts.diff().dt.total_seconds().div(3600.0)
    gaps = diffs[diffs > 1.0]
    return [int(round(x - 1.0)) for x in gaps.values]

def pivot_events_wide(event_df, machine_id, full_index, value_col, prefix):
    sub = event_df[event_df["machineID"] == machine_id].copy()
    if sub.empty:
        return pd.DataFrame(index=full_index)

    sub["value"] = 1
    wide = sub.pivot_table(
        index="datetime",
        columns=value_col,
        values="value",
        aggfunc="max",
        fill_value=0,
    )
    wide.columns = [f"{prefix}{c}" for c in wide.columns]
    return wide.reindex(full_index, fill_value=0)

def build_machine_hourly(telemetry, errors, failures, maint, machines_meta, machine_id):
    tel = telemetry[telemetry["machineID"] == machine_id].copy()
    tel = tel.sort_values("datetime").set_index("datetime")

    full_index = pd.date_range(start=tel.index.min(), end=tel.index.max(), freq="h")
    df = tel.reindex(full_index)
    df.index.name = "datetime"

    telemetry_cols = ["volt", "rotate", "pressure", "vibration"]
    missing_frac = float(df[telemetry_cols].isna().any(axis=1).mean())

    err_w = pivot_events_wide(errors, machine_id, full_index, "errorID", "error_")
    fai_w = pivot_events_wide(failures, machine_id, full_index, "failure", "failure_")
    mai_w = pivot_events_wide(maint, machine_id, full_index, "comp", "maint_")
    df = df.join([err_w, fai_w, mai_w]).fillna(0)

    row = machines_meta[machines_meta["machineID"] == machine_id]
    df["model"] = row.iloc[0]["model"] if not row.empty else np.nan
    df["age"] = row.iloc[0]["age"] if not row.empty else np.nan
    df["machineID"] = machine_id

    df = df.reset_index()

    stats = {
        "machineID": int(machine_id),
        "time_start": str(full_index.min()),
        "time_end": str(full_index.max()),
        "n_rows_hourly": int(len(full_index)),
        "missing_frac_telemetry_rows": missing_frac,
        "gap_lengths_hours": gap_lengths_hours(tel.reset_index()["datetime"]),
    }

    return df, stats

def compute_acf_decay_lag(series, max_lag, threshold, consecutive_below):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < max_lag + 5:
        return None

    below_run = 0
    for lag in range(1, max_lag + 1):
        acf = s.autocorr(lag=lag)
        if pd.isna(acf):
            continue
        if abs(float(acf)) < threshold:
            below_run += 1
            if below_run >= consecutive_below:
                return lag - consecutive_below + 1
        else:
            below_run = 0

    return max_lag

def safe_int_from_percentile(values, pctl, clip_max):
    if not values:
        return 0
    v = int(np.percentile(np.array(values), pctl))
    return int(min(max(v, 0), clip_max))

def main():
    data_dir = PROJECT_ROOT / "data"
    out_machines = PROJECT_ROOT / "preprocessed" / "machines"
    out_meta = PROJECT_ROOT / "preprocessed" / "metadata"

    out_machines.mkdir(parents=True, exist_ok=True)
    out_meta.mkdir(parents=True, exist_ok=True)

    raw = load_raw(data_dir)
    telemetry = raw["telemetry"]
    errors = raw["errors"]
    failures = raw["failures"]
    maint = raw["maint"]
    machines_meta = raw["machines"]

    machine_ids = sorted(machines_meta["machineID"].unique().tolist())

    gap_stats_rows = []
    event_stats_rows = []
    acf_rows = []
    tau_machine_rows = []

    all_gap_lengths = []
    hours_per_machine = []

    telemetry_cols = ["volt", "rotate", "pressure", "vibration"]

    for mid in machine_ids:
        df_m, stats = build_machine_hourly(telemetry, errors, failures, maint, machines_meta, int(mid))
        (out_machines / f"machine_{int(mid)}.csv").write_text(df_m.to_csv(index=False), encoding="utf-8")

        gaps = stats["gap_lengths_hours"]
        all_gap_lengths.extend(gaps)
        hours_per_machine.append(int(stats["n_rows_hourly"]))

        gap_stats_rows.append(
            {
                "machineID": int(mid),
                "n_rows_hourly": int(stats["n_rows_hourly"]),
                "missing_frac_telemetry_rows": float(stats["missing_frac_telemetry_rows"]),
                "n_gaps": int(len(gaps)),
                "max_gap_hours": int(max(gaps)) if gaps else 0,
                "p95_gap_hours_machine": int(np.percentile(gaps, 95)) if gaps else 0,
                "time_start": stats["time_start"],
                "time_end": stats["time_end"],
            }
        )

        event_cols = [c for c in df_m.columns if c.startswith(("error_", "maint_", "failure_"))]
        n_hours = int(df_m.shape[0])
        for c in event_cols:
            cnt = int(pd.to_numeric(df_m[c], errors="coerce").fillna(0).sum())
            event_stats_rows.append(
                {
                    "machineID": int(mid),
                    "event_col": c,
                    "count": cnt,
                    "rate": float(cnt / n_hours) if n_hours else np.nan,
                    "n_hours": n_hours,
                }
            )

        tau_by_thr = {thr: [] for thr in ACF_THRESHOLDS}

        for var in telemetry_cols:
            s_num = pd.to_numeric(df_m[var], errors="coerce").dropna()
            if len(s_num) >= ACF_MAX_LAG_HOURS + 5:
                for lag in range(1, ACF_MAX_LAG_HOURS + 1):
                    acf_val = s_num.autocorr(lag=lag)
                    if pd.isna(acf_val):
                        continue
                    for thr in ACF_THRESHOLDS:
                        acf_rows.append(
                            {
                                "machineID": int(mid),
                                "variable": var,
                                "lag_hours": lag,
                                "acf": float(acf_val),
                                "threshold": thr,
                            }
                        )

            for thr in ACF_THRESHOLDS:
                decay = compute_acf_decay_lag(df_m[var], ACF_MAX_LAG_HOURS, thr, ACF_CONSECUTIVE_BELOW)
                if decay is not None:
                    tau_by_thr[thr].append(int(decay))

        row = {"machineID": int(mid)}
        for thr in ACF_THRESHOLDS:
            row[f"tau_thr_{thr:.2f}"] = int(max(tau_by_thr[thr])) if tau_by_thr[thr] else np.nan
        row["acf_max_lag_hours"] = ACF_MAX_LAG_HOURS
        row["acf_consecutive_below"] = ACF_CONSECUTIVE_BELOW
        tau_machine_rows.append(row)

    pd.DataFrame(gap_stats_rows).to_csv(out_meta / "gap_stats.csv", index=False)
    pd.DataFrame(event_stats_rows).to_csv(out_meta / "event_stats.csv", index=False)
    pd.DataFrame(acf_rows).to_csv(out_meta / "acf_values.csv", index=False)
    pd.DataFrame(tau_machine_rows).to_csv(out_meta / "tau_per_machine.csv", index=False)

    hours_median = int(np.median(hours_per_machine)) if hours_per_machine else 0
    max_gap_recommended = safe_int_from_percentile(all_gap_lengths, GAP_RECOMMEND_PCTL, GAP_CLIP_MAX_HOURS)
    max_gap_conservative = safe_int_from_percentile(all_gap_lengths, GAP_CONSERVATIVE_PCTL, GAP_CLIP_MAX_HOURS)

    tau_by_threshold = {}
    tau_per_machine_df = pd.DataFrame(tau_machine_rows)
    for thr in ACF_THRESHOLDS:
        col = f"tau_thr_{thr:.2f}"
        vals = tau_per_machine_df[col].dropna().astype(int).tolist()
        tau_by_threshold[str(thr)] = {
            "tau_max_hours": int(np.median(vals)) if vals else None,
            "tau_max_conservative_hours": int(np.percentile(np.array(vals), 75)) if vals else None,
        }

    min_event_rate_suggestions = {str(c): (float(c / hours_median) if hours_median else np.nan) for c in MIN_EVENT_COUNTS}

    recommended_params = {
        "fleet_summary": {
            "n_machines": int(len(machine_ids)),
            "median_hours_per_machine": int(hours_median),
            "total_gap_samples": int(len(all_gap_lengths)),
        },
        "recommended": {
            "max_gap_hours": int(max_gap_recommended),
            "max_gap_conservative_hours": int(max_gap_conservative),
            "min_event_rate_default": float(min_event_rate_suggestions.get("20", np.nan)),
            "min_event_rate_suggestions_by_min_count": min_event_rate_suggestions,
            "tau_by_threshold": tau_by_threshold,
            "tau_default_threshold": 0.15,
            "tau_default": tau_by_threshold.get("0.15", {}),
        },
    }

    (out_meta / "recommended_params.json").write_text(
        json.dumps(recommended_params, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print("Preprocessing done")
    print(out_machines)
    print(out_meta)

if __name__ == "__main__":
    main()
