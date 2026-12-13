"""AURA-RCA Phase 1: runnable, read-only metric anomaly baseline.

Examples:
    python AURA_RCA_01_Foundation_and_Anomaly_Detection.py --demo
    python AURA_RCA_01_Foundation_and_Anomaly_Detection.py --case /path/to/blind/case

Only provide anonymized, label-free case folders to --case.
Created By Subhasis Mukherjee
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TIME_COLUMNS = {"time", "timestamp", "ts"}


def create_project_dirs(root: Path) -> None:
    for folder in ("datasets", "src", "agents", "tools", "reports", "results", "evaluation", "test_data"):
        (root / folder).mkdir(parents=True, exist_ok=True)


def query_metrics(case_directory: Path) -> pd.DataFrame:
    """Read only metric CSVs; never open answer/ground-truth files."""
    case_directory = Path(case_directory)
    if not case_directory.is_dir():
        raise FileNotFoundError(f"Case directory does not exist: {case_directory}")
    paths = sorted(p for p in case_directory.rglob("*.csv")
                   if "metric" in p.name.lower() or "simple_data" in p.name.lower())
    if not paths:
        raise FileNotFoundError(f"No compatible metrics CSV found under {case_directory}")
    frames = []
    for path in paths:
        data = pd.read_csv(path)
        time_col = next((c for c in data.columns if str(c).lower() in TIME_COLUMNS), None)
        if time_col is None:
            continue
        data = data.rename(columns={time_col: "time"})
        data["time"] = pd.to_numeric(data["time"], errors="coerce")
        data = data.dropna(subset=["time"]).sort_values("time").drop_duplicates("time")
        cols = [c for c in data.columns if c != "time"]
        if not cols or len(data) < 12:
            continue
        data[cols] = data[cols].apply(pd.to_numeric, errors="coerce")
        frames.append(data.set_index("time"))
    if not frames:
        raise ValueError("No metric CSV with a numeric time column and at least 12 rows")
    merged = pd.concat(frames, axis=1).sort_index()
    return merged.loc[:, ~merged.columns.duplicated()]


def detect_anomalies(metrics_df: pd.DataFrame, threshold: float = 2.5) -> list[dict[str, Any]]:
    """Robust baseline-vs-incident detector; assumes first half is healthy."""
    n = len(metrics_df)
    cut = max(5, n // 2)
    if n - cut < 5:
        raise ValueError("Insufficient metric observations")
    baseline, incident = metrics_df.iloc[:cut], metrics_df.iloc[cut:]
    anomalies = []
    for metric in metrics_df.columns:
        a = baseline[metric].dropna().to_numpy(dtype=float)
        b = incident[metric].dropna().to_numpy(dtype=float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 5 or len(b) < 5:
            continue
        center = float(np.median(a))
        mad = float(np.median(np.abs(a - center)))
        scale = max(1.4826 * mad, float(np.std(a)) * 0.1, 1e-6)
        z = np.abs((b - center) / scale)
        severity = float(min(np.median(z), 30.0))
        if severity < threshold:
            continue
        # Locate first anomaly using original incident row positions, including missing values.
        values = incident[metric].to_numpy(dtype=float)
        positions = np.flatnonzero(np.isfinite(values) & (np.abs((values - center) / scale) >= 3))
        onset = float(incident.index[positions[0]]) if len(positions) else None
        anomalies.append({"evidence_id": f"metric:{metric}", "metric": str(metric),
                          "severity": round(severity, 3), "baseline_median": center,
                          "incident_median": float(np.median(b)), "first_anomaly_time": onset})
    return sorted(anomalies, key=lambda item: -item["severity"])


def extract_service(metric_name: str) -> str:
    """Prototype heuristic, NOT an RCAEval schema-aware service resolver."""
    return (re.split(r"[_:.]", str(metric_name).split("{")[0])[0].strip() or "unknown")


def infer_fault_type(metric_names: list[str]) -> str:
    text = " ".join(metric_names).lower()
    for keyword, fault in (("cpu", "cpu"), ("memory", "memory"), ("mem", "memory"),
                           ("disk", "disk"), ("packet", "network"), ("network", "network"),
                           ("latency", "delay"), ("duration", "delay")):
        if keyword in text:
            return fault
    return "unknown"


def rank_root_causes(anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in anomalies:
        grouped.setdefault(extract_service(item["metric"]), []).append(item)
    candidates = []
    for service, items in grouped.items():
        top = sorted(items, key=lambda item: -item["severity"])[:5]
        candidates.append({"service": service, "fault_type": infer_fault_type([x["metric"] for x in top]),
                           "score": round(sum(x["severity"] for x in top[:3]), 3),
                           "evidence": top})
    return sorted(candidates, key=lambda x: (-x["score"], x["service"]))


def investigate_incident(case_directory: Path) -> dict[str, Any]:
    start = time.perf_counter()
    metrics = query_metrics(case_directory)
    anomalies = detect_anomalies(metrics)
    candidates = rank_root_causes(anomalies)
    best = candidates[0] if candidates else None
    timeline = sorted(({"time": a["first_anomaly_time"], "metric": a["metric"],
                        "severity": a["severity"], "evidence_id": a["evidence_id"]}
                       for a in anomalies if a["first_anomaly_time"] is not None),
                      key=lambda x: x["time"])
    return {"case_id": Path(case_directory).name,
            "status": "candidate_found" if best else "insufficient_evidence",
            "root_cause": best["service"] if best else None,
            "fault_type": best["fault_type"] if best else "unknown",
            "ranked_candidates": candidates[:3], "timeline": timeline[:20],
            "tool_calls": [{"tool": "query_metrics", "status": "success"}],
            "execution_time_seconds": round(time.perf_counter() - start, 4),
            "limitations": ["Metric-only baseline", "Assumes first-half healthy baseline",
                            "Heuristic service extraction", "No causal or log/trace validation",
                            "Fault-type guesses are not confirmed diagnoses"]}


def make_demo_case(path: Path) -> None:
    """Create explicitly synthetic test telemetry; never used for benchmark scoring."""
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": range(40), "checkout_cpu": [10.0] * 20 + [90.0] * 20,
                  "payment_cpu": [10.0] * 40, "catalog_cpu": [10.0] * 40}).to_csv(
                      path / "simple_data.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="AURA-RCA Phase 1 baseline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="Run a synthetic smoke test")
    group.add_argument("--case", type=Path, help="Path to one anonymized, label-free case")
    parser.add_argument("--project-root", type=Path, default=Path.cwd() / "AURA_RCA")
    parser.add_argument("--output", type=Path, help="Output JSON path (default: reports/incident_report.json)")
    args = parser.parse_args()
    create_project_dirs(args.project_root)
    case = args.project_root / "test_data" / "synthetic_case" if args.demo else args.case
    if args.demo:
        make_demo_case(case)
    report = investigate_incident(case)
    output = args.output or args.project_root / "reports" / "incident_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "root_cause": report["root_cause"],
                      "fault_type": report["fault_type"], "report": str(output)}, indent=2))
    if args.demo:
        assert report["root_cause"] == "checkout", "Demo test failed"
        assert report["fault_type"] == "cpu", "Demo test failed"
        print("Synthetic smoke test PASSED")


if __name__ == "__main__":
    main()
