import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path("artifacts/baselines/lgbm_numeric_v1_subsample")
REPORT = Path("portfolio/reports/validation_summary.json")
EXPECTED_RECORDS = 20000


def load_jsonl(filename):
    with (BASE / filename).open(encoding="utf-8") as f:
        return pd.DataFrame(
            json.loads(line) for line in f if line.strip()
        )


def validate_records(preds, eos, narratives):
    """Validate identifiers, scores, actions and narratives."""

    p = preds.copy()
    e = eos.copy()
    n = narratives.copy()

    p["TransactionID"] = p["TransactionID"].astype(str)
    e["event_id"] = e["event_id"].astype(str)
    n["event_id"] = n["event_id"].astype(str)

    duplicates = {
        "predictions": int(p["TransactionID"].duplicated().sum()),
        "evidence_objects": int(e["event_id"].duplicated().sum()),
        "narratives": int(n["event_id"].duplicated().sum()),
    }

    p_ids = set(p["TransactionID"])
    e_ids = set(e["event_id"])
    n_ids = set(n["event_id"])

    reconciliation = {
        "predictions_without_eos": len(p_ids - e_ids),
        "eos_without_predictions": len(e_ids - p_ids),
        "predictions_without_narratives": len(p_ids - n_ids),
        "narratives_without_predictions": len(n_ids - p_ids),
        "common_records": len(p_ids & e_ids & n_ids),
    }

    result = {
        "status": "FAIL",
        "records_checked": 0,
        "source_counts": {
            "predictions": len(p),
            "evidence_objects": len(e),
            "narratives": len(n),
        },
        "duplicates": duplicates,
        "reconciliation": reconciliation,
        "score_mismatches": None,
        "action_mismatches": None,
        "missing_narratives": None,
        "reason": None,
    }

    if any(duplicates.values()):
        result["reason"] = "Duplicate transaction identifiers"
        return result

    df = (
        p.merge(
            e,
            left_on="TransactionID",
            right_on="event_id",
            validate="one_to_one",
        )
        .merge(
            n,
            on="event_id",
            suffixes=("_eo", "_narrative"),
            validate="one_to_one",
        )
    )

    result["records_checked"] = len(df)

    result["score_mismatches"] = int(
        (
            df["y_pred"].isna()
            | df["score"].isna()
            | ((df["y_pred"] - df["score"]).abs() > 1e-8)
        ).sum()
    )

    result["action_mismatches"] = int(
        (
            df["recommended_action_class_eo"].isna()
            | df["recommended_action_class_narrative"].isna()
            | (
                df["recommended_action_class_eo"]
                != df["recommended_action_class_narrative"]
            )
        ).sum()
    )

    result["missing_narratives"] = int(
        (
            df["text"].isna()
            | df["text"].fillna("").astype(str).str.strip().eq("")
        ).sum()
    )

    passed = (
        p_ids == e_ids == n_ids
        and result["score_mismatches"] == 0
        and result["action_mismatches"] == 0
        and result["missing_narratives"] == 0
    )

    result["status"] = "PASS" if passed else "FAIL"

    if not passed:
        result["reason"] = "Data reconciliation or consistency failure"

    return result


def main():
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FAIL",
        "expected_records": EXPECTED_RECORDS,
        "governance_limitations": [
            "Drift status is illustrative, not live monitoring.",
            "Data coverage scores use heuristic values.",
            "Decision thresholds are not production-calibrated.",
            "Narrative semantic accuracy is not established.",
            "This is an offline research demonstrator.",
        ],
    }

    try:
        preds = pd.read_csv(BASE / "test_predictions.csv")
        eos = load_jsonl("eos_test_with_drivers.jsonl")
        narratives = load_jsonl(
            "narratives_ops_triage_template.jsonl"
        )

        result = validate_records(preds, eos, narratives)
        report.update(result)

        report["model_identifiers"] = sorted(
            eos["model"].dropna().astype(str).unique().tolist()
        )
        report["split_identifiers"] = sorted(
            eos["split_id"].dropna().astype(str).unique().tolist()
        )
        report["git_shas"] = sorted(
            eos["git_sha"].dropna().astype(str).unique().tolist()
        )

        if any(
            count != EXPECTED_RECORDS
            for count in result["source_counts"].values()
        ):
            report["status"] = "FAIL"
            report["reason"] = "Unexpected source record count"

    except Exception as exc:
        report["status"] = "FAIL"
        report["reason"] = (
            f"Validation execution error: {type(exc).__name__}: {exc}"
        )

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Validation:", report["status"])
    print("Records checked:", report.get("records_checked", 0))
    print("Report:", REPORT)

    if report["status"] != "PASS":
        print("Reason:", report.get("reason"))
        raise SystemExit(1)


if __name__ == "__main__":
    main()