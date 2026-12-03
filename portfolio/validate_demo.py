import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path("artifacts/baselines/lgbm_numeric_v1_subsample")
REPORT = Path("portfolio/reports/validation_summary.json")


def load_jsonl(filename):
    with (BASE / filename).open(encoding="utf-8") as f:
        return pd.DataFrame(
            json.loads(line) for line in f if line.strip()
        )


def main():
    preds = pd.read_csv(BASE / "test_predictions.csv")
    eos = load_jsonl("eos_test_with_drivers.jsonl")
    narratives = load_jsonl("narratives_ops_triage_template.jsonl")

    preds["TransactionID"] = preds["TransactionID"].astype(str)
    eos["event_id"] = eos["event_id"].astype(str)
    narratives["event_id"] = narratives["event_id"].astype(str)

    duplicates = {
        "predictions": int(preds["TransactionID"].duplicated().sum()),
        "evidence_objects": int(eos["event_id"].duplicated().sum()),
        "narratives": int(narratives["event_id"].duplicated().sum()),
    }

    p = set(preds["TransactionID"])
    e = set(eos["event_id"])
    n = set(narratives["event_id"])

    reconciliation = {
        "predictions_without_eos": len(p - e),
        "eos_without_predictions": len(e - p),
        "predictions_without_narratives": len(p - n),
        "narratives_without_predictions": len(n - p),
        "common_records": len(p & e & n),
    }

    df = (
        preds
        .merge(
            eos,
            left_on="TransactionID",
            right_on="event_id",
            validate="one_to_one",
        )
        .merge(
            narratives,
            on="event_id",
            suffixes=("_eo", "_narrative"),
            validate="one_to_one",
        )
    )

    score_mismatches = int(
        (abs(df["y_pred"] - df["score"]) > 1e-8).sum()
    )

    action_mismatches = int(
        (
            df["recommended_action_class_eo"]
            != df["recommended_action_class_narrative"]
        ).sum()
    )

    missing_narratives = int(
        (df["text"].isna() | df["text"].eq("")).sum()
    )

    passed = (
        len(preds) == len(eos) == len(narratives) == 20000
        and all(v == 0 for v in duplicates.values())
        and all(
            reconciliation[k] == 0
            for k in reconciliation
            if k != "common_records"
        )
        and reconciliation["common_records"] == 20000
        and score_mismatches == 0
        and action_mismatches == 0
        and missing_narratives == 0
    )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "records_checked": len(df),
        "duplicates": duplicates,
        "reconciliation": reconciliation,
        "score_mismatches": score_mismatches,
        "action_mismatches": action_mismatches,
        "missing_narratives": missing_narratives,
        "model_identifiers": sorted(eos["model"].unique().tolist()),
        "split_identifiers": sorted(eos["split_id"].unique().tolist()),
        "git_shas": sorted(eos["git_sha"].unique().tolist()),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Validation:", report["status"])
    print("Records checked:", report["records_checked"])
    print("Score mismatches:", score_mismatches)
    print("Action mismatches:", action_mismatches)
    print("Missing narratives:", missing_narratives)
    print("Report:", REPORT)

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()