import json
from pathlib import Path

import pandas as pd

BASE = Path("artifacts/baselines/lgbm_numeric_v1_subsample")
OUT = Path("portfolio/data")
OUT.mkdir(parents=True, exist_ok=True)

preds = pd.read_csv(BASE / "test_predictions.csv")
preds["TransactionID"] = preds["TransactionID"].astype(str)

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

eos = read_jsonl(BASE / "eos_test_with_drivers.jsonl")
narratives = read_jsonl(BASE / "narratives_ops_triage_template.jsonl")

eo_df = pd.DataFrame([
    {
        "TransactionID": str(e["event_id"]),
        "eo_score": e["score"],
        "risk_band": e["risk_band"],
        "recommended_action": e["recommended_action_class"],
        "evidence_strength": e["evidence_strength"],
        "thin_file_flag": e["thin_file_flag"],
        "top_drivers": json.dumps(e["top_drivers"]),
        "model": e["model"],
        "split_id": e["split_id"],
        "git_sha": e["git_sha"],
    }
    for e in eos
])

narrative_df = pd.DataFrame([
    {
        "TransactionID": str(n["event_id"]),
        "narrative": n["text"],
        "narrative_action": n["recommended_action_class"],
    }
    for n in narratives
])

joined = (
    preds
    .merge(eo_df, on="TransactionID", how="inner", validate="one_to_one")
    .merge(narrative_df, on="TransactionID", how="inner", validate="one_to_one")
)

sample_sizes = {
    "LOW": 40,
    "MED": 30,
    "HIGH": 30,
}

samples = []

for band, n in sample_sizes.items():
    subset = joined[joined["risk_band"] == band]

    if len(subset) < n:
        raise ValueError(
            f"Insufficient {band} records: {len(subset)} available"
        )

    samples.append(
        subset.sample(n=n, random_state=42)
    )

demo = pd.concat(samples, ignore_index=True)


assert len(demo) == 100, "Expected 100 joined records"

assert (
    abs(demo["y_pred"] - demo["eo_score"]) < 1e-8
).all(), "Prediction and EO scores differ"

assert (
    demo["recommended_action"] == demo["narrative_action"]
).all(), "EO and narrative actions differ"

assert demo["narrative"].notna().all(), "Missing narratives"

output = OUT / "fraud_decisions_demo_balanced_100.parquet"
demo.to_parquet(output, index=False)

print("SUCCESS")
print("Records:", len(demo))
print("Columns:", len(demo.columns))
print("Output:", output)
print("Risk bands:")
print(demo["risk_band"].value_counts())
