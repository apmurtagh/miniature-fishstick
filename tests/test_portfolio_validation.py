import sys
from pathlib import Path

import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "portfolio")
)

from validate_demo import validate_records


def sample_data():
    preds = pd.DataFrame({
        "TransactionID": ["1", "2"],
        "y_pred": [0.1, 0.9],
    })

    eos = pd.DataFrame({
        "event_id": ["1", "2"],
        "score": [0.1, 0.9],
        "recommended_action_class": ["allow", "review"],
    })

    narratives = pd.DataFrame({
        "event_id": ["1", "2"],
        "recommended_action_class": ["allow", "review"],
        "text": ["Low risk", "High risk"],
    })

    return preds, eos, narratives


def test_valid_records():
    preds, eos, narratives = sample_data()
    result = validate_records(preds, eos, narratives)
    assert result["status"] == "PASS"


def test_duplicate_identifier():
    preds, eos, narratives = sample_data()
    bad_preds = pd.concat([preds, preds.iloc[[0]]])

    result = validate_records(bad_preds, eos, narratives)

    assert result["status"] == "FAIL"
    assert result["duplicates"]["predictions"] == 1


def test_score_mismatch():
    preds, eos, narratives = sample_data()
    eos.loc[0, "score"] = 0.5

    result = validate_records(preds, eos, narratives)

    assert result["status"] == "FAIL"
    assert result["score_mismatches"] == 1


def test_action_mismatch():
    preds, eos, narratives = sample_data()
    narratives.loc[0, "recommended_action_class"] = "review"

    result = validate_records(preds, eos, narratives)

    assert result["status"] == "FAIL"
    assert result["action_mismatches"] == 1
