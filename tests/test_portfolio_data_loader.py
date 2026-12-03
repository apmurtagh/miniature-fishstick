from pathlib import Path

import pyarrow.parquet as pq
import pytest


def test_portfolio_parquet_sample():
    path = Path("artifacts/data_cache/joined_train.parquet")

    if not path.exists():
        pytest.skip("Local thesis data cache unavailable")

    columns = [
        "TransactionID",
        "isFraud",
        "TransactionDT",
        "TransactionAmt",
        "card1",
    ]

    parquet_file = pq.ParquetFile(path)

    batch = next(
        parquet_file.iter_batches(
            batch_size=1000,
            columns=columns,
        )
    )

    df = batch.to_pandas()

    assert len(df) == 1000
    assert list(df.columns) == columns
    assert df["TransactionID"].notna().all()
    assert df["TransactionID"].is_unique