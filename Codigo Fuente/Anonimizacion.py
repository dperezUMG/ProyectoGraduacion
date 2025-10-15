# validate_and_anonymize.py
import pandas as pd
import hashlib

REQUIRED = ["txn_id", "customer_id", "merchant_id", "amount", "timestamp", "category"]

def hash_id(x: str) -> str:
    return hashlib.sha256(x.encode("utf-8")).hexdigest()[:16]

def validate(df: pd.DataFrame) -> None:
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    assert not missing_cols, f"Faltan columnas: {missing_cols}"
    assert df["amount"].ge(0).all(), "amount con valores negativos"
    assert pd.to_datetime(df["timestamp"], errors="coerce").notna().all(), "timestamp inválidos"

def anonymize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cliente_hash"] = df["customer_id"].astype(str).map(hash_id)
    df["comercio_hash"] = df["merchant_id"].astype(str).map(hash_id)
    return df.drop(columns=["customer_id", "merchant_id"])

if __name__ == "__main__":
    raw = pd.read_parquet("data/txns_raw.parquet")
    validate(raw)
    clean = anonymize(raw)
    clean.to_parquet("data/txns_clean.parquet", index=False)
