# psi_monitor.py
import numpy as np
import pandas as pd

def psi(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    q = np.linspace(0, 1, buckets + 1)
    cuts = expected.quantile(q).unique()
    expected_counts = np.histogram(expected, bins=cuts)[0] + 1e-6
    actual_counts   = np.histogram(actual, bins=cuts)[0] + 1e-6
    expected_perc = expected_counts / expected_counts.sum()
    actual_perc   = actual_counts / actual_counts.sum()
    return float(np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc)))

if __name__ == "__main__":
    base = pd.read_parquet("monitor/base_week.parquet")
    week = pd.read_parquet("monitor/this_week.parquet")
    features = ["frecuencia_90","monetario_90","ticket_prom_90","recencia_dias"]
    psi_vals = {f: psi(base[f], week[f]) for f in features}
    alert = any(v >= 0.2 for v in psi_vals.values())
    print("PSI:", psi_vals, "ALERTA" if alert else "OK")
