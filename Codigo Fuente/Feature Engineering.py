# train_segmentation.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

SEED=42
FEATURES = ["frecuencia_90","monetario_90","ticket_prom_90","recencia_dias",
            "ratio_freq_30_90","ratio_monet_30_90"]

df = pd.read_parquet("data/features.parquet").dropna(subset=FEATURES)
X = df[FEATURES].values
scaler = StandardScaler().fit(X)
Xz = scaler.transform(X)

# selección simple de K con grid corto
best_k, best_sil, best_model = None, -1, None
for k in [3,4,5,6]:
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(Xz)
    sil = silhouette_score(Xz, km.labels_)
    if sil > best_sil:
        best_k, best_sil, best_model = k, sil, km

print(f"Mejor K={best_k}, Silhouette={best_sil:.3f}")
joblib.dump(scaler, "models/seg_scaler.joblib")
joblib.dump(best_model, "models/seg_kmeans.joblib")
