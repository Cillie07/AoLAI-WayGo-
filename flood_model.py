"""
Rumusan Masalah 1 - Prediksi risiko banjir dengan Random Forest
Tahapan (sesuai proposal C.1.1):
 1. Pengumpulan data  2. Preprocessing  3. Pelatihan  4. Evaluasi
 5. Prediksi risiko   6. Visualisasi (dilakukan di frontend)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)
from sklearn.model_selection import train_test_split

from data import FEATURES, LABELS, NODES, generate_training_data


class FloodModel:
    def __init__(self):
        self.model = None
        self.metrics = {}
        self._train()

    # -- 1-4. data, preprocessing, training, evaluasi -------------------------
    def _train(self):
        df = generate_training_data()
        df = df.drop_duplicates().dropna()                    # preprocessing
        X, y = df[FEATURES], df["risiko"]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y)

        self.model = RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1,
            class_weight="balanced")
        self.model.fit(X_tr, y_tr)

        pred = self.model.predict(X_te)
        p, r, f1, _ = precision_recall_fscore_support(
            y_te, pred, average="macro", zero_division=0)
        p_c, r_c, f_c, s_c = precision_recall_fscore_support(
            y_te, pred, labels=[0, 1, 2], zero_division=0)

        self.metrics = {
            "accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
            "per_class": [
                dict(label=LABELS[i], precision=round(float(p_c[i]), 3),
                     recall=round(float(r_c[i]), 3), f1=round(float(f_c[i]), 3),
                     support=int(s_c[i])) for i in range(3)
            ],
            "confusion": confusion_matrix(y_te, pred, labels=[0, 1, 2]).tolist(),
            "labels": LABELS,
            "importance": sorted(
                [dict(fitur=f, nilai=round(float(v), 4))
                 for f, v in zip(FEATURES, self.model.feature_importances_)],
                key=lambda d: -d["nilai"]),
            "n_train": int(len(X_tr)),
            "n_test": int(len(X_te)),
            "n_trees": 200,
        }

    # -- 5. prediksi ----------------------------------------------------------
    def _proba(self, rows):
        """rows: list of [curah, tinggi_air, kelembapan, elevasi] -> array (n, 3)"""
        X = pd.DataFrame(rows, columns=FEATURES, dtype=float)
        proba = self.model.predict_proba(X)
        full = np.zeros((len(rows), 3))
        for j, c in enumerate(self.model.classes_):
            full[:, int(c)] = proba[:, j]
        return full

    @staticmethod
    def _format(p):
        idx = int(p.argmax())
        return {
            "kelas": LABELS[idx],
            "indeks": idx,
            "probabilitas": {LABELS[i]: round(float(p[i]), 3) for i in range(3)},
            # skor 0..1 dipakai sebagai biaya tambahan di UCS
            "skor": round(float(p[1] * 0.5 + p[2] * 1.0), 3),
        }

    def predict(self, curah, tinggi_air, kelembapan, elevasi):
        return self._format(self._proba([[curah, tinggi_air, kelembapan, elevasi]])[0])

    def predict_all_nodes(self, curah, tinggi_air, kelembapan, air_override=None):
        """Prediksi untuk setiap lokasi pada peta berdasarkan skenario cuaca."""
        keys, rows, locs = list(NODES), [], []
        for key in keys:
            n = NODES[key]
            # kondisi lokal: drainase buruk => genangan lebih tinggi; dekat sungai => muka air naik
            local_rain = curah * (1.10 - 0.20 * n["drainase"])
            local_water = tinggi_air * (0.60 + 0.50 * n["sungai"])
            if air_override and key in air_override:
                local_water = air_override[key]          # data pos pantau nyata
            rows.append([local_rain, local_water, kelembapan, n["elevasi"]])
            locs.append((local_rain, local_water))
        probs = self._proba(rows)
        out = {}
        for key, p, (lr, lw) in zip(keys, probs, locs):
            res = self._format(p)
            res.update(nama=NODES[key]["nama"], elevasi=NODES[key]["elevasi"],
                       curah_lokal=round(lr, 1), tinggi_air_lokal=round(lw, 1))
            out[key] = res
        return out
