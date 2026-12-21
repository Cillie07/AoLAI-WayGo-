"""
WayGo - Prediksi Banjir & Optimasi Rute Berbasis AI
Random Forest (risiko banjir) + Uniform Cost Search (rute) + data real-time PetaBencana.id

Jalankan:
    pip install flask scikit-learn numpy pandas
    python waygo.py
Browser akan terbuka otomatis di http://127.0.0.1:5000

Isi file ini (cari dengan Ctrl+F):
  1. DATA          - lokasi, ruas jalan, dataset latih (SIMULASI)
  2. MODEL         - Random Forest
  3. RUTE          - Uniform Cost Search
  4. PETABENCANA   - API real-time  (URL_GAUGES / URL_FLOODS / URL_REPORTS ada di sini)
  5. SERVER        - Flask API
  6. TAMPILAN      - HTML, CSS, JavaScript (logo dibaca dari static/logo.png)
"""
import heapq
import json
import math
import os
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split


# ==========================================================================
# 1. DATA  (lokasi, ruas jalan, dataset latih SIMULASI - ganti dengan data BNPB/BMKG)
# ==========================================================================

# ----------------------------------------------------------------------------
# 1. SIMPUL (lokasi / persimpangan)
#    lat, lon  : koordinat kira-kira
#    elevasi   : meter di atas permukaan laut (perkiraan)
#    sungai    : 0..1 seberapa dekat dengan sungai/laut/kanal (faktor tinggi air)
#    drainase  : 0..1 kualitas drainase (1 = baik)
# ----------------------------------------------------------------------------
NODES = {
    "BINUS":      dict(nama="BINUS Kemanggisan", lat=-6.2017, lon=106.7819, elevasi=8.0,  sungai=0.35, drainase=0.65),
    "GROGOL":     dict(nama="Grogol",            lat=-6.1670, lon=106.7900, elevasi=4.0,  sungai=0.70, drainase=0.45),
    "TOMANG":     dict(nama="Tomang",            lat=-6.1780, lon=106.7960, elevasi=6.0,  sungai=0.45, drainase=0.55),
    "PLUIT":      dict(nama="Pluit",             lat=-6.1170, lon=106.7900, elevasi=0.8,  sungai=1.00, drainase=0.30),
    "KOTA":       dict(nama="Kota Tua",          lat=-6.1352, lon=106.8133, elevasi=1.5,  sungai=0.90, drainase=0.35),
    "MONAS":      dict(nama="Monas",             lat=-6.1754, lon=106.8272, elevasi=8.0,  sungai=0.30, drainase=0.75),
    "TABANG":     dict(nama="Tanah Abang",       lat=-6.1860, lon=106.8110, elevasi=7.0,  sungai=0.55, drainase=0.50),
    "HI":         dict(nama="Bundaran HI",       lat=-6.1951, lon=106.8230, elevasi=9.0,  sungai=0.25, drainase=0.80),
    "SENEN":      dict(nama="Senen",             lat=-6.1760, lon=106.8450, elevasi=6.0,  sungai=0.50, drainase=0.55),
    "KEMAYORAN":  dict(nama="Kemayoran",         lat=-6.1650, lon=106.8520, elevasi=3.5,  sungai=0.65, drainase=0.50),
    "KGADING":    dict(nama="Kelapa Gading",     lat=-6.1580, lon=106.9050, elevasi=2.0,  sungai=0.85, drainase=0.40),
    "MANGGARAI":  dict(nama="Manggarai",         lat=-6.2100, lon=106.8500, elevasi=10.0, sungai=0.80, drainase=0.45),
    "KMELAYU":    dict(nama="Kampung Melayu",    lat=-6.2240, lon=106.8630, elevasi=11.0, sungai=1.00, drainase=0.30),
    "JATINEGARA": dict(nama="Jatinegara",        lat=-6.2150, lon=106.8700, elevasi=12.0, sungai=0.75, drainase=0.45),
    "SEMANGGI":   dict(nama="Semanggi",          lat=-6.2180, lon=106.8140, elevasi=14.0, sungai=0.30, drainase=0.75),
    "KUNINGAN":   dict(nama="Kuningan",          lat=-6.2300, lon=106.8300, elevasi=20.0, sungai=0.25, drainase=0.80),
    "BLOKM":      dict(nama="Blok M",            lat=-6.2440, lon=106.8000, elevasi=25.0, sungai=0.20, drainase=0.80),
    "KBLAMA":     dict(nama="Kebayoran Lama",    lat=-6.2430, lon=106.7790, elevasi=18.0, sungai=0.60, drainase=0.55),
    "PANCORAN":   dict(nama="Pancoran",          lat=-6.2450, lon=106.8450, elevasi=22.0, sungai=0.35, drainase=0.70),
    "CAWANG":     dict(nama="Cawang",            lat=-6.2420, lon=106.8680, elevasi=16.0, sungai=0.65, drainase=0.50),
}

# ----------------------------------------------------------------------------
# 2. SISI (ruas jalan dua arah) -> (asal, tujuan, nama ruas)
#    Jarak dihitung otomatis dari koordinat (haversine x faktor kelokan jalan)
# ----------------------------------------------------------------------------
EDGES = [
    ("BINUS", "TOMANG", "Jl. Tomang Raya"),
    ("BINUS", "GROGOL", "Jl. Letjen S. Parman"),
    ("BINUS", "SEMANGGI", "Jl. Gatot Subroto Barat"),
    ("BINUS", "KBLAMA", "Jl. Kebayoran Lama"),
    ("GROGOL", "TOMANG", "Jl. Tomang Utara"),
    ("GROGOL", "PLUIT", "Jl. Pluit Raya"),
    ("GROGOL", "KOTA", "Jl. Gajah Mada"),
    ("TOMANG", "TABANG", "Jl. KS Tubun"),
    ("TOMANG", "MONAS", "Jl. Tomang - Cideng"),
    ("PLUIT", "KOTA", "Jl. Pluit Selatan"),
    ("KOTA", "MONAS", "Jl. Hayam Wuruk"),
    ("KOTA", "KEMAYORAN", "Jl. Gunung Sahari"),
    ("MONAS", "TABANG", "Jl. Abdul Muis"),
    ("MONAS", "HI", "Jl. MH Thamrin"),
    ("MONAS", "SENEN", "Jl. Kwini - Senen"),
    ("TABANG", "HI", "Jl. KH Wahid Hasyim"),
    ("TABANG", "SEMANGGI", "Jl. Jend. Sudirman Barat"),
    ("HI", "SEMANGGI", "Jl. Jend. Sudirman"),
    ("HI", "KUNINGAN", "Jl. HR Rasuna Said"),
    ("HI", "MANGGARAI", "Jl. Diponegoro - Matraman"),
    ("SENEN", "KEMAYORAN", "Jl. Kramat Raya Utara"),
    ("SENEN", "MANGGARAI", "Jl. Salemba - Matraman"),
    ("KEMAYORAN", "KGADING", "Jl. Yos Sudarso"),
    ("KGADING", "JATINEGARA", "Jl. Perintis Kemerdekaan"),
    ("MANGGARAI", "KMELAYU", "Jl. Jatinegara Barat"),
    ("MANGGARAI", "KUNINGAN", "Jl. Dr. Saharjo"),
    ("MANGGARAI", "JATINEGARA", "Jl. Matraman Raya"),
    ("JATINEGARA", "KMELAYU", "Jl. Otista"),
    ("JATINEGARA", "CAWANG", "Jl. DI Panjaitan"),
    ("KMELAYU", "CAWANG", "Jl. Kampung Melayu Kecil"),
    ("SEMANGGI", "KUNINGAN", "Jl. Gatot Subroto"),
    ("SEMANGGI", "BLOKM", "Jl. Jend. Sudirman Selatan"),
    ("KUNINGAN", "PANCORAN", "Jl. Gatot Subroto Timur"),
    ("KUNINGAN", "BLOKM", "Jl. Wolter Monginsidi"),
    ("BLOKM", "KBLAMA", "Jl. Kyai Maja"),
    ("PANCORAN", "CAWANG", "Jl. MT Haryono"),
]

ROAD_FACTOR = 1.25     # jarak jalan ~ 1.25 x jarak garis lurus


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def build_graph():
    """Graf tak berarah: {simpul: [(tetangga, jarak_km, nama_ruas), ...]}"""
    graph = {k: [] for k in NODES}
    for a, b, nama in EDGES:
        na, nb = NODES[a], NODES[b]
        d = haversine_km(na["lat"], na["lon"], nb["lat"], nb["lon"]) * ROAD_FACTOR
        d = round(d, 2)
        graph[a].append((b, d, nama))
        graph[b].append((a, d, nama))
    return graph


# ----------------------------------------------------------------------------
# 3. DATASET LATIH (sintetis)
# ----------------------------------------------------------------------------
FEATURES = ["curah_hujan", "tinggi_air", "kelembapan", "elevasi"]
LABELS = ["Rendah", "Sedang", "Tinggi"]


def _risk_score(curah, tinggi_air, lembap, elevasi):
    """Aturan 'dunia nyata' sederhana untuk membuat label sintetis (+ noise di luar)."""
    s = (
        0.40 * np.clip(curah / 250.0, 0, 1)            # curah hujan harian (mm)
        + 0.30 * np.clip(tinggi_air / 300.0, 0, 1)     # tinggi muka air sungai/kanal (cm)
        + 0.10 * np.clip((lembap - 50) / 50.0, 0, 1)   # kelembapan (%)
        + 0.20 * (1 - np.clip(elevasi / 30.0, 0, 1))   # elevasi rendah => rawan
    )
    return s


def generate_training_data(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    curah = np.clip(rng.gamma(shape=1.6, scale=40, size=n), 0, 300)       # mm/hari
    tinggi = np.clip(rng.normal(120, 70, n) + curah * 0.35, 0, 350)        # cm
    lembap = np.clip(rng.normal(80, 10, n), 40, 100)                        # %
    elev = np.clip(rng.gamma(shape=2.0, scale=6.0, size=n), 0.3, 40)        # m
    score = _risk_score(curah, tinggi, lembap, elev) + rng.normal(0, 0.04, n)
    label = np.where(score < 0.40, 0, np.where(score < 0.56, 1, 2))
    df = pd.DataFrame(
        dict(curah_hujan=curah, tinggi_air=tinggi, kelembapan=lembap, elevasi=elev, risiko=label)
    )
    return df

# ==========================================================================
# 2. MODEL  Random Forest - prediksi risiko banjir
# ==========================================================================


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

# ==========================================================================
# 3. RUTE  Uniform Cost Search
# ==========================================================================

GRAPH = build_graph()

KECEPATAN_NORMAL = 30.0      # km/jam di kondisi kering (perkotaan)
KECEPATAN_MIN = 6.0          # km/jam saat genangan parah
BATAS_SEDANG = 0.25          # skor edge >= ini  -> kategori sedang
BATAS_TINGGI = 0.60          # skor edge >= ini  -> kategori tinggi (dianggap tidak aman)


def kategori(skor):
    if skor >= BATAS_TINGGI:
        return "Tinggi"
    if skor >= BATAS_SEDANG:
        return "Sedang"
    return "Rendah"


def edge_info(a, b, jarak, risk):
    """Hitung atribut sisi a-b dari risiko kedua simpul ujungnya."""
    skor = (risk[a]["skor"] + risk[b]["skor"]) / 2.0
    # banjir memperlambat kendaraan (Pregnolato et al., 2017: kecepatan turun saat genangan naik)
    kecepatan = max(KECEPATAN_MIN, KECEPATAN_NORMAL * (1 - 0.8 * skor))
    waktu = jarak / kecepatan * 60.0
    return dict(jarak=jarak, waktu=waktu, skor=skor, kategori=kategori(skor))


def ucs(start, goal, risk, w_jarak=0.3, w_waktu=0.3, w_risiko=0.4, hindari_tinggi=True):
    """
    Uniform Cost Search murni.
    Mengembalikan dict rute atau None jika tidak ada jalur aman.
    """
    if start == goal:
        return _bangun_hasil([start], [], risk, w_jarak, w_waktu, w_risiko, 0)

    frontier = [(0.0, start)]                 # priority queue (biaya kumulatif, simpul)
    best = {start: 0.0}
    parent = {start: None}                    # simpul -> (induk, nama_ruas)
    explored = 0

    while frontier:
        biaya, u = heapq.heappop(frontier)
        if biaya > best.get(u, float("inf")):
            continue                           # entri usang
        explored += 1
        if u == goal:
            break
        for v, jarak, nama in GRAPH[u]:
            e = edge_info(u, v, jarak, risk)
            if hindari_tinggi and e["kategori"] == "Tinggi":
                continue                       # jalan tidak aman dihindari
            c = (w_jarak * e["jarak"] + w_waktu * e["waktu"] + w_risiko * e["skor"] * 10.0)
            nb = biaya + c
            if nb < best.get(v, float("inf")):
                best[v] = nb
                parent[v] = (u, nama)
                heapq.heappush(frontier, (nb, v))

    if goal not in parent:
        return None

    path, ruas = [goal], []
    cur = goal
    while parent[cur] is not None:
        p, nama = parent[cur]
        ruas.append(nama)
        path.append(p)
        cur = p
    path.reverse()
    ruas.reverse()
    return _bangun_hasil(path, ruas, risk, w_jarak, w_waktu, w_risiko, explored)


def _bangun_hasil(path, ruas, risk, wj, wt, wr, explored):
    segmen = []
    tot_j = tot_w = tot_b = 0.0
    skor_max = 0.0
    skor_wt = 0.0
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        jarak = next(d for v, d, _ in GRAPH[a] if v == b)
        e = edge_info(a, b, jarak, risk)
        c = wj * e["jarak"] + wt * e["waktu"] + wr * e["skor"] * 10.0
        tot_j += e["jarak"]
        tot_w += e["waktu"]
        tot_b += c
        skor_max = max(skor_max, e["skor"])
        skor_wt += e["skor"] * e["jarak"]
        segmen.append(dict(dari=a, ke=b, dari_nama=NODES[a]["nama"], ke_nama=NODES[b]["nama"],
                           ruas=ruas[i], jarak=round(e["jarak"], 2), waktu=round(e["waktu"], 1),
                           skor=round(e["skor"], 3), kategori=e["kategori"], biaya=round(c, 2)))
    return {
        "path": path,
        "nama_path": [NODES[k]["nama"] for k in path],
        "segmen": segmen,
        "total_jarak": round(tot_j, 2),
        "total_waktu": round(tot_w, 1),
        "total_biaya": round(tot_b, 2),
        "risiko_maks": round(skor_max, 3),
        "risiko_rata": round(skor_wt / tot_j, 3) if tot_j else 0.0,
        "kategori_maks": kategori(skor_max),
        "simpul_dieksplorasi": explored,
    }

# ==========================================================================
# 4. PETABENCANA  data real-time (ganti URL / API key di sini)
# ==========================================================================

UA = "WayGo-Student-Project/1.0 (BINUS University AI course)"
URL_GAUGES = "https://data.petabencana.id/floodgauges?admin=ID-JK"
URL_FLOODS = "https://data.petabencana.id/floods?admin=ID-JK&minimum_state=1"
URL_REPORTS = "https://api.petabencana.id/reports"
# Cuaca real-time Jakarta (Open-Meteo, gratis tanpa API key): hujan per jam + kelembapan saat ini
URL_CUACA = ("https://api.open-meteo.com/v1/forecast?latitude=-6.2&longitude=106.82"
             "&current=relative_humidity_2m&hourly=precipitation&past_days=1&forecast_days=1"
             "&timezone=Asia%2FJakarta")
TTL = 300                      # cache 5 menit
_cache = {}

GAUGE_RADIUS_KM = 6.0          # pos pantau dianggap mewakili simpul dalam radius ini
REPORT_RADIUS_KM = 1.5
REPORT_MAX_AGE_H = 24          # laporan warga lebih tua dari ini diabaikan
FLOOD_MAX_AGE_H = 24           # area banjir yang tidak diperbarui selama ini dianggap sudah surut
GAUGE_MAX_AGE_H = 24           # bacaan pos TMA lebih tua dari ini diabaikan
AIR_NORMAL_CM = 60             # tinggi air acuan bila tidak ada pos TMA yang aktif


# ----------------------------------------------------------------- HTTP
def _get(url, ttl=TTL):
    now = time.time()
    hit = _cache.get(url)
    if hit and now - hit[0] < ttl:
        return hit[1]
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=12) as r:
        data = json.loads(r.read().decode("utf-8"))
    _cache[url] = (now, data)
    return data


# ----------------------------------------------------------------- TopoJSON / GeoJSON
def _decode_topology(topo):
    arcs = topo.get("arcs", [])
    tf = topo.get("transform")

    def pt(x, y):
        return (x * tf["scale"][0] + tf["translate"][0], y * tf["scale"][1] + tf["translate"][1]) if tf else (x, y)

    def arc(i):
        a = arcs[~i if i < 0 else i]
        out, x, y = [], 0, 0
        for p in a:
            if tf:                     # delta-encoded
                x += p[0]; y += p[1]
                out.append(pt(x, y))
            else:
                out.append((p[0], p[1]))
        return out[::-1] if i < 0 else out

    def ring(idx):
        pts = []
        for i in idx:
            seg = arc(i)
            pts.extend(seg if not pts else seg[1:])
        return pts

    feats = []
    for obj in topo.get("objects", {}).values():
        for g in obj.get("geometries", []):
            t, props = g.get("type"), g.get("properties") or {}
            if t == "Polygon":
                geom = {"type": "Polygon", "coordinates": [ring(r) for r in g["arcs"]]}
            elif t == "MultiPolygon":
                geom = {"type": "MultiPolygon", "coordinates": [[ring(r) for r in poly] for poly in g["arcs"]]}
            elif t == "Point":
                c = g["coordinates"]
                geom = {"type": "Point", "coordinates": list(pt(c[0], c[1]))}
            else:
                continue
            feats.append({"type": "Feature", "geometry": geom, "properties": props})
    return feats


def _features(payload):
    res = payload.get("result", payload) if isinstance(payload, dict) else payload
    if isinstance(res, dict) and res.get("type") == "Topology":
        return _decode_topology(res)
    if isinstance(res, dict) and res.get("type") == "FeatureCollection":
        return res.get("features", [])
    return []


def _in_ring(lon, lat, ring):
    inside, j = False, len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def _in_geom(lon, lat, geom):
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for rings in polys:
        if rings and _in_ring(lon, lat, rings[0]) and not any(_in_ring(lon, lat, h) for h in rings[1:]):
            return True
    return False


# ----------------------------------------------------------------- parsing sumber
def _tofloat(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _gauge_height(props):
    obs = props.get("observations") or []
    if isinstance(obs, str):
        try:
            obs = json.loads(obs)
        except ValueError:
            obs = []
    if not obs:
        return None, None
    obs = sorted(obs, key=lambda o: str(o.get("measuredatetime", "")))
    last = obs[-1]
    for k in ("f3", "height", "tinggi", "water_level", "f2", "f1"):   # nama field bisa berbeda
        v = _tofloat(last.get(k))
        if v is not None and v >= 0:
            return v, last.get("measuredatetime")
    return None, last.get("measuredatetime")


def _too_old(ts, max_age_h):
    """True bila waktu ISO `ts` lebih tua dari max_age_h jam. Waktu yang tak terbaca dianggap tidak basi."""
    if not ts:
        return False
    try:
        t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return False
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t < datetime.now(timezone.utc) - timedelta(hours=max_age_h)


def fetch_cuaca():
    """Curah hujan 24 jam terakhir (mm) dan kelembapan saat ini (%) untuk Jakarta, dari Open-Meteo."""
    d = _get(URL_CUACA)
    lembap = _tofloat((d.get("current") or {}).get("relative_humidity_2m"))
    now = datetime.now(timezone(timedelta(hours=7)))           # WIB, sama dengan timezone permintaan
    batas_atas = now.replace(tzinfo=None)
    batas_bawah = batas_atas - timedelta(hours=24)
    jam = d.get("hourly") or {}
    curah = 0.0
    for t, mm in zip(jam.get("time", []), jam.get("precipitation", [])):
        if mm is not None and batas_bawah < datetime.fromisoformat(t) <= batas_atas:
            curah += mm
    if lembap is None:
        raise ValueError("kelembapan tidak tersedia")
    return dict(curah=round(curah, 1), lembap=round(lembap), waktu=(d.get("current") or {}).get("time"))


def fetch_live():
    """Ambil semua sumber. Tiap sumber gagal sendiri-sendiri tanpa menjatuhkan yang lain."""
    out = {"ok": False, "status": {}, "gauges": [], "floods": [], "reports": [], "cuaca": None,
           "basi": {"floods": 0, "gauges": 0}, "waktu": datetime.now().strftime("%H:%M")}

    try:
        out["cuaca"] = fetch_cuaca()
        out["status"]["cuaca"] = "ok"
    except Exception as e:
        out["status"]["cuaca"] = f"gagal: {e}"

    try:
        for f in _features(_get(URL_GAUGES)):
            g = f.get("geometry") or {}
            if g.get("type") != "Point":
                continue
            p = f.get("properties") or {}
            h, t = _gauge_height(p)
            if h is None:
                continue
            if _too_old(t, GAUGE_MAX_AGE_H):
                out["basi"]["gauges"] += 1
                continue
            out["gauges"].append(dict(nama=p.get("gaugenameid") or p.get("gaugeid") or "Pos pantau",
                                      lon=g["coordinates"][0], lat=g["coordinates"][1], tinggi=h,
                                      level=p.get("warninglevel"), waktu=t))
        out["status"]["gauges"] = "ok"
    except Exception as e:
        out["status"]["gauges"] = f"gagal: {e}"

    try:
        for f in _features(_get(URL_FLOODS)):
            g = f.get("geometry") or {}
            if g.get("type") in ("Polygon", "MultiPolygon"):
                if _too_old((f.get("properties") or {}).get("last_updated"), FLOOD_MAX_AGE_H):
                    out["basi"]["floods"] += 1
                    continue
                st = _tofloat((f.get("properties") or {}).get("state")) or 1
                out["floods"].append(dict(geom=g, state=int(st),
                                          area=(f["properties"] or {}).get("area_id")))
        out["status"]["floods"] = "ok"
    except Exception as e:
        out["status"]["floods"] = f"gagal: {e}"

    try:
        for f in _features(_get(URL_REPORTS)):
            g = f.get("geometry") or {}
            p = f.get("properties") or {}
            if g.get("type") != "Point":
                continue
            rd = p.get("report_data") or {}
            depth = _tofloat(rd.get("flood_depth"))
            if depth is None:
                continue
            if _too_old(p.get("created_at"), REPORT_MAX_AGE_H):
                continue
            out["reports"].append(dict(lon=g["coordinates"][0], lat=g["coordinates"][1], depth=depth))
        out["status"]["reports"] = "ok"
    except Exception as e:
        out["status"]["reports"] = f"gagal: {e}"

    out["ok"] = any(v == "ok" for v in out["status"].values())
    return out


def get_live():
    try:
        return fetch_live()
    except Exception as e:                          # jaring pengaman terakhir
        return {"ok": False, "status": {"semua": f"gagal: {e}"}, "gauges": [], "floods": [],
                "reports": [], "cuaca": None, "basi": {"floods": 0, "gauges": 0},
                "waktu": datetime.now().strftime("%H:%M")}


def summary(lv):
    g = sorted(x["tinggi"] for x in lv["gauges"])
    return dict(ok=lv["ok"], waktu=lv["waktu"], status=lv["status"], cuaca=lv.get("cuaca"),
                air_median=(g[len(g) // 2] if g else None), air_normal=AIR_NORMAL_CM,
                basi=lv.get("basi", {}),
                n_gauges=len(lv["gauges"]), n_floods=len(lv["floods"]), n_reports=len(lv["reports"]))


# ----------------------------------------------------------------- penerapan ke model
def gauge_override(lv):
    """{simpul: tinggi_air_cm} dari pos pantau terdekat (dalam radius)."""
    res = {}
    for key, n in NODES.items():
        best = None
        for g in lv["gauges"]:
            d = haversine_km(n["lat"], n["lon"], g["lat"], g["lon"])
            if d <= GAUGE_RADIUS_KM and (best is None or d < best[0]):
                best = (d, g)
        if best:
            res[key] = best[1]["tinggi"]
    return res


def enrich(risk, lv):
    """Naikkan risiko di simpul yang terkonfirmasi banjir oleh area banjir / laporan warga."""
    for key, r in risk.items():
        n = NODES[key]
        bukti, level = [], 0
        for f in lv["floods"]:
            if _in_geom(n["lon"], n["lat"], f["geom"]):
                bukti.append(f"Area banjir aktif (status {f['state']})")
                level = max(level, 2 if f["state"] >= 2 else 1)
        for rp in lv["reports"]:
            if haversine_km(n["lat"], n["lon"], rp["lat"], rp["lon"]) <= REPORT_RADIUS_KM:
                bukti.append(f"Laporan warga: genangan {rp['depth']:.0f} cm")
                level = max(level, 2 if rp["depth"] >= 30 else 1)
        if level == 2 and r["indeks"] < 2:
            r.update(kelas="Tinggi", indeks=2, skor=max(r["skor"], 0.85))
        elif level == 1 and r["indeks"] < 1:
            r.update(kelas="Sedang", indeks=1, skor=max(r["skor"], 0.40))
        elif level >= 1:
            r["skor"] = max(r["skor"], 0.85 if r["indeks"] == 2 else 0.40)
        r["bukti"] = bukti[:3]
        r["terkonfirmasi"] = bool(bukti)
    return risk

# ==========================================================================
# 5. SERVER  Flask API
# ==========================================================================

app = Flask(__name__)
flood = FloodModel()          # model dilatih sekali saat server menyala

MAX_SNAP_KM = 4.0             # titik bebas harus berada <= 4 km dari simpul terdekat


def _num(name, default, lo, hi):
    try:
        v = float(request.args.get(name, default))
    except (TypeError, ValueError):
        v = default
    return min(max(v, lo), hi)


def _skenario():
    return (_num("curah", 90, 0, 300),
            _num("air", 140, 0, 350),
            _num("lembap", 80, 40, 100))


def _hitung_risiko(curah, air, lembap):
    """Prediksi Random Forest; bawaan dipadukan dengan data real-time (?live=0 untuk simulasi murni)."""
    if request.args.get("live", "1") != "1":
        return flood.predict_all_nodes(curah, air, lembap), None
    lv = get_live()
    risk = flood.predict_all_nodes(curah, air, lembap, air_override=gauge_override(lv))
    if lv["ok"]:
        risk = enrich(risk, lv)
    return risk, summary(lv)


def _snap(lat, lon):
    """Simpul graf terdekat dari sebuah koordinat."""
    best = min(NODES, key=lambda k: haversine_km(lat, lon, NODES[k]["lat"], NODES[k]["lon"]))
    return best, haversine_km(lat, lon, NODES[best]["lat"], NODES[best]["lon"])


def _resolve(prefix):
    """Baca titik dari ?asal=KEY atau ?asal_lat=..&asal_lon=.. -> (kunci_simpul, info) atau (None, error)."""
    lat, lon = request.args.get(prefix + "_lat"), request.args.get(prefix + "_lon")
    if lat and lon:
        try:
            lat, lon = float(lat), float(lon)
        except ValueError:
            return None, "Koordinat tidak valid."
        key, jarak = _snap(lat, lon)
        if jarak > MAX_SNAP_KM:
            return None, (f"Lokasi '{request.args.get(prefix + '_label', 'titik')}' berada {jarak:.1f} km "
                          f"dari simpul terdekat, di luar area cakupan peta (Jakarta).")
        return key, dict(node=key, nama=NODES[key]["nama"], lat=lat, lon=lon,
                         jarak_ke_simpul=round(jarak, 2), label=request.args.get(prefix + "_label", ""))
    key = request.args.get(prefix)
    if key in NODES:
        n = NODES[key]
        return key, dict(node=key, nama=n["nama"], lat=n["lat"], lon=n["lon"], jarak_ke_simpul=0.0, label=n["nama"])
    return None, "Lokasi asal/tujuan belum diisi atau tidak dikenal."


# ------------------------------------------------------------------ halaman
@app.route("/")
def index():
    return Response(HTML, mimetype="text/html")


@app.route("/logo.png")
def logo():
    with open(LOGO_PATH, "rb") as f:
        return Response(f.read(), mimetype="image/png")


# ------------------------------------------------------------------ API
@app.route("/api/graph")
def api_graph():
    return jsonify(
        nodes={k: dict(nama=v["nama"], lat=v["lat"], lon=v["lon"], elevasi=v["elevasi"])
               for k, v in NODES.items()},
        edges=[dict(a=a, b=b, nama=n) for a, b, n in EDGES],
    )


@app.route("/api/model")
def api_model():
    return jsonify(flood.metrics)


@app.route("/api/live")
def api_live():
    """Ringkasan status data real-time PetaBencana.id (cache 5 menit)."""
    return jsonify(summary(get_live()))


@app.route("/api/live/raw")
def api_live_raw():
    """Debug: contoh properti asli dari tiap sumber, untuk memeriksa nama field."""
    out = {}
    for nama, url in (("gauges", URL_GAUGES), ("floods", URL_FLOODS), ("reports", URL_REPORTS)):
        try:
            feats = _features(_get(url))
            first = feats[0] if feats else None
            out[nama] = dict(jumlah=len(feats), contoh=first and first.get("properties"))
        except Exception as e:
            out[nama] = dict(error=str(e))
    return jsonify(out)


_geo_cache = {}


@app.route("/api/geocode")
def api_geocode():
    """Cari alamat/nama tempat (OpenStreetMap Nominatim), dibatasi area Jakarta."""
    q = (request.args.get("q") or "").strip()
    if len(q) < 3:
        return jsonify(hasil=[])
    if q.lower() in _geo_cache:
        return jsonify(hasil=_geo_cache[q.lower()])
    url = ("https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode({
        "q": q, "format": "jsonv2", "limit": 5, "countrycodes": "id",
        "viewbox": "106.68,-6.08,106.98,-6.38", "bounded": 1}))
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=8) as r:
            rows = json.loads(r.read().decode("utf-8"))
        hasil = [dict(nama=x["display_name"], lat=float(x["lat"]), lon=float(x["lon"])) for x in rows]
        _geo_cache[q.lower()] = hasil
        time.sleep(0.2)
        return jsonify(hasil=hasil)
    except Exception as e:
        return jsonify(hasil=[], error=f"Pencarian alamat tidak tersedia: {e}"), 200


@app.route("/api/risk")
def api_risk():
    curah, air, lembap = _skenario()
    risk, lv = _hitung_risiko(curah, air, lembap)
    ringkas = {l: 0 for l in LABELS}
    for r in risk.values():
        ringkas[r["kelas"]] += 1
    edges = []
    for a, b, nama in EDGES:
        jarak = next(d for v, d, _ in GRAPH[a] if v == b)
        e = edge_info(a, b, jarak, risk)
        edges.append(dict(a=a, b=b, nama=nama, jarak=jarak, skor=round(e["skor"], 3),
                          kategori=e["kategori"], waktu=round(e["waktu"], 1)))
    return jsonify(skenario=dict(curah=curah, air=air, lembap=lembap), risk=risk,
                   ringkasan=ringkas, edges=edges, live=lv)


@app.route("/api/predict")
def api_predict():
    return jsonify(flood.predict(_num("curah", 90, 0, 300), _num("air", 140, 0, 350),
                                 _num("lembap", 80, 40, 100), _num("elevasi", 8, 0, 40)))


@app.route("/api/route")
def api_route():
    asal, info_a = _resolve("asal")
    if asal is None:
        return jsonify(error=info_a), 400
    tujuan, info_t = _resolve("tujuan")
    if tujuan is None:
        return jsonify(error=info_t), 400

    curah, air, lembap = _skenario()
    wj, wt, wr = (_num("wj", 0.3, 0, 1), _num("wt", 0.3, 0, 1), _num("wr", 0.4, 0, 1))
    if wj + wt + wr == 0:
        wj = wt = wr = 1 / 3
    hindari = request.args.get("hindari", "1") == "1"

    risk, lv = _hitung_risiko(curah, air, lembap)

    rekomendasi = ucs(asal, tujuan, risk, wj, wt, wr, hindari)
    terpendek = ucs(asal, tujuan, risk, 1.0, 0.0, 0.0, False)      # pembanding: hanya jarak
    if terpendek:
        terpendek = _bangun_hasil(terpendek["path"], [s["ruas"] for s in terpendek["segmen"]],
                                  risk, wj, wt, wr, terpendek["simpul_dieksplorasi"])

    pesan = None
    if rekomendasi is None:
        pesan = ("Tidak ada rute yang aman pada skenario ini. Semua jalur menuju tujuan melewati "
                 "ruas berisiko tinggi. Coba matikan opsi 'hindari ruas berisiko tinggi' atau kurangi curah hujan.")
    elif terpendek and rekomendasi["path"] != terpendek["path"]:
        pesan = (f"Rute rekomendasi {rekomendasi['total_jarak'] - terpendek['total_jarak']:+.1f} km dibanding rute "
                 f"terpendek, tetapi risiko banjir rata-rata turun dari {terpendek['risiko_rata'] * 100:.0f}% "
                 f"menjadi {rekomendasi['risiko_rata'] * 100:.0f}%.")
    elif rekomendasi:
        pesan = "Rute terpendek sekaligus rute terbaik pada skenario ini."

    return jsonify(rekomendasi=rekomendasi, terpendek=terpendek, pesan=pesan,
                   asal=info_a, tujuan=info_t,
                   skenario=dict(curah=curah, air=air, lembap=lembap), live=lv)


# ==========================================================================
# 6. TAMPILAN  logo, HTML, CSS, JavaScript (tertanam)
# ==========================================================================

LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "logo.png")

HTML = r"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>WayGo</title>
  <link rel="icon" href="/logo.png">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
/* =========================================================
   WayGo Dashboard - tema baby blue, palet diambil dari logo
   navy #08347d | biru #1e6fe0 | sky #5dafff | merah #d41924
   ========================================================= */
:root {
  --bg: #dcedff;            /* baby blue */
  --bg-2: #e9f4ff;
  --card: #ffffff;
  --card-soft: #f4f9ff;
  --navy: #08347d;
  --ink: #0b2554;
  --muted: #5a6f96;
  --blue: #1e6fe0;
  --sky: #5dafff;
  --line: #c6dcf6;
  --red: #d41924;

  --risk-low: #1fa971;
  --risk-mid: #f4b400;
  --risk-high: #e5303a;
  --risk-low-bg: #dcf5ea;
  --risk-mid-bg: #fff2cc;
  --risk-high-bg: #ffe0e2;

  --radius: 18px;
  --shadow: 0 6px 20px rgba(8, 52, 125, .09), 0 1px 3px rgba(8, 52, 125, .06);
  --font: "Poppins", "Segoe UI", system-ui, -apple-system, Roboto, sans-serif;
}

* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: var(--font);
  color: var(--ink);
  background:
    radial-gradient(1000px 500px at 85% -10%, rgba(93, 175, 255, .35), transparent 60%),
    radial-gradient(800px 500px at -10% 30%, rgba(255, 255, 255, .7), transparent 60%),
    linear-gradient(180deg, var(--bg-2), var(--bg) 60%, #d0e6ff);
  background-attachment: fixed;
  min-height: 100vh;
  font-size: 14px;
  line-height: 1.5;
}
h1, h2, h3, h4 { margin: 0; line-height: 1.25; }
button, select, input { font-family: inherit; }
.num { font-variant-numeric: tabular-nums; }

/* ---------- layout ---------- */
.shell { display: grid; grid-template-columns: 252px minmax(0, 1fr); gap: 0; max-width: 1560px; margin: 0 auto; }
.sidebar {
  position: sticky; top: 0; align-self: start; height: 100vh;
  padding: 22px 18px; display: flex; flex-direction: column; gap: 18px; overflow-y: auto;
}
.brand img { width: 100%; max-width: 210px; display: block; margin: 0 auto; filter: drop-shadow(0 6px 10px rgba(8,52,125,.18)); }
.nav { display: flex; flex-direction: column; gap: 4px; }
.nav a {
  display: flex; align-items: center; gap: 10px; text-decoration: none; color: var(--navy);
  padding: 9px 12px; border-radius: 12px; font-weight: 500; font-size: 13.5px;
  transition: background .15s, color .15s;
}
.nav a:hover { background: rgba(255,255,255,.65); }
.nav a.active { background: var(--navy); color: #fff; box-shadow: 0 4px 12px rgba(8,52,125,.25); }
.nav a .tag { margin-left: auto; font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 99px; background: rgba(30,111,224,.14); color: var(--blue); }
.nav a.active .tag { background: rgba(255,255,255,.2); color: #fff; }
.side-foot { margin-top: auto; font-size: 11.5px; color: var(--muted); background: rgba(255,255,255,.55); border-radius: 14px; padding: 12px 14px; }
.side-foot b { color: var(--navy); display: block; margin-bottom: 2px; }

main { padding: 22px 26px 40px 8px; display: flex; flex-direction: column; gap: 22px; min-width: 0; }
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
.topbar h1 { font-size: 24px; font-weight: 700; color: var(--navy); }
.topbar p { margin: 2px 0 0; color: var(--muted); }
.chips { display: flex; gap: 8px; flex-wrap: wrap; }
.chip { background: rgba(255,255,255,.8); border: 1px solid var(--line); border-radius: 99px; padding: 5px 12px; font-size: 12px; font-weight: 500; color: var(--navy); display: inline-flex; align-items: center; gap: 6px; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--risk-low); box-shadow: 0 0 0 3px rgba(31,169,113,.2); }

.card { background: var(--card); border-radius: var(--radius); box-shadow: var(--shadow); padding: 18px 20px; border: 1px solid rgba(198,220,246,.6); min-width: 0; }
.card-h { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
.card-h h2, .card-h h3 { font-size: 15.5px; font-weight: 600; color: var(--navy); }
.rm { font-size: 10.5px; font-weight: 700; letter-spacing: .04em; padding: 3px 9px; border-radius: 99px; background: var(--navy); color: #fff; white-space: nowrap; }
.rm.red { background: var(--red); }
.rm.blue { background: var(--blue); }
.sec-title { display: flex; align-items: baseline; gap: 10px; margin: 6px 2px -8px; }
.sec-title h2 { font-size: 18px; color: var(--navy); font-weight: 700; }
.sec-title span { color: var(--muted); font-size: 13px; }

.grid-2 { display: grid; grid-template-columns: 1.05fr 1fr; gap: 20px; }
.grid-map { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(300px, 1fr); gap: 20px; align-items: start; }
.grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }

/* ---------- scenario ---------- */
.presets { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
.btn {
  border: 1px solid var(--line); background: var(--card-soft); color: var(--navy);
  padding: 7px 14px; border-radius: 12px; font-weight: 500; font-size: 13px; cursor: pointer;
  transition: transform .1s, background .15s, border-color .15s;
}
.btn:hover { background: #e7f2ff; border-color: var(--sky); }
.btn:active { transform: translateY(1px); }
.btn.on { background: var(--navy); color: #fff; border-color: var(--navy); }
.live-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--risk-low); margin-right: 7px; vertical-align: 1px; box-shadow: 0 0 0 3px rgba(31,169,113,.22); }
.btn.primary { background: var(--red); border-color: var(--red); color: #fff; font-weight: 600; }
.btn.primary:hover { background: #b9141e; }
.btn:focus-visible, select:focus-visible, input:focus-visible { outline: 3px solid rgba(30,111,224,.4); outline-offset: 2px; }

.field { margin-bottom: 12px; }
.field label, .lbl { display: flex; justify-content: space-between; align-items: baseline; font-size: 12.5px; font-weight: 500; color: var(--muted); margin-bottom: 4px; }
.field label b { color: var(--navy); font-size: 14px; font-weight: 600; }
input[type=range] { -webkit-appearance: none; appearance: none; width: 100%; height: 6px; border-radius: 99px; background: linear-gradient(90deg, var(--sky), var(--blue)); outline: none; margin: 6px 0; }
input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 20px; height: 20px; border-radius: 50%; background: #fff; border: 4px solid var(--navy); cursor: pointer; box-shadow: 0 2px 6px rgba(8,52,125,.3); }
input[type=range]::-moz-range-thumb { width: 14px; height: 14px; border-radius: 50%; background: #fff; border: 4px solid var(--navy); cursor: pointer; }
input[type=range].w::-webkit-slider-thumb { border-color: var(--red); }
input[type=range].w::-moz-range-thumb { border-color: var(--red); }
select {
  width: 100%; padding: 9px 12px; border-radius: 12px; border: 1px solid var(--line); background: var(--card-soft); color: var(--navy); font-weight: 500; font-size: 13.5px;
}
.check { display: flex; gap: 8px; align-items: flex-start; font-size: 13px; color: var(--ink); cursor: pointer; margin: 10px 0 14px; }
.check input { width: 18px; height: 18px; accent-color: var(--navy); margin-top: 1px; }

/* ---------- KPI ---------- */
.kpis { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.kpi { display: flex; flex-direction: column; justify-content: center; border-radius: 16px; padding: 14px 16px; background: var(--card); box-shadow: var(--shadow); border: 1px solid rgba(198,220,246,.6); position: relative; overflow: hidden; }
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--c, var(--blue)); }
.kpi small { color: var(--muted); font-weight: 500; font-size: 12px; display: block; }
.kpi .v { font-size: 30px; font-weight: 700; color: var(--navy); line-height: 1.15; }
.kpi .v em { font-style: normal; font-size: 13px; font-weight: 500; color: var(--muted); margin-left: 4px; }
.kpi.low { --c: var(--risk-low); } .kpi.mid { --c: var(--risk-mid); } .kpi.high { --c: var(--risk-high); } .kpi.acc { --c: var(--blue); }

/* ---------- badges ---------- */
.badge { display: inline-block; padding: 2px 10px; border-radius: 99px; font-size: 11.5px; font-weight: 600; white-space: nowrap; }
.badge.Rendah { background: var(--risk-low-bg); color: #0d7048; }
.badge.Sedang { background: var(--risk-mid-bg); color: #7d5a00; }
.badge.Tinggi { background: var(--risk-high-bg); color: #b3121c; }

/* ---------- map ---------- */
.map-wrap { position: relative; border-radius: 14px; overflow: hidden; background: linear-gradient(180deg, #cfe6ff, #eaf4ff 28%, #f6faff); border: 1px solid var(--line); }
#map { display: block; width: 100%; height: auto; }
.map-tip {
  position: absolute; pointer-events: none; background: var(--navy); color: #fff; padding: 9px 12px; border-radius: 12px; font-size: 12px; line-height: 1.45;
  box-shadow: 0 8px 20px rgba(8,52,125,.35); opacity: 0; transform: translate(-50%, -110%); transition: opacity .12s; z-index: 5; min-width: 150px;
}
.map-tip.show { opacity: 1; }
.map-tip b { font-size: 13px; display: block; margin-bottom: 2px; }
.map-tip .row { display: flex; justify-content: space-between; gap: 14px; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 16px; padding: 10px 4px 0; font-size: 12px; color: var(--muted); align-items: center; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; border: 2px solid #fff; box-shadow: 0 0 0 1px var(--line); }
.legend .ln { display: inline-block; width: 24px; height: 0; border-top: 5px solid var(--navy); margin-right: 6px; vertical-align: 3px; border-radius: 3px; }
.legend .ln.dash { border-top: 3px dashed #7f8fae; }
.map-hint { font-size: 12px; color: var(--muted); margin-top: 6px; }
.node-g { cursor: pointer; }
.node-g:hover circle.n { stroke: var(--navy); stroke-width: 3.5; }
.flow { animation: flow 1.1s linear infinite; }
@keyframes flow { to { stroke-dashoffset: -28; } }
@media (prefers-reduced-motion: reduce) { .flow { animation: none; } html { scroll-behavior: auto; } }

/* ---------- route results ---------- */
.msg { border-radius: 12px; padding: 10px 14px; font-size: 13px; margin-bottom: 12px; background: #e6f1ff; color: var(--navy); border: 1px solid #bcd7fb; }
.msg.warn { background: var(--risk-high-bg); color: #8f0f18; border-color: #ffb9be; }
.msg.ok { background: var(--risk-low-bg); color: #0d6a45; border-color: #a9e5cb; }
.cmp { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.rcard { border-radius: 14px; padding: 12px 14px; border: 1.5px solid var(--line); background: var(--card-soft); }
.rcard.best { border-color: var(--navy); background: linear-gradient(180deg, #fff, #eef6ff); box-shadow: 0 6px 16px rgba(8,52,125,.14); }
.rcard h4 { font-size: 12.5px; font-weight: 600; color: var(--muted); display: flex; align-items: center; gap: 6px; margin-bottom: 8px; }
.rcard.best h4 { color: var(--navy); }
.stat { display: flex; justify-content: space-between; align-items: baseline; padding: 3px 0; font-size: 13px; color: var(--muted); }
.stat b { color: var(--navy); font-size: 15px; font-weight: 600; }
.delta { font-size: 11px; font-weight: 600; margin-left: 6px; }
.delta.good { color: #0d7048; } .delta.bad { color: #b3121c; }
.path { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; margin: 12px 0 4px; font-size: 12.5px; }
.path span.st { background: var(--navy); color: #fff; border-radius: 99px; padding: 2px 10px; font-weight: 500; }
.path span.st.end { background: var(--red); }
.path span.ar { color: var(--sky); font-weight: 700; }

table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: left; font-weight: 600; color: var(--muted); font-size: 11.5px; letter-spacing: .03em; text-transform: uppercase; padding: 8px 10px; border-bottom: 2px solid var(--line); white-space: nowrap; }
td { padding: 8px 10px; border-bottom: 1px solid #e3eefb; }
tr:last-child td { border-bottom: 0; }
td.r, th.r { text-align: right; }
.tbl-wrap { overflow-x: auto; }
.stack { display: flex; height: 10px; border-radius: 99px; overflow: hidden; background: #e8f1fc; min-width: 120px; }
.stack i { display: block; height: 100%; }
.stack .a { background: var(--risk-low); } .stack .b { background: var(--risk-mid); } .stack .c { background: var(--risk-high); }

/* ---------- prediction result ---------- */
.result { text-align: center; padding: 14px 10px 6px; }
.result .big { display: inline-block; font-size: 26px; font-weight: 700; padding: 6px 28px; border-radius: 16px; margin: 4px 0 12px; }
.result .big.Rendah { background: var(--risk-low-bg); color: #0d7048; }
.result .big.Sedang { background: var(--risk-mid-bg); color: #7d5a00; }
.result .big.Tinggi { background: var(--risk-high-bg); color: #b3121c; }
.pbar { display: grid; grid-template-columns: 62px 1fr 48px; align-items: center; gap: 10px; margin: 7px 0; font-size: 12.5px; text-align: left; }
.pbar .tr { height: 12px; border-radius: 99px; background: #e8f1fc; overflow: hidden; }
.pbar .tr i { display: block; height: 100%; border-radius: 99px; transition: width .35s ease; }
.pbar b { text-align: right; color: var(--navy); }

/* ---------- evaluation ---------- */
.metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
.metric { background: var(--card-soft); border-radius: 14px; padding: 12px 14px; border: 1px solid var(--line); }
.metric small { color: var(--muted); font-size: 12px; font-weight: 500; }
.metric .v { font-size: 24px; font-weight: 700; color: var(--navy); }
.cm { border-collapse: separate; border-spacing: 4px; width: 100%; text-align: center; }
.cm th { text-transform: none; border: 0; text-align: center; font-size: 12px; padding: 4px; }
.cm td { border: 0; border-radius: 10px; padding: 14px 6px; font-weight: 600; font-size: 15px; }
.cm .axis { font-size: 11px; color: var(--muted); font-weight: 500; text-align: center; margin: 4px 0; }
.imp { display: grid; grid-template-columns: 110px 1fr 48px; gap: 10px; align-items: center; margin: 9px 0; font-size: 13px; }
.imp .tr { height: 14px; background: #e8f1fc; border-radius: 99px; overflow: hidden; }
.imp .tr i { display: block; height: 100%; background: linear-gradient(90deg, var(--sky), var(--navy)); border-radius: 99px; }
.imp b { text-align: right; color: var(--navy); }

/* ---------- steps ---------- */
.steps { counter-reset: s; list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; }
.steps li { counter-increment: s; display: grid; grid-template-columns: 30px 1fr; gap: 12px; align-items: start; }
.steps li::before { content: counter(s); width: 28px; height: 28px; border-radius: 50%; background: var(--navy); color: #fff; font-weight: 600; display: grid; place-items: center; font-size: 13px; }
.steps.red li::before { background: var(--red); }
.steps b { color: var(--navy); display: block; }
.steps span { color: var(--muted); font-size: 12.5px; }
.formula { background: var(--card-soft); border: 1px dashed var(--sky); border-radius: 12px; padding: 10px 14px; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12.5px; color: var(--navy); margin: 10px 0; overflow-x: auto; }
.note { font-size: 12px; color: var(--muted); background: rgba(255,255,255,.6); border-radius: 12px; padding: 10px 14px; border: 1px solid var(--line); }

.toast { position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%); background: var(--red); color: #fff; padding: 10px 18px; border-radius: 12px; font-weight: 500; box-shadow: 0 8px 20px rgba(0,0,0,.2); z-index: 20; display: none; }
.toast.show { display: block; }

/* ---------- responsive ---------- */
@media (max-width: 1180px) {
  .grid-map, .grid-2 { grid-template-columns: 1fr; }
}
@media (max-width: 900px) {
  .shell { grid-template-columns: 1fr; }
  .sidebar { position: static; height: auto; flex-direction: row; flex-wrap: wrap; align-items: center; padding: 14px 16px 0; }
  .brand img { max-width: 140px; margin: 0; }
  .nav { flex-direction: row; flex-wrap: wrap; flex: 1; }
  .side-foot { display: none; }
  main { padding: 14px 16px 36px; }
  .metrics { grid-template-columns: repeat(2, 1fr); }
  .grid-3 { grid-template-columns: 1fr; }
  .cmp { grid-template-columns: 1fr; }
}

/* ---------- input rute bebas & live ---------- */
input[type=text] { width: 100%; padding: 9px 12px; border-radius: 12px; border: 1px solid var(--line); background: var(--card-soft); color: var(--navy); font-weight: 500; font-size: 13.5px; }
input[type=text]::placeholder { color: #8da2c6; font-weight: 400; font-size: 12.5px; }
.inrow { display: flex; gap: 8px; }
.btn.icon { padding: 6px 10px; flex: none; }
.resolved { display: block; min-height: 16px; margin-top: 4px; font-size: 11.5px; color: var(--muted); }
.resolved.err { color: #b3121c; }
.livebox { margin-top: 10px; font-size: 12px; border-radius: 12px; padding: 9px 12px; background: var(--card-soft); border: 1px solid var(--line); color: var(--muted); }
.livebox.ok { background: var(--risk-low-bg); border-color: #a9e5cb; color: #0d6a45; }
.livebox.bad { background: var(--risk-mid-bg); border-color: #f0d68a; color: #7d5a00; }
[hidden] { display: none !important; }

.about { max-width: 760px; }
section[id] { scroll-margin-top: 18px; }
.site-foot { background: var(--navy); color: #fff; display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; padding: 12px max(26px, calc((100vw - 1560px) / 2 + 26px)); }
.foot-brand { display: flex; align-items: center; gap: 8px; font-size: 15px; letter-spacing: .4px; }
.foot-brand img { height: 26px; width: auto; }
.foot-brand b { font-weight: 700; }
.foot-copy { font-size: 13px; color: #b9cdee; }
.about p { margin: 4px 0 0; font-size: 14.5px; line-height: 1.6; color: var(--muted); }

</style>
</head>
<body>
<div class="shell">

  <!-- ================= SIDEBAR ================= -->
  <aside class="sidebar">
    <div class="brand"><img src="/logo.png" alt="Logo WayGo"></div>
    <nav class="nav" id="nav">
      <a href="#skenario" class="active">Skenario Cuaca</a>
      <a href="#peta">Peta &amp; Rute</a>
      <a href="#rincian">Rincian Rute</a>
      <a href="#prediksi">Prediksi Banjir</a>
      <a href="#evaluasi">Evaluasi Model</a>
    </nav>
  </aside>

  <!-- ================= MAIN ================= -->
  <main>
    <div class="topbar">
      <div class="about">
        <h1>Prediksi Banjir &amp; Optimasi Rute</h1>
        <p>WayGo membantu kamu bepergian dengan lebih aman saat musim hujan di Jakarta. Website ini memprediksi risiko banjir di tiap wilayah, lalu merekomendasikan rute yang menghindari daerah rawan banjir dengan tetap mempertimbangkan jarak dan waktu tempuh, supaya rutemu tetap aman dan perjalananmu tetap tenang di musim hujan.</p>
      </div>
    </div>

    <!-- ===== Skenario + KPI ===== -->
    <section id="skenario" class="grid-2">
      <div class="card">
        <div class="card-h"><h2>Skenario Cuaca</h2></div>
        <div class="presets" id="presets">
          <button class="btn on" data-live="1"><span class="live-dot"></span>Sekarang</button>
          <button class="btn" data-p="20,60,70">Cerah</button>
          <button class="btn" data-p="60,100,80">Hujan sedang</button>
          <button class="btn" data-p="90,140,85">Hujan lebat</button>
          <button class="btn" data-p="150,220,92">Ekstrem</button>
        </div>
        <div class="field"><label for="sCurah">Curah hujan harian <b><span id="vCurah">60</span> mm</b></label>
          <input type="range" id="sCurah" min="0" max="300" step="1" value="60"></div>
        <div class="field"><label for="sAir">Tinggi muka air sungai <b><span id="vAir">100</span> cm</b></label>
          <input type="range" id="sAir" min="0" max="350" step="5" value="100"></div>
        <div class="field"><label for="sLembap">Kelembapan udara <b><span id="vLembap">80</span> %</b></label>
          <input type="range" id="sLembap" min="40" max="100" step="1" value="80"></div>
        <div class="livebox" id="liveBox">Memuat data real-time…</div>
      </div>

      <div class="kpis">
        <div class="kpi low"><small>Lokasi risiko rendah</small><div class="v" id="kLow">–</div></div>
        <div class="kpi mid"><small>Lokasi risiko sedang</small><div class="v" id="kMid">–</div></div>
        <div class="kpi high"><small>Lokasi risiko tinggi</small><div class="v" id="kHigh">–</div></div>
        <div class="kpi acc"><small>Akurasi model (uji)</small><div class="v" id="kAcc">–</div></div>
      </div>
    </section>

    <!-- ===== Peta + Rute ===== -->
    <section id="peta" class="grid-map">
      <div class="card">
        <div class="card-h">
          <h2>Peta Risiko Banjir &amp; Rute Rekomendasi</h2>
        </div>
        <div class="map-wrap">
          <svg id="map" viewBox="0 0 800 640" role="img" aria-label="Peta skematik risiko banjir dan rute"></svg>
          <div class="map-tip" id="tip"></div>
        </div>
        <div class="legend">
          <span><i style="background:var(--risk-low)"></i>Risiko rendah</span>
          <span><i style="background:var(--risk-mid)"></i>Sedang</span>
          <span><i style="background:var(--risk-high)"></i>Tinggi</span>
          <span><span class="ln"></span>Rute rekomendasi (UCS)</span>
          <span><span class="ln dash"></span>Rute terpendek</span>
        </div>
        <div class="map-hint" id="mapHint">Klik lokasi pada peta untuk memilih <b>asal</b>, lalu <b>tujuan</b>. Peta bersifat skematik.</div>
      </div>

      <div class="card" id="routeCard">
        <div class="card-h"><h2>Pencarian Rute</h2></div>
        <div class="field"><label for="inAsal">Titik awal</label>
          <div class="inrow"><input type="text" id="inAsal" list="placeList" autocomplete="off" placeholder="Ketik tempat/alamat, koordinat, atau klik peta">
          <button class="btn icon" id="btnGeo" type="button" title="Pakai lokasi saya">📍</button></div>
          <small class="resolved" id="resAsal"></small></div>
        <div class="field"><label for="inTujuan">Tujuan</label>
          <div class="inrow"><input type="text" id="inTujuan" list="placeList" autocomplete="off" placeholder="Ketik tempat/alamat, koordinat, atau klik peta"></div>
          <small class="resolved" id="resTujuan"></small></div>
        <datalist id="placeList"></datalist>
        <button class="btn" id="swap" type="button" style="margin-bottom:14px">⇅ Tukar asal &amp; tujuan</button>

        <div class="lbl" style="margin-top:2px">Prioritas rute <span>(dinormalisasi otomatis)</span></div>
        <div class="field"><label for="wJ">Jarak <b id="vwJ">30%</b></label><input class="w" type="range" id="wJ" min="0" max="100" value="30"></div>
        <div class="field"><label for="wT">Waktu tempuh <b id="vwT">30%</b></label><input class="w" type="range" id="wT" min="0" max="100" value="30"></div>
        <div class="field"><label for="wR">Risiko banjir <b id="vwR">40%</b></label><input class="w" type="range" id="wR" min="0" max="100" value="40"></div>

        <label class="check"><input type="checkbox" id="hindari" checked>
          <span>Hindari ruas berisiko <b>tinggi</b> (dianggap tidak aman)</span></label>
        <button class="btn primary" id="btnRoute" type="button" style="width:100%">Cari rute teraman</button>

        <div id="routeMsg" style="margin-top:14px" aria-live="polite"></div>
      </div>
    </section>

    <!-- ===== Rincian rute ===== -->
    <section id="rincian" class="card">
      <div class="card-h"><h2>Rincian Rute</h2></div>
      <div class="cmp" id="cmp"></div>
      <div class="path" id="pathChips"></div>
      <div class="tbl-wrap" style="margin-top:10px">
        <table id="segTable">
          <thead><tr><th>#</th><th>Ruas</th><th>Dari → Ke</th><th class="r">Jarak</th><th class="r">Waktu</th><th>Risiko</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </section>

    <!-- ===== RM1 : prediksi ===== -->
    <section id="prediksi" class="grid-2">
      <div class="card">
        <div class="card-h"><h2>Prediksi Risiko Banjir Manual</h2></div>
        <div class="field"><label for="pCurah">Curah hujan <b><span id="vpCurah">90</span> mm</b></label><input type="range" id="pCurah" min="0" max="300" step="5" value="90"></div>
        <div class="field"><label for="pAir">Ketinggian air <b><span id="vpAir">140</span> cm</b></label><input type="range" id="pAir" min="0" max="350" step="5" value="140"></div>
        <div class="field"><label for="pLembap">Kelembapan <b><span id="vpLembap">80</span> %</b></label><input type="range" id="pLembap" min="40" max="100" value="80"></div>
        <div class="field"><label for="pElev">Elevasi wilayah <b><span id="vpElev">6</span> m</b></label><input type="range" id="pElev" min="0" max="40" step="0.5" value="6"></div>
        <div class="result" id="predResult" aria-live="polite"></div>
      </div>

      <div class="card">
        <div class="card-h"><h2>Risiko per Wilayah</h2></div>
        <div class="tbl-wrap" style="max-height:430px; overflow:auto">
          <table id="riskTable">
            <thead><tr><th>Wilayah</th><th class="r">Elev.</th><th>Kelas</th><th>Probabilitas R · S · T</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ===== Evaluasi ===== -->
    <section id="evaluasi" class="card">
      <div class="card-h"><h2>Evaluasi Model Random Forest</h2></div>
      <div class="metrics" id="metrics"></div>
      <div class="grid-2" style="gap:28px">
        <div>
          <div class="lbl">Confusion matrix (data uji)</div>
          <div class="axis" style="text-align:center;font-size:11px;color:var(--muted)">Prediksi →</div>
          <table class="cm" id="cm"></table>
        </div>
        <div>
          <div class="lbl">Pentingnya fitur (feature importance)</div>
          <div id="imp"></div>
          <div class="tbl-wrap" style="margin-top:14px">
            <table id="perClass"><thead><tr><th>Kelas</th><th class="r">Precision</th><th class="r">Recall</th><th class="r">F1</th><th class="r">Data uji</th></tr></thead><tbody></tbody></table>
          </div>
        </div>
      </div>
    </section>

  </main>
</div>
<footer class="site-foot">
  <div class="foot-brand"><img src="/logo.png" alt=""><span><b>Way</b>Go</span></div>
  <div class="foot-copy">Copyright 2026 WayGo, All rights reserved.</div>
</footer>
<div class="toast" id="toast"></div>
<script>
/* WayGo dashboard - logika tampilan (vanilla JS, tanpa library eksternal) */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const nf = (v, d = 1) => Number(v).toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (v, d = 0) => nf(v * 100, d) + "%";
  const COLOR = { Rendah: "#1fa971", Sedang: "#f4b400", Tinggi: "#e5303a" };
  const NAVY = "#08347d";

  const state = { graph: null, model: null, risk: null, edges: null, route: null, asal: null, tujuan: null, pick: "asal", seq: 0, sugg: {}, live: true };

  /* ---------- util ---------- */
  const debounce = (fn, ms = 220) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const fmtTime = (m) => (m < 60 ? `${Math.round(m)} mnt` : `${Math.floor(m / 60)} j ${Math.round(m % 60)} mnt`);
  function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); setTimeout(() => t.classList.remove("show"), 3500); }
  async function api(path, params = {}) {
    const q = new URLSearchParams(params).toString();
    const r = await fetch(`/api/${path}${q ? "?" + q : ""}`);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
    return r.json();
  }

  /* ---------- input skenario & bobot ---------- */
  const scn = () => ({ curah: $("#sCurah").value, air: $("#sAir").value, lembap: $("#sLembap").value, live: state.live ? 1 : 0 });
  function weights() {
    let j = +$("#wJ").value, t = +$("#wT").value, r = +$("#wR").value;
    let s = j + t + r;
    if (s === 0) { j = t = r = 1; s = 3; }
    return { wj: j / s, wt: t / s, wr: r / s };
  }
  function syncLabels() {
    $("#vCurah").textContent = $("#sCurah").value;
    $("#vAir").textContent = $("#sAir").value;
    $("#vLembap").textContent = $("#sLembap").value;
    const w = weights();
    $("#vwJ").textContent = Math.round(w.wj * 100) + "%";
    $("#vwT").textContent = Math.round(w.wt * 100) + "%";
    $("#vwR").textContent = Math.round(w.wr * 100) + "%";
  }

  /* ---------- peta ---------- */
  const SVGNS = "http://www.w3.org/2000/svg";
  const proj = (n) => [(n.lon - 106.76) / 0.155 * 640 + 80, 70 + (-6.105 - n.lat) / 0.15 * 520];
  const LABEL = {
    BINUS: [-14, 4, "end"], GROGOL: [-14, 4, "end"], TOMANG: [-14, 4, "end"], PLUIT: [-14, 4, "end"],
    KOTA: [14, 4, "start"], MONAS: [0, -15, "middle"], TABANG: [-10, 20, "end"], HI: [14, 4, "start"],
    SENEN: [12, 20, "start"], KEMAYORAN: [12, -10, "start"], KGADING: [14, 4, "start"],
    MANGGARAI: [0, 26, "middle"], KMELAYU: [0, 26, "middle"], JATINEGARA: [14, 4, "start"],
    SEMANGGI: [-14, 4, "end"], KUNINGAN: [-14, 4, "end"], BLOKM: [0, 24, "middle"], KBLAMA: [-14, 4, "end"],
    PANCORAN: [0, 24, "middle"], CAWANG: [14, 4, "start"],
  };
  const ekey = (a, b) => (a < b ? a + "|" + b : b + "|" + a);
  const pts = (path) => path.map((k) => proj(state.graph.nodes[k]).map((v) => v.toFixed(1)).join(",")).join(" L");

  function pin(x, y, color, letter) {
    return `<g transform="translate(${x},${y})" pointer-events="none">
      <path d="M0 0 C-6 -10 -16 -18 -16 -30 A16 16 0 1 1 16 -30 C16 -18 6 -10 0 0Z" fill="${color}" stroke="#fff" stroke-width="2.5"/>
      <circle cx="0" cy="-30" r="9" fill="#fff"/>
      <text x="0" y="-26" text-anchor="middle" font-size="12" font-weight="700" fill="${color}">${letter}</text></g>`;
  }

  function drawMap() {
    const { graph, risk, edges, route } = state;
    if (!graph || !risk) return;
    const P = (k) => proj(graph.nodes[k]);
    const rec = route && route.rekomendasi, sh = route && route.terpendek;
    const recPath = rec ? rec.path : null;
    const onRec = new Set(recPath || []);
    const sameAsShortest = rec && sh && rec.path.join() === sh.path.join();

    let s = "";
    /* laut & sungai (dekoratif) */
    s += `<path d="M0 0H800V68C650 96 520 70 380 88C250 104 120 84 0 98Z" fill="#bfdfff" opacity=".75"/>
          <text x="640" y="42" font-size="13" font-style="italic" fill="#5b8fcf" text-anchor="middle">Teluk Jakarta</text>`;
    const river = ["KMELAYU", "MANGGARAI", "SEMANGGI", "TABANG", "GROGOL", "PLUIT"].map(P);
    let d = `M${river[0][0]},${river[0][1]}`;
    for (let i = 1; i < river.length; i++) {
      const [px, py] = river[i - 1], [x, y] = river[i];
      d += ` Q${(px + x) / 2 + (i % 2 ? 18 : -18)},${(py + y) / 2} ${x},${y}`;
    }
    s += `<path d="${d}" fill="none" stroke="#a9d2ff" stroke-width="13" stroke-linecap="round" opacity=".55"/>
          <path d="${d}" fill="none" stroke="#d7ebff" stroke-width="5" stroke-linecap="round" opacity=".9"/>`;

    /* ruas */
    for (const e of edges) {
      const [x1, y1] = P(e.a), [x2, y2] = P(e.b);
      s += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#fff" stroke-width="9" stroke-linecap="round"/>
            <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${COLOR[e.kategori]}" stroke-width="4.5" stroke-linecap="round" opacity=".85">
            <title>${esc(e.nama)} · risiko ${e.kategori} (${pct(e.skor)}) · ${nf(e.jarak)} km</title></line>`;
    }

    /* rute terpendek (pembanding) */
    if (sh && !sameAsShortest) {
      s += `<path d="M${pts(sh.path)}" fill="none" stroke="#fff" stroke-width="10" stroke-linecap="round" stroke-linejoin="round" opacity=".9"/>
            <path d="M${pts(sh.path)}" fill="none" stroke="#7f8fae" stroke-width="4" stroke-dasharray="3 9" stroke-linecap="round" stroke-linejoin="round"/>`;
    }
    /* rute rekomendasi */
    if (rec) {
      s += `<path d="M${pts(rec.path)}" fill="none" stroke="#fff" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M${pts(rec.path)}" fill="none" stroke="${NAVY}" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
            <path class="flow" d="M${pts(rec.path)}" fill="none" stroke="#fff" stroke-width="2.6" stroke-dasharray="14 14" stroke-linecap="round" stroke-linejoin="round"/>`;
    }

    /* simpul */
    for (const [k, n] of Object.entries(graph.nodes)) {
      const [x, y] = P(k), r = risk[k], [dx, dy, anc] = LABEL[k] || [12, 4, "start"];
      s += `<g class="node-g" data-key="${k}">
        <circle cx="${x}" cy="${y}" r="20" fill="transparent"/>
        <circle class="n" cx="${x}" cy="${y}" r="${onRec.has(k) ? 11 : 9}" fill="${COLOR[r.kelas]}" stroke="#fff" stroke-width="3"/>
        <text x="${x + dx}" y="${y + dy}" text-anchor="${anc}" font-size="12.5" font-weight="${onRec.has(k) ? 700 : 600}"
              fill="${NAVY}" stroke="#fff" stroke-width="4" paint-order="stroke" stroke-linejoin="round">${esc(n.nama)}</text></g>`;
    }
    /* penanda asal / tujuan */
    for (const [pt, color, letter] of [[state.asal, NAVY, "A"], [state.tujuan, "#d41924", "B"]]) {
      if (!pt) continue;
      const [px, py] = proj(pt);
      const info = route && (letter === "A" ? route.asal : route.tujuan);
      if (info && info.jarak_ke_simpul > 0.05) {       // titik bebas: garis putus ke simpul terdekat
        const [nx, ny] = P(info.node);
        s += `<line x1="${px}" y1="${py}" x2="${nx}" y2="${ny}" stroke="${color}" stroke-width="2.5" stroke-dasharray="4 4" pointer-events="none"/>
              <circle cx="${px}" cy="${py}" r="4" fill="${color}" stroke="#fff" stroke-width="2" pointer-events="none"/>`;
      }
      s += pin(px, py - 2, color, letter);
    }

    $("#map").innerHTML = s;
  }

  /* tooltip */
  function bindMapEvents() {
    const svg = $("#map"), tip = $("#tip"), wrap = svg.parentElement;
    svg.addEventListener("mousemove", (ev) => {
      const g = ev.target.closest(".node-g");
      if (!g || !state.risk) { tip.classList.remove("show"); return; }
      const k = g.dataset.key, r = state.risk[k], p = r.probabilitas;
      tip.innerHTML = `<b>${esc(r.nama)}</b>
        <div class="row"><span>Risiko</span><span><b style="display:inline">${r.kelas}</b></span></div>
        <div class="row"><span>R · S · T</span><span>${pct(p.Rendah)} · ${pct(p.Sedang)} · ${pct(p.Tinggi)}</span></div>
        <div class="row"><span>Elevasi</span><span>${nf(r.elevasi)} m</span></div>
        <div class="row"><span>Curah lokal</span><span>${nf(r.curah_lokal, 0)} mm</span></div>
        <div class="row"><span>Tinggi air</span><span>${nf(r.tinggi_air_lokal, 0)} cm</span></div>` +
        (r.bukti && r.bukti.length ? `<div style="margin-top:5px;padding-top:5px;border-top:1px solid rgba(255,255,255,.3)">${r.bukti.map(esc).join("<br>")}</div>` : "");
      const b = wrap.getBoundingClientRect();
      tip.style.left = Math.min(Math.max(ev.clientX - b.left, 90), b.width - 90) + "px";
      tip.style.top = ev.clientY - b.top - 6 + "px";
      tip.classList.add("show");
    });
    svg.addEventListener("mouseleave", () => tip.classList.remove("show"));
    svg.addEventListener("click", (ev) => {
      const g = ev.target.closest(".node-g");
      if (!g) return;
      const k = g.dataset.key;
      const n = state.graph.nodes[k], pt = { lat: n.lat, lon: n.lon, label: n.nama, key: k };
      if (state.pick === "asal") { state.asal = pt; state.pick = "tujuan"; $("#inAsal").value = n.nama; }
      else { state.tujuan = pt; state.pick = "asal"; $("#inTujuan").value = n.nama; }
      $("#mapHint").innerHTML = `Klik berikutnya akan memilih <b>${state.pick}</b>. Peta bersifat skematik.`;
      refresh();
    });
  }

  /* ---------- render panel ---------- */
  function renderKPI(ringkasan) {
    $("#kLow").textContent = ringkasan.Rendah;
    $("#kMid").textContent = ringkasan.Sedang;
    $("#kHigh").textContent = ringkasan.Tinggi;
  }

  function renderRiskTable() {
    const rows = Object.entries(state.risk).sort((a, b) => b[1].skor - a[1].skor);
    $("#riskTable tbody").innerHTML = rows.map(([k, r]) => {
      const p = r.probabilitas;
      return `<tr><td><b>${esc(r.nama)}</b></td><td class="r num">${nf(r.elevasi)} m</td>
        <td><span class="badge ${r.kelas}">${r.kelas}</span></td>
        <td><div class="stack" title="Rendah ${pct(p.Rendah)} · Sedang ${pct(p.Sedang)} · Tinggi ${pct(p.Tinggi)}">
          <i class="a" style="width:${p.Rendah * 100}%"></i><i class="b" style="width:${p.Sedang * 100}%"></i><i class="c" style="width:${p.Tinggi * 100}%"></i></div>
          <small class="num" style="color:var(--muted)">${pct(p.Rendah)} · ${pct(p.Sedang)} · ${pct(p.Tinggi)}</small></td></tr>`;
    }).join("");
  }

  function delta(v, unit, d = 1, lowerBetter = true) {
    if (Math.abs(v) < 0.05) return "";
    const good = lowerBetter ? v < 0 : v > 0;
    return `<span class="delta ${good ? "good" : "bad"}">${v > 0 ? "+" : "−"}${nf(Math.abs(v), d)}${unit}</span>`;
  }

  function routeCard(title, r, ref, best) {
    const dl = (k, u, d) => (ref ? delta(r[k] - ref[k], u, d) : "");
    return `<div class="rcard ${best ? "best" : ""}">
      <h4>${best ? "★" : "•"} ${title}</h4>
      <div class="stat">Jarak <b class="num">${nf(r.total_jarak)} km${dl("total_jarak", " km", 1)}</b></div>
      <div class="stat">Waktu tempuh <b class="num">${fmtTime(r.total_waktu)}${ref ? delta(r.total_waktu - ref.total_waktu, " mnt", 0) : ""}</b></div>
      <div class="stat">Risiko rata-rata <b class="num">${pct(r.risiko_rata)}${ref ? delta((r.risiko_rata - ref.risiko_rata) * 100, " pp", 0) : ""}</b></div>
      <div class="stat">Risiko tertinggi <span class="badge ${r.kategori_maks}">${r.kategori_maks}</span></div>
    </div>`;
  }

  function renderRoute() {
    const R = state.route, rec = R.rekomendasi, sh = R.terpendek;
    const msgBox = $("#routeMsg");
    const cls = !rec ? "warn" : rec.path.join() === (sh && sh.path.join()) ? "ok" : "";
    msgBox.innerHTML = R.pesan ? `<div class="msg ${cls}">${esc(R.pesan)}</div>` : "";

    let cmp = "";
    if (rec && sh) {
      cmp = routeCard("Rute rekomendasi (UCS)", rec, sh, true) + routeCard("Rute terpendek (pembanding)", sh, null, false);
    } else if (sh) {
      cmp = routeCard("Rute terpendek (tidak aman)", sh, null, false) +
        `<div class="rcard"><h4>⚠ Rute rekomendasi</h4><p style="margin:0;color:var(--muted)">Tidak tersedia. Semua jalur melewati ruas berisiko tinggi. Matikan opsi hindari ruas tinggi atau turunkan curah hujan.</p></div>`;
    }
    $("#cmp").innerHTML = cmp;

    const use = rec || sh;
    if (!use) { $("#pathChips").innerHTML = ""; $("#segTable tbody").innerHTML = ""; return; }
    $("#pathChips").innerHTML = use.nama_path.map((n, i, a) =>
      `<span class="st ${i === a.length - 1 ? "end" : ""}">${esc(n)}</span>${i < a.length - 1 ? '<span class="ar">→</span>' : ""}`).join("") +
      `<span style="margin-left:10px;color:var(--muted);font-size:12px">${use.simpul_dieksplorasi} simpul dieksplorasi UCS</span>`;
    $("#segTable tbody").innerHTML = use.segmen.map((g, i) =>
      `<tr><td>${i + 1}</td><td>${esc(g.ruas)}</td><td>${esc(g.dari_nama)} → ${esc(g.ke_nama)}</td>
       <td class="r num">${nf(g.jarak)} km</td><td class="r num">${fmtTime(g.waktu)}</td>
       <td><span class="badge ${g.kategori}">${g.kategori}</span></td></tr>`).join("") +
      `<tr><td></td><td colspan="2"><b>Total</b></td><td class="r num"><b>${nf(use.total_jarak)} km</b></td>
       <td class="r num"><b>${fmtTime(use.total_waktu)}</b></td><td></td></tr>`;
  }

  /* ---------- refresh utama (RM1 + RM2 + RM3) ---------- */
  function ptParams(prefix, pt) {
    if (!pt) return {};
    return pt.key ? { [prefix]: pt.key } : { [prefix + "_lat"]: pt.lat, [prefix + "_lon"]: pt.lon, [prefix + "_label"]: pt.label || "" };
  }
  function renderLive(lv) {
    const box = $("#liveBox");
    if (!state.live || !lv) {
      box.className = "livebox";
      box.innerHTML = "Mode simulasi: angka cuaca berasal dari preset/slider, bukan kondisi sebenarnya. Klik <b>Sekarang</b> untuk kembali ke data real-time.";
      return;
    }
    if (!lv.ok) {
      box.className = "livebox bad";
      box.textContent = "Tidak dapat terhubung ke sumber data real-time (cek internet). Sementara memakai angka di slider.";
      return;
    }
    const st = lv.status || {}, c = lv.cuaca, b = lv.basi || {};
    const cuaca = c
      ? `Hujan 24 jam terakhir <b>${nf(c.curah, 1)} mm</b> · kelembapan <b>${c.lembap}%</b> <span style="opacity:.75">(Open-Meteo)</span>`
      : `Data cuaca tidak tersedia (${esc(st.cuaca || "-")}); curah hujan &amp; kelembapan memakai slider.`;
    const pb = [st.gauges, st.floods, st.reports].every((s) => s === "ok")
      ? `${lv.n_gauges} pos TMA aktif · ${lv.n_floods} area banjir aktif · ${lv.n_reports} laporan warga (24 jam) <span style="opacity:.75">(PetaBencana.id)</span>`
      : `Sebagian data PetaBencana.id gagal dimuat.`;
    const catatan = [];
    if (!lv.n_gauges) catatan.push(`Tidak ada pos TMA yang aktif saat ini, tinggi air memakai acuan normal ${lv.air_normal} cm.`);
    if (b.floods) catatan.push(`${b.floods} area banjir lama (tidak diperbarui &gt; 24 jam) diabaikan.`);
    box.className = "livebox ok";
    box.innerHTML = `<b>Kondisi sekarang</b> · diperbarui ${esc(lv.waktu)} WIB<br>${cuaca}<br>${pb}` +
      (catatan.length ? `<br><span style="opacity:.8">${catatan.join(" ")}</span>` : "");
  }
  function showResolved(id, info) {
    const el = $(id); el.classList.remove("err");
    el.textContent = info && info.jarak_ke_simpul > 0.05
      ? `Dipetakan ke simpul terdekat: ${info.nama} (${nf(info.jarak_ke_simpul)} km)` : "";
  }

  async function refresh() {
    const my = ++state.seq;
    syncLabels();
    const w = weights();
    try {
      const risk = await api("risk", scn());
      if (my !== state.seq) return;
      state.risk = risk.risk; state.edges = risk.edges;
      renderKPI(risk.ringkasan); renderRiskTable(); renderLive(risk.live);
      if (!state.asal || !state.tujuan) { state.route = null; drawMap(); return; }
      try {
        const route = await api("route", { ...scn(), ...ptParams("asal", state.asal), ...ptParams("tujuan", state.tujuan),
          wj: w.wj, wt: w.wt, wr: w.wr, hindari: $("#hindari").checked ? 1 : 0 });
        if (my !== state.seq) return;
        state.route = route; renderRoute(); showResolved("#resAsal", route.asal); showResolved("#resTujuan", route.tujuan);
      } catch (e) {
        if (my !== state.seq) return;
        state.route = null; $("#routeMsg").innerHTML = `<div class="msg warn">${esc(e.message)}</div>`;
        $("#cmp").innerHTML = ""; $("#pathChips").innerHTML = ""; $("#segTable tbody").innerHTML = "";
      }
      drawMap();
    } catch (e) { toast("Gagal memuat data: " + e.message); }
  }
  const refreshSoon = debounce(refresh, 200);

  /* ---------- prediksi manual ---------- */
  async function predict() {
    const q = { curah: $("#pCurah").value, air: $("#pAir").value, lembap: $("#pLembap").value, elevasi: $("#pElev").value };
    $("#vpCurah").textContent = q.curah; $("#vpAir").textContent = q.air; $("#vpLembap").textContent = q.lembap; $("#vpElev").textContent = q.elevasi;
    try {
      const r = await api("predict", q), p = r.probabilitas;
      $("#predResult").innerHTML = `<small style="color:var(--muted)">Hasil prediksi Random Forest</small><br>
        <span class="big ${r.kelas}">Risiko ${r.kelas}</span>` +
        ["Rendah", "Sedang", "Tinggi"].map((l) =>
          `<div class="pbar"><span>${l}</span><div class="tr"><i style="width:${p[l] * 100}%;background:${COLOR[l]}"></i></div><b class="num">${pct(p[l])}</b></div>`).join("");
    } catch (e) { toast("Prediksi gagal: " + e.message); }
  }
  const predictSoon = debounce(predict, 150);

  /* ---------- evaluasi model ---------- */
  const FITUR = { curah_hujan: "Curah hujan", tinggi_air: "Tinggi air", kelembapan: "Kelembapan", elevasi: "Elevasi" };
  function renderModel(m) {
    $("#kAcc").innerHTML = `${nf(m.accuracy * 100, 1)}<em>%</em>`;
    $("#metrics").innerHTML = [["Akurasi", m.accuracy], ["Precision (macro)", m.precision], ["Recall (macro)", m.recall], ["F1-score (macro)", m.f1]]
      .map(([n, v]) => `<div class="metric"><small>${n}</small><div class="v num">${nf(v * 100, 1)}%</div></div>`).join("");
    const L = m.labels;
    $("#cm").innerHTML = `<thead><tr><th></th>${L.map((l) => `<th>${l}</th>`).join("")}</tr></thead><tbody>` +
      m.confusion.map((row, i) => {
        const tot = row.reduce((a, b) => a + b, 0) || 1;
        return `<tr><th style="text-align:right">Aktual ${L[i]}</th>` + row.map((v) => {
          const a = 0.07 + 0.88 * (v / tot);
          return `<td class="num" style="background:rgba(30,111,224,${a.toFixed(2)});color:${a > 0.5 ? "#fff" : NAVY}">${v}</td>`;
        }).join("") + "</tr>";
      }).join("") + "</tbody>";
    const max = Math.max(...m.importance.map((i) => i.nilai));
    $("#imp").innerHTML = m.importance.map((i) =>
      `<div class="imp"><span>${FITUR[i.fitur] || i.fitur}</span><div class="tr"><i style="width:${(i.nilai / max) * 100}%"></i></div><b class="num">${nf(i.nilai * 100, 1)}%</b></div>`).join("");
    $("#perClass tbody").innerHTML = m.per_class.map((c) =>
      `<tr><td><span class="badge ${c.label}">${c.label}</span></td><td class="r num">${nf(c.precision * 100, 1)}%</td><td class="r num">${nf(c.recall * 100, 1)}%</td><td class="r num">${nf(c.f1 * 100, 1)}%</td><td class="r num">${c.support}</td></tr>`).join("");
  }

  /* ---------- init ---------- */
  const markPreset = (btn) => $$("#presets .btn").forEach((b) => b.classList.toggle("on", b === btn));
  function setPreset(btn) {
    if (btn.dataset.live) { loadLive(); return; }
    state.live = false;
    const [c, a, l] = btn.dataset.p.split(",");
    $("#sCurah").value = c; $("#sAir").value = a; $("#sLembap").value = l;
    markPreset(btn);
    refresh();
  }
  /* isi slider dengan kondisi sebenarnya: cuaca Open-Meteo + pos TMA PetaBencana.id */
  async function loadLive() {
    state.live = true;
    markPreset($("#presets [data-live]"));
    try {
      const lv = await api("live");
      if (!state.live) return;
      const clamp = (v, lo, hi) => Math.min(Math.max(Math.round(v), lo), hi);
      if (lv.cuaca) { $("#sCurah").value = clamp(lv.cuaca.curah, 0, 300); $("#sLembap").value = clamp(lv.cuaca.lembap, 40, 100); }
      $("#sAir").value = clamp(lv.air_median ?? lv.air_normal, 0, 350);
    } catch (e) { toast("Data real-time belum bisa dimuat: " + e.message); }
    refresh();
  }

  async function init() {
    syncLabels();
    try {
      const [graph, model] = await Promise.all([api("graph"), api("model")]);
      state.graph = graph; state.model = model;
      $("#placeList").innerHTML = Object.values(graph.nodes).map((n) => `<option value="${esc(n.nama)}"></option>`).join("");
      const b = graph.nodes.BINUS, g = graph.nodes.KGADING;
      state.asal = { lat: b.lat, lon: b.lon, label: b.nama, key: "BINUS" };
      state.tujuan = { lat: g.lat, lon: g.lon, label: g.nama, key: "KGADING" };
      $("#inAsal").value = b.nama; $("#inTujuan").value = g.nama;
      renderModel(model);
      bindMapEvents();
    } catch (e) { toast("Gagal memuat: " + e.message); return; }
    loadLive(); predict();
    setInterval(() => { if (state.live && !document.hidden) loadLive(); }, 5 * 60 * 1000);   // perbarui tiap 5 menit
  }

  /* events */
  $$("#presets .btn").forEach((b) => b.addEventListener("click", () => setPreset(b)));
  ["#sCurah", "#sAir", "#sLembap"].forEach((s) => $(s).addEventListener("input", () => { state.live = false; markPreset(null); syncLabels(); refreshSoon(); }));
  ["#wJ", "#wT", "#wR"].forEach((s) => $(s).addEventListener("input", () => { syncLabels(); refreshSoon(); }));
  ["#pCurah", "#pAir", "#pLembap", "#pElev"].forEach((s) => $(s).addEventListener("input", predictSoon));
  /* ---- input titik bebas: nama tempat / alamat / koordinat ---- */
  const norm = (t) => t.trim().toLowerCase().replace(/\s+/g, " ");
  async function resolveText(text, resId) {
    const t = norm(text);
    if (!t) return null;
    const node = Object.entries(state.graph.nodes).find(([, n]) => norm(n.nama) === t);
    if (node) return { lat: node[1].lat, lon: node[1].lon, label: node[1].nama, key: node[0] };
    const m = t.match(/^(-?\d+(?:[.,]\d+)?)\s*[,; ]\s*(-?\d+(?:[.,]\d+)?)$/);
    if (m) return { lat: parseFloat(m[1].replace(",", ".")), lon: parseFloat(m[2].replace(",", ".")), label: `${m[1]}, ${m[2]}` };
    if (state.sugg[t]) return state.sugg[t];
    $(resId).textContent = "Mencari alamat…"; $(resId).classList.remove("err");
    const r = await api("geocode", { q: text.trim() });
    if (r.hasil && r.hasil.length) { const h = r.hasil[0]; return { lat: h.lat, lon: h.lon, label: h.nama.split(",").slice(0, 2).join(",") }; }
    throw new Error(r.error ? "Pencarian alamat tidak tersedia (perlu internet). Pilih dari daftar, ketik koordinat 'lat, lon', atau klik peta." : `Lokasi "${text}" tidak ditemukan.`);
  }
  async function commit(which) {
    const input = which === "asal" ? "#inAsal" : "#inTujuan", res = which === "asal" ? "#resAsal" : "#resTujuan";
    try {
      const pt = await resolveText($(input).value, res);
      if (!pt) return false;
      state[which] = pt; $(res).textContent = ""; return true;
    } catch (e) { $(res).textContent = e.message; $(res).classList.add("err"); return false; }
  }
  const suggest = debounce(async (input) => {
    const q = input.value.trim(); if (q.length < 3) return;
    const local = Object.values(state.graph.nodes).filter((n) => norm(n.nama).includes(norm(q)));
    let remote = [];
    if (!local.length || local.length < 3) { try { remote = (await api("geocode", { q })).hasil || []; } catch (_) {} }
    state.sugg = {};
    remote.forEach((h) => { const lab = h.nama.split(",").slice(0, 3).join(","); state.sugg[norm(lab)] = { lat: h.lat, lon: h.lon, label: lab }; });
    $("#placeList").innerHTML = Object.values(state.graph.nodes).map((n) => `<option value="${esc(n.nama)}"></option>`).join("") +
      Object.values(state.sugg).map((p) => `<option value="${esc(p.label)}"></option>`).join("");
  }, 500);
  [["#inAsal", "asal"], ["#inTujuan", "tujuan"]].forEach(([sel, which]) => {
    $(sel).addEventListener("input", (e) => suggest(e.target));
    $(sel).addEventListener("change", async () => { if (await commit(which)) refresh(); });
  });
  $("#btnGeo").addEventListener("click", () => {
    if (!navigator.geolocation) return toast("Browser tidak mendukung lokasi.");
    navigator.geolocation.getCurrentPosition((p) => {
      state.asal = { lat: p.coords.latitude, lon: p.coords.longitude, label: "Lokasi saya" };
      $("#inAsal").value = "Lokasi saya"; refresh();
    }, () => toast("Izin lokasi ditolak atau tidak tersedia."));
  });
  $("#swap").addEventListener("click", () => {
    [state.asal, state.tujuan] = [state.tujuan, state.asal];
    const a = $("#inAsal").value; $("#inAsal").value = $("#inTujuan").value; $("#inTujuan").value = a; refresh();
  });
  $("#hindari").addEventListener("change", refresh);
  $("#btnRoute").addEventListener("click", async () => { await commit("asal"); await commit("tujuan"); await refresh(); $("#rincian").scrollIntoView({ behavior: "smooth", block: "start" }); });

  /* scroll-spy navigasi */
  const links = $$("#nav a");
  const setActive = (href) => links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === href));
  let navLocked = false, unlockTimer = 0;
  function spy() {
    if (navLocked) return;
    const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
    let cur = links[0];
    if (atBottom) cur = links[links.length - 1];
    else links.forEach((a) => { const s = $(a.getAttribute("href")); if (s && s.getBoundingClientRect().top <= window.innerHeight * 0.35) cur = a; });
    setActive(cur.getAttribute("href"));
  }
  const unlock = () => { navLocked = false; clearTimeout(unlockTimer); };
  links.forEach((a) => a.addEventListener("click", () => {
    setActive(a.getAttribute("href"));
    navLocked = true; clearTimeout(unlockTimer); unlockTimer = setTimeout(unlock, 2000);   // cadangan bila scrollend tidak didukung
  }));
  window.addEventListener("scrollend", () => { if (navLocked) setTimeout(unlock, 50); });
  window.addEventListener("scroll", spy, { passive: true });
  window.addEventListener("wheel", unlock, { passive: true });
  window.addEventListener("touchstart", unlock, { passive: true });
  spy();

  init();
})();

</script>
</body>
</html>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    if not os.environ.get("COLAB_RELEASE_TAG") and not os.environ.get("PORT"):
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    print(f"WayGo berjalan di http://{host}:{port}  (tekan Ctrl+C untuk berhenti)")
    app.run(debug=False, host=host, port=port)
