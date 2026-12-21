"""
Data WayGo
==========
Berisi:
1. Jaringan jalan (graf) wilayah Jakarta yang disederhanakan -> simpul (node) & sisi (edge)
2. Pembangkit dataset historis banjir SINTETIS untuk melatih Random Forest

CATATAN PENTING
---------------
Dataset di sini adalah data SIMULASI untuk keperluan prototipe. Untuk penelitian
yang sebenarnya, ganti fungsi `generate_training_data()` dengan data historis asli
(mis. dari Geoportal BNPB https://gis.bnpb.go.id/ atau BMKG) dengan kolom yang sama:
curah_hujan, tinggi_air, kelembapan, elevasi, risiko.
"""
import math
import numpy as np
import pandas as pd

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
