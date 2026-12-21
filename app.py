"""
WayGo - Dashboard Prediksi Banjir & Optimasi Rute Berbasis AI
Kelompok 7 - Artificial Intelligence - BINUS University (LC01)

Jalankan:
    pip install -r requirements.txt
    python app.py
Lalu buka http://127.0.0.1:5000
"""
import json
import time
import urllib.parse
import urllib.request

from flask import Flask, jsonify, render_template, request

import live
from data import EDGES, LABELS, NODES, haversine_km
from flood_model import FloodModel
from routing import GRAPH, _bangun_hasil, edge_info, ucs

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
    """Prediksi Random Forest; bila ?live=1, dipadukan dengan data real-time PetaBencana.id."""
    if request.args.get("live", "0") != "1":
        return flood.predict_all_nodes(curah, air, lembap), None
    lv = live.get_live()
    risk = flood.predict_all_nodes(curah, air, lembap, air_override=live.gauge_override(lv))
    if lv["ok"]:
        risk = live.enrich(risk, lv)
    return risk, live.summary(lv)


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
    return render_template("index.html")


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
    return jsonify(live.summary(live.get_live()))


@app.route("/api/live/raw")
def api_live_raw():
    """Debug: contoh properti asli dari tiap sumber, untuk memeriksa nama field."""
    out = {}
    for nama, url in (("gauges", live.URL_GAUGES), ("floods", live.URL_FLOODS), ("reports", live.URL_REPORTS)):
        try:
            feats = live._features(live._get(url))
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
        req = urllib.request.Request(url, headers={"User-Agent": live.UA})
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


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    print(f"WayGo berjalan di http://{host}:{port}  (tekan Ctrl+C untuk berhenti)")
    app.run(debug=False, host=host, port=port)
