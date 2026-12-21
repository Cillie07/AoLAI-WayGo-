"""
Data real-time PetaBencana.id (Jakarta, admin=ID-JK)
====================================================
Tiga sumber yang dipakai (URL sesuai yang diberikan kelompok):
  1. Pos pantau tinggi muka air : https://data.petabencana.id/floodgauges?admin=ID-JK
  2. Area banjir aktif          : https://data.petabencana.id/floods?admin=ID-JK&minimum_state=1
  3. Laporan urun daya          : https://api.petabencana.id/reports
  

PENTING: ini data KONDISI SAAT INI, bukan dataset historis berlabel. Jadi tidak dipakai untuk melatih
Random Forest, tetapi untuk (a) mengganti 'tinggi air' dengan hasil pos pantau terdekat dan
(b) mengonfirmasi/menaikkan risiko di lokasi yang benar-benar dilaporkan banjir.
Jika internet / API tidak tersedia, dashboard otomatis kembali ke simulasi.

Format respons diparse secara toleran (TopoJSON atau GeoJSON). Periksa nama field asli lewat
endpoint /api/live/raw bila hasilnya tidak sesuai harapan.
"""
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone

from data import NODES, haversine_km

UA = "WayGo-Student-Project/1.0 (BINUS University AI course)"
URL_GAUGES = "https://data.petabencana.id/floodgauges?admin=ID-JK"
URL_FLOODS = "https://data.petabencana.id/floods?admin=ID-JK&minimum_state=1"
URL_REPORTS = "https://api.petabencana.id/reports"
TTL = 300                      # cache 5 menit
_cache = {}

GAUGE_RADIUS_KM = 6.0          # pos pantau dianggap mewakili simpul dalam radius ini
REPORT_RADIUS_KM = 1.5
REPORT_MAX_AGE_H = 24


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
def _num(v):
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
        v = _num(last.get(k))
        if v is not None and v >= 0:
            return v, last.get("measuredatetime")
    return None, last.get("measuredatetime")


def fetch_live():
    """Ambil ketiga sumber. Tiap sumber gagal sendiri-sendiri tanpa menjatuhkan yang lain."""
    out = {"ok": False, "status": {}, "gauges": [], "floods": [], "reports": [],
           "waktu": datetime.now().strftime("%H:%M")}

    try:
        for f in _features(_get(URL_GAUGES)):
            g = f.get("geometry") or {}
            if g.get("type") != "Point":
                continue
            p = f.get("properties") or {}
            h, t = _gauge_height(p)
            if h is None:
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
                st = _num((f.get("properties") or {}).get("state")) or 1
                out["floods"].append(dict(geom=g, state=int(st),
                                          area=(f["properties"] or {}).get("area_id")))
        out["status"]["floods"] = "ok"
    except Exception as e:
        out["status"]["floods"] = f"gagal: {e}"

    try:
        batas = datetime.now(timezone.utc) - timedelta(hours=REPORT_MAX_AGE_H)
        for f in _features(_get(URL_REPORTS)):
            g = f.get("geometry") or {}
            p = f.get("properties") or {}
            if g.get("type") != "Point":
                continue
            rd = p.get("report_data") or {}
            depth = _num(rd.get("flood_depth"))
            if depth is None:
                continue
            ts = p.get("created_at")
            try:
                if ts and datetime.fromisoformat(str(ts).replace("Z", "+00:00")) < batas:
                    continue
            except ValueError:
                pass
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
                "reports": [], "waktu": datetime.now().strftime("%H:%M")}


def summary(lv):
    return dict(ok=lv["ok"], waktu=lv["waktu"], status=lv["status"],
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
