"""
Rumusan Masalah 2 - Optimasi rute dengan Uniform Cost Search (UCS)
Tahapan (sesuai proposal C.2.1):
 1. Representasi jalan sebagai graf   2. Titik awal & tujuan
 3. Biaya perjalanan                  4. Pencarian UCS (priority queue)
 5. Pemilihan rute terbaik            6. Visualisasi (di frontend)

Fungsi biaya sisi (semua >= 0 supaya UCS valid):
    biaya = w_jarak * jarak_km + w_waktu * waktu_menit + w_risiko * (skor_risiko * 10)
"""
import heapq

from data import NODES, build_graph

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
