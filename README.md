# WayGo - Dashboard Prediksi Banjir & Optimasi Rute (Kelompok 7, LC01)

Menjawab 3 rumusan masalah proposal (semuanya ada di `waygo.py`, cari dengan Ctrl+F):
1. Random Forest untuk prediksi risiko banjir (rendah / sedang / tinggi)  -> bagian `2. MODEL`
2. Uniform Cost Search untuk rute (jarak + waktu + risiko banjir)         -> bagian `3. RUTE`
3. Prototipe website terintegrasi (peta risiko + rute rekomendasi)        -> bagian `5. SERVER` dan `6. TAMPILAN`

## Isi repo
| File | Fungsi |
|---|---|
| `waygo.py` | Seluruh aplikasi: data, model, rute, data real-time, server Flask, tampilan |
| `static/logo.png` | Logo (dibaca oleh `waygo.py`) |
| `WayGo_Colab.ipynb` | Menjalankan WayGo di Google Colab |
| `requirements.txt` | Library yang dibutuhkan |

## Menjalankan di Google Colab
Buka `WayGo_Colab.ipynb` di Colab (File > Open notebook > GitHub, tempel URL repo ini), lalu
Runtime > Run all. Klik link yang muncul di sel terakhir untuk membuka website.

## Menjalankan di komputer sendiri
    pip install -r requirements.txt
    python waygo.py
Browser terbuka otomatis di http://127.0.0.1:5000. Biarkan terminal tetap terbuka selama website dipakai.

## Catatan
- Data latih Random Forest adalah SIMULASI (`generate_training_data()` di bagian `1. DATA`). Ganti dengan data
  BNPB/BMKG bila tersedia (kolom: curah_hujan, tinggi_air, kelembapan, elevasi, risiko).
- Graf jalan = 20 lokasi Jakarta yang disederhanakan; tambah di `NODES` dan `EDGES` pada bagian `1. DATA`.
- Font Poppins dimuat dari Google Fonts (butuh internet); tanpa internet otomatis memakai font sistem.

## Data real-time
Dashboard langsung memakai kondisi sekarang (tombol "Sekarang", perlu internet) dan memperbaruinya tiap 5 menit:
- Cuaca Jakarta dari Open-Meteo: curah hujan 24 jam terakhir dan kelembapan saat ini.
- PetaBencana.id: pos duga air (floodgauges), area banjir (floods), laporan warga (reports).
  Data yang tidak diperbarui lebih dari 24 jam diabaikan.
Bila tidak ada pos TMA yang aktif, tinggi air memakai acuan normal 60 cm. Tombol Cerah/Hujan/Ekstrem atau menggeser
slider = mode simulasi. Data real-time tidak dipakai untuk melatih Random Forest (bukan data historis berlabel).
Cek nama field asli di `/api/live/raw` bila hasilnya aneh.

## Titik awal & tujuan
Ketik nama tempat/alamat (dicari lewat OpenStreetMap), koordinat "lat, lon", pilih dari daftar, atau klik peta.
Titik dipetakan ke simpul graf terdekat (maks. 4 km).
