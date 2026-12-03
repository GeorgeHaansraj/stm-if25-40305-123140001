# Respiratory Shoulder Tracking

Aplikasi Streamlit untuk melacak gerakan bahu dari webcam menggunakan Lucas-Kanade Optical Flow (Metode A) atau MediaPipe Pose Landmarker (Metode B). Dashboard menampilkan video ber-overlay, grafik P0/P1/P2, status pengumpulan data, dan estimasi laju pernapasan setelah sinyal cukup panjang dan stabil. Sampel sinyal direkam otomatis ke CSV dengan kolom `timestamp_seconds,signal`.

## Menjalankan aplikasi

Jalankan dari folder proyek:

```powershell
streamlit run app.py
```

Pilih metode di halaman aplikasi, izinkan akses kamera, lalu mulai streaming. Hentikan streaming untuk mengakhiri sesi. Tombol reset membersihkan buffer live pada sesi pengguna saat ini tanpa menghapus CSV. CSV ditulis per frame, termasuk baris dengan `signal` kosong ketika tracking tidak valid:

- Metode A: `recordings/classic/rekaman_webcam.csv`
- Metode B: `recordings/pose/rekaman_webcam.csv`

File dipisahkan per metode agar sinyal perpindahan piksel Metode A tidak tercampur dengan sinyal ternormalisasi Metode B. Sesi baru ditambahkan ke file metode yang sama.

Buffer grafik dibatasi untuk menjaga penggunaan memori, dan pertukaran data antara callback `streamlit-webrtc` dan antarmuka dilindungi lock. Estimasi laju napas memakai puncak dari P2, dengan rentang awal 6–42 napas/menit dan minimal tiga interval antarpuncak yang valid. Filter P2 mengecualikan 10 detik di setiap ujung segmen; pengumpulan sekitar 60 detik kontinu membantu menyediakan tiga interval pada batas 6 napas/menit setelah efek tepi filter. Estimasi ditahan bila variasi interval terlalu besar. Nilai ini bersifat eksperimental, bukan pengukuran klinis.

## Preprocessing sinyal

`src/signal_processing.py` menyediakan `preprocess_signal(timestamps_seconds, signal)`. Timestamp harus dalam detik. Data dengan nilai kosong/tidak valid diabaikan; pengamatan diresampling ke grid seragam dengan sample rate paling tinggi 10 Hz dan tidak melebihi median sample rate masukan. Gap lebih dari 0,5 detik dipertahankan sebagai gap, bukan diisi dengan interpolasi.

Konfigurasi perbandingan:

- **P0** — sinyal mentah yang diresampling.
- **P1** — detrending linear dan moving average 0,5 detik.
- **P2** — detrending linear, Butterworth band-pass orde 2 pada 0,1–0,7 Hz dengan `sosfiltfilt`, lalu moving average ringan 0,3 detik.

P2 membutuhkan segmen kontinu yang cukup panjang. Satu periode pada batas bawah 0,1 Hz adalah 10 detik; sampel dalam 10 detik pertama dan terakhir setiap segmen P2 ditandai `NaN` karena efek tepi filter. Segmen terlalu pendek atau sample rate yang tidak memenuhi Nyquist tidak menghasilkan P2.

## Hasil aktual — rekaman webcam Metode B

Grafik berikut dibuat dari `recordings/pose/rekaman_webcam.csv`, bukan sinyal ilustrasi:

![Perbandingan preprocessing P0, P1, dan P2 dari rekaman webcam aktual Metode B](img/preprocessing_comparison.png)

Rekaman berisi 1.084 baris dengan 1.084 sinyal valid. Durasi timestamp keseluruhan adalah 165,53 detik dengan median sample rate 7,872 Hz. Terdapat dua segmen kontinu (29,07 detik dan 98,26 detik); gap di antaranya tidak dijembatani. Segmen pertama terlalu pendek untuk P2. Setelah edge mask, 616 sampel (78,13 detik) dari segmen kedua dapat dibandingkan pada ketiga konfigurasi.

| Konfigurasi | RMS perubahan antar-sampel | Rasio daya luar/dalam passband | Puncak spektrum 0,1–0,7 Hz |
|---|---:|---:|---:|
| P0 | 0,00215675 | 0,3393 | 0,2152 Hz |
| P1 | 0,00129630 | 0,2846 | 0,2152 Hz |
| P2 | 0,00120976 | 0,0667 | 0,2152 Hz |

RMS perubahan antar-sampel dihitung pada 616 sampel valid yang sama: turun 39,9% pada P1 dan 43,9% pada P2 dibanding P0. Rasio daya luar/dalam passband dihitung dengan Welch pada rentang 0,1–0,7 Hz; P2 menurunkannya sekitar 80,3% dibanding P0, sementara puncak spektrum dalam passband tetap di 0,2152 Hz. Ini menunjukkan variasi cepat berkurang tanpa menghilangkan komponen periodik dominan pada rekaman ini.

Hasil tersebut mengukur kestabilan dan kandungan frekuensi sinyal tracking, bukan ground truth napas. Dashboard kini menampilkan estimasi napas/menit berbasis puncak P2 ketika kualitas sinyal mencukupi, tetapi angka tersebut belum divalidasi terhadap ground truth pernapasan dan tidak dianggap sebagai laju napas terverifikasi.

Untuk membuat grafik ulang:

```python
from src.signal_processing import plot_preprocessing_comparison, preprocess_signal

result = preprocess_signal(timestamps_seconds, signal_values)
plot_preprocessing_comparison(
    result,
    "img/preprocessing_comparison.png",
    title="Method B — actual webcam recording (P0 / P1 / P2)",
)
```

## Validasi estimasi dan ketahanan

### Akurasi terhadap hitungan manual

Hitung satu siklus setiap kali dada/bahu menyelesaikan satu gerakan napas selama 60 detik. Lakukan beberapa ulangan pada kondisi pelan, normal, dan relatif cepat yang nyaman; untuk setiap ulangan, catat hitungan manual dan hasil aplikasi Metode A serta Metode B pada interval yang sama. Rekaman yang tersedia saat ini hanya mencakup Metode B dan tidak diberi label kondisi atau hitungan manual. Karena itu error absolut dan MAE terhadap manusia belum dapat dihitung, dan tabel ini sengaja tidak diisi dengan angka perkiraan.

| Kondisi | Manual (napas/menit) | LK | Error LK | Pose | Error Pose |
|---|---:|---:|---:|---:|---:|
| Pelan | Belum diukur | Belum direkam | N/A | Belum direkam | N/A |
| Normal | Belum diukur | Belum direkam | N/A | Belum direkam | N/A |
| Relatif cepat | Belum diukur | Belum direkam | N/A | Belum direkam | N/A |

`Error = |RR_aplikasi - RR_manual|`; hitung MAE dari semua ulangan yang memiliki pasangan manual dan aplikasi. Jangan mencampurkan percobaan atau durasi yang berbeda.

### Perbandingan preprocessing pada rekaman yang tersedia

Estimasi berikut dihitung dari satu rekaman Metode B yang sudah ada (1.084 sampel, dua segmen kontinu). Kondisi napas dan hitungan manualnya tidak diketahui, jadi angka RR di bawah adalah kandidat sinyal, bukan akurasi terhadap manusia.

| Metode | Sinyal | Hasil RR (napas/menit) | Error terhadap manual |
|---|---|---:|---:|
| LK | P0 raw | Belum stabil; estimasi ditahan | N/A |
| LK | P1 detrend + smoothing | Tidak ada rekaman Metode A | N/A |
| LK | P2 detrend + band-pass | Tidak ada rekaman Metode A | N/A |
| Pose | P0 raw | Tidak stabil; variabilitas interval 0,441 | N/A |
| Pose | P1 detrend + smoothing | 13,95 | N/A |
| Pose | P2 detrend + band-pass | 14,11 | N/A |

Pada rekaman Pose ini, P2 lebih stabil daripada P0 dan sedikit lebih stabil daripada P1 menurut variabilitas interval antarpuncak (P0 ditahan, P1 0,151, P2 0,116). Ini belum membuktikan P2 paling akurat terhadap laju napas sebenarnya karena tidak ada referensi manual.

### Ketahanan timestamp/FPS

Tes otomatis memberi sinyal sinus buatan dengan timestamp yang diberi jitter, lalu menjalankan resampling, preprocessing, dan estimasi yang sama. Ini memverifikasi jalur hitung pada FPS rendah; ini **bukan** tes kamera, pencahayaan, tubuh, ataupun pernapasan manusia.

| FPS simulasi | Target buatan | Hasil estimasi | Error algoritme |
|---:|---:|---:|---:|
| 10 | 12 | 12,00 | <0,001 |
| 10 | 24 | 24,00 | <0,001 |
| 10 | 36 | 36,00 | <0,001 |
| 15 | 12 | 12,00 | <0,001 |
| 15 | 24 | 24,00 | <0,001 |
| 15 | 36 | 36,00 | 0,002 |

Error simulasi di atas membandingkan hasil kode dengan frekuensi sinyal buatan yang diketahui; jangan menyamakannya dengan MAE pada orang. Gap timestamp panjang diperlakukan sebagai segmen baru, bukan napas berkelanjutan.
MAE pada enam pasangan simulasi adalah 0,000586 napas/menit (maksimum 0,002305 napas/menit); angka ini hanya mengukur galat algoritme pada sinyal sintetis.

| Skenario webcam | Status |
|---|---|
| Cahaya terang/redup | Belum diuji pada webcam fisik |
| Posisi lebih jauh | Belum diuji pada webcam fisik |
| Orang berbeda | Belum diuji |
| Gerakan badan kecil | Belum diuji pada webcam fisik |
| FPS fisik 10–15 | Belum diuji; baru diuji dengan timestamp simulasi |

Jalankan tes otomatis dengan:

```powershell
python -m unittest discover -s tests -v
```