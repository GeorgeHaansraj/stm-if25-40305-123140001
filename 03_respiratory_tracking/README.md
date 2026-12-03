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

Buffer grafik dibatasi untuk menjaga penggunaan memori, dan pertukaran data antara callback `streamlit-webrtc` dan antarmuka dilindungi lock. Estimasi BPM memakai puncak dari P2, dengan rentang awal 6–42 BPM dan minimal tiga interval antarpuncak yang valid. Filter P2 mengecualikan 10 detik di setiap ujung segmen; pengumpulan sekitar 60 detik kontinu membantu menyediakan tiga interval pada batas 6 BPM setelah efek tepi filter. Estimasi ditahan bila variasi interval terlalu besar. Nilai ini bersifat eksperimental, bukan pengukuran klinis.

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

Hasil tersebut mengukur kestabilan dan kandungan frekuensi sinyal tracking, bukan ground truth napas. Dashboard kini menampilkan estimasi BPM berbasis puncak P2 ketika kualitas sinyal mencukupi, tetapi angka tersebut belum divalidasi terhadap ground truth pernapasan dan tidak dianggap sebagai laju napas terverifikasi.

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