"""
face_alignment_dlib.py
========================
Modul 2B - Face Alignment | Praktikum Ekstraksi Landmark & Alignment dengan dlib

Skrip ini mendemonstrasikan:
1. Deteksi wajah + ekstraksi 68 titik landmark menggunakan dlib.
2. Normalisasi wajah (rotate & scale) berdasarkan posisi mata kiri-kanan,
   lalu menyimpan hasil wajah yang sudah di-align.

Catatan: perlu file model 'shape_predictor_68_face_landmarks.dat' yang
diunduh terpisah dari situs resmi dlib (dlib.net) dan diletakkan pada
folder yang sama dengan skrip ini.

Cara pakai:
    python face_alignment_dlib.py --image sample.jpg
    python face_alignment_dlib.py --image sample.jpg --align
"""

import argparse
import os
import sys

import cv2
import dlib
import numpy as np

MODEL_LANDMARK = "shape_predictor_68_face_landmarks.dat"

# Indeks titik landmark untuk mata kiri dan mata kanan pada skema 68 titik dlib
# (indeks landmark dlib dimulai dari 0; mata kiri = 36-41, mata kanan = 42-47)
INDEKS_MATA_KIRI = list(range(36, 42))
INDEKS_MATA_KANAN = list(range(42, 48))


def muat_detektor_dan_predictor():
    """Memuat detektor wajah HOG+SVM bawaan dlib serta predictor 68 landmark."""
    detektor_wajah = dlib.get_frontal_face_detector()

    if not os.path.exists(MODEL_LANDMARK):
        print(f"Error: File model '{MODEL_LANDMARK}' tidak ditemukan di folder ini.")
        print("Unduh dari http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        print("lalu ekstrak file .bz2 tersebut (hasilnya berupa file .dat)")
        print("dan letakkan di folder yang sama dengan skrip ini.")
        sys.exit(1)

    try:
        predictor_landmark = dlib.shape_predictor(MODEL_LANDMARK)
    except RuntimeError as exc:
        # Umumnya terjadi bila file .dat masih terkompresi (.bz2) atau korup
        print(f"Error: Gagal memuat model '{MODEL_LANDMARK}': {exc}")
        print("Pastikan file .bz2 sudah diekstrak menjadi file .dat yang utuh.")
        sys.exit(1)

    return detektor_wajah, predictor_landmark


def shape_ke_koordinat(shape):
    """Mengubah objek dlib 'full_object_detection' menjadi array numpy (68, 2)."""
    koordinat = np.zeros((68, 2), dtype=int)
    for i in range(68):
        koordinat[i] = (shape.part(i).x, shape.part(i).y)
    return koordinat


def gambar_landmark(frame, koordinat):
    """Menggambar 68 titik landmark sebagai lingkaran kecil pada gambar."""
    for (x, y) in koordinat:
        cv2.circle(frame, (x, y), 2, (0, 200, 0), -1)
    return frame


def hitung_pusat_mata(koordinat):
    """Menghitung titik tengah (centroid) mata kiri dan mata kanan dari 68 landmark."""
    mata_kiri = koordinat[INDEKS_MATA_KIRI].mean(axis=0)
    mata_kanan = koordinat[INDEKS_MATA_KANAN].mean(axis=0)
    return mata_kiri, mata_kanan


def align_wajah(frame, koordinat, ukuran_output=256):
    """
    Menormalisasi (align) wajah berdasarkan posisi mata:
    1. Hitung sudut kemiringan garis yang menghubungkan mata kiri & kanan.
    2. Hitung skala agar jarak antar-mata konsisten dengan ukuran output.
    3. Terapkan transformasi affine (rotate + scale + translate) sekaligus.
    """
    mata_kiri, mata_kanan = hitung_pusat_mata(koordinat)

    # 1) Hitung sudut rotasi dari selisih posisi mata (dalam derajat)
    dy = mata_kanan[1] - mata_kiri[1]
    dx = mata_kanan[0] - mata_kiri[0]
    sudut = np.degrees(np.arctan2(dy, dx))

    # 2) Hitung skala agar jarak mata konsisten menjadi proporsi tertentu dari ukuran_output
    jarak_mata_saat_ini = np.sqrt((dx ** 2) + (dy ** 2))
    jarak_mata_target = 0.35 * ukuran_output  # mata diposisikan mengisi ~35% lebar output
    skala = jarak_mata_target / (jarak_mata_saat_ini + 1e-6)

    # Titik tengah antara kedua mata sebagai pusat rotasi
    pusat_mata = ((mata_kiri[0] + mata_kanan[0]) // 2, (mata_kiri[1] + mata_kanan[1]) // 2)

    # 3) Bangun matriks transformasi affine (rotasi + skala) menggunakan OpenCV
    matriks_rotasi = cv2.getRotationMatrix2D(tuple(map(float, pusat_mata)), sudut, skala)

    # Geser (translate) agar titik tengah mata berada pada posisi standar di output
    tx = ukuran_output * 0.5
    ty = ukuran_output * 0.35
    matriks_rotasi[0, 2] += (tx - pusat_mata[0])
    matriks_rotasi[1, 2] += (ty - pusat_mata[1])

    # Terapkan transformasi affine ke seluruh gambar sekaligus
    wajah_align = cv2.warpAffine(
        frame, matriks_rotasi, (ukuran_output, ukuran_output), flags=cv2.INTER_CUBIC
    )
    return wajah_align, sudut


def main():
    parser = argparse.ArgumentParser(description="Ekstraksi landmark & alignment wajah menggunakan dlib.")
    parser.add_argument("--image", type=str, required=True, help="Path ke file gambar wajah.")
    parser.add_argument("--align", action="store_true", help="Jalankan normalisasi (rotate/scale) wajah.")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Error: Tidak dapat membaca gambar dari '{args.image}'")
        sys.exit(1)

    detektor_wajah, predictor_landmark = muat_detektor_dan_predictor()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    daftar_wajah = detektor_wajah(gray, 1)  # angka 1 = upsample sekali agar wajah kecil lebih mudah terdeteksi

    if len(daftar_wajah) == 0:
        print("Tidak ada wajah yang terdeteksi pada gambar ini.")
        sys.exit(0)

    print(f"Jumlah wajah terdeteksi: {len(daftar_wajah)}")

    frame_tampil = frame.copy()

    for i, rect_wajah in enumerate(daftar_wajah, start=1):
        # Prediksi 68 titik landmark untuk wajah ke-i
        shape = predictor_landmark(gray, rect_wajah)
        koordinat = shape_ke_koordinat(shape)

        frame_tampil = gambar_landmark(frame_tampil, koordinat)

        if args.align:
            wajah_align, sudut = align_wajah(frame, koordinat)
            print(f"  Wajah #{i}: sudut kemiringan = {sudut:.2f} derajat")

            output_path = f"aligned_output_{i}.jpg" if len(daftar_wajah) > 1 else "aligned_output.jpg"
            cv2.imwrite(output_path, wajah_align)
            print(f"  Hasil alignment disimpan ke: {output_path}")

    cv2.imshow("68 Titik Landmark - dlib (tekan sembarang tombol untuk keluar)", frame_tampil)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
