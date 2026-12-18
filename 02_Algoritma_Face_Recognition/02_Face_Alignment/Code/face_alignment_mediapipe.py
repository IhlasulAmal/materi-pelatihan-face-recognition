"""
face_alignment_mediapipe.py
=============================
Modul 2B - Face Alignment | Praktikum Ekstraksi Landmark & Alignment dengan MediaPipe

Skrip ini mendemonstrasikan:
1. Deteksi wajah + ekstraksi landmark menggunakan MediaPipe Face Mesh (468 titik 3D).
2. Mengambil beberapa titik kunci (mata kiri, mata kanan) untuk keperluan alignment.
3. Normalisasi wajah (rotate & scale) dan menyimpan hasilnya, mirip pendekatan pada
   face_alignment_dlib.py namun dengan sumber landmark yang berbeda.

Cara pakai:
    python face_alignment_mediapipe.py --image sample.jpg
    python face_alignment_mediapipe.py --image sample.jpg --align
"""

import argparse
import sys

import cv2
import mediapipe as mp
import numpy as np

# Indeks titik landmark kunci pada skema 468 titik MediaPipe Face Mesh.
# Titik-titik ini dipilih sebagai representasi pusat mata kiri & kanan.
INDEKS_MATA_KIRI = [33, 133, 159, 145]
INDEKS_MATA_KANAN = [362, 263, 386, 374]


def muat_face_mesh():
    """Memuat model MediaPipe Face Mesh untuk mode gambar statis (static_image_mode=True).

    Catatan: dengan refine_landmarks=True, MediaPipe menambahkan 10 titik
    khusus iris sehingga total menjadi 478 titik (bukan 468 seperti pada
    mode dasar). Indeks 0-467 tetap sama, jadi indeks mata di atas valid.
    """
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=5,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    return face_mesh, mp_face_mesh


def landmark_ke_koordinat_piksel(landmarks, lebar, tinggi):
    """Mengubah landmark ternormalisasi (0-1) MediaPipe menjadi koordinat piksel (x, y)."""
    koordinat = np.zeros((len(landmarks), 2), dtype=float)
    for i, lm in enumerate(landmarks):
        koordinat[i] = (lm.x * lebar, lm.y * tinggi)
    return koordinat


def gambar_face_mesh(frame, koordinat):
    """Menggambar seluruh titik face mesh sebagai titik-titik kecil pada gambar."""
    for (x, y) in koordinat:
        cv2.circle(frame, (int(x), int(y)), 1, (0, 180, 255), -1)
    return frame


def hitung_pusat_mata(koordinat):
    """Menghitung titik tengah mata kiri & kanan dari titik kunci MediaPipe Face Mesh."""
    mata_kiri = koordinat[INDEKS_MATA_KIRI].mean(axis=0)
    mata_kanan = koordinat[INDEKS_MATA_KANAN].mean(axis=0)
    return mata_kiri, mata_kanan


def align_wajah(frame, koordinat, ukuran_output=256):
    """
    Menormalisasi wajah berdasarkan posisi mata (sama prinsipnya dengan versi dlib):
    hitung sudut rotasi & skala dari posisi mata, lalu terapkan transformasi affine.
    """
    mata_kiri, mata_kanan = hitung_pusat_mata(koordinat)

    dy = mata_kanan[1] - mata_kiri[1]
    dx = mata_kanan[0] - mata_kiri[0]
    sudut = np.degrees(np.arctan2(dy, dx))

    jarak_mata_saat_ini = np.sqrt((dx ** 2) + (dy ** 2))
    jarak_mata_target = 0.35 * ukuran_output
    skala = jarak_mata_target / (jarak_mata_saat_ini + 1e-6)

    pusat_mata = ((mata_kiri[0] + mata_kanan[0]) / 2, (mata_kiri[1] + mata_kanan[1]) / 2)

    matriks_rotasi = cv2.getRotationMatrix2D(pusat_mata, sudut, skala)

    tx = ukuran_output * 0.5
    ty = ukuran_output * 0.35
    matriks_rotasi[0, 2] += (tx - pusat_mata[0])
    matriks_rotasi[1, 2] += (ty - pusat_mata[1])

    wajah_align = cv2.warpAffine(
        frame, matriks_rotasi, (ukuran_output, ukuran_output), flags=cv2.INTER_CUBIC
    )
    return wajah_align, sudut


def main():
    parser = argparse.ArgumentParser(description="Ekstraksi landmark & alignment wajah menggunakan MediaPipe Face Mesh.")
    parser.add_argument("--image", type=str, required=True, help="Path ke file gambar wajah.")
    parser.add_argument("--align", action="store_true", help="Jalankan normalisasi (rotate/scale) wajah.")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Error: Tidak dapat membaca gambar dari '{args.image}'")
        sys.exit(1)

    tinggi, lebar = frame.shape[:2]
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_mesh, mp_face_mesh = muat_face_mesh()
    hasil = face_mesh.process(frame_rgb)

    if not hasil.multi_face_landmarks:
        print("Tidak ada wajah yang terdeteksi pada gambar ini.")
        sys.exit(0)

    print(f"Jumlah wajah terdeteksi: {len(hasil.multi_face_landmarks)}")

    frame_tampil = frame.copy()

    for i, wajah_landmarks in enumerate(hasil.multi_face_landmarks, start=1):
        koordinat = landmark_ke_koordinat_piksel(wajah_landmarks.landmark, lebar, tinggi)
        frame_tampil = gambar_face_mesh(frame_tampil, koordinat)

        if args.align:
            wajah_align, sudut = align_wajah(frame, koordinat)
            print(f"  Wajah #{i}: sudut kemiringan = {sudut:.2f} derajat")

            output_path = f"aligned_output_mp_{i}.jpg" if len(hasil.multi_face_landmarks) > 1 else "aligned_output_mp.jpg"
            cv2.imwrite(output_path, wajah_align)
            print(f"  Hasil alignment disimpan ke: {output_path}")

    cv2.imshow("Face Mesh - MediaPipe (tekan sembarang tombol untuk keluar)", frame_tampil)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    face_mesh.close()


if __name__ == "__main__":
    main()
