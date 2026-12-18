"""
=============================================================================
 Modul 1 - Pengenalan Face Recognition
 Praktikum: Pengolahan Citra Dasar dengan OpenCV
=============================================================================

Script ini mendemonstrasikan operasi-operasi dasar pengolahan citra yang
menjadi fondasi sebelum masuk ke deteksi & pengenalan wajah, yaitu:

    1. Membaca gambar dari file (cv2.imread)
    2. Konversi ruang warna: BGR -> RGB dan BGR -> Grayscale (cv2.cvtColor)
    3. Resize / mengubah ukuran gambar (cv2.resize)
    4. Menggambar bounding box (kotak pembatas) secara manual (cv2.rectangle)
    5. Menyimpan seluruh hasil ke folder "output/" (cv2.imwrite)

Cara menjalankan:
    1. Pastikan library pada requirements.txt sudah terinstal
       (lihat bab Persiapan Environment pada buku modul, atau jalankan:
        pip install -r requirements.txt  — atau cukup: uv run pengolahan_citra_dasar.py)
    2. Letakkan sebuah foto wajah pada folder yang sama dengan script ini,
       lalu beri nama "sample.jpg" (atau ubah nilai NAMA_FILE_GAMBAR di bawah).
    3. Jalankan: python pengolahan_citra_dasar.py
    4. Cek folder "output/" untuk melihat hasilnya.

Catatan:
    Jika file gambar "sample.jpg" tidak ditemukan, script akan otomatis
    membuat gambar contoh (dummy) sederhana agar tetap bisa dijalankan
    dan dipelajari alurnya tanpa perlu menyiapkan foto terlebih dahulu.
=============================================================================
"""

import os

import cv2
import numpy as np

# -----------------------------------------------------------------------
# KONFIGURASI
# -----------------------------------------------------------------------
NAMA_FILE_GAMBAR = "sample.jpg"      # Ganti sesuai nama file foto kamu
FOLDER_OUTPUT = "output"             # Folder untuk menyimpan seluruh hasil
UKURAN_RESIZE = (224, 224)           # (lebar, tinggi) target resize


def siapkan_folder_output(folder: str) -> None:
    """Membuat folder output jika belum ada."""
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"[INFO] Folder '{folder}/' berhasil dibuat.")


def buat_gambar_contoh(path_simpan: str) -> None:
    """
    Membuat gambar contoh (dummy) sederhana berupa kanvas warna solid
    dengan sebuah lingkaran (merepresentasikan 'wajah').

    Fungsi ini hanya dipanggil sebagai fallback apabila peserta belum
    menyiapkan foto asli, supaya praktikum tetap bisa dijalankan.
    """
    print("[INFO] File gambar tidak ditemukan, membuat gambar contoh (dummy)...")
    tinggi, lebar = 480, 640
    # Kanvas dengan warna latar (format BGR, karena OpenCV memakai urutan BGR)
    kanvas = np.full((tinggi, lebar, 3), (235, 220, 200), dtype=np.uint8)

    # Gambar lingkaran sederhana sebagai representasi "wajah"
    pusat = (lebar // 2, tinggi // 2)
    cv2.circle(kanvas, pusat, 120, (160, 190, 245), thickness=-1)   # wajah
    cv2.circle(kanvas, (pusat[0] - 40, pusat[1] - 20), 12, (60, 60, 60), -1)  # mata kiri
    cv2.circle(kanvas, (pusat[0] + 40, pusat[1] - 20), 12, (60, 60, 60), -1)  # mata kanan
    cv2.ellipse(kanvas, (pusat[0], pusat[1] + 40), (50, 25), 0, 0, 180, (60, 60, 60), 4)  # senyum

    cv2.imwrite(path_simpan, kanvas)
    print(f"[INFO] Gambar contoh disimpan sebagai '{path_simpan}'.")


def langkah_1_baca_gambar(path_gambar: str):
    """
    LANGKAH 1: Membaca gambar dengan OpenCV.

    cv2.imread() mengembalikan gambar sebagai array NumPy berdimensi
    (tinggi, lebar, channel) dengan urutan channel warna BGR (Blue-Green-Red),
    BUKAN RGB seperti kebanyakan library lain (mis. Pillow/matplotlib).
    """
    print("\n=== LANGKAH 1: Membaca Gambar ===")
    gambar_bgr = cv2.imread(path_gambar)

    if gambar_bgr is None:
        raise FileNotFoundError(
            f"Gagal membaca gambar '{path_gambar}'. Pastikan file ada dan formatnya didukung."
        )

    tinggi, lebar, channel = gambar_bgr.shape
    print(f"[INFO] Gambar berhasil dibaca: {path_gambar}")
    print(f"[INFO] Dimensi gambar (tinggi, lebar, channel) = ({tinggi}, {lebar}, {channel})")
    print(f"[INFO] Tipe data array           = {gambar_bgr.dtype}")

    return gambar_bgr


def langkah_2_konversi_warna(gambar_bgr):
    """
    LANGKAH 2: Konversi ruang warna.

    - BGR -> RGB   : diperlukan saat ingin menampilkan/menyimpan gambar
                     menggunakan library yang mengharapkan urutan RGB
                     (misalnya matplotlib atau Pillow).
    - BGR -> Grayscale : menyederhanakan gambar menjadi 1 channel (skala abu-abu),
                     sering digunakan sebagai tahap awal sebelum face detection
                     karena mempercepat komputasi.
    """
    print("\n=== LANGKAH 2: Konversi Ruang Warna ===")

    gambar_rgb = cv2.cvtColor(gambar_bgr, cv2.COLOR_BGR2RGB)
    print("[INFO] Konversi BGR -> RGB selesai.")

    gambar_gray = cv2.cvtColor(gambar_bgr, cv2.COLOR_BGR2GRAY)
    print(f"[INFO] Konversi BGR -> Grayscale selesai. Dimensi grayscale = {gambar_gray.shape}")

    return gambar_rgb, gambar_gray


def langkah_3_resize_gambar(gambar, ukuran_baru):
    """
    LANGKAH 3: Resize (mengubah ukuran) gambar.

    cv2.resize() menerima parameter ukuran dalam format (lebar, tinggi).
    Perhatikan bahwa mengubah lebar & tinggi tanpa mempertahankan rasio
    aspek asli dapat membuat gambar terlihat gepeng/terdistorsi.
    """
    print("\n=== LANGKAH 3: Resize Gambar ===")
    gambar_resize = cv2.resize(gambar, ukuran_baru, interpolation=cv2.INTER_AREA)
    print(f"[INFO] Gambar berhasil di-resize menjadi {ukuran_baru[0]}x{ukuran_baru[1]} piksel.")
    return gambar_resize


def langkah_4_gambar_bounding_box(gambar_bgr):
    """
    LANGKAH 4: Menggambar bounding box (kotak pembatas) secara manual.

    Pada praktikum ini kita belum menggunakan model deteksi wajah otomatis
    (itu akan dipelajari di Modul 2). Sebagai gantinya, kita mendemonstrasikan
    cara menggambar kotak dengan koordinat manual menggunakan cv2.rectangle(),
    seolah-olah koordinat tersebut adalah hasil dari sebuah algoritma
    face detection.

    PENTING: kita menggambar di atas SALINAN (copy) gambar asli, bukan
    gambar aslinya secara langsung, supaya data gambar original tetap utuh
    dan bisa dipakai ulang untuk proses lain.
    """
    print("\n=== LANGKAH 4: Menggambar Bounding Box ===")

    # Bekerja pada salinan gambar, bukan gambar asli
    gambar_dengan_kotak = gambar_bgr.copy()
    tinggi, lebar = gambar_dengan_kotak.shape[:2]

    # Contoh koordinat bounding box (x_awal, y_awal, x_akhir, y_akhir)
    # Di kasus nyata, koordinat ini berasal dari output algoritma face detection.
    x_awal = int(lebar * 0.25)
    y_awal = int(tinggi * 0.15)
    x_akhir = int(lebar * 0.75)
    y_akhir = int(tinggi * 0.85)

    warna_kotak = (0, 165, 255)  # Oranye dalam format BGR
    ketebalan_garis = 3

    cv2.rectangle(
        gambar_dengan_kotak,
        (x_awal, y_awal),
        (x_akhir, y_akhir),
        warna_kotak,
        ketebalan_garis,
    )

    # Tambahkan label teks kecil di atas bounding box
    label = "Wajah (contoh)"
    cv2.putText(
        gambar_dengan_kotak,
        label,
        (x_awal, max(y_awal - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        warna_kotak,
        2,
        cv2.LINE_AA,
    )

    print(f"[INFO] Bounding box digambar pada koordinat ({x_awal}, {y_awal}) - ({x_akhir}, {y_akhir}).")
    return gambar_dengan_kotak


def langkah_5_simpan_hasil(folder_output: str, hasil: dict) -> None:
    """
    LANGKAH 5: Menyimpan seluruh hasil pengolahan ke folder output.

    Catatan penting: cv2.imwrite() mengharapkan array dalam format BGR.
    Jika kita menyimpan array yang sudah dikonversi ke RGB menggunakan
    cv2.imwrite(), warnanya akan tampak terbalik (channel merah & biru tertukar).
    Oleh karena itu, gambar RGB di bawah ini dikonversi kembali ke BGR
    sebelum disimpan, khusus untuk keperluan penyimpanan file.
    """
    print("\n=== LANGKAH 5: Menyimpan Hasil ===")

    for nama_file, gambar in hasil.items():
        path_simpan = os.path.join(folder_output, nama_file)
        cv2.imwrite(path_simpan, gambar)
        print(f"[INFO] Tersimpan: {path_simpan}")


def main():
    print("=" * 70)
    print(" PRAKTIKUM MODUL 1: PENGOLAHAN CITRA DASAR DENGAN OPENCV")
    print("=" * 70)

    siapkan_folder_output(FOLDER_OUTPUT)

    # Jika file gambar belum ada, buatkan gambar contoh agar praktikum
    # tetap bisa dijalankan tanpa foto asli.
    if not os.path.exists(NAMA_FILE_GAMBAR):
        buat_gambar_contoh(NAMA_FILE_GAMBAR)

    # Langkah 1: Baca gambar asli (format BGR)
    gambar_bgr = langkah_1_baca_gambar(NAMA_FILE_GAMBAR)

    # Langkah 2: Konversi ruang warna
    gambar_rgb, gambar_gray = langkah_2_konversi_warna(gambar_bgr)

    # Langkah 3: Resize gambar (menggunakan versi BGR asli)
    gambar_resize = langkah_3_resize_gambar(gambar_bgr, UKURAN_RESIZE)

    # Langkah 4: Gambar bounding box pada salinan gambar asli
    gambar_bbox = langkah_4_gambar_bounding_box(gambar_bgr)

    # Langkah 5: Simpan seluruh hasil ke folder output
    # Catatan: gambar_rgb dikonversi kembali ke BGR sebelum disimpan
    # agar warnanya tampil benar saat dibuka dengan aplikasi lain.
    hasil_untuk_disimpan = {
        "01_gambar_asli_bgr.jpg": gambar_bgr,
        "02_gambar_rgb_disimpan_sebagai_bgr.jpg": cv2.cvtColor(gambar_rgb, cv2.COLOR_RGB2BGR),
        "03_gambar_grayscale.jpg": gambar_gray,
        "04_gambar_resize.jpg": gambar_resize,
        "05_gambar_bounding_box.jpg": gambar_bbox,
    }
    langkah_5_simpan_hasil(FOLDER_OUTPUT, hasil_untuk_disimpan)

    print("\n" + "=" * 70)
    print(" SELESAI! Silakan buka folder 'output/' untuk melihat seluruh hasil.")
    print("=" * 70)


if __name__ == "__main__":
    main()
