"""
face_detection_haar.py
=======================
Modul 2A - Face Detection | Praktikum Haar Cascade Classifier (Viola-Jones)

Skrip ini mendemonstrasikan deteksi wajah menggunakan Haar Cascade Classifier
bawaan OpenCV, baik pada gambar statis maupun video real-time dari webcam.

Cara pakai:
    python face_detection_haar.py --image sample.jpg
    python face_detection_haar.py --webcam
"""

import argparse
import sys
import time

import cv2


def muat_detektor_haar():
    """
    Memuat file cascade classifier bawaan OpenCV untuk deteksi wajah frontal.
    File .xml ini berisi model Haar Cascade yang sudah dilatih (pretrained)
    dan disertakan langsung dalam paket instalasi opencv-python.

    PENTING: Haar Cascade hanya tersedia pada OpenCV versi 4.x. OpenCV 5.0
    menghapus API cv2.CascadeClassifier beserta seluruh file .xml bawaannya,
    sehingga praktikum ini WAJIB dijalankan pada opencv-python < 5.
    """
    # Deteksi dini agar peserta tidak bingung dengan AttributeError mentah
    # bila tanpa sengaja memasang opencv-python 5.x.
    if not hasattr(cv2, "CascadeClassifier"):
        raise SystemExit(
            f"OpenCV {cv2.__version__} terdeteksi.\n"
            "Haar Cascade (cv2.CascadeClassifier) sudah DIHAPUS pada OpenCV 5.\n"
            "Pasang versi 4.x untuk mengikuti praktikum ini:\n"
            '    pip install "opencv-python<5"'
        )

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detektor = cv2.CascadeClassifier(cascade_path)

    if detektor.empty():
        raise IOError(
            f"Gagal memuat file cascade dari path: {cascade_path}\n"
            'Coba pasang ulang dengan: pip install --force-reinstall "opencv-python<5"'
        )

    return detektor


def deteksi_wajah_pada_frame(frame, detektor, scale_factor=1.1, min_neighbors=5):
    """
    Mendeteksi wajah pada satu frame/gambar menggunakan Haar Cascade.

    Parameter:
        frame          : gambar dalam format BGR (hasil cv2.imread / cv2.VideoCapture)
        detektor       : objek cv2.CascadeClassifier yang sudah dimuat
        scale_factor   : seberapa besar ukuran gambar dikecilkan tiap skala pencarian
                         (nilai lebih kecil = lebih teliti tapi lebih lambat)
        min_neighbors  : jumlah minimum "tetangga" deteksi agar dianggap wajah valid
                         (nilai lebih besar = lebih ketat, mengurangi false positive)

    Return:
        list bounding box wajah dalam format (x, y, w, h)
    """
    # Haar Cascade bekerja pada citra grayscale (satu kanal), bukan BGR/RGB
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Fungsi utama: mencari wajah dengan sliding window multi-skala
    wajah = detektor.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(30, 30),  # abaikan objek yang terlalu kecil untuk dianggap wajah
    )
    return wajah


def gambar_bounding_box(frame, daftar_wajah):
    """Menggambar kotak (bounding box) hijau di sekitar setiap wajah yang terdeteksi."""
    for (x, y, w, h) in daftar_wajah:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
    return frame


def mode_gambar(path_gambar):
    """Mode 1: Deteksi wajah pada satu file gambar statis, lalu tampilkan hasilnya."""
    frame = cv2.imread(path_gambar)
    if frame is None:
        print(f"Error: Tidak dapat membaca gambar dari '{path_gambar}'")
        sys.exit(1)

    detektor = muat_detektor_haar()

    waktu_mulai = time.time()
    daftar_wajah = deteksi_wajah_pada_frame(frame, detektor)
    durasi = (time.time() - waktu_mulai) * 1000  # konversi ke milidetik

    frame = gambar_bounding_box(frame, daftar_wajah)

    # Tampilkan informasi jumlah wajah dan waktu proses di terminal
    print(f"Jumlah wajah terdeteksi : {len(daftar_wajah)}")
    print(f"Waktu proses deteksi    : {durasi:.2f} ms")

    # Tampilkan teks ringkas juga di atas gambar
    teks = f"Wajah terdeteksi: {len(daftar_wajah)}"
    cv2.putText(frame, teks, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)

    cv2.imshow("Deteksi Wajah - Haar Cascade (tekan sembarang tombol untuk keluar)", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Simpan hasil deteksi ke file baru
    output_path = "haar_output.jpg"
    cv2.imwrite(output_path, frame)
    print(f"Hasil deteksi disimpan ke: {output_path}")


def mode_webcam(indeks_kamera=0):
    """Mode 2: Deteksi wajah secara real-time dari live video webcam."""
    detektor = muat_detektor_haar()

    cap = cv2.VideoCapture(indeks_kamera)
    if not cap.isOpened():
        print("Error: Tidak dapat membuka webcam. Pastikan kamera terhubung dan tidak dipakai aplikasi lain.")
        sys.exit(1)

    print("Webcam aktif. Tekan tombol 'q' pada jendela video untuk keluar.")

    fps_sebelumnya = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari webcam.")
            break

        daftar_wajah = deteksi_wajah_pada_frame(frame, detektor)
        frame = gambar_bounding_box(frame, daftar_wajah)

        # Hitung FPS secara sederhana untuk informasi performa real-time
        waktu_sekarang = time.time()
        fps = 1.0 / (waktu_sekarang - fps_sebelumnya + 1e-6)
        fps_sebelumnya = waktu_sekarang

        info = f"Wajah: {len(daftar_wajah)} | FPS: {fps:.1f}"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)

        cv2.imshow("Deteksi Wajah Real-time - Haar Cascade (tekan 'q' untuk keluar)", frame)

        # Keluar dari loop jika tombol 'q' ditekan
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Deteksi wajah menggunakan Haar Cascade Classifier (OpenCV).")
    parser.add_argument("--image", type=str, help="Path ke file gambar untuk deteksi wajah statis.")
    parser.add_argument("--webcam", action="store_true", help="Jalankan deteksi wajah real-time dari webcam.")
    parser.add_argument("--camera-index", type=int, default=0, help="Indeks kamera (default: 0).")
    args = parser.parse_args()

    if args.image:
        mode_gambar(args.image)
    elif args.webcam:
        mode_webcam(args.camera_index)
    else:
        print("Silakan tentukan mode: --image <path_gambar> atau --webcam")
        parser.print_help()


if __name__ == "__main__":
    main()
