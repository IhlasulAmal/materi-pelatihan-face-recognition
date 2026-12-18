"""
face_detection_mtcnn.py
========================
Modul 2A - Face Detection | Praktikum Detektor Berbasis CNN (MTCNN)

Skrip ini mendemonstrasikan deteksi wajah menggunakan MTCNN (Multi-task
Cascaded Convolutional Networks), sebagai pembanding terhadap Haar Cascade.
MTCNN juga menghasilkan 5 titik landmark wajah (mata kiri, mata kanan,
hidung, sudut mulut kiri, sudut mulut kanan) sekaligus.

Cara pakai:
    python face_detection_mtcnn.py --image sample.jpg
"""

import argparse
import sys
import time

import cv2

# Library mtcnn menyediakan implementasi MTCNN yang siap pakai (pretrained)
from mtcnn import MTCNN


def deteksi_wajah_mtcnn(frame_rgb, detektor):
    """
    Mendeteksi wajah pada satu frame menggunakan MTCNN.

    MTCNN bekerja pada citra RGB (bukan BGR seperti default OpenCV),
    sehingga konversi warna perlu dilakukan sebelum memanggil fungsi ini.

    Return:
        list dict, masing-masing berisi 'box' (x, y, w, h), 'confidence',
        dan 'keypoints' (5 titik landmark wajah).
    """
    hasil = detektor.detect_faces(frame_rgb)
    return hasil


def gambar_hasil_mtcnn(frame, hasil_deteksi):
    """Menggambar bounding box serta 5 titik landmark hasil deteksi MTCNN."""
    for deteksi in hasil_deteksi:
        # Beberapa versi mtcnn mengembalikan numpy int/float; paksa ke int
        # Python karena fungsi menggambar OpenCV hanya menerima int.
        x, y, w, h = (int(v) for v in deteksi["box"])
        # MTCNN kadang menghasilkan koordinat negatif kecil; amankan ke 0
        x, y = max(x, 0), max(y, 0)

        confidence = float(deteksi["confidence"])

        # Gambar bounding box wajah
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 140, 255), 2)

        # Tampilkan skor keyakinan (confidence) di atas kotak
        label = f"{confidence * 100:.1f}%"
        cv2.putText(frame, label, (x, max(y - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

        # Gambar 5 titik landmark (mata kiri, mata kanan, hidung, mulut kiri, mulut kanan)
        keypoints = deteksi["keypoints"]
        for nama_titik, (px, py) in keypoints.items():
            cv2.circle(frame, (int(px), int(py)), 3, (255, 0, 100), -1)

    return frame


def main():
    parser = argparse.ArgumentParser(description="Deteksi wajah menggunakan MTCNN (deep learning).")
    parser.add_argument("--image", type=str, required=True, help="Path ke file gambar untuk deteksi wajah.")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Error: Tidak dapat membaca gambar dari '{args.image}'")
        sys.exit(1)

    # Konversi BGR (default OpenCV) ke RGB karena MTCNN mengharapkan format RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    print("Memuat model MTCNN (pretrained)...")
    detektor = MTCNN()

    waktu_mulai = time.time()
    hasil_deteksi = deteksi_wajah_mtcnn(frame_rgb, detektor)
    durasi = (time.time() - waktu_mulai) * 1000  # ke milidetik

    print(f"Jumlah wajah terdeteksi : {len(hasil_deteksi)}")
    print(f"Waktu proses deteksi    : {durasi:.2f} ms")

    for i, deteksi in enumerate(hasil_deteksi, start=1):
        print(f"  Wajah #{i}: box={deteksi['box']}, confidence={deteksi['confidence']:.3f}")

    frame = gambar_hasil_mtcnn(frame, hasil_deteksi)

    teks = f"MTCNN - Wajah terdeteksi: {len(hasil_deteksi)}"
    cv2.putText(frame, teks, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2)

    cv2.imshow("Deteksi Wajah - MTCNN (tekan sembarang tombol untuk keluar)", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    output_path = "mtcnn_output.jpg"
    cv2.imwrite(output_path, frame)
    print(f"Hasil deteksi disimpan ke: {output_path}")


if __name__ == "__main__":
    main()
