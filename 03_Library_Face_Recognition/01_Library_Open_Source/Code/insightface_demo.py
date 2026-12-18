"""
insightface_demo.py
Modul 3A - Library Open Source Face Recognition
------------------------------------------------
Demo penggunaan InsightFace (model ArcFace + buffalo series) untuk:
1. Deteksi wajah pada gambar (bounding box + landmark)
2. Ekstraksi embedding wajah (512 dimensi)
3. Perhitungan cosine similarity untuk menentukan kecocokan dua wajah
4. Contoh sederhana pemrosesan real-time dari webcam/video

Instalasi:
    pip install insightface onnxruntime opencv-python numpy

Catatan:
    - Gunakan onnxruntime-gpu jika tersedia GPU NVIDIA untuk performa
      real-time yang optimal.
    - Model buffalo_l akan otomatis diunduh saat pertama kali dijalankan.
"""

import cv2
import numpy as np
from insightface.app import FaceAnalysis


def load_model(model_name: str = "buffalo_l", ctx_id: int = 0) -> FaceAnalysis:
    """Memuat model InsightFace dari buffalo series.

    model_name: 'buffalo_l' (akurasi maksimal), 'buffalo_m' (seimbang),
                'buffalo_s' (ringan/real-time), 'buffalo_sc' (deteksi saja).
    ctx_id: 0 untuk GPU pertama, -1 untuk CPU.
    """
    app = FaceAnalysis(name=model_name)
    app.prepare(ctx_id=ctx_id, det_size=(640, 640))
    return app


def detect_and_extract(app: FaceAnalysis, image_path: str):
    """Mendeteksi wajah pada gambar dan mengekstrak embedding-nya."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    faces = app.get(image)
    print(f"Jumlah wajah terdeteksi: {len(faces)}")

    for i, face in enumerate(faces):
        bbox = face.bbox.astype(int)
        print(f"Wajah #{i + 1}")
        print(f"  Bounding box : {bbox.tolist()}")
        print(f"  Skor deteksi : {face.det_score:.4f}")
        print(f"  Embedding    : vektor {face.normed_embedding.shape[0]} dimensi")

    return faces


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Menghitung cosine similarity antara dua embedding wajah.

    Nilai mendekati 1.0 berarti sangat mirip (kemungkinan orang yang sama),
    nilai mendekati 0 atau negatif berarti wajah berbeda.
    """
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))


def compare_two_faces(app: FaceAnalysis, img_path1: str, img_path2: str, threshold: float = 0.5):
    """Membandingkan wajah pada dua gambar berbeda menggunakan cosine similarity."""
    faces1 = detect_and_extract(app, img_path1)
    faces2 = detect_and_extract(app, img_path2)

    if not faces1 or not faces2:
        print("Wajah tidak terdeteksi pada salah satu gambar.")
        return None

    similarity = cosine_similarity(faces1[0].normed_embedding, faces2[0].normed_embedding)
    is_match = similarity >= threshold

    print("=== Hasil Perbandingan ===")
    print(f"Cosine similarity : {similarity:.4f}")
    print(f"Threshold         : {threshold}")
    print(f"Kesimpulan        : {'WAJAH SAMA' if is_match else 'WAJAH BERBEDA'}")
    return similarity


def realtime_webcam_demo(app: FaceAnalysis, camera_index: int = 0):
    """Contoh pemrosesan real-time dari webcam.

    Tekan tombol 'q' untuk keluar dari jendela preview.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Tidak dapat mengakses kamera.")
        return

    print("Menjalankan deteksi real-time... tekan 'q' untuk keluar.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = app.get(frame)
        for face in faces:
            box = face.bbox.astype(int)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 184, 169), 2)
            label = f"{face.det_score:.2f}"
            cv2.putText(frame, label, (box[0], box[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 184, 169), 2)

        cv2.imshow("InsightFace Real-time Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    face_app = load_model(model_name="buffalo_l", ctx_id=-1)  # -1 = pakai CPU

    # --- 1. Deteksi + ekstraksi embedding pada satu gambar ---
    detect_and_extract(face_app, "contoh_wajah.jpg")

    # --- 2. Bandingkan dua wajah menggunakan cosine similarity ---
    compare_two_faces(face_app, "wajah_referensi.jpg", "wajah_uji.jpg")

    # --- 3. Demo real-time webcam (opsional, uncomment untuk mencoba) ---
    # realtime_webcam_demo(face_app, camera_index=0)
