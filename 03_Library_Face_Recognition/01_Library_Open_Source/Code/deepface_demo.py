"""
deepface_demo.py
Modul 3A - Library Open Source Face Recognition
------------------------------------------------
Demo penggunaan DeepFace untuk:
1. Face analysis (age, gender, emotion, race)
2. Face verification (1:1) dengan beberapa pilihan model backend
3. Face identification / pencarian wajah dalam database gambar (1:N)

Instalasi:
    pip install deepface

Catatan:
    - Saat pertama kali dijalankan, DeepFace akan otomatis mengunduh bobot
      model yang dibutuhkan (butuh koneksi internet).
    - Ganti path gambar di bagian "__main__" sesuai foto yang Anda miliki.
"""

from deepface import DeepFace


def analyze_face(img_path: str) -> dict:
    """Menganalisis atribut wajah: usia, gender, emosi, dan ras.

    Mengembalikan dictionary hasil analisis pertama (wajah pertama
    yang terdeteksi pada gambar).
    """
    results = DeepFace.analyze(
        img_path=img_path,
        actions=["age", "gender", "emotion", "race"],
        enforce_detection=False,  # tetap lanjut meski deteksi wajah kurang yakin
    )
    face = results[0] if isinstance(results, list) else results

    print("=== Hasil Face Analysis ===")
    print(f"Perkiraan usia   : {face['age']} tahun")
    print(f"Gender dominan   : {face['dominant_gender']}")
    print(f"Emosi dominan    : {face['dominant_emotion']}")
    print(f"Ras/etnis dominan: {face['dominant_race']}")
    return face


def verify_faces(img1_path: str, img2_path: str, model_name: str = "VGG-Face") -> dict:
    """Memverifikasi apakah dua gambar adalah wajah orang yang sama (1:1).

    model_name dapat diganti menjadi salah satu dari:
    'VGG-Face', 'Facenet', 'ArcFace', 'DeepID', 'Dlib', dsb.
    """
    result = DeepFace.verify(
        img1_path=img1_path,
        img2_path=img2_path,
        model_name=model_name,
    )

    print(f"=== Hasil Verifikasi (model: {model_name}) ===")
    print(f"Wajah yang sama? : {result['verified']}")
    print(f"Jarak (distance) : {result['distance']:.4f}")
    print(f"Threshold        : {result['threshold']:.4f}")
    return result


def find_face_in_database(img_path: str, db_path: str, model_name: str = "ArcFace"):
    """Mencari wajah yang cocok di dalam folder database gambar (1:N).

    db_path adalah folder berisi banyak foto referensi, misalnya
    folder foto karyawan. DeepFace akan membangun index embedding
    (representations_*.pkl) secara otomatis pada pemanggilan pertama.
    """
    matches = DeepFace.find(
        img_path=img_path,
        db_path=db_path,
        model_name=model_name,
        enforce_detection=False,
    )

    print(f"=== Hasil Pencarian (model: {model_name}) ===")
    if len(matches) > 0 and not matches[0].empty:
        print(matches[0].head())
    else:
        print("Tidak ditemukan wajah yang cocok di database.")
    return matches


if __name__ == "__main__":
    # --- 1. Analisis atribut wajah ---
    analyze_face(img_path="contoh_wajah.jpg")

    # --- 2. Verifikasi dua wajah (bandingkan beberapa model backend) ---
    for model in ["VGG-Face", "ArcFace", "Facenet"]:
        verify_faces(
            img1_path="wajah_referensi.jpg",
            img2_path="wajah_uji.jpg",
            model_name=model,
        )

    # --- 3. Pencarian wajah dalam database (opsional) ---
    # find_face_in_database(img_path="wajah_uji.jpg", db_path="database_wajah/")
