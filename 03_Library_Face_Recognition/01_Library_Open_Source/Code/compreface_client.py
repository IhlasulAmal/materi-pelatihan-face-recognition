"""
compreface_client.py
Modul 3A - Library Open Source Face Recognition
------------------------------------------------
Contoh klien Python sederhana untuk berinteraksi dengan REST API
CompreFace (self-hosted via Docker Compose, lihat docker-compose.yml).

Prasyarat:
    1. CompreFace sudah berjalan melalui `docker compose up -d`
       (lihat file docker-compose.yml pada folder ini).
    2. Buka http://localhost:8000, buat akun admin, Application baru,
       dan Face Collection di dalamnya.
    3. Generate API Key dari Application tersebut, lalu isi variabel
       API_KEY di bawah ini.

Instalasi:
    pip install requests
"""

import requests

# Alamat server CompreFace. Seluruh REST API diakses melalui container
# frontend (compreface-fe) pada port 8000 — port yang SAMA dengan UI admin.
# Container compreface-api tidak diakses langsung; ia berada di belakang
# reverse proxy frontend tersebut.
COMPREFACE_URL = "http://localhost:8000"

# Ganti dengan API Key dari Application yang dibuat di UI admin CompreFace
API_KEY = "GANTI_DENGAN_API_KEY_APPLIKASI_ANDA"

HEADERS = {"x-api-key": API_KEY}


def register_face(image_path: str, subject: str) -> dict:
    """Mendaftarkan (train) satu foto wajah ke Face Collection dengan
    label 'subject' (misalnya nama karyawan atau ID pelanggan).
    """
    url = f"{COMPREFACE_URL}/api/v1/recognition/faces"
    params = {"subject": subject}

    with open(image_path, "rb") as f:
        files = {"file": f}
        response = requests.post(url, headers=HEADERS, params=params, files=files)

    response.raise_for_status()
    result = response.json()
    print(f"Wajah untuk subject '{subject}' berhasil didaftarkan: {result}")
    return result


def recognize_face(image_path: str, limit: int = 1, det_prob_threshold: float = 0.8) -> dict:
    """Memanggil endpoint /recognize untuk mengenali wajah pada gambar
    terhadap seluruh koleksi wajah yang telah didaftarkan.
    """
    url = f"{COMPREFACE_URL}/api/v1/recognition/recognize"
    params = {
        "limit": limit,
        "det_prob_threshold": det_prob_threshold,
        "face_plugins": "age,gender",  # plugin tambahan opsional
    }

    with open(image_path, "rb") as f:
        files = {"file": f}
        response = requests.post(url, headers=HEADERS, params=params, files=files)

    response.raise_for_status()
    result = response.json()

    print("=== Hasil Recognize ===")
    for item in result.get("result", []):
        box = item.get("box", {})
        subjects = item.get("subjects", [])
        print(f"Bounding box     : {box}")
        if subjects:
            best = subjects[0]
            print(f"Subject teratas  : {best['subject']} (similarity={best['similarity']:.4f})")
        else:
            print("Subject teratas  : tidak dikenali")
    return result


def verify_face(image_path: str, subject_image_path: str) -> dict:
    """Memverifikasi satu wajah terhadap gambar subject tertentu (1:1)
    menggunakan endpoint /verify.
    """
    url = f"{COMPREFACE_URL}/api/v1/verification/verify"

    with open(image_path, "rb") as f, open(subject_image_path, "rb") as f2:
        files = {"source_image": f, "target_image": f2}
        response = requests.post(url, headers=HEADERS, files=files)

    response.raise_for_status()
    result = response.json()
    print(f"=== Hasil Verify === \n{result}")
    return result


def delete_face(face_id: str) -> dict:
    """Menghapus satu entri wajah dari koleksi berdasarkan face_id."""
    url = f"{COMPREFACE_URL}/api/v1/recognition/faces/{face_id}"
    response = requests.delete(url, headers=HEADERS)
    response.raise_for_status()
    result = response.json()
    print(f"Wajah dengan id '{face_id}' berhasil dihapus.")
    return result


if __name__ == "__main__":
    # --- 1. Registrasi (train) beberapa wajah ke koleksi ---
    register_face("budi_referensi.jpg", subject="budi_santoso")
    register_face("siti_referensi.jpg", subject="siti_aminah")

    # --- 2. Panggil endpoint recognize dengan foto uji ---
    recognize_face("foto_absensi.jpg", limit=1, det_prob_threshold=0.8)

    # --- 3. (Opsional) Verifikasi 1:1 terhadap satu subject tertentu ---
    # verify_face("foto_absensi.jpg", "budi_referensi.jpg")
