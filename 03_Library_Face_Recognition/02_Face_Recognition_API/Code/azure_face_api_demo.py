"""
azure_face_api_demo.py
Modul 3B - Face Recognition API (Cloud)
-----------------------------------------
Contoh pemanggilan Microsoft Azure Face API menggunakan library `requests`
untuk:
1. Detect - mendeteksi wajah pada gambar & memperoleh faceId
2. Verify  - memverifikasi apakah dua faceId adalah orang yang sama (1:1)

PERINGATAN KEAMANAN:
    ENDPOINT dan API KEY di bawah ini adalah PLACEHOLDER. Jangan pernah
    menuliskan subscription key asli langsung di dalam kode sumber.
    Simpan pada environment variable atau secret manager (Azure Key Vault, dsb.).

CATATAN AKSES:
    Fitur Verify dan Identify pada Azure Face API termasuk Limited Access.
    Akun Azure Anda perlu disetujui terlebih dahulu melalui formulir
    Responsible AI dari Microsoft sebelum endpoint /verify dapat dipakai.
    Endpoint /detect tetap dapat diakses tanpa persetujuan tersebut.

Instalasi:
    pip install requests
"""

import requests

# ==== GANTI bagian ini dengan milik Anda sendiri (Azure Portal > Resource) ====
FACE_API_ENDPOINT = "https://GANTI_DENGAN_ENDPOINT_ANDA.cognitiveservices.azure.com"
FACE_API_KEY = "GANTI_DENGAN_API_KEY_ANDA"
# ===============================================================================

HEADERS_JSON = {
    "Ocp-Apim-Subscription-Key": FACE_API_KEY,
    "Content-Type": "application/json",
}
HEADERS_OCTET = {
    "Ocp-Apim-Subscription-Key": FACE_API_KEY,
    "Content-Type": "application/octet-stream",
}


def detect_face(image_path: str) -> str:
    """Mendeteksi wajah pada gambar dan mengembalikan faceId pertama.

    faceId bersifat sementara (biasanya berlaku 24 jam) dan digunakan
    sebagai input untuk endpoint Verify/Identify.

    CATATAN PENTING tentang atribut wajah:
        Sejak Juni 2022 Microsoft MENARIK atribut age, gender, emotion,
        smile, hair, dan makeup dari Face API sebagai bagian dari
        kebijakan Responsible AI. Meminta atribut tersebut sekarang
        menghasilkan error, bukan data.

        Selain itu, setiap detectionModel hanya menerima atribut tertentu:
            detection_01 : accessories, blur, exposure, glasses,
                           headPose, noise, occlusion, qualityForRecognition
            detection_03 : headPose, mask, qualityForRecognition
        Karena di bawah ini kita memakai detection_03 (paling akurat untuk
        wajah kecil), atribut yang diminta harus dari daftar detection_03.
    """
    url = f"{FACE_API_ENDPOINT}/face/v1.0/detect"
    params = {
        "returnFaceId": "true",
        "returnFaceAttributes": "headPose,mask,qualityForRecognition",
        "detectionModel": "detection_03",
        # recognitionModel menentukan kualitas embedding yang dipakai Verify.
        # Kedua faceId yang dibandingkan HARUS berasal dari model yang sama.
        "recognitionModel": "recognition_04",
    }

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    response = requests.post(url, params=params, headers=HEADERS_OCTET, data=image_bytes)
    response.raise_for_status()
    faces = response.json()

    if not faces:
        raise ValueError(f"Tidak ada wajah terdeteksi pada {image_path}")

    face_id = faces[0]["faceId"]
    print(f"Wajah terdeteksi pada '{image_path}', faceId: {face_id}")
    return face_id


def verify_faces(face_id_1: str, face_id_2: str) -> dict:
    """Memverifikasi apakah dua faceId adalah orang yang sama (1:1)
    menggunakan endpoint /face/v1.0/verify.
    """
    url = f"{FACE_API_ENDPOINT}/face/v1.0/verify"
    body = {
        "faceId1": face_id_1,
        "faceId2": face_id_2,
    }

    response = requests.post(url, headers=HEADERS_JSON, json=body)
    response.raise_for_status()
    result = response.json()

    print("=== Hasil Verify ===")
    print(f"Wajah sama?       : {result['isIdentical']}")
    print(f"Confidence        : {result['confidence']:.4f}")
    return result


if __name__ == "__main__":
    # --- 1. Deteksi wajah pada dua gambar untuk memperoleh faceId ---
    face_id_referensi = detect_face("wajah_referensi.jpg")
    face_id_uji = detect_face("wajah_uji.jpg")

    # --- 2. Verifikasi apakah keduanya orang yang sama ---
    verify_faces(face_id_referensi, face_id_uji)
