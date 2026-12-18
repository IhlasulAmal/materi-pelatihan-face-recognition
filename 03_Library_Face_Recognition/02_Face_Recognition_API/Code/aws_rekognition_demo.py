"""
aws_rekognition_demo.py
Modul 3B - Face Recognition API (Cloud)
-----------------------------------------
Contoh pemanggilan Amazon Rekognition menggunakan boto3 untuk:
1. DetectFaces  - mendeteksi wajah & atribut pada satu gambar
2. CompareFaces - membandingkan wajah pada dua gambar (source vs target)

PERINGATAN KEAMANAN:
    Kredensial di bawah ini adalah PLACEHOLDER. Jangan pernah menuliskan
    Access Key / Secret Key asli langsung di dalam kode sumber.
    Gunakan environment variable, AWS CLI profile (`aws configure`),
    atau IAM Role bila dijalankan di infrastruktur AWS (EC2/Lambda/ECS).

Instalasi:
    pip install boto3
"""

import boto3

# ==== GANTI bagian ini dengan kredensial Anda sendiri (gunakan akun uji) ====
AWS_ACCESS_KEY_ID = "GANTI_DENGAN_ACCESS_KEY_ANDA"
AWS_SECRET_ACCESS_KEY = "GANTI_DENGAN_SECRET_KEY_ANDA"
AWS_REGION = "ap-southeast-1"
# =============================================================================


def get_rekognition_client():
    """Membuat client boto3 untuk Amazon Rekognition.

    Praktik terbaik di lingkungan produksi: hindari hardcode kredensial,
    gunakan IAM Role / environment variable / AWS CLI profile.

    Fungsi ini mendukung KEDUA cara:
    - Bila variabel di atas masih berisi placeholder, boto3 dibiarkan
      mencari kredensial sendiri melalui rantai standar (environment
      variable AWS_ACCESS_KEY_ID, file ~/.aws/credentials hasil
      `aws configure`, atau IAM Role) — ini cara yang DIANJURKAN.
    - Bila variabel sudah diisi manual, nilainya yang dipakai.
    """
    masih_placeholder = AWS_ACCESS_KEY_ID.startswith("GANTI_DENGAN")

    if masih_placeholder:
        print(
            "[INFO] Kredensial pada file ini masih placeholder. "
            "Menggunakan konfigurasi AWS standar (aws configure / "
            "environment variable / IAM Role)."
        )
        return boto3.client("rekognition", region_name=AWS_REGION)

    return boto3.client(
        "rekognition",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
    )


def detect_faces(client, image_path: str) -> dict:
    """Mendeteksi wajah pada gambar dan menampilkan atribut utamanya."""
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    response = client.detect_faces(
        Image={"Bytes": image_bytes},
        Attributes=["ALL"],
    )

    print("=== Hasil DetectFaces ===")
    for i, face in enumerate(response["FaceDetails"]):
        print(f"Wajah #{i + 1}")
        print(f"  Kepercayaan deteksi : {face['Confidence']:.2f}%")
        print(f"  Perkiraan usia      : {face['AgeRange']['Low']}-{face['AgeRange']['High']} tahun")
        print(f"  Gender              : {face['Gender']['Value']} ({face['Gender']['Confidence']:.2f}%)")

        # Ambil emosi dengan confidence TERTINGGI, jangan asumsikan
        # elemen pertama sudah yang paling dominan.
        emosi = max(face["Emotions"], key=lambda e: e["Confidence"])
        print(f"  Emosi dominan       : {emosi['Type']} ({emosi['Confidence']:.2f}%)")
    return response


def compare_faces(client, source_image_path: str, target_image_path: str, similarity_threshold: int = 80) -> dict:
    """Membandingkan wajah pada gambar sumber terhadap gambar target.

    similarity_threshold: skor minimum (0-100) agar dianggap sebagai
    kecocokan yang valid.
    """
    with open(source_image_path, "rb") as f:
        source_bytes = f.read()
    with open(target_image_path, "rb") as f:
        target_bytes = f.read()

    response = client.compare_faces(
        SourceImage={"Bytes": source_bytes},
        TargetImage={"Bytes": target_bytes},
        SimilarityThreshold=similarity_threshold,
    )

    print("=== Hasil CompareFaces ===")
    matches = response.get("FaceMatches", [])
    if not matches:
        print("Tidak ditemukan wajah yang cocok di atas threshold yang ditentukan.")
    for match in matches:
        similarity = match["Similarity"]
        confidence = match["Face"]["Confidence"]
        print(f"Similarity  : {similarity:.2f}%")
        print(f"Confidence  : {confidence:.2f}%")
    return response


if __name__ == "__main__":
    rekognition_client = get_rekognition_client()

    # --- 1. Deteksi wajah pada satu gambar ---
    detect_faces(rekognition_client, "foto_karyawan.jpg")

    # --- 2. Bandingkan dua wajah (verifikasi identitas) ---
    compare_faces(
        rekognition_client,
        source_image_path="wajah_referensi.jpg",
        target_image_path="wajah_absensi.jpg",
        similarity_threshold=80,
    )
