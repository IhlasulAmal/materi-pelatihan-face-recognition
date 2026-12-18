"""
face_database.py
==================
Modul 2D - Face Recognition | Praktikum Face Database Sederhana (SQLite)

Skrip ini mendemonstrasikan alur lengkap face recognition sederhana:
1. Inisialisasi database SQLite untuk menyimpan embedding wajah + nama.
2. Registrasi (enrollment) wajah baru ke database.
3. Prediksi/pengenalan identitas dari wajah baru (identification 1:N)
   menggunakan threshold-based matching berbasis cosine similarity.
4. Evaluasi performa sederhana (akurasi) pada sekumpulan data uji.

Cara pakai:
    python face_database.py --init
    python face_database.py --bootstrap                  # daftarkan dataset selebriti bawaan
    python face_database.py --register "Nama Orang" foto.jpg
    python face_database.py --recognize foto_baru.jpg
    python face_database.py --evaluate folder_uji/
    python face_database.py --evaluate                    # default: dataset-celebrity-small/Newdata/val
    python face_database.py --evaluate-unknown             # uji open-set (harus TIDAK DIKENAL semua)

--bootstrap dan default --evaluate/--evaluate-unknown memakai dataset
selebriti bawaan di 'dataset-celebrity-small/Newdata/' (subfolder
train/val/unknown), bila folder tersebut ditemukan relatif terhadap lokasi
repo. Ini membuat praktikum dapat langsung dijalankan tanpa peserta perlu
mendaftarkan wajah satu per satu secara manual.
"""

import argparse
import os
import pickle
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN

DB_PATH = "face_db.sqlite"
THRESHOLD_DEFAULT = 0.5  # ambang batas cosine similarity untuk dianggap 'cocok'


def cari_dataset_bawaan(subfolder="train"):
    """
    Menelusuri direktori mulai dari lokasi skrip ini ke atas untuk mencari
    'dataset-celebrity-small/Newdata/<subfolder>' (train/val/unknown).

    Dipakai oleh --bootstrap dan sebagai default --evaluate/--evaluate-unknown,
    supaya praktikum bisa langsung dijalankan dengan dataset selebriti yang
    sudah disertakan dalam paket ini. Mengembalikan None bila tidak ditemukan.
    """
    mulai = Path(__file__).resolve().parent
    for folder in (mulai, *mulai.parents):
        kandidat = folder / "dataset-celebrity-small" / "Newdata" / subfolder
        if kandidat.is_dir():
            return str(kandidat)
    return None


def label_dari_nama_folder(nama_folder):
    """
    Mengubah nama folder gaya 'snake_case' (mis. 'ben_afflek') menjadi label
    tampilan 'Title Case' (mis. 'Ben Afflek').

    Dipakai baik saat --bootstrap mendaftarkan nama dari folder dataset,
    maupun saat --evaluate membaca label sebenarnya dari nama folder uji,
    supaya keduanya konsisten dan bisa dibandingkan langsung.
    """
    return nama_folder.replace("_", " ").title()


# ---------------------------------------------------------------------------
# Bagian 1: Ekstraksi embedding (memakai model yang sama seperti Modul 2C)
# ---------------------------------------------------------------------------

def muat_model(device):
    """Memuat detektor MTCNN (untuk crop wajah) dan model FaceNet untuk embedding."""
    detektor = MTCNN(image_size=160, margin=20, device=device)
    model_embedding = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    return detektor, model_embedding


def ekstrak_embedding(path_gambar, detektor, model_embedding, device):
    """Mengekstrak satu vektor embedding wajah dari sebuah file gambar."""
    # cv2.imread pada Windows gagal diam-diam untuk path relatif yang mengandung
    # '..' (mis. '../../../dataset-celebrity-large'); path absolut selalu aman.
    frame_bgr = cv2.imread(os.path.abspath(path_gambar))
    if frame_bgr is None:
        print(f"Error: gagal membaca gambar '{path_gambar}'")
        return None

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    wajah_tensor = detektor(frame_rgb)

    if wajah_tensor is None:
        print(f"Peringatan: tidak ada wajah terdeteksi pada '{path_gambar}'")
        return None

    with torch.no_grad():
        embedding = model_embedding(wajah_tensor.unsqueeze(0).to(device))

    return embedding.squeeze().cpu().numpy()


def cosine_similarity(vektor_a, vektor_b):
    """Menghitung cosine similarity antara dua vektor embedding."""
    a = vektor_a / (np.linalg.norm(vektor_a) + 1e-10)
    b = vektor_b / (np.linalg.norm(vektor_b) + 1e-10)
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# Bagian 2: Pengelolaan database SQLite
# ---------------------------------------------------------------------------

def init_database(db_path=DB_PATH):
    """
    Membuat file database SQLite beserta tabel 'wajah' jika belum ada.
    Embedding (array numpy) disimpan dalam bentuk BLOB hasil serialisasi pickle,
    karena SQLite secara native tidak mendukung tipe data array/vektor.
    """
    koneksi = sqlite3.connect(db_path)
    cursor = koneksi.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS wajah (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nama TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
    """)
    koneksi.commit()
    koneksi.close()
    print(f"Database berhasil diinisialisasi: {db_path}")


def simpan_embedding_ke_db(nama, embedding, db_path=DB_PATH):
    """Menyimpan satu pasangan (nama, embedding) baru ke dalam tabel 'wajah'."""
    koneksi = sqlite3.connect(db_path)
    cursor = koneksi.cursor()
    embedding_blob = pickle.dumps(embedding)
    cursor.execute("INSERT INTO wajah (nama, embedding) VALUES (?, ?)", (nama, embedding_blob))
    koneksi.commit()
    koneksi.close()


def pastikan_database_siap(db_path=DB_PATH):
    """
    Memastikan file database dan tabel 'wajah' benar-benar sudah ada.

    Tanpa pengecekan ini, sqlite3.connect() akan diam-diam membuat file
    database KOSONG saat path belum ada, lalu query berikutnya gagal dengan
    pesan 'no such table: wajah' yang membingungkan bagi peserta.
    """
    if not os.path.exists(db_path):
        print(f"Error: database '{db_path}' belum ada.")
        print("Jalankan terlebih dahulu: python face_database.py --init")
        sys.exit(1)

    koneksi = sqlite3.connect(db_path)
    cursor = koneksi.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='wajah'")
    tabel_ada = cursor.fetchone() is not None
    koneksi.close()

    if not tabel_ada:
        print(f"Error: tabel 'wajah' tidak ditemukan pada '{db_path}'.")
        print("Jalankan terlebih dahulu: python face_database.py --init")
        sys.exit(1)


def ambil_semua_embedding(db_path=DB_PATH):
    """Mengambil seluruh data (nama, embedding) yang tersimpan di database."""
    pastikan_database_siap(db_path)

    koneksi = sqlite3.connect(db_path)
    cursor = koneksi.cursor()
    cursor.execute("SELECT nama, embedding FROM wajah")
    baris = cursor.fetchall()
    koneksi.close()

    hasil = []
    for nama, embedding_blob in baris:
        embedding = pickle.loads(embedding_blob)
        hasil.append({"nama": nama, "embedding": embedding})
    return hasil


# ---------------------------------------------------------------------------
# Bagian 3: Registrasi (enrollment) wajah baru
# ---------------------------------------------------------------------------

def registrasi_wajah(nama, path_foto, db_path=DB_PATH):
    """Mendaftarkan satu wajah baru: ekstrak embedding lalu simpan ke database."""
    if not os.path.exists(db_path):
        print("Database belum diinisialisasi, menjalankan --init terlebih dahulu...")
        init_database(db_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detektor, model_embedding = muat_model(device)

    embedding = ekstrak_embedding(path_foto, detektor, model_embedding, device)
    if embedding is None:
        print("Registrasi gagal: tidak ada embedding yang dapat diekstrak.")
        sys.exit(1)

    simpan_embedding_ke_db(nama, embedding, db_path)
    print(f"Berhasil mendaftarkan '{nama}' ke database (dari file: {path_foto}).")


def bootstrap_dari_dataset_bawaan(db_path=DB_PATH):
    """
    Mendaftarkan seluruh identitas pada dataset selebriti bawaan
    (dataset-celebrity-small/Newdata/train) ke database secara otomatis.

    Setiap foto per identitas didaftarkan sebagai template referensi
    terpisah (bukan hanya satu foto per orang), sehingga satu identitas bisa
    punya beberapa embedding referensi sekaligus — pendekatan yang disebut
    pada pembahasan buku untuk meningkatkan akurasi pencocokan.
    """
    folder_train = cari_dataset_bawaan("train")
    if folder_train is None:
        print("Error: dataset bawaan 'dataset-celebrity-small' tidak ditemukan.")
        print("Pastikan folder ini masih berada di dalam repo materi pelatihan.")
        sys.exit(1)

    if not os.path.exists(db_path):
        init_database(db_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan device: {device}")
    detektor, model_embedding = muat_model(device)

    total_terdaftar = 0
    for nama_folder in sorted(os.listdir(folder_train)):
        folder_orang = os.path.join(folder_train, nama_folder)
        if not os.path.isdir(folder_orang):
            continue

        nama_tampil = label_dari_nama_folder(nama_folder)
        print(f"Mendaftarkan identitas: {nama_tampil}")

        for nama_file in sorted(os.listdir(folder_orang)):
            path_foto = os.path.join(folder_orang, nama_file)
            embedding = ekstrak_embedding(path_foto, detektor, model_embedding, device)
            if embedding is not None:
                simpan_embedding_ke_db(nama_tampil, embedding, db_path)
                total_terdaftar += 1

    print(f"\nBootstrap selesai: {total_terdaftar} foto dari '{folder_train}' didaftarkan ke database.")


# ---------------------------------------------------------------------------
# Bagian 4: Prediksi / pengenalan identitas (identification 1:N)
# ---------------------------------------------------------------------------

def kenali_wajah(path_foto, db_path=DB_PATH, threshold=THRESHOLD_DEFAULT, cetak=True, model=None):
    """
    Mengenali identitas satu wajah baru dengan membandingkan embedding-nya
    terhadap seluruh embedding di database (skenario identification 1:N).

    Parameter `model` bersifat opsional, berisi tuple (detektor, model_embedding,
    device) yang sudah dimuat sebelumnya. Ini penting saat memproses BANYAK
    foto (lihat evaluasi_folder_uji): memuat ulang bobot FaceNet untuk setiap
    foto sangat lambat, jadi model cukup dimuat sekali lalu dipakai berulang.

    Return:
        (nama_terbaik, skor_similarity_terbaik) - nama_terbaik bernilai None
        jika similarity tertinggi masih di bawah threshold ("tidak dikenal").
    """
    database = ambil_semua_embedding(db_path)
    if len(database) == 0:
        print("Database kosong. Silakan registrasi wajah terlebih dahulu.")
        return None, 0.0

    if model is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        detektor, model_embedding = muat_model(device)
    else:
        detektor, model_embedding, device = model

    embedding_baru = ekstrak_embedding(path_foto, detektor, model_embedding, device)
    if embedding_baru is None:
        return None, 0.0

    # Bandingkan embedding baru terhadap SETIAP entri di database (1:N)
    similarity_terbaik = -1.0
    nama_terbaik = None

    for entri in database:
        sim = cosine_similarity(embedding_baru, entri["embedding"])
        if sim > similarity_terbaik:
            similarity_terbaik = sim
            nama_terbaik = entri["nama"]

    if similarity_terbaik < threshold:
        if cetak:
            print(f"Hasil: TIDAK DIKENAL (similarity tertinggi = {similarity_terbaik:.4f}, di bawah threshold {threshold})")
        return None, similarity_terbaik
    else:
        if cetak:
            print(f"Hasil: {nama_terbaik} (similarity = {similarity_terbaik:.4f})")
        return nama_terbaik, similarity_terbaik


# ---------------------------------------------------------------------------
# Bagian 5: Evaluasi performa sederhana
# ---------------------------------------------------------------------------

def evaluasi_folder_uji(folder_uji, db_path=DB_PATH, threshold=THRESHOLD_DEFAULT):
    """
    Mengevaluasi akurasi sistem menggunakan struktur folder uji yang sama
    dengan struktur dataset (satu subfolder = satu label nama asli).

    Akurasi dihitung sebagai: (jumlah prediksi benar) / (jumlah total data uji)
    """
    total_data = 0
    prediksi_benar = 0

    # Muat model SEKALI di awal, lalu pakai ulang untuk seluruh foto uji.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Memuat model (device: {device})...")
    detektor, model_embedding = muat_model(device)
    model = (detektor, model_embedding, device)

    for nama_folder in sorted(os.listdir(folder_uji)):
        folder_orang = os.path.join(folder_uji, nama_folder)
        if not os.path.isdir(folder_orang):
            continue

        # Nama folder ('ben_afflek') dinormalisasi ke label tampilan ('Ben Afflek')
        # agar sebanding dengan nama yang tersimpan di database lewat --bootstrap.
        nama_asli = label_dari_nama_folder(nama_folder)

        for nama_file in sorted(os.listdir(folder_orang)):
            path_foto = os.path.join(folder_orang, nama_file)
            nama_prediksi, skor = kenali_wajah(path_foto, db_path, threshold, cetak=False, model=model)

            total_data += 1
            benar = (nama_prediksi == nama_asli)
            if benar:
                prediksi_benar += 1

            status = "BENAR" if benar else "SALAH"
            print(f"  [{status}] {nama_folder}/{nama_file} -> prediksi: {nama_prediksi} (label asli: {nama_asli}, skor={skor:.4f})")

    if total_data == 0:
        print("Tidak ada data uji yang ditemukan.")
        return

    akurasi = prediksi_benar / total_data * 100
    print(f"\nTotal data uji     : {total_data}")
    print(f"Prediksi benar     : {prediksi_benar}")
    print(f"Akurasi keseluruhan: {akurasi:.2f}%")


def evaluasi_unknown(folder_unknown, db_path=DB_PATH, threshold=THRESHOLD_DEFAULT):
    """
    Menguji rejection pada skenario open-set: seluruh foto pada folder ini
    adalah orang yang TIDAK terdaftar di database, sehingga prediksi yang
    benar untuk setiap foto adalah TIDAK DIKENAL (nama_prediksi is None).

    Melaporkan False Accept Rate (FAR): persentase foto yang seharusnya
    ditolak tetapi malah dicocokkan ke salah satu identitas terdaftar.
    """
    total_data = 0
    ditolak_benar = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Memuat model (device: {device})...")
    detektor, model_embedding = muat_model(device)
    model = (detektor, model_embedding, device)

    for nama_file in sorted(os.listdir(folder_unknown)):
        path_foto = os.path.join(folder_unknown, nama_file)
        if not os.path.isfile(path_foto):
            continue

        nama_prediksi, skor = kenali_wajah(path_foto, db_path, threshold, cetak=False, model=model)

        total_data += 1
        benar = nama_prediksi is None
        if benar:
            ditolak_benar += 1

        status = "BENAR (ditolak)" if benar else f"SALAH (dikira '{nama_prediksi}')"
        print(f"  [{status}] {nama_file} (skor={skor:.4f})")

    if total_data == 0:
        print("Tidak ada data uji unknown yang ditemukan.")
        return

    false_accept_rate = (total_data - ditolak_benar) / total_data * 100
    print(f"\nTotal data uji unknown : {total_data}")
    print(f"Ditolak dengan benar   : {ditolak_benar}")
    print(f"False Accept Rate (FAR): {false_accept_rate:.2f}%")


# ---------------------------------------------------------------------------
# Entry point CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Face database sederhana: registrasi, pengenalan, dan evaluasi.")
    parser.add_argument("--init", action="store_true", help="Inisialisasi database SQLite baru.")
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="Daftarkan otomatis seluruh identitas dari dataset selebriti bawaan "
             "(dataset-celebrity-small/Newdata/train).",
    )
    parser.add_argument("--register", nargs=2, metavar=("NAMA", "FOTO"), help="Daftarkan wajah baru ke database.")
    parser.add_argument("--recognize", type=str, metavar="FOTO", help="Kenali identitas dari sebuah foto wajah.")
    parser.add_argument(
        "--evaluate", type=str, nargs="?", const=cari_dataset_bawaan("val"), metavar="FOLDER_UJI",
        help="Evaluasi akurasi pada folder data uji. Tanpa nilai path, memakai "
             "dataset-celebrity-small/Newdata/val bawaan.",
    )
    parser.add_argument(
        "--evaluate-unknown", action="store_true",
        help="Uji open-set: kenali seluruh foto pada dataset-celebrity-small/Newdata/unknown "
             "(orang yang TIDAK terdaftar) dan laporkan False Accept Rate.",
    )
    parser.add_argument("--threshold", type=float, default=THRESHOLD_DEFAULT, help="Ambang batas cosine similarity.")
    args = parser.parse_args()

    if args.init:
        init_database()
    elif args.bootstrap:
        bootstrap_dari_dataset_bawaan()
    elif args.register:
        nama, foto = args.register
        registrasi_wajah(nama, foto)
    elif args.recognize:
        kenali_wajah(args.recognize, threshold=args.threshold)
    elif args.evaluate:
        evaluasi_folder_uji(args.evaluate, threshold=args.threshold)
    elif args.evaluate_unknown:
        folder_unknown = cari_dataset_bawaan("unknown")
        if folder_unknown is None:
            print("Error: dataset bawaan 'dataset-celebrity-small/Newdata/unknown' tidak ditemukan.")
            sys.exit(1)
        evaluasi_unknown(folder_unknown, threshold=args.threshold)
    else:
        print("Silakan tentukan mode: --init, --bootstrap, --register, --recognize, --evaluate, atau --evaluate-unknown")
        parser.print_help()


if __name__ == "__main__":
    main()
