"""
feature_extraction_embedding.py
=================================
Modul 2C - Feature Extraction | Praktikum Ekstraksi Embedding Wajah

Skrip ini mendemonstrasikan:
1. Ekstraksi embedding wajah dari model deep learning pretrained (FaceNet
   melalui pustaka facenet-pytorch) untuk seluruh foto pada sebuah folder
   dataset, lalu menyimpannya ke file pickle.
2. Membandingkan dua wajah menggunakan cosine similarity dan Euclidean distance.

Struktur folder dataset yang diharapkan:
    dataset/
        Nama_Orang_1/
            foto1.jpg
            foto2.jpg
        Nama_Orang_2/
            foto1.jpg
            ...

Jika --dataset tidak diisi, skrip otomatis memakai dataset selebriti bawaan
di 'dataset-celebrity-small/Newdata/train' (7 identitas) bila folder tersebut
ditemukan relatif terhadap lokasi repo, sehingga praktikum tetap bisa
dijalankan tanpa menyiapkan foto sendiri terlebih dahulu.

Cara pakai:
    python feature_extraction_embedding.py --dataset dataset/
    python feature_extraction_embedding.py --dataset "../../../dataset-celebrity-large/Celebrities Images"
    python feature_extraction_embedding.py --compare foto1.jpg foto2.jpg
    python feature_extraction_embedding.py                      # otomatis pakai dataset bawaan
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN


def cari_dataset_bawaan(subfolder="train"):
    """
    Menelusuri direktori mulai dari lokasi skrip ini ke atas untuk mencari
    'dataset-celebrity-small/Newdata/<subfolder>' (mis. train/val/unknown).

    Dipakai sebagai fallback ketika --dataset tidak diisi, supaya praktikum
    tetap bisa langsung dijalankan dengan dataset selebriti yang sudah
    disertakan dalam paket ini. Mengembalikan None bila tidak ditemukan
    (mis. folder Code/ ini disalin berdiri sendiri di luar repo).
    """
    mulai = Path(__file__).resolve().parent
    for folder in (mulai, *mulai.parents):
        kandidat = folder / "dataset-celebrity-small" / "Newdata" / subfolder
        if kandidat.is_dir():
            return str(kandidat)
    return None


def muat_model(device):
    """
    Memuat detektor wajah MTCNN (untuk crop wajah) dan model FaceNet
    (InceptionResnetV1, pretrained pada dataset VGGFace2) untuk menghasilkan embedding.
    """
    detektor = MTCNN(image_size=160, margin=20, device=device)
    model_embedding = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    return detektor, model_embedding


def ekstrak_embedding_dari_gambar(path_gambar, detektor, model_embedding, device):
    """
    Alur ekstraksi embedding untuk satu gambar:
    1. Baca gambar dan konversi ke RGB.
    2. Deteksi & crop wajah menggunakan MTCNN (sekaligus alignment sederhana).
    3. Lewatkan hasil crop ke model FaceNet untuk menghasilkan vektor embedding.
    """
    # cv2.imread pada Windows gagal diam-diam untuk path relatif yang mengandung
    # '..' (mis. '../../../dataset-celebrity-large'); path absolut selalu aman.
    frame_bgr = cv2.imread(os.path.abspath(path_gambar))
    if frame_bgr is None:
        print(f"  Peringatan: gagal membaca '{path_gambar}', dilewati.")
        return None

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # MTCNN dari facenet-pytorch langsung mengembalikan tensor wajah yang sudah di-crop
    wajah_tensor = detektor(frame_rgb)
    if wajah_tensor is None:
        print(f"  Peringatan: tidak ada wajah terdeteksi pada '{path_gambar}', dilewati.")
        return None

    with torch.no_grad():
        # Tambahkan dimensi batch (1, C, H, W) sebelum masuk ke model
        embedding = model_embedding(wajah_tensor.unsqueeze(0).to(device))

    # Ubah tensor menjadi numpy array 1 dimensi.
    # InceptionResnetV1 (pretrained="vggface2") menghasilkan 512 nilai float.
    return embedding.squeeze().cpu().numpy()


def bangun_database_embedding(path_dataset, output_path="embeddings.pkl"):
    """
    Menelusuri seluruh folder dataset (satu subfolder = satu identitas),
    mengekstrak embedding tiap foto, lalu menyimpan semuanya ke file pickle.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan device: {device}")

    detektor, model_embedding = muat_model(device)

    daftar_embedding = []  # list of dict: {"nama": ..., "embedding": ..., "file": ...}

    for nama_orang in sorted(os.listdir(path_dataset)):
        folder_orang = os.path.join(path_dataset, nama_orang)
        if not os.path.isdir(folder_orang):
            continue

        print(f"Memproses identitas: {nama_orang}")
        for nama_file in sorted(os.listdir(folder_orang)):
            path_foto = os.path.join(folder_orang, nama_file)
            embedding = ekstrak_embedding_dari_gambar(path_foto, detektor, model_embedding, device)

            if embedding is not None:
                daftar_embedding.append({
                    "nama": nama_orang,
                    "file": nama_file,
                    "embedding": embedding,
                })
                print(f"  {nama_file}: embedding berhasil diekstrak (dimensi={embedding.shape[0]})")

    with open(output_path, "wb") as f:
        pickle.dump(daftar_embedding, f)

    print(f"\nTotal embedding tersimpan: {len(daftar_embedding)}")
    print(f"Database embedding disimpan ke: {output_path}")


def cosine_similarity(vektor_a, vektor_b):
    """Menghitung cosine similarity antara dua vektor embedding."""
    a = vektor_a / (np.linalg.norm(vektor_a) + 1e-10)
    b = vektor_b / (np.linalg.norm(vektor_b) + 1e-10)
    return float(np.dot(a, b))


def euclidean_distance(vektor_a, vektor_b):
    """Menghitung Euclidean distance antara dua vektor embedding."""
    return float(np.linalg.norm(vektor_a - vektor_b))


def bandingkan_dua_wajah(path_foto_a, path_foto_b):
    """Mengekstrak embedding dua foto wajah lalu membandingkannya."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detektor, model_embedding = muat_model(device)

    embedding_a = ekstrak_embedding_dari_gambar(path_foto_a, detektor, model_embedding, device)
    embedding_b = ekstrak_embedding_dari_gambar(path_foto_b, detektor, model_embedding, device)

    if embedding_a is None or embedding_b is None:
        print("Tidak dapat membandingkan: salah satu wajah gagal diekstrak.")
        sys.exit(1)

    sim = cosine_similarity(embedding_a, embedding_b)
    dist = euclidean_distance(embedding_a, embedding_b)

    print(f"Cosine similarity  : {sim:.4f}  (mendekati 1 = sangat mirip)")
    print(f"Euclidean distance : {dist:.4f}  (mendekati 0 = sangat mirip)")

    # Ambang batas contoh (perlu disesuaikan berdasarkan eksperimen nyata)
    threshold_sim = 0.5
    if sim >= threshold_sim:
        print(f"Kesimpulan: kemungkinan wajah yang SAMA (similarity >= {threshold_sim}).")
    else:
        print(f"Kesimpulan: kemungkinan wajah yang BERBEDA (similarity < {threshold_sim}).")


def main():
    parser = argparse.ArgumentParser(description="Ekstraksi embedding wajah & perbandingan similarity.")
    parser.add_argument(
        "--dataset", type=str,
        help="Path folder dataset (satu subfolder per identitas). "
             "Default: dataset-celebrity-small/Newdata/train bawaan, bila ditemukan.",
    )
    parser.add_argument("--compare", nargs=2, metavar=("FOTO_A", "FOTO_B"), help="Bandingkan dua foto wajah.")
    args = parser.parse_args()

    if args.dataset:
        bangun_database_embedding(args.dataset)
    elif args.compare:
        bandingkan_dua_wajah(args.compare[0], args.compare[1])
    else:
        dataset_bawaan = cari_dataset_bawaan("train")
        if dataset_bawaan:
            print(f"--dataset tidak diisi, memakai dataset bawaan: {dataset_bawaan}")
            bangun_database_embedding(dataset_bawaan)
        else:
            print("Silakan tentukan mode: --dataset <folder> atau --compare <fotoA> <fotoB>")
            parser.print_help()


if __name__ == "__main__":
    main()
