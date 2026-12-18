"""
tsne_visualization.py
=======================
Modul 2C - Feature Extraction | Praktikum Visualisasi Embedding dengan t-SNE

Skrip ini membaca file embeddings.pkl (hasil dari feature_extraction_embedding.py),
mereduksi dimensi embedding (128/512 dimensi) menjadi 2 dimensi menggunakan t-SNE,
lalu menampilkan scatter plot dengan warna berbeda untuk tiap identitas.

Cara pakai:
    python tsne_visualization.py --embeddings embeddings.pkl
    python tsne_visualization.py                       # default: embeddings.pkl di folder saat ini
"""

import argparse
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


def muat_embeddings(path_pickle):
    """Membaca file pickle berisi list dict {'nama', 'file', 'embedding'}."""
    with open(path_pickle, "rb") as f:
        data = pickle.load(f)
    return data


def siapkan_matriks_dan_label(data):
    """
    Mengubah list embedding menjadi:
    - matriks X berukuran (jumlah_sampel, dimensi_embedding)
    - list label (nama orang) sepanjang jumlah_sampel
    """
    matriks_x = np.array([item["embedding"] for item in data])
    label = [item["nama"] for item in data]
    return matriks_x, label


def jalankan_tsne(matriks_x, perplexity=5):
    """
    Menjalankan t-SNE untuk mereduksi embedding berdimensi tinggi menjadi 2D.

    Parameter perplexity mengontrol keseimbangan antara struktur lokal vs
    global saat t-SNE membangun peta 2D. Untuk dataset kecil (puluhan sampel),
    nilai perplexity yang kecil (mis. 5) biasanya lebih sesuai.
    """
    # Perplexity harus lebih kecil dari jumlah sampel agar t-SNE tidak error
    perplexity_aman = min(perplexity, max(1, matriks_x.shape[0] - 1))

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity_aman,
        random_state=42,
        init="pca",
        learning_rate="auto",
    )
    hasil_2d = tsne.fit_transform(matriks_x)
    return hasil_2d


def plot_hasil_tsne(hasil_2d, label, output_path="tsne_plot.png"):
    """Membuat scatter plot 2D dari hasil t-SNE, satu warna per identitas unik."""
    label_unik = sorted(set(label))
    # Catatan: plt.cm.get_cmap() sudah deprecated sejak Matplotlib 3.7 dan
    # dihapus pada 3.11. plt.get_cmap() adalah penggantinya.
    warna_map = plt.get_cmap("tab10", max(len(label_unik), 1))

    plt.figure(figsize=(9, 7))

    for i, nama in enumerate(label_unik):
        idx = [j for j, l in enumerate(label) if l == nama]
        plt.scatter(
            hasil_2d[idx, 0], hasil_2d[idx, 1],
            label=nama, color=warna_map(i), s=80, edgecolors="white",
        )

    plt.title("Visualisasi t-SNE dari Face Embedding")
    plt.xlabel("Dimensi t-SNE 1")
    plt.ylabel("Dimensi t-SNE 2")
    plt.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Plot t-SNE disimpan ke: {output_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualisasi embedding wajah menggunakan t-SNE.")
    parser.add_argument("--embeddings", type=str, default="embeddings.pkl", help="Path ke file embeddings.pkl (default: embeddings.pkl).")
    parser.add_argument("--perplexity", type=int, default=5, help="Nilai perplexity t-SNE (default: 5).")
    args = parser.parse_args()

    try:
        data = muat_embeddings(args.embeddings)
    except FileNotFoundError:
        print(f"Error: file '{args.embeddings}' tidak ditemukan. Jalankan dulu feature_extraction_embedding.py --dataset ...")
        sys.exit(1)

    if len(data) < 2:
        print("Error: dibutuhkan minimal 2 embedding untuk visualisasi t-SNE yang bermakna.")
        sys.exit(1)

    matriks_x, label = siapkan_matriks_dan_label(data)
    print(f"Jumlah sampel embedding : {len(label)}")
    print(f"Dimensi embedding       : {matriks_x.shape[1]}")
    print(f"Jumlah identitas unik   : {len(set(label))}")

    hasil_2d = jalankan_tsne(matriks_x, perplexity=args.perplexity)
    plot_hasil_tsne(hasil_2d, label)


if __name__ == "__main__":
    main()
