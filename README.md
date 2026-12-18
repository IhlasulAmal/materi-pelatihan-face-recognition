# Materi Pelatihan Face Recognition (4 Hari)

Bundel notebook pelatihan **Face Recognition** yang disusun untuk kegiatan asisten dosen. Terdiri dari empat modul (±180 menit per modul):

1. **Pengenalan Face Recognition** — dasar pengolahan citra
2. **Algoritma Face Recognition** — deteksi wajah (Haar, MTCNN), alignment (dlib, MediaPipe), ekstraksi fitur/embedding, t-SNE, database wajah
3. **Library Face Recognition** — DeepFace, InsightFace, CompreFace, serta API cloud (AWS Rekognition, Azure Face)
4. **Membangun Aplikasi Face Recognition** — backend API (FastAPI) dan frontend (HTML/JS dan Streamlit)

Panduan instalasi dan cara memakai notebook ada di [README_NOTEBOOKS.md](README_NOTEBOOKS.md).

## Dataset

Folder `dataset-celebrity-small/` (foto selebriti untuk latihan pengenalan wajah) **tidak disertakan** di repositori ini. Siapkan dataset sendiri dengan struktur:

```
dataset-celebrity-small/
└── Newdata/
    ├── train/<nama_orang>/*.jpg
    └── val/<nama_orang>/*.jpg
```

## Catatan

Kunci API pada contoh kode (`compreface_client.py`, `azure_face_api_demo.py`, dll.) masih berupa placeholder. Isi dengan kunci milik sendiri dan jangan di-commit.
