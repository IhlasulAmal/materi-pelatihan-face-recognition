# Face Recognition Training — Notebook Bundle

Bundel minimal ini berisi empat notebook untuk empat hari pelatihan. Struktur
folder jangan diubah karena notebook mengimpor implementasi dari folder `Code/`
dan membaca gambar dari `assets/` serta `dataset-celebrity-small/`.

## Isi

1. `01_Pengenalan_Face_Recognition.ipynb`
2. `02_Algoritma_Face_Recognition.ipynb`
3. `03_Library_Face_Recognition.ipynb`
4. `04_Membangun_Aplikasi_Face_Recognition.ipynb`

Setiap notebook memiliki agenda sekitar 180 menit.

## Instalasi

Gunakan Python 3.10–3.12. Python 3.12 disarankan.

### Windows PowerShell

Karena beberapa dependency memiliki path internal panjang, gunakan virtual
environment di lokasi pendek:

```powershell
uv venv --python 3.12 C:\venvs\face-notebooks
uv pip install --python C:\venvs\face-notebooks\Scripts\python.exe -r requirements-notebooks.txt
C:\venvs\face-notebooks\Scripts\python.exe -m jupyter lab
```

### macOS/Linux

```bash
uv venv --python 3.12 .venv-notebooks
uv pip install --python .venv-notebooks -r requirements-notebooks.txt
.venv-notebooks/bin/python -m jupyter lab
```

Buka notebook secara berurutan dari Modul 01 sampai Modul 04. Saat pelatihan,
jangan langsung memakai **Run All**; berhenti pada bagian **Giliran Peserta**
dan mini-project.

## Bagian Opsional

Sel default tidak membutuhkan kredensial cloud atau server eksternal. Bagian
berikut hanya berjalan bila diaktifkan dan prasyaratnya tersedia:

- Webcam lokal
- Docker/CompreFace dan API key
- AWS Rekognition atau Azure Face API
- InsightFace native package dan model buffalo
- dlib serta `shape_predictor_68_face_landmarks.dat`

Semua bagian default dapat dijalankan tanpa komponen opsional tersebut.
