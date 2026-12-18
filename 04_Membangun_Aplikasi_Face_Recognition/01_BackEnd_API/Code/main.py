"""
main.py - Backend API Face Recognition Sederhana
=================================================

Modul   : 04 - Membangun Aplikasi Face Recognition Sederhana
Subtopik: 04A - BackEnd API (FastAPI)

Aplikasi FastAPI ini menyediakan API untuk:
- Registrasi wajah baru (upload foto -> ekstrak embedding -> simpan ke SQLite)
- Pengenalan wajah (upload foto -> ekstrak embedding -> bandingkan dengan
  seluruh embedding yang tersimpan -> kembalikan nama + confidence score)
- Melihat daftar orang yang terdaftar
- Menghapus data orang berdasarkan id

Library ekstraksi embedding menggunakan DeepFace (model Facenet). DeepFace
dipilih karena mudah dipasang, mendukung banyak model (Facenet, ArcFace,
VGG-Face, dsb), dan otomatis melakukan deteksi wajah sebelum ekstraksi.

Cara menjalankan (lihat juga README.md):
    pip install -r requirements.txt
    uvicorn main:app --reload

Dokumentasi otomatis (Swagger UI) tersedia di: http://127.0.0.1:8000/docs
"""

import io
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager, contextmanager
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Konfigurasi umum
# ---------------------------------------------------------------------------

DB_PATH = os.environ.get(
    "DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_recognition.db")
)
UPLOAD_DIR = os.environ.get(
    "UPLOAD_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Model DeepFace yang digunakan untuk ekstraksi embedding.
# Facenet menghasilkan vektor embedding berdimensi 128.
MODEL_NAME = "Facenet"
DETECTOR_BACKEND = "opencv"  # cepat dan cukup akurat untuk keperluan latihan

# Ambang batas (threshold) jarak cosine distance untuk menganggap wajah "match".
# Semakin kecil jarak, semakin mirip. Nilai ini hasil percobaan umum untuk Facenet.
RECOGNITION_THRESHOLD = 0.40

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_FILE_SIZE_MB = 5

# ---------------------------------------------------------------------------
# Inisialisasi FastAPI
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan handler: kode sebelum `yield` dijalankan sekali saat server
    START, kode sesudahnya saat server SHUTDOWN.

    Di sini kita memastikan tabel SQLite sudah dibuat sebelum request
    pertama masuk. (Cara lama `@app.on_event("startup")` sudah deprecated
    pada FastAPI versi baru dan akan dihapus.)
    """
    init_db()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Face Recognition API",
    description=(
        "API sederhana untuk registrasi dan pengenalan wajah. "
        "Dibangun dengan FastAPI + DeepFace + SQLite sebagai bahan pelatihan "
        "Modul 4: Membangun Aplikasi Face Recognition Sederhana."
    ),
    version="1.0.0",
)

# Mengizinkan akses dari frontend (mis. file HTML/JS lokal atau Streamlit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Database helper (SQLite)
# ---------------------------------------------------------------------------

@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                embedding TEXT NOT NULL,
                image_path TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )


# ---------------------------------------------------------------------------
# Skema response (Pydantic)
# ---------------------------------------------------------------------------

class PersonOut(BaseModel):
    id: int
    name: str
    created_at: float


class RegisterResponse(BaseModel):
    id: int
    name: str
    message: str


class RecognizeResponse(BaseModel):
    recognized: bool
    name: Optional[str] = None
    confidence: Optional[float] = None
    distance: Optional[float] = None
    message: str


class DeleteResponse(BaseModel):
    id: int
    message: str


# ---------------------------------------------------------------------------
# Helper: validasi & ekstraksi embedding
# ---------------------------------------------------------------------------

def validate_image(file: UploadFile, content: bytes):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Tipe file tidak didukung: {file.content_type}. Gunakan JPG atau PNG.",
        )

    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Ukuran file terlalu besar ({size_mb:.2f} MB). Maksimal {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        image = Image.open(io.BytesIO(content))
        image.verify()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File yang diunggah bukan gambar yang valid.",
        )


def extract_embedding(image_path: str) -> List[float]:
    """
    Mengekstrak embedding wajah menggunakan DeepFace.
    Mengembalikan list of float (vektor embedding).

    Jika tidak ada wajah yang terdeteksi pada gambar, DeepFace akan
    melempar exception -> ditangkap dan diteruskan sebagai HTTP 400.
    """
    try:
        from deepface import DeepFace

        result = DeepFace.represent(
            img_path=image_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
        )
        # DeepFace.represent mengembalikan list (bisa lebih dari satu wajah).
        # Untuk keperluan latihan ini, kita ambil wajah pertama saja.
        embedding = result[0]["embedding"]
        return embedding
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Wajah tidak terdeteksi pada gambar: {exc}",
        )
    except ImportError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Library 'deepface' belum terpasang. Jalankan: pip install deepface"
            ),
        )


def cosine_distance(a: List[float], b: List[float]) -> float:
    a = np.array(a)
    b = np.array(b)
    similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(1 - similarity)


def distance_to_confidence(distance: float) -> float:
    """Konversi sederhana jarak -> confidence (0-1) untuk ditampilkan ke user."""
    confidence = max(0.0, 1 - (distance / RECOGNITION_THRESHOLD) * 0.5)
    return round(min(confidence, 1.0), 4)


# ---------------------------------------------------------------------------
# Endpoint: root & health check
# ---------------------------------------------------------------------------

@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Face Recognition API aktif.",
        "docs": "/docs",
        "endpoints": ["/register", "/recognize", "/persons", "/person/{id}"],
    }


# ---------------------------------------------------------------------------
# Endpoint: POST /register
# ---------------------------------------------------------------------------

@app.post("/register", response_model=RegisterResponse, tags=["Face Recognition"])
async def register(name: str, file: UploadFile = File(...)):
    """
    Mendaftarkan wajah baru.

    - **name**: nama orang yang didaftarkan (query/form parameter)
    - **file**: file gambar wajah (JPG/PNG)

    Alur proses:
    1. Validasi file (tipe & ukuran)
    2. Simpan file ke folder uploads/
    3. Ekstraksi embedding wajah menggunakan DeepFace
    4. Simpan nama + embedding (JSON) + path gambar ke SQLite
    """
    if not name or not name.strip():
        raise HTTPException(status_code=400, detail="Nama tidak boleh kosong.")

    content = await file.read()
    validate_image(file, content)

    timestamp = time.time()
    safe_name = "".join(c for c in name if c.isalnum() or c in (" ", "_", "-")).strip()
    filename = f"{safe_name.replace(' ', '_')}_{int(timestamp)}.jpg"
    image_path = os.path.join(UPLOAD_DIR, filename)

    with open(image_path, "wb") as f:
        f.write(content)

    # Jika ekstraksi gagal (mis. wajah tidak terdeteksi), file yang sudah
    # terlanjur ditulis harus dihapus kembali. Tanpa ini, setiap percobaan
    # registrasi yang gagal akan meninggalkan sampah di folder uploads/.
    try:
        embedding = extract_embedding(image_path)
    except HTTPException:
        if os.path.exists(image_path):
            os.remove(image_path)
        raise

    with get_db() as conn:
        cursor = conn.execute(
            "INSERT INTO persons (name, embedding, image_path, created_at) VALUES (?, ?, ?, ?)",
            (name, json.dumps(embedding), image_path, timestamp),
        )
        person_id = cursor.lastrowid

    return RegisterResponse(
        id=person_id,
        name=name,
        message=f"Wajah '{name}' berhasil didaftarkan dengan id={person_id}.",
    )


# ---------------------------------------------------------------------------
# Endpoint: POST /recognize
# ---------------------------------------------------------------------------

@app.post("/recognize", response_model=RecognizeResponse, tags=["Face Recognition"])
async def recognize(file: UploadFile = File(...)):
    """
    Mengenali wajah dari gambar yang diunggah.

    Membandingkan embedding wajah pada gambar dengan seluruh embedding yang
    tersimpan di database menggunakan cosine distance. Mengembalikan nama
    dengan jarak terkecil beserta confidence score jika di bawah threshold.
    """
    content = await file.read()
    validate_image(file, content)

    temp_path = os.path.join(UPLOAD_DIR, f"_recognize_temp_{int(time.time() * 1000)}.jpg")
    with open(temp_path, "wb") as f:
        f.write(content)

    try:
        query_embedding = extract_embedding(temp_path)

        with get_db() as conn:
            rows = conn.execute("SELECT id, name, embedding FROM persons").fetchall()

        if not rows:
            return RecognizeResponse(
                recognized=False,
                message="Belum ada data wajah terdaftar di database.",
            )

        best_match = None
        best_distance = float("inf")

        for row in rows:
            stored_embedding = json.loads(row["embedding"])
            distance = cosine_distance(query_embedding, stored_embedding)
            if distance < best_distance:
                best_distance = distance
                best_match = row["name"]

        if best_distance <= RECOGNITION_THRESHOLD:
            confidence = distance_to_confidence(best_distance)
            return RecognizeResponse(
                recognized=True,
                name=best_match,
                confidence=confidence,
                distance=round(best_distance, 4),
                message=f"Wajah dikenali sebagai '{best_match}'.",
            )
        else:
            return RecognizeResponse(
                recognized=False,
                distance=round(best_distance, 4),
                message="Wajah tidak dikenali (tidak ada kecocokan di atas ambang batas).",
            )
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ---------------------------------------------------------------------------
# Endpoint: GET /persons
# ---------------------------------------------------------------------------

@app.get("/persons", response_model=List[PersonOut], tags=["Manajemen Data"])
def list_persons():
    """Mengembalikan daftar seluruh orang yang terdaftar (tanpa embedding)."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, name, created_at FROM persons ORDER BY created_at DESC"
        ).fetchall()
    return [PersonOut(id=r["id"], name=r["name"], created_at=r["created_at"]) for r in rows]


# ---------------------------------------------------------------------------
# Endpoint: DELETE /person/{id}
# ---------------------------------------------------------------------------

@app.delete("/person/{person_id}", response_model=DeleteResponse, tags=["Manajemen Data"])
def delete_person(person_id: int):
    """Menghapus data orang (beserta file gambar) berdasarkan id."""
    with get_db() as conn:
        row = conn.execute("SELECT id, image_path FROM persons WHERE id = ?", (person_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Data dengan id={person_id} tidak ditemukan.")

        if row["image_path"] and os.path.exists(row["image_path"]):
            os.remove(row["image_path"])

        conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))

    return DeleteResponse(id=person_id, message=f"Data id={person_id} berhasil dihapus.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
