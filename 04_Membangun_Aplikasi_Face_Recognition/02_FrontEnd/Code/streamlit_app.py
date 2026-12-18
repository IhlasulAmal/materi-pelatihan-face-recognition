"""
streamlit_app.py - Alternatif Frontend Face Recognition menggunakan Streamlit

Modul 4B - FrontEnd (versi alternatif yang lebih sederhana dibanding HTML+JS)

Menggunakan komponen bawaan Streamlit `st.camera_input` untuk mengakses
webcam (via browser, sama seperti getUserMedia di balik layar), lalu
mengirim gambar ke Backend API (lihat 01_BackEnd_API/Code/main.py) melalui
library `requests`.

Endpoint backend yang dipanggil (harus SAMA PERSIS dengan main.py):
    POST   /register?name=<nama>   (form-data: file)
    POST   /recognize              (form-data: file)
    GET    /persons
    DELETE /person/{id}

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run streamlit_app.py
"""

import os
from datetime import datetime

import requests
import streamlit as st

# Sesuaikan dengan alamat server FastAPI (lihat 01_BackEnd_API/Code/main.py).
# Bisa di-override lewat environment variable API_BASE_URL (dipakai saat
# menjalankan lewat Docker Compose, di mana backend diakses lewat nama
# service, mis. http://backend:8000).
API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Face Recognition - Streamlit", page_icon=":camera:", layout="centered")

st.title("Face Recognition App (Streamlit)")
st.caption("Modul 4B — Alternatif frontend sederhana menggunakan Streamlit")

with st.sidebar:
    st.header("Pengaturan")
    api_url = st.text_input("API Base URL", value=API_BASE_URL)
    st.markdown("---")
    st.write("Pastikan backend FastAPI sudah berjalan:")
    st.code("uvicorn main:app --reload", language="bash")

tab_register, tab_recognize, tab_manage = st.tabs(
    ["Registrasi Wajah", "Kenali Wajah", "Manajemen Data"]
)

# ---------------------------------------------------------------------
# Tab 1: Registrasi
# ---------------------------------------------------------------------
with tab_register:
    st.subheader("Daftarkan Wajah Baru")
    name = st.text_input("Nama", key="reg_name")
    photo = st.camera_input("Ambil foto wajah untuk registrasi", key="reg_camera")

    if st.button("Daftarkan", type="primary", disabled=not (name and photo)):
        with st.spinner("Mengirim data ke server..."):
            try:
                files = {"file": ("capture.jpg", photo.getvalue(), "image/jpeg")}
                response = requests.post(
                    f"{api_url}/register",
                    params={"name": name},
                    files=files,
                    timeout=60,
                )
                data = response.json()
                if response.ok:
                    st.success(data.get("message", "Registrasi berhasil."))
                else:
                    st.error(data.get("detail", "Registrasi gagal."))
            except requests.exceptions.ConnectionError:
                st.error(f"Tidak dapat terhubung ke backend di {api_url}. Pastikan server berjalan.")

# ---------------------------------------------------------------------
# Tab 2: Pengenalan
# ---------------------------------------------------------------------
with tab_recognize:
    st.subheader("Kenali Wajah")
    photo = st.camera_input("Ambil foto wajah untuk dikenali", key="rec_camera")

    if st.button("Kenali Wajah", type="primary", disabled=photo is None):
        with st.spinner("Memproses pengenalan wajah..."):
            try:
                files = {"file": ("capture.jpg", photo.getvalue(), "image/jpeg")}
                response = requests.post(f"{api_url}/recognize", files=files, timeout=60)
                data = response.json()

                if response.ok:
                    if data.get("recognized"):
                        confidence_pct = data["confidence"] * 100
                        st.success(f"Wajah dikenali sebagai: **{data['name']}**")
                        st.metric("Confidence Score", f"{confidence_pct:.1f}%")
                        st.caption(f"Distance: {data.get('distance')}")
                    else:
                        st.warning(data.get("message", "Wajah tidak dikenali."))
                else:
                    st.error(data.get("detail", "Pengenalan gagal."))
            except requests.exceptions.ConnectionError:
                st.error(f"Tidak dapat terhubung ke backend di {api_url}. Pastikan server berjalan.")

# ---------------------------------------------------------------------
# Tab 3: Manajemen Data
# ---------------------------------------------------------------------
with tab_manage:
    st.subheader("Daftar Wajah Terdaftar")

    if st.button("Muat Ulang Daftar"):
        st.rerun()

    try:
        response = requests.get(f"{api_url}/persons", timeout=30)
        persons = response.json() if response.ok else []
    except requests.exceptions.ConnectionError:
        persons = []
        st.error(f"Tidak dapat terhubung ke backend di {api_url}. Pastikan server berjalan.")

    if not persons:
        st.info("Belum ada wajah terdaftar.")
    else:
        for person in persons:
            col1, col2, col3 = st.columns([1, 3, 1])
            tanggal = datetime.fromtimestamp(person["created_at"]).strftime("%d-%m-%Y %H:%M")
            col1.write(f"#{person['id']}")
            col2.write(f"**{person['name']}** — terdaftar {tanggal}")
            if col3.button("Hapus", key=f"del_{person['id']}"):
                del_response = requests.delete(f"{api_url}/person/{person['id']}", timeout=30)
                if del_response.ok:
                    st.success(f"Data id={person['id']} dihapus.")
                    st.rerun()
                else:
                    st.error("Gagal menghapus data.")
