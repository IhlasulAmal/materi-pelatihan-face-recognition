/**
 * app.js - Frontend Face Recognition (Webcam Capture + Fetch ke Backend API)
 *
 * Modul 4B - FrontEnd
 *
 * Endpoint backend yang dipanggil (harus SAMA PERSIS dengan main.py di
 * folder 01_BackEnd_API/Code):
 *   POST   /register?name=<nama>   (form-data: file)
 *   POST   /recognize              (form-data: file)
 *   GET    /persons
 *   DELETE /person/{id}
 */

// Sesuaikan dengan alamat server FastAPI (lihat 01_BackEnd_API/Code/main.py)
const API_BASE_URL = "http://127.0.0.1:8000";

// --- State ---
let currentStream = null;
let capturedBlob = null;

// --- Elemen DOM ---
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const preview = document.getElementById("preview");

const btnStartCamera = document.getElementById("btnStartCamera");
const btnCapture = document.getElementById("btnCapture");
const btnRegister = document.getElementById("btnRegister");
const btnRecognize = document.getElementById("btnRecognize");
const btnRefreshList = document.getElementById("btnRefreshList");

const regName = document.getElementById("regName");
const registerResult = document.getElementById("registerResult");
const recognizeResult = document.getElementById("recognizeResult");
const personTableBody = document.getElementById("personTableBody");
const apiBaseLabel = document.getElementById("apiBaseLabel");

apiBaseLabel.textContent = API_BASE_URL;

// ---------------------------------------------------------------------
// 1. Akses Kamera (WebRTC getUserMedia)
// ---------------------------------------------------------------------

async function startCamera() {
  try {
    currentStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 480, height: 360 },
      audio: false,
    });
    video.srcObject = currentStream;
    btnCapture.disabled = false;
    btnStartCamera.textContent = "Kamera Aktif";
    btnStartCamera.disabled = true;
  } catch (err) {
    alert("Gagal mengakses kamera: " + err.message +
      "\nPastikan izin kamera browser sudah diberikan dan halaman diakses via https/localhost.");
  }
}

// ---------------------------------------------------------------------
// 2. Ambil Foto (capture frame video ke canvas -> blob JPEG)
// ---------------------------------------------------------------------

function captureFrame() {
  const context = canvas.getContext("2d");
  canvas.width = video.videoWidth || 480;
  canvas.height = video.videoHeight || 360;
  context.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(
    (blob) => {
      capturedBlob = blob;
      preview.src = URL.createObjectURL(blob);
      preview.style.display = "block";
      btnRegister.disabled = false;
      btnRecognize.disabled = false;
    },
    "image/jpeg",
    0.92
  );
}

// ---------------------------------------------------------------------
// 3. Registrasi wajah -> POST /register?name=...
// ---------------------------------------------------------------------

async function registerFace() {
  const name = regName.value.trim();
  if (!name) {
    registerResult.textContent = "Nama harus diisi terlebih dahulu.";
    registerResult.className = "result-text error";
    return;
  }
  if (!capturedBlob) {
    registerResult.textContent = "Ambil foto terlebih dahulu.";
    registerResult.className = "result-text error";
    return;
  }

  const formData = new FormData();
  formData.append("file", capturedBlob, "capture.jpg");

  registerResult.textContent = "Mengirim data ke server...";
  registerResult.className = "result-text";

  try {
    const url = `${API_BASE_URL}/register?name=${encodeURIComponent(name)}`;
    const response = await fetch(url, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Registrasi gagal.");
    }

    registerResult.textContent = data.message;
    registerResult.className = "result-text success";
    regName.value = "";
    loadPersons();
  } catch (err) {
    registerResult.textContent = "Error: " + err.message;
    registerResult.className = "result-text error";
  }
}

// ---------------------------------------------------------------------
// 4. Kenali wajah -> POST /recognize
// ---------------------------------------------------------------------

async function recognizeFace() {
  if (!capturedBlob) {
    recognizeResult.innerHTML = `<p class="error">Ambil foto terlebih dahulu.</p>`;
    return;
  }

  const formData = new FormData();
  formData.append("file", capturedBlob, "capture.jpg");

  recognizeResult.innerHTML = `<p>Memproses pengenalan wajah...</p>`;

  try {
    const response = await fetch(`${API_BASE_URL}/recognize`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Pengenalan gagal.");
    }

    if (data.recognized) {
      const confidencePct = (data.confidence * 100).toFixed(1);
      recognizeResult.innerHTML = `
        <p class="success"><strong>Nama:</strong> ${data.name}</p>
        <p class="success"><strong>Confidence:</strong> ${confidencePct}%</p>
        <p class="muted"><strong>Distance:</strong> ${data.distance}</p>
      `;
    } else {
      recognizeResult.innerHTML = `<p class="error">${data.message}</p>`;
    }
  } catch (err) {
    recognizeResult.innerHTML = `<p class="error">Error: ${err.message}</p>`;
  }
}

// ---------------------------------------------------------------------
// 5. Manajemen data -> GET /persons dan DELETE /person/{id}
// ---------------------------------------------------------------------

async function loadPersons() {
  personTableBody.innerHTML = `<tr><td colspan="4" class="muted">Memuat data...</td></tr>`;

  try {
    const response = await fetch(`${API_BASE_URL}/persons`);
    const persons = await response.json();

    if (!persons.length) {
      personTableBody.innerHTML = `<tr><td colspan="4" class="muted">Belum ada wajah terdaftar.</td></tr>`;
      return;
    }

    personTableBody.innerHTML = "";
    persons.forEach((person) => {
      const tanggal = new Date(person.created_at * 1000).toLocaleString("id-ID");
      const row = document.createElement("tr");
      row.innerHTML = `
        <td>${person.id}</td>
        <td>${person.name}</td>
        <td>${tanggal}</td>
        <td><button class="btn btn-danger btn-small" data-id="${person.id}">Hapus</button></td>
      `;
      personTableBody.appendChild(row);
    });

    document.querySelectorAll(".btn-danger").forEach((btn) => {
      btn.addEventListener("click", () => deletePerson(btn.dataset.id));
    });
  } catch (err) {
    personTableBody.innerHTML = `<tr><td colspan="4" class="error">Gagal memuat data: ${err.message}</td></tr>`;
  }
}

async function deletePerson(id) {
  if (!confirm(`Hapus data dengan id=${id}?`)) return;

  try {
    const response = await fetch(`${API_BASE_URL}/person/${id}`, { method: "DELETE" });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Gagal menghapus data.");
    }

    loadPersons();
  } catch (err) {
    alert("Error: " + err.message);
  }
}

// ---------------------------------------------------------------------
// Event Listeners
// ---------------------------------------------------------------------

btnStartCamera.addEventListener("click", startCamera);
btnCapture.addEventListener("click", captureFrame);
btnRegister.addEventListener("click", registerFace);
btnRecognize.addEventListener("click", recognizeFace);
btnRefreshList.addEventListener("click", loadPersons);

// Muat daftar orang saat halaman dibuka
window.addEventListener("DOMContentLoaded", loadPersons);
