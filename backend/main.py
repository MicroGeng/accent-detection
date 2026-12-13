from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from soundfile import LibsndfileError

from predict import predict_accent

app = FastAPI(title="API Deteksi Aksen")

# Izinkan frontend React lokal mengirim rekaman ke API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://accent-detection.vercel.app",
    ],
    allow_methods=["POST"],
    allow_headers=["*"],
)
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(file: UploadFile):
    if file.size == 0:
        raise HTTPException(status_code=400, detail="File audio kosong.")

    try:
        label = predict_accent(file.file)
    except (LibsndfileError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail="Audio tidak bisa diproses. Coba rekaman MP3 atau WAV yang bisa diputar.",
        ) from error

    return {"predicted_label": label}