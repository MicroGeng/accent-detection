import argparse
from pathlib import Path
from typing import BinaryIO

import joblib
import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel

MODEL_PATH = Path(__file__).with_name("v2_final_accent_classifier_bundle.joblib")
SAMPLE_RATE = 16_000

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Letakkan file model di {MODEL_PATH}")

bundle = joblib.load(MODEL_PATH)
classifier = bundle["model"]
backbone_name = bundle["backbone_name"]
chunk_samples = int(SAMPLE_RATE * bundle["chunk_sec"])
stride_samples = int(chunk_samples * (1.0 - bundle["overlap"]))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoFeatureExtractor.from_pretrained(backbone_name)
backbone = AutoModel.from_pretrained(
    backbone_name, output_hidden_states=True
).to(device).eval()

def audio_chunks(audio: np.ndarray) -> list[np.ndarray]:
    """Use the same chunk boundaries and tail rule as the training notebook."""
    if audio.size <= chunk_samples:
        return [audio]

    last_start = audio.size - chunk_samples
    chunks = [
        audio[start : start + chunk_samples]
        for start in range(0, last_start + 1, stride_samples)
    ]
    if last_start % stride_samples >= int(SAMPLE_RATE * 1.5):
        chunks.append(audio[-chunk_samples:])
    return chunks

@torch.inference_mode()
def predict_accent(audio_source: str | Path | BinaryIO) -> str:
    """Return one accent label for a path or an uploaded audio file."""
    audio, _ = librosa.load(audio_source, sr=SAMPLE_RATE, mono=True)
    trimmed, _ = librosa.effects.trim(audio, top_db=35)
    if trimmed.size >= SAMPLE_RATE // 2:
        audio = trimmed
    if audio.size < 400:
        raise ValueError("Rekaman terlalu pendek untuk diproses oleh WavLM.")

    features = []
    for chunk in audio_chunks(audio):
        inputs = processor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        output = backbone(input_values=inputs["input_values"].to(device))
        middle_layers = torch.stack(output.hidden_states[6:11]).mean(dim=0)[0]
        embedding = torch.cat(
            [middle_layers.mean(dim=0), middle_layers.std(dim=0, unbiased=False)]
        )
        features.append(embedding.cpu().numpy())

    feature_matrix = np.stack(features).astype(np.float32, copy=False)
    probabilities = classifier.predict_proba(feature_matrix).mean(axis=0)
    return str(classifier.classes_[probabilities.argmax()])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prediksi aksen dari file audio")
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    print(f"Model: {backbone_name} + Logistic Regression")
    print(f"Prediksi aksen: {predict_accent(args.audio)}")