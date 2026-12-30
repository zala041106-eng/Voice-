import os, re, tempfile, subprocess
import numpy as np
import soundfile as sf
import librosa
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def clean_emotion_tags(text: str):
    text = text.replace("[whisper]", "... ").replace("[calm]", "... ")
    text = text.replace("[angry]", "! ").replace("[epic]", "! ")
    text = text.replace("[laugh]", " ... ha ha ... ")
    text = re.sub(r"\[.*?\]", "", text).strip()
    return text

@app.post("/generate")
async def generate(
    ref_audio: UploadFile = File(...),
    ref_text: str = Form(""),
    gen_text: str = Form(...),
    speed: float = Form(0.90),
    pitch: float = Form(-1.0)
):
    with tempfile.TemporaryDirectory() as tmp:
        ref_path = os.path.join(tmp, "ref.wav")
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir, exist_ok=True)

        with open(ref_path, "wb") as f:
            f.write(await ref_audio.read())

        cleaned_text = clean_emotion_tags(gen_text)

        cmd = [
            "f5-tts_infer-cli",
            "--ref_audio", ref_path,
            "--ref_text", ref_text,
            "--gen_text", cleaned_text,
            "--output_dir", out_dir,
            "--speed", str(speed)
        ]
        subprocess.run(cmd, check=True)

        wav_files = [f for f in os.listdir(out_dir) if f.endswith(".wav")]
        raw_out = os.path.join(out_dir, wav_files[0])

        final_out = "/tmp/final_anime_voice.wav"
        y, sr = librosa.load(raw_out, sr=None)
        if abs(pitch) > 0.01:
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=float(pitch))
        sf.write(final_out, y, sr)

        return FileResponse(final_out, media_type="audio/wav", filename="anime_voice.wav")
