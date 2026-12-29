"""Interface web : uvicorn app:app --reload  puis http://127.0.0.1:8000"""
import io, os

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from train import EVAL_TF, build_model

ckpt = torch.load(os.getenv("MODEL", "model.pt"), map_location="cpu", weights_only=True)
model = build_model(pretrained=False)
model.load_state_dict(ckpt["state"])
model.eval()

app = FastAPI(title="Détection de colis endommagés")

PAGE = """<!doctype html><meta charset="utf-8"><title>Contrôle des colis</title>
<style>body{font-family:sans-serif;max-width:600px;margin:40px auto}img{max-width:100%}
li.alerte{color:#c00;font-weight:bold}li.ok{color:#080}</style>
<h1>Contrôle des colis</h1>
<input type="file" id="f" accept="image/*"><p><img id="img"></p>
<h2>Historique</h2><ul id="log"></ul>
<script>
f.onchange = async () => {
  const file = f.files[0]; if (!file) return;
  img.src = URL.createObjectURL(file);
  const body = new FormData(); body.append("file", file);
  const r = await fetch("/predict", {method: "POST", body});
  const d = await r.json();
  const li = document.createElement("li");
  li.className = r.ok && !d.alerte ? "ok" : "alerte";
  li.textContent = file.name + " : " + (r.ok
    ? (d.alerte ? "ALERTE, à inspecter" : "intact") + " (score endommagé " + (100*d.score).toFixed(1) + " %)"
    : d.detail);
  log.prepend(li); f.value = "";
};
</script>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Fichier image invalide")
    with torch.no_grad():
        score = model(EVAL_TF(image).unsqueeze(0)).softmax(1)[0, 0].item()
    return {"score": score, "alerte": score >= ckpt["threshold"]}
