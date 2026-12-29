"""Interface web : streamlit run app.py"""
import io, os
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps

from train import EVAL_TF, build_model

MODEL = os.getenv("MODEL", Path(__file__).with_name("model.pt"))


@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_modele():
    """Charge le modèle une seule fois, au premier lancement."""
    ckpt = torch.load(MODEL, map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["threshold"]


def ouvrir(fichier):
    """Retourne l'image à l'endroit (photos de téléphone), ou None si elle est illisible."""
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(fichier.getvalue()))).convert("RGB")
    except OSError:
        return None


@torch.no_grad()
def score_dommage(model, image):
    return model(EVAL_TF(image).unsqueeze(0)).softmax(1)[0, 0].item()


def pourcent(x):
    return f"{100 * x:.1f} %".replace(".", ",")


st.set_page_config(page_title="Contrôle des colis", page_icon="📦", layout="wide")
st.title("Contrôle des colis")
st.write("Ajoutez des photos de colis pour repérer ceux qui semblent endommagés.")

model, seuil = charger_modele()
fichiers = st.file_uploader("Photos de colis", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)

if not fichiers:
    st.info("Aucune photo pour le moment. Vous pouvez en ajouter plusieurs à la fois.")
    st.stop()

# Analyse de chaque photo
resultats = []
with st.spinner("Analyse en cours…"):
    for f in fichiers:
        image = ouvrir(f)
        if image is None:
            st.error(f"{f.name} : ce fichier n'est pas une image lisible.")
        else:
            resultats.append((score_dommage(model, image), f.name, image))
resultats.sort(key=lambda r: r[0], reverse=True)  # les plus suspects en premier

# Bilan
alertes = sum(score >= seuil for score, _, _ in resultats)
a, b, c = st.columns(3)
a.metric("Colis analysés", len(resultats))
b.metric("À inspecter", alertes)
c.metric("Sans dommage détecté", len(resultats) - alertes)

if st.toggle("Afficher seulement les colis à inspecter"):
    resultats = [r for r in resultats if r[0] >= seuil]

# Une carte par colis, trois par ligne
for debut in range(0, len(resultats), 3):
    for colonne, (score, nom, image) in zip(st.columns(3), resultats[debut:debut + 3]):
        with colonne.container(border=True):
            st.image(ImageOps.pad(image, (600, 450), color="white"))
            if score >= seuil:
                st.error("**Alerte : à inspecter**")
            else:
                st.success("**Aucun dommage détecté**")
            st.progress(score, text=f"Score de dommage : {pourcent(score)}")
            st.caption(nom)

st.caption(f"Alerte à partir d'un score de {pourcent(seuil)}. Le modèle peut se tromper : en cas de doute, inspectez le colis.")
