# Détection de colis endommagés

## 1. Installer
    pip install -r requirements.txt

Pour entraîner sur un GPU NVIDIA, installer ensuite la version CUDA :

    pip install --force-reinstall torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

## 2. Préparer les données
    data/train/endommage   data/train/intact
    data/val/endommage     data/val/intact
    data/test/endommage    data/test/intact

Répartition conseillée : 70 / 15 / 15. Les photos d'un même colis (et les copies
augmentées) doivent rester dans un seul ensemble.
Sources possibles (vérifier la qualité des images et la licence) :
- https://universe.roboflow.com/vidit-joczn/intact-or-damaged-asmxc
- https://universe.roboflow.com/sih-yna9n/boxcondition-onzuw
Exporter au format classification, puis renommer les dossiers `endommage` et `intact`.

## 3. Entraîner (GPU gratuit sur Google Colab conseillé)
    python train.py --data data --epochs 15

## 4. Lancer l'application
    streamlit run app.py
Puis ouvrir http://localhost:8501
