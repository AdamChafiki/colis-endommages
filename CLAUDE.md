# Damaged parcel detection (deep learning course project)

## Goal
Classify parcel images as damaged or intact, and alert an operator about suspect parcels.
Context: a warehouse conveyor belt with a camera (future extension, not built yet).

## Files
- `train.py`: ResNet18 transfer learning. Trains, picks the alert threshold on validation, evaluates on test, saves `model.pt`.
- `app.py`: Streamlit app. Loads `model.pt` (or the path in `MODEL`). `app_fastapi.py` is the old FastAPI version.
- `data/{train,val,test}/{endommage,intact}/`: images.

## Commands
    pip install -r requirements.txt
    python train.py --data data --epochs 15
    streamlit run app.py

## Current state
- The code was tested only on synthetic images. There is no real model or real result yet.
- Next step: get a real dataset, train, then analyse the errors.
- Candidate datasets (quality and size not checked):
  - https://universe.roboflow.com/vidit-joczn/intact-or-damaged-asmxc
  - https://universe.roboflow.com/sih-yna9n/boxcondition-onzuw
- Roboflow exports use `valid` and may use other class names: rename to `val`, `endommage`, `intact`.

## Rules
- Class order is `["endommage", "intact"]`: index 0 is the damaged class. Keep it in `train.py` and `app.py`.
- Recall on `endommage` matters most (target 0.95). Always report Precision too.
- Choose the threshold and tune settings on validation only, never on test.
- Keep photos of the same parcel, and augmented copies, in one split.
- Never invent or estimate results. Report only numbers printed by a real run.
- Do not commit `data/` to Git. `model.pt` is committed because the Streamlit Cloud app needs it.
- Code stays simple enough for a student to explain at the presentation.
- The interface and the report are in French. Explain things to me in simple English.

## Report plan
Description, context, data, model, performance, deployment, limits.
Limits to mention: one camera cannot see every face; public images may differ from warehouse images.

## Possible extensions
1. Compare with a small CNN built from scratch.
2. Grad-CAM to show the area that triggered an alert.
3. YOLO detection for several parcels in one image (metrics: IoU, mAP).
