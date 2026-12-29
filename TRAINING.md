# How the model was trained

Goal: look at a parcel photo and say `endommage` (damaged) or `intact`.

## 1. The data

- Source: https://universe.roboflow.com/vidit-joczn/my-first-project-fwsf7 (licence CC BY 4.0)
- The ZIP had 581 images. We used 580: one damaged parcel was in both `valid` and
  `test`, so its `valid` copy was left out.
- Folders were renamed: `valid` -> `val`, `damaged` -> `endommage`.

| Set | endommage | intact | Used for |
|---|---|---|---|
| train | 177 | 237 | learning |
| val | 35 | 45 | choosing the best epoch and the alert threshold |
| test | 43 | 43 | final exam, never used to choose anything |

## 2. The model

We use **ResNet18**, a neural network already trained on ImageNet (over a million photos).
It already recognises edges, shapes and textures. We replace its last layer with a new one
that has 2 outputs: `endommage` and `intact`. Then we continue training the whole
network on our photos. This is called **transfer learning**. It helps when we have few images.

## 3. The training steps (`train.py`)

1. **Prepare each image:** 224 x 224 pixels, with normalised colours.
2. **Change the training images randomly:** crop, flip, small rotation, colour changes.
   The model sees more variety. This is **data augmentation**. It is not used on val or test.
3. **Predict:** the model looks at 32 images at a time (a **batch**).
4. **Measure the error:** this is the **loss** (cross-entropy). The smaller class gets more
   weight, because there are fewer damaged images than intact ones.
5. **Correct the model:** the AdamW optimiser changes the weights a little
   (learning rate 0.0001).
6. **Repeat:** one pass over all training images is an **epoch**. We did 15.
7. **Keep the best epoch:** the one with the lowest validation loss.

Command:

    python train.py --data data --epochs 15

## 4. What happened

| Epoch | train_loss | val_loss |
|---|---|---|
| 1 | 0.4215 | 0.4371 |
| **3 (kept)** | **0.1634** | **0.4347** |
| 15 | 0.0125 | 0.6842 |

After epoch 3, the training error kept going down but the validation error went up.
The model was starting to memorise the training images. This is **overfitting**.

## 5. The alert threshold

The model gives a damage score from 0 to 1. The alert starts at **0.130**.
This value was chosen on validation, to catch at least 95 % of damaged parcels there.
A low threshold misses fewer damaged parcels but gives more false alarms.

## 6. Results on the test set (86 images)

| | Predicted endommage | Predicted intact |
|---|---|---|
| **Really endommage** | 40 | 3 |
| **Really intact** | 14 | 29 |

- **Recall (endommage) = 40 / 43 = 0.93**: share of damaged parcels that were caught.
- **Precision (endommage) = 40 / 54 = 0.74**: share of alerts that were correct.
- **Accuracy = 69 / 86 = 0.80**: share of all answers that were correct.

The 0.95 recall target was reached on validation, but not on test.

## 7. Limits

- The dataset is small, so the results are not very precise.
- Some labels look wrong (for example, a gift box labelled as damaged).
- Many intact images are clean product pictures, while many damaged images show brown
  cardboard. The model may partly learn this style difference instead of the damage.
- Few images look like a real warehouse conveyor belt.
- One camera cannot see every face of a parcel.
