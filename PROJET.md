# Mini-projet : détection de colis endommagés

## 1. Quelle architecture de deep learning ?

| Architecture | Sert surtout à | Utilisée ici ? |
|---|---|---|
| **CNN** | images (2D), signaux (1D) | **Oui** : nos données sont des photos |
| RNN | séries temporelles, suites de données | Non : chaque photo est analysée seule, sans ordre dans le temps |
| GAN | générer de nouvelles images | Non : nous voulons classer des images, pas en créer |
| RL (apprentissage par renforcement) | apprendre par essais et récompenses | Non : nous avons déjà des photos avec la bonne réponse |

Notre projet est donc une **classification d'images supervisée avec un CNN 2D**.

## 2. Contexte de l'application

Dans un entrepôt, vérifier chaque colis à la main prend du temps.
L'application analyse la photo d'un colis et répond :

- **Alerte : à inspecter** (le colis semble endommagé) ;
- **Aucun dommage détecté**.

L'opérateur garde la décision finale. Rater un colis endommagé est plus grave
qu'une fausse alerte : nous cherchons donc d'abord un bon **rappel**.

Extension possible, non réalisée : une caméra au-dessus d'un convoyeur.

## 3. Données

- Source : https://universe.roboflow.com/vidit-joczn/my-first-project-fwsf7 (licence CC BY 4.0)
- 581 images dans le fichier d'origine, **580 utilisées** : un même colis était dans
  la validation et dans le test, nous avons retiré sa copie de la validation.

| Ensemble | endommage | intact | Rôle |
|---|---|---|---|
| train | 177 | 237 | apprendre |
| val | 35 | 45 | choisir la meilleure époque et le seuil |
| test | 43 | 43 | évaluation finale |

**Préparation :** images en 224 x 224 pixels, couleurs normalisées.
**Augmentation (train seulement) :** recadrage, miroir, petite rotation, changement de couleurs.

## 4. Modèle de deep learning

Nous utilisons **ResNet18**, un CNN d'environ 11 millions de paramètres.

    photo -> couches de convolution -> 512 caractéristiques -> couche finale -> endommage / intact

- Les **convolutions** repèrent des bords, des textures, puis des formes plus complexes.
- **Transfer learning** : le modèle a déjà appris sur ImageNet (plus d'un million d'images).
  Nous remplaçons sa dernière couche par une couche à 2 sorties, puis nous
  réentraînons tout le réseau sur nos photos. C'est utile quand on a peu de données.

| Réglage | Valeur |
|---|---|
| Fonction de perte | entropie croisée, pondérée selon la taille des classes |
| Optimiseur | AdamW, taux d'apprentissage 0,0001 |
| Taille de lot (batch) | 32 |
| Époques | 15, la meilleure est gardée (époque 3) |
| Matériel | GPU NVIDIA RTX 4050 |

Après l'époque 3, l'erreur d'entraînement baisse encore, mais l'erreur de validation
augmente : c'est du **surapprentissage**. Nous gardons donc l'époque 3.

## 5. Mesure de la performance

Le modèle donne un score de dommage entre 0 et 1. L'alerte commence à **0,130**.
Ce seuil a été choisi sur la validation, pour y atteindre un rappel d'au moins 0,95.

Matrice de confusion sur les 86 images de test :

| | Prédit endommage | Prédit intact |
|---|---|---|
| **Réel endommage** | 40 | 3 |
| **Réel intact** | 14 | 29 |

| Mesure | Résultat | Signification |
|---|---|---|
| Rappel (endommage) | 40 / 43 = **0,93** | part des colis endommagés détectés |
| Précision (endommage) | 40 / 54 = **0,74** | part des alertes justifiées |
| F1 (endommage) | **0,82** | équilibre entre rappel et précision |
| Exactitude (accuracy) | 69 / 86 = **0,80** | part des réponses correctes |

L'objectif de rappel de 0,95 n'est pas tout à fait atteint sur le test.

## 6. Déploiement

**Réalisé : une application Streamlit** (`app.py`), lancée en local. On peut :

- ajouter plusieurs photos à la fois ;
- voir le résultat et le score de chaque colis, les plus suspects en premier ;
- afficher seulement les colis à inspecter.

Commande, depuis le dossier `colis` :

    .\.venv\Scripts\python.exe -m streamlit run app.py

**Non réalisé : Docker.** Il permettrait de regrouper l'application, le modèle et
les bibliothèques pour les lancer de la même façon sur un autre ordinateur.

## 7. Limites

- Peu d'images : les résultats restent peu précis.
- Certaines étiquettes semblent fausses (par exemple, une boîte cadeau classée endommagée).
- Beaucoup d'images « intact » sont des photos publicitaires, alors que beaucoup d'images
  « endommagé » montrent du carton brun. Le modèle peut apprendre cette différence de style.
- Peu d'images ressemblent à un vrai convoyeur d'entrepôt.
- Une seule caméra ne voit pas toutes les faces du colis.

## 8. Améliorations possibles

1. Corriger les étiquettes et ajouter de vraies photos d'entrepôt.
2. Comparer avec un petit CNN créé de zéro.
3. Utiliser Grad-CAM pour montrer la zone qui a déclenché l'alerte.
4. Créer une image Docker.

## 9. Fichiers du projet

| Fichier | Rôle |
|---|---|
| `train.py` | entraîne et évalue le modèle |
| `model.pt` | modèle entraîné et seuil |
| `app.py` | application Streamlit |
| `data/` | images train, val et test |
| `TRAINING.md` | explication détaillée de l'entraînement (en anglais) |
