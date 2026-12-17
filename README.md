# SMART DESK FOCUS ASSISTANT

Systeme de surveillance de l'attention en temps reel, base sur une webcam et le Deep Learning.
Tous les modeles sont **entraines from scratch** (poids aleatoires, aucun poids pre-entraine).

## Presentation

L'application analyse le flux webcam d'un etudiant et determine son etat :
**Focused**, **Drowsy** ou **Distracted**, avec des alertes vocales.

## Architecture generale

Webcam -> detection du visage -> classification des yeux (Open / Closed) -> detection de telephone
-> moteur d'attention (`attention_engine.py`) -> etat + alerte vocale.

## Les trois modeles

| # | Modele | Tache | Technologie |
|---|---|---|---|
| 1 | Face Detection | Detecter le visage | YOLOv8 from scratch (Ultralytics) |
| 2 | Eye State Classification | Classer les yeux Open / Closed | CNN personnalise (PyTorch) |
| 3 | Phone Detection | Detecter les smartphones | YOLOv8 from scratch (Ultralytics) |

## Technologies

Python 3.11, PyTorch, Torchvision, Ultralytics (YOLOv8), OpenCV, NumPy, Matplotlib,
Scikit-learn, Pyttsx3.

## Structure des dossiers

    smart-desk-focus/
    |-- datasets/   (face, eyes, phone)
    |-- models/     (face_detection, eye_classification, phone_detection)
    |-- src/        (webcam, face_detector, eye_classifier, phone_detector, attention_engine, alerts)
    |-- configs/    (fichiers YAML de configuration)
    |-- tests/      (test_environment.py)
    |-- docs/       (documentation)
    |-- app.py
    |-- requirements.txt

Details : `docs/PROJECT_STRUCTURE.md`.

## Installation (Windows, VS Code, PowerShell)

1. Creer et activer l'environnement virtuel (Python 3.11) :

        py -3.11 -m venv .venv
        .venv\Scripts\Activate.ps1
        python -m pip install --upgrade pip

2. Installer **PyTorch et Torchvision en premier**, avec la commande generee par le selecteur
   officiel (OS : Windows, Package : Pip, Language : Python, Compute Platform : une version CUDA
   compatible avec votre driver) : https://pytorch.org/get-started/locally/

3. Installer ensuite les autres dependances :

        pip install -r requirements.txt

   Ne jamais installer `ultralytics` avant PyTorch : il pourrait installer une version CPU.

## Verifier le GPU

    nvidia-smi
    python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
    python tests/test_environment.py

Le test doit indiquer que CUDA est disponible et que le GPU NVIDIA RTX 4050 est detecte.

## Entrainement YOLOv8 from scratch

Voir `docs/YOLO_FROM_SCRATCH.md`. Aucun poids pre-entraine ne doit etre utilise.

## Etat du projet

Etape 1 : preparation de l'environnement (en cours). Datasets et modeles : a venir.
