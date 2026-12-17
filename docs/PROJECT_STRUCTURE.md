# Role de chaque dossier et fichier

| Element | Role |
|---|---|
| `datasets/face/` | Images et annotations YOLO pour la detection de visages (Modele 1) |
| `datasets/eyes/` | Images d'yeux classees Open / Closed (Modele 2) |
| `datasets/phone/` | Images et annotations YOLO pour la detection de telephones (Modele 3) |
| `models/face_detection/` | Poids et resultats d'entrainement du Modele 1 |
| `models/eye_classification/` | Poids et resultats d'entrainement du Modele 2 |
| `models/phone_detection/` | Poids et resultats d'entrainement du Modele 3 |
| `src/webcam.py` | Capture du flux webcam |
| `src/face_detector.py` | Inference du detecteur de visages |
| `src/eye_classifier.py` | Inference du CNN Open / Closed |
| `src/phone_detector.py` | Inference du detecteur de telephones |
| `src/attention_engine.py` | Regles de decision : Focused / Drowsy / Distracted |
| `src/alerts.py` | Alertes vocales (pyttsx3) |
| `configs/` | Fichiers de configuration (datasets YOLO, parametres) |
| `tests/` | Tests de l'environnement et, plus tard, des modules |
| `docs/` | Documentation du projet |
| `app.py` | Point d'entree de l'application |
| `requirements.txt` | Dependances Python (hors PyTorch/Torchvision) |

Les datasets et les poids ne sont pas versionnes dans Git (voir `.gitignore`).
