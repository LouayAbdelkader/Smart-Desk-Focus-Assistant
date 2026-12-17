# Entrainer YOLOv8 from scratch (sans poids pre-entraines)

Ce document est une preparation. Aucun entrainement n'est lance a ce stade.

## Principe

Avec Ultralytics, la facon de creer le modele determine l'initialisation :

| Ecriture | Effet |
|---|---|
| `YOLO("yolov8n.yaml")` | Construit l'architecture depuis la config, poids **aleatoires** (from scratch) |
| `YOLO("yolov8n.pt")` | Charge des poids **pre-entraines** (INTERDIT dans ce projet) |

Regles du projet :
1. Toujours utiliser un fichier `.yaml`, jamais un `.pt`.
2. Passer `pretrained=False` a l'entrainement.
3. Ne jamais utiliser `model.load(...)` ni `YOLO("xxx.pt")`.

## Exemple (pour plus tard, NE PAS LANCER MAINTENANT)

```python
from ultralytics import YOLO

model = YOLO("yolov8n.yaml")      # architecture seule, poids aleatoires
model.train(
    data="configs/face.yaml",
    pretrained=False,             # aucun poids pre-entraine
    device=0,                     # GPU CUDA
    epochs=100,
    imgsz=640,
    batch=4,                      # depart prudent (RTX 4050 : 6 Go de VRAM) ; tester 8 ensuite
)
```

## Points de vigilance

- **Verifier que la config existe dans la version installee.** Une fois Ultralytics installe :

```powershell
python -c "import ultralytics, pathlib; p = pathlib.Path(ultralytics.__file__).parent / 'cfg' / 'models'; print(sorted(x.as_posix() for x in p.rglob('yolov8*.yaml')))"
```

  Si `yolov8.yaml` n'apparait pas dans cette version, nous adapterons le choix de la config.

- **Telechargements automatiques.** Ultralytics peut telecharger de lui-meme certains fichiers
  pendant l'entrainement (par exemple une police pour les graphiques, ou un petit modele pour
  la verification AMP). A surveiller dans les logs au premier entrainement. Si un modele `.pt`
  est telecharge pour la verification AMP, il ne sert qu'a ce test et pas a initialiser
  l'entrainement ; on pourra desactiver ce test avec `amp=False` si vous souhaitez
  eviter tout poids pre-entraine sur le disque (entrainement plus lent). A confirmer sur la
  version retenue.
- **Entrainement from scratch** : il demande plus d'images et d'epoques qu'un fine-tuning.
- **VRAM 6 Go** : commencer avec `yolov8n` et `batch=4`, puis tester `batch=8` selon la memoire GPU disponible (`nvidia-smi`).
- Verification GPU avant tout entrainement : `python tests/test_environment.py`.
