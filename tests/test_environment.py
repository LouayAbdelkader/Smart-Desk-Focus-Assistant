"""
Test de l'environnement - SMART DESK FOCUS ASSISTANT

Verifie : Python, PyTorch, CUDA, GPU NVIDIA RTX 4050, OpenCV, webcam.

Utilisation (depuis la racine du projet, environnement active) :
    python tests/test_environment.py
    python tests/test_environment.py --show        # affiche 5 s de flux webcam
    python tests/test_environment.py --camera 1    # autre index de camera
    python tests/test_environment.py --skip-webcam

Aucun modele n'est telecharge ni entraine par ce script.
"""
import argparse
import platform
import sys
import time

OK, FAIL, WARN = "[OK]    ", "[ECHEC] ", "[ATTENTION]"
results = []  # (nom, statut)


def report(name, status, detail=""):
    results.append((name, status))
    print(f"{status} {name}" + (f" : {detail}" if detail else ""))


def check_python():
    v = sys.version_info
    detail = f"{platform.python_version()} ({sys.executable})"
    if (v.major, v.minor) == (3, 11):
        report("Python", OK, detail)
    else:
        report("Python", WARN, detail + " -> version recommandee : 3.11")
    if ".venv" not in sys.executable.lower() and "venv" not in sys.prefix.lower():
        report("Environnement virtuel", WARN, "le .venv ne semble pas active")
    else:
        report("Environnement virtuel", OK, sys.prefix)


def check_torch():
    try:
        import torch
    except Exception as e:
        report("PyTorch", FAIL, f"import impossible : {e}")
        return
    report("PyTorch", OK, f"version {torch.__version__}")
    try:
        import torchvision
        report("Torchvision", OK, f"version {torchvision.__version__}")
    except Exception as e:
        report("Torchvision", FAIL, f"import impossible : {e}")

    cuda_build = torch.version.cuda
    if cuda_build is None:
        report("Build CUDA de PyTorch", FAIL,
               "PyTorch installe est une version CPU (torch.version.cuda = None). "
               "Reinstallez la version CUDA depuis le selecteur officiel.")
        return
    report("Build CUDA de PyTorch", OK, f"CUDA {cuda_build}")

    if not torch.cuda.is_available():
        report("CUDA disponible", FAIL,
               "torch.cuda.is_available() = False (driver NVIDIA ou installation a verifier)")
        return
    report("CUDA disponible", OK, f"{torch.cuda.device_count()} GPU detecte(s)")

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    mem_gb = props.total_memory / 1024 ** 3
    if "4050" in name:
        report("GPU RTX 4050", OK, f"{name} - {mem_gb:.1f} Go VRAM, "
               f"capacite de calcul {props.major}.{props.minor}")
    else:
        report("GPU RTX 4050", WARN, f"GPU detecte : {name} (pas de '4050' dans le nom)")

    try:
        a = torch.rand(1000, 1000, device="cuda")
        b = torch.rand(1000, 1000, device="cuda")
        c = (a @ b).sum().item()
        torch.cuda.synchronize()
        report("Calcul sur GPU", OK, f"multiplication matricielle reussie ({c:.1f})")
    except Exception as e:
        report("Calcul sur GPU", FAIL, str(e))


def check_opencv():
    try:
        import cv2
    except Exception as e:
        report("OpenCV", FAIL, f"import impossible : {e}")
        return None
    report("OpenCV", OK, f"version {cv2.__version__}")
    return cv2


def check_webcam(cv2, index, show):
    if cv2 is None:
        report("Webcam", WARN, "OpenCV indisponible")
        return
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if platform.system() == "Windows" \
        else cv2.VideoCapture(index)
    if not cap.isOpened():
        report("Webcam", WARN,
               f"impossible d'ouvrir la camera {index}. Verifiez : camera branchee, "
               "autorisations Windows (Parametres > Confidentialite > Camera), "
               "application qui utilise deja la camera, autre index (--camera 1).")
        cap.release()
        return
    ok, frame = cap.read()
    if not ok or frame is None:
        report("Webcam", WARN, "camera ouverte mais aucune image lue")
        cap.release()
        return
    h, w = frame.shape[:2]
    report("Webcam", OK, f"index {index}, image lue en {w}x{h}")

    if show:
        print("Affichage du flux 5 secondes (touche 'q' pour quitter)...")
        t0 = time.time()
        while time.time() - t0 < 5:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Test webcam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()
    cap.release()


def check_optional_libs():
    for mod in ["numpy", "matplotlib", "sklearn", "pyttsx3", "ultralytics"]:
        try:
            m = __import__(mod)
            report(mod, OK, f"version {getattr(m, '__version__', 'inconnue')}")
        except Exception as e:
            report(mod, WARN, f"non installe ou erreur : {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--show", action="store_true")
    p.add_argument("--skip-webcam", action="store_true")
    p.add_argument("--skip-optional", action="store_true",
                   help="ne pas tester numpy/matplotlib/sklearn/pyttsx3/ultralytics")
    args = p.parse_args()

    print("=" * 60)
    print("TEST DE L'ENVIRONNEMENT - SMART DESK FOCUS ASSISTANT")
    print("=" * 60)
    check_python()
    check_torch()
    cv2 = check_opencv()
    if not args.skip_webcam:
        check_webcam(cv2, args.camera, args.show)
    if not args.skip_optional:
        check_optional_libs()

    print("=" * 60)
    n_fail = sum(1 for _, s in results if s == FAIL)
    n_warn = sum(1 for _, s in results if s == WARN)
    print(f"Resultat : {len(results)} verifications, {n_fail} echec(s), {n_warn} avertissement(s)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
