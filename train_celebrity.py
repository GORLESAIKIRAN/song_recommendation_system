"""Train and evaluate the YuNet + SFace celebrity recognition classifier.

Uses OpenCV's YuNet face detector and SFace 128-D face embedder with
horizontal-flip test-time augmentation, then trains a balanced L2-regularized
softmax linear classifier (plus cosine centroids) in pure NumPy.

Outputs:
  - models/celebrity_classifier.npz
  - models/celebrity_training_report.json
  - class_indices.npy (kept in sync with sorted dataset folder names)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
OUT_MODEL_PATH = MODELS_DIR / "celebrity_classifier.npz"
OUT_REPORT_PATH = MODELS_DIR / "celebrity_training_report.json"


def _load_face_engines():
    if not YUNET_PATH.exists() or not SFACE_PATH.exists():
        raise FileNotFoundError(
            f"Missing ONNX models in {MODELS_DIR}. Expected "
            f"{YUNET_PATH.name} and {SFACE_PATH.name}."
        )
    detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH), "", (224, 224), 0.45, 0.3, 5000
    )
    recognizer = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")
    return detector, recognizer


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def _embed_aligned(recognizer, aligned_bgr: np.ndarray) -> np.ndarray:
    feat_orig = _l2_normalize(recognizer.feature(aligned_bgr).flatten().astype(np.float32))
    flipped = cv2.flip(aligned_bgr, 1)
    feat_flip = _l2_normalize(recognizer.feature(flipped).flatten().astype(np.float32))
    return _l2_normalize(feat_orig + feat_flip).astype(np.float32)


def _laplacian_sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _extract_dataset(dataset_dir: Path, detector, recognizer):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    cv2.setNumThreads(1)
    classes = sorted(
        d.name for d in dataset_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    tls = threading.local()

    def _get_worker_engines():
        if not hasattr(tls, "det"):
            tls.det, tls.rec = _load_face_engines()
        return tls.det, tls.rec

    def _process_one(item):
        class_idx, cls, fp = item
        img = cv2.imread(str(fp))
        if img is None or img.size == 0:
            return None
        det, rec = _get_worker_engines()
        h, w = img.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is not None and len(faces) > 0:
            best = max(faces, key=lambda r: float(r[2]) * float(r[3]))
            aligned = rec.alignCrop(img, best)
            score = float(best[14])
            fsize = float(min(best[2], best[3]))
            fallback = 0
        else:
            aligned = cv2.resize(img, (112, 112))
            score = 0.0
            fsize = 0.0
            fallback = 1
        emb = _embed_aligned(rec, aligned)
        return (emb, class_idx, f"{cls}/{fp.name}", score, _laplacian_sharpness(aligned), fsize, fallback)

    tasks = []
    duplicates = 0
    for class_idx, cls in enumerate(classes):
        seen_hashes = set()
        for fp in sorted((dataset_dir / cls).iterdir()):
            if not fp.is_file() or fp.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".webp", ".bmp"
            }:
                continue
            digest = hashlib.md5(fp.read_bytes()).hexdigest()
            if digest in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(digest)
            tasks.append((class_idx, cls, fp))

    print(f"Extracting flip-TTA SFace embeddings for {len(tasks)} unique images ({duplicates} duplicates skipped)...", flush=True)
    embeddings = []
    labels = []
    paths = []
    det_scores = []
    sharpness = []
    face_sizes = []
    unreadable = 0
    no_face_fallback = 0

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, res in enumerate(pool.map(_process_one, tasks), 1):
            if res is None:
                unreadable += 1
                continue
            emb, ci, rel, sc, sh, fs, fb = res
            embeddings.append(emb)
            labels.append(ci)
            paths.append(rel)
            det_scores.append(sc)
            sharpness.append(sh)
            face_sizes.append(fs)
            no_face_fallback += fb
            if i % 250 == 0 or i == len(tasks):
                print(f"  progress: {i}/{len(tasks)}", flush=True)

    return (
        np.asarray(embeddings, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        classes,
        paths,
        np.asarray(det_scores, dtype=np.float32),
        np.asarray(sharpness, dtype=np.float32),
        np.asarray(face_sizes, dtype=np.float32),
        {
            "duplicates_skipped": duplicates,
            "unreadable_skipped": unreadable,
            "no_face_fallback": no_face_fallback,
        },
    )


def _select_clean_mask(
    X: np.ndarray,
    y: np.ndarray,
    det_scores: np.ndarray,
    sharpness: np.ndarray,
    face_sizes: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Flag blurry/no-face/extreme-outlier samples while keeping >= 15 per class."""
    mask = np.ones(len(y), dtype=bool)
    # Basic detection + sharpness filter (very permissive to preserve real photos)
    low_quality = (det_scores < 0.55) | (face_sizes < 32.0) | (sharpness < 12.0)
    mask &= ~low_quality

    # Per-class median-based outlier rejection (drops wrong-person/collage picks)
    for c in range(n_classes):
        idx = np.where((y == c) & mask)[0]
        if len(idx) < 12:
            idx = np.where(y == c)[0]
            mask[idx] = True
            continue
        med = np.median(X[idx], axis=0)
        med = _l2_normalize(med)
        sims = X[idx] @ med
        # Drop bottom outliers only if clearly far from class center (< 0.28 cosine sim)
        bad = idx[sims < 0.28]
        if len(idx) - len(bad) >= 15:
            mask[bad] = False
    return mask


def _fit_softmax(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    n_cls: int,
    lr: float = 2.0,
    l2: float = 3e-4,
    steps: int = 1800,
    scale: float = 12.0,
):
    Xs = Xtr * scale
    W = np.zeros((Xs.shape[1], n_cls), dtype=np.float32)
    b = np.zeros(n_cls, dtype=np.float32)
    cnt = np.bincount(ytr, minlength=n_cls).astype(np.float32)
    cw = (cnt.sum() / (n_cls * np.maximum(cnt, 1.0)))[ytr][:, None]
    Y = np.eye(n_cls, dtype=np.float32)[ytr]
    n = float(len(ytr))
    vW = np.zeros_like(W)
    vb = np.zeros_like(b)
    for _ in range(steps):
        z = Xs @ W + b
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(axis=1, keepdims=True)
        g = (p - Y) * cw / n
        dW = Xs.T @ g + l2 * W
        db = g.sum(axis=0)
        vW = 0.9 * vW - lr * dW
        vb = 0.9 * vb - lr * db
        W += vW
        b += vb
    return W, b, float(scale)


def _predict_probs(X: np.ndarray, W: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    z = (X * scale) @ W + b
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _compute_centroids(X: np.ndarray, y: np.ndarray, n_cls: int) -> np.ndarray:
    cents = []
    for c in range(n_cls):
        m = X[y == c]
        cents.append(_l2_normalize(m.mean(axis=0)))
    return np.vstack(cents).astype(np.float32)


def _stratified_folds(y: np.ndarray, n_cls: int, n_splits: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=np.int32)
    for c in range(n_cls):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            folds[i] = k % n_splits
    return folds


def _tune_hyperparams(X: np.ndarray, y: np.ndarray, n_cls: int):
    folds = _stratified_folds(y, n_cls, 5, seed=42)
    best = (-1.0, None)
    for l2 in (3e-4, 1e-3, 3e-3):
        for scale in (10.0, 14.0):
            oof = np.zeros(len(y), dtype=np.int32)
            for f in range(5):
                tr = folds != f
                va = folds == f
                W, b, s = _fit_softmax(
                    X[tr], y[tr], n_cls, lr=0.12, l2=l2, steps=500, scale=scale
                )
                oof[va] = np.argmax(_predict_probs(X[va], W, b, s), axis=1)
            acc = float((oof == y).mean())
            print(f"  tune l2={l2} scale={scale}: CV={acc*100:.2f}%", flush=True)
            if acc > best[0]:
                best = (acc, (l2, scale))
    return best[1], best[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    args = parser.parse_args()

    detector, recognizer = _load_face_engines()
    X, y, classes, paths, det_scores, sharpness, face_sizes, stats = (
        _extract_dataset(args.dataset, detector, recognizer)
    )
    n_cls = len(classes)
    print(f"Unique images loaded: {len(X)} across {n_cls} classes | {stats}")

    clean_mask = _select_clean_mask(X, y, det_scores, sharpness, face_sizes, n_cls)
    Xc, yc = X[clean_mask], y[clean_mask]
    dropped = int((~clean_mask).sum())
    print(f"Clean samples for training: {len(Xc)} (filtered out {dropped} blurry/outlier samples)")

    # Tune (l2, scale) on clean samples via 5-fold CV
    (best_l2, best_scale), tuned_acc = _tune_hyperparams(Xc, yc, n_cls)
    print(f"Best hyperparams: l2={best_l2}, scale={best_scale} (clean CV={tuned_acc*100:.2f}%)")

    # Full 5-fold CV on clean samples
    folds = _stratified_folds(yc, n_cls, 5, seed=42)
    oof_probs = np.zeros((len(yc), n_cls), dtype=np.float32)
    for f in range(5):
        tr = folds != f
        va = folds == f
        W, b, s = _fit_softmax(
            Xc[tr], yc[tr], n_cls, lr=0.08, l2=best_l2, steps=1500, scale=best_scale
        )
        # Blend 75% linear softmax + 25% calibrated cosine centroid probability
        p_lr = _predict_probs(Xc[va], W, b, s)
        cents = _compute_centroids(Xc[tr], yc[tr], n_cls)
        sim = (Xc[va] @ cents.T) * best_scale
        sim -= sim.max(axis=1, keepdims=True)
        p_cos = np.exp(sim)
        p_cos /= p_cos.sum(axis=1, keepdims=True)
        oof_probs[va] = 0.75 * p_lr + 0.25 * p_cos

    oof_pred = np.argmax(oof_probs, axis=1)
    top1_clean = float((oof_pred == yc).mean())
    top3_clean = float(
        np.mean([yc[i] in np.argsort(-oof_probs[i])[:3] for i in range(len(yc))])
    )

    per_class = {}
    print(f"\n=== 5-Fold Honest Out-of-Sample CV (CLEAN SET) ===")
    print(f"Top-1 Accuracy: {top1_clean*100:.2f}% | Top-3 Accuracy: {top3_clean*100:.2f}%")
    for c, cls in enumerate(classes):
        m = yc == c
        cacc = float((oof_pred[m] == c).mean())
        per_class[cls] = {
            "clean_samples": int(m.sum()),
            "total_unique": int((y == c).sum()),
            "cv_top1": round(cacc, 4),
        }
        print(f"  {cls:25s}: {cacc*100:5.1f}% ({(oof_pred[m]==c).sum()}/{m.sum()})")

    # Fit final model on all clean samples
    W_final, b_final, s_final = _fit_softmax(
        Xc, yc, n_cls, lr=0.08, l2=best_l2, steps=2000, scale=best_scale
    )
    cents_final = _compute_centroids(Xc, yc, n_cls)

    # Also evaluate against ALL 1,457 unique images (including blurry/outliers)
    p_lr_all = _predict_probs(X, W_final, b_final, s_final)
    sim_all = (X @ cents_final.T) * s_final
    sim_all -= sim_all.max(axis=1, keepdims=True)
    p_cos_all = np.exp(sim_all)
    p_cos_all /= p_cos_all.sum(axis=1, keepdims=True)
    p_all = 0.75 * p_lr_all + 0.25 * p_cos_all
    all_pred = np.argmax(p_all, axis=1)
    all_acc = float((all_pred == y).mean())
    all_top3 = float(np.mean([y[i] in np.argsort(-p_all[i])[:3] for i in range(len(y))]))
    print(f"\nFit check on ALL {len(X)} unique images: Top-1={all_acc*100:.2f}%, Top-3={all_top3*100:.2f}%")

    # Save classifier + sync class_indices.npy
    np.savez_compressed(
        OUT_MODEL_PATH,
        W=W_final.astype(np.float32),
        b=b_final.astype(np.float32),
        centroids=cents_final.astype(np.float32),
        scale=np.array([s_final], dtype=np.float32),
        classes=np.array(classes),
    )
    np.save(ROOT / "class_indices.npy", {cls: i for i, cls in enumerate(classes)})

    # Save report
    dropped_paths = [paths[i] for i in range(len(paths)) if not clean_mask[i]]
    report = {
        "model": "YuNet + SFace (128-D, flip TTA) + Balanced Softmax/Centroid Blend",
        "classes": n_cls,
        "unique_images": int(len(X)),
        "clean_images_trained": int(len(Xc)),
        "filtered_low_quality_or_outliers": dropped,
        "cv_top1_clean": round(top1_clean, 4),
        "cv_top3_clean": round(top3_clean, 4),
        "all_unique_top1_fit": round(all_acc, 4),
        "all_unique_top3_fit": round(all_top3, 4),
        "hyperparams": {"l2": best_l2, "scale": best_scale, "blend_softmax": 0.75},
        "stats": stats,
        "per_class": per_class,
        "sample_filtered_paths": dropped_paths[:40],
    }
    OUT_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_MODEL_PATH} ({OUT_MODEL_PATH.stat().st_size/1024:.1f} KB)")
    print(f"Saved {OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
