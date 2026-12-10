"""Reusable inference & classical CV feature extraction for Part B (Flowers Recognition).

Loads pre-trained artifacts from processed_part_b_v3/ and models_part_b_v3/
without retraining. Matches the exact feature pipeline of preprocessing.ipynb.
"""

from pathlib import Path
import json
import cv2
import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.preprocessing import normalize

IMG_SIZE = (128, 128)
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)
VOCAB_SIZE = 256

_SIFT = cv2.SIFT_create()
_DENSE_KPS = [
    cv2.KeyPoint(float(x), float(y_), 16.0)
    for y_ in range(16, 120, 16)
    for x in range(16, 120, 16)
]
_DENSE_KPS_FINE = [
    cv2.KeyPoint(float(x), float(y_), 8.0)
    for y_ in range(24, 108, 16)
    for x in range(24, 108, 16)
]
_ALL_KPS = _DENSE_KPS + _DENSE_KPS_FINE
_KP_XY = np.array([kp.pt for kp in _ALL_KPS])
_MASK_Q = [
    (_KP_XY[:, 0] < 64) & (_KP_XY[:, 1] < 64),
    (_KP_XY[:, 0] >= 64) & (_KP_XY[:, 1] < 64),
    (_KP_XY[:, 0] < 64) & (_KP_XY[:, 1] >= 64),
    (_KP_XY[:, 0] >= 64) & (_KP_XY[:, 1] >= 64),
    (_KP_XY[:, 0] >= 24) & (_KP_XY[:, 0] < 104) & (_KP_XY[:, 1] >= 24) & (_KP_XY[:, 1] < 104),
]


def _l2(v, w=1.0):
    return ((v / (np.linalg.norm(v) + 1e-6)) * w).astype(np.float32)


def _hl2(v, w=1.0):
    return _l2(np.sqrt(np.maximum(v, 0.0)), w=w)


def _hsv_hist(hsv, bins=(8, 6, 4), w=1.0):
    h = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256]).flatten()
    return _hl2(h / (h.sum() + 1e-6), w=w)


def _lab_hist(lab, bins=(4, 8, 8), w=1.0):
    h = cv2.calcHist([lab], [0, 1, 2], None, list(bins), [0, 256, 0, 256, 0, 256]).flatten()
    return _hl2(h / (h.sum() + 1e-6), w=w)


def _hs_2d(hsv, w=1.0):
    h = cv2.calcHist([hsv], [0, 1], None, [18, 6], [0, 180, 0, 256]).flatten()
    return _hl2(h / (h.sum() + 1e-6), w=w)


def _ab_2d(lab, w=1.0):
    h = cv2.calcHist([lab], [1, 2], None, [12, 12], [0, 256, 0, 256]).flatten()
    return _hl2(h / (h.sum() + 1e-6), w=w)


def _lbp(gray_u8, p, r, w=1.0):
    lbp = local_binary_pattern(gray_u8, P=p, R=r, method="uniform")
    nb = p + 2
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, nb + 1), range=(0, nb))
    return _hl2(hist.astype(np.float32) / (hist.sum() + 1e-6), w=w)


def _moments(u8):
    rgb = u8.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    out = []
    for sp in (rgb, hsv, lab):
        out.extend([sp.mean(axis=(0, 1)), sp.std(axis=(0, 1))])
    return np.concatenate(out).astype(np.float32)


def _compute_dense_rootsift(img_u8):
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    _, des = _SIFT.compute(gray, _ALL_KPS)
    des = des.astype(np.float32)
    des /= des.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(des)


def extract_single_feature(u8, bovw_centers, bovw_centers_sq):
    """Extract the 7014-dim classical CV feature vector from a 128x128 RGB uint8 image."""
    h, w = u8.shape[:2]
    gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)

    cy1, cy2, cx1, cx2 = int(h * 0.18), int(h * 0.82), int(w * 0.18), int(w * 0.82)
    iy1, iy2, ix1, ix2 = int(h * 0.32), int(h * 0.68), int(w * 0.32), int(w * 0.68)
    u8_c, gray_c, hsv_c, lab_c = (
        u8[cy1:cy2, cx1:cx2],
        gray[cy1:cy2, cx1:cx2],
        hsv[cy1:cy2, cx1:cx2],
        lab[cy1:cy2, cx1:cx2],
    )
    u8_i, hsv_i, lab_i = u8[iy1:iy2, ix1:ix2], hsv[iy1:iy2, ix1:ix2], lab[iy1:iy2, ix1:ix2]

    hog_full = _l2(hog(gray, **HOG_PARAMS), 1.2)
    gray_c64 = cv2.resize(gray_c, (64, 64), interpolation=cv2.INTER_AREA)
    hog_c = _l2(hog(gray_c64, **HOG_PARAMS), 1.0)
    hog_a = _l2(hog(cv2.resize(lab[:, :, 1], (64, 64), interpolation=cv2.INTER_AREA), **HOG_PARAMS), 0.9)
    hog_b = _l2(hog(cv2.resize(lab[:, :, 2], (64, 64), interpolation=cv2.INTER_AREA), **HOG_PARAMS), 0.9)
    hog_s = _l2(hog(cv2.resize(hsv[:, :, 1], (64, 64), interpolation=cv2.INTER_AREA), **HOG_PARAMS), 0.8)

    col_feats = [
        _hsv_hist(hsv, (8, 6, 4), 1.1),
        _lab_hist(lab, (4, 8, 8), 1.1),
        _hsv_hist(hsv_c, (8, 6, 4), 1.3),
        _lab_hist(lab_c, (4, 8, 8), 1.3),
        _hsv_hist(hsv_i, (6, 4, 3), 1.0),
        _lab_hist(lab_i, (3, 6, 6), 1.0),
        _hs_2d(hsv, 1.0),
        _hs_2d(hsv_c, 1.2),
        _ab_2d(lab, 1.0),
        _ab_2d(lab_c, 1.2),
    ]
    my, mx = h // 2, w // 2
    for gy1, gy2, gx1, gx2 in [(0, my, 0, mx), (0, my, mx, w), (my, h, 0, mx), (my, h, mx, w)]:
        col_feats.append(_hsv_hist(hsv[gy1:gy2, gx1:gx2], (6, 4, 3), 0.75))
        col_feats.append(_lab_hist(lab[gy1:gy2, gx1:gx2], (3, 6, 6), 0.75))

    lbp_feats = np.concatenate([
        _lbp(gray, 8, 1, 0.7),
        _lbp(gray_c64, 16, 2, 0.9),
    ])

    mf, mc, mi = _moments(u8), _moments(u8_c), _moments(u8_i)
    moms = _l2(np.concatenate([mf, mc, mi, mc - mf, mi - mf]), 1.0)

    des = _compute_dense_rootsift(u8)
    des_sq = (des ** 2).sum(axis=1, keepdims=True)
    words = np.argmin(des_sq + bovw_centers_sq[None, :] - 2.0 * (des @ bovw_centers.T), axis=1)
    bg = np.bincount(words, minlength=VOCAB_SIZE).astype(np.float32)
    bovw = [_hl2(bg / (bg.sum() + 1e-6), 1.3)]
    for mq in _MASK_Q:
        bh = np.bincount(words[mq], minlength=VOCAB_SIZE).astype(np.float32)
        bovw.append(_hl2(bh / (bh.sum() + 1e-6), 0.8))

    vec = np.concatenate([hog_full, hog_c, hog_a, hog_b, hog_s, *col_feats, lbp_feats, moms, *bovw])
    return _l2(vec, 1.0)


def _tta_proba(model, x_orig, x_flip):
    """Average class probabilities over original and horizontal-flip views."""
    return 0.5 * (model.predict_proba(x_orig)[0] + model.predict_proba(x_flip)[0])


class FlowerPredictor:
    """Loads saved preprocessing objects and trained classifiers for fast inference."""

    def __init__(self, base_dir=None):
        root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
        proc_dir = root / "processed_part_b_v3"
        models_dir = root / "models_part_b_v3"

        objects = joblib.load(proc_dir / "objects.pkl")
        self.scaler = objects["scaler"]
        self.pca = objects["pca"]
        self.classes = list(objects["classes"])
        bovw = objects["bovw"]
        self.bovw_centers = bovw.cluster_centers_.astype(np.float32)
        self.bovw_centers_sq = (self.bovw_centers ** 2).sum(axis=1)
        self.pca_var = self.pca.explained_variance_.astype(np.float32)

        self.lr_model = joblib.load(models_dir / "logistic_regression.pkl")
        self.knn_bundle = joblib.load(models_dir / "knn_classifier.pkl")
        self.km_bundle = joblib.load(models_dir / "kmeans_clustering.pkl")

        bonus_path = models_dir / "bonus_ensemble.pkl"
        self.bonus_bundle = joblib.load(bonus_path) if bonus_path.exists() else None

        meta_path = models_dir / "metadata.json"
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.test_acc = {
            str(k): float(v)
            for k, v in self.metadata.get("test_accuracy", {}).items()
        }
        if self.bonus_bundle is not None:
            bonus_acc = self.bonus_bundle.get("test_accuracy", {})
            for k, v in bonus_acc.items():
                self.test_acc[str(k)] = float(v)
            if "Soft Voting (Top 3)" in bonus_acc:
                self.test_acc["Bonus Ensemble"] = float(bonus_acc["Soft Voting (Top 3)"])

    def _predict_bonus(self, s_orig, s_flip, p_raw, lr_probs, knn_probs):
        """Run Part B bonus ensemble models (Soft Voting, RBF SVM, Bagging, Boosting, Stacking)."""
        p_norm = normalize(p_raw)
        svm_probs = _tta_proba(self.bonus_bundle["rbf_svm"], p_norm[:1], p_norm[1:2])
        bag_probs = _tta_proba(self.bonus_bundle["bagging_lr"], s_orig, s_flip)
        hgb_dim = int(self.bonus_bundle.get("hgb_n_pca", 120))
        hgb_probs = _tta_proba(
            self.bonus_bundle["hgb"], p_raw[:1, :hgb_dim], p_raw[1:2, :hgb_dim]
        )

        stack_x = np.hstack([lr_probs, svm_probs, hgb_probs, knn_probs])[None, :]
        stack_probs = self.bonus_bundle["stacking_meta_lr"].predict_proba(stack_x)[0]

        voting_probs = (lr_probs + svm_probs + bag_probs) / 3.0
        voting_idx = int(np.argmax(voting_probs))

        def _summary(probs):
            idx = int(np.argmax(probs))
            return {"label": self.classes[idx], "confidence": float(probs[idx])}

        return {
            "label": self.classes[voting_idx],
            "confidence": float(voting_probs[voting_idx]),
            "probs": {cls: float(p) for cls, p in zip(self.classes, voting_probs)},
            "members": {
                "RBF SVM": _summary(svm_probs),
                "Bagging LR": _summary(bag_probs),
                "Boosting": _summary(hgb_probs),
                "Stacking": _summary(stack_probs),
            },
        }

    def predict(self, image_path_or_pil):
        """Predict flower species with base models and (when available) the bonus ensemble."""
        if isinstance(image_path_or_pil, Image.Image):
            orig_size = image_path_or_pil.size
            pil_rgb = image_path_or_pil.convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS)
        else:
            with Image.open(image_path_or_pil) as im:
                orig_size = im.size
                pil_rgb = im.convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS)

        img_u8 = np.asarray(pil_rgb, dtype=np.uint8)
        img_flip = img_u8[:, ::-1, :]

        f_orig = extract_single_feature(img_u8, self.bovw_centers, self.bovw_centers_sq)
        f_flip = extract_single_feature(img_flip, self.bovw_centers, self.bovw_centers_sq)
        feats = np.stack([f_orig, f_flip]).astype(np.float32)

        s_feats = self.scaler.transform(feats).astype(np.float32)
        s_orig, s_flip = s_feats[:1], s_feats[1:2]

        # 1) Logistic Regression (with flip TTA)
        lr_probs = _tta_proba(self.lr_model, s_orig, s_flip)
        lr_idx = int(np.argmax(lr_probs))

        # 2) KNN Classifier (with flip TTA)
        p_raw = self.pca.transform(s_feats)
        in_dim = int(self.knn_bundle["in_dim"])
        knn_orig = normalize(p_raw[:1, :in_dim])
        knn_flip = normalize(p_raw[1:2, :in_dim])
        knn_probs = _tta_proba(self.knn_bundle["model"], knn_orig, knn_flip)
        knn_idx = int(np.argmax(knn_probs))

        # 3) K-Means Clustering (unsupervised cluster -> mapped label)
        km_n_pca = int(self.km_bundle["n_pca"])
        km_whiten = bool(self.km_bundle["whiten"])
        km_sub = p_raw[:1, :km_n_pca]
        if km_whiten:
            km_sub = km_sub / (np.sqrt(self.pca_var[:km_n_pca]) + 1e-6)
        km_vec = normalize(km_sub)
        cluster_id = int(self.km_bundle["model"].predict(km_vec)[0])
        km_idx = int(self.km_bundle["cluster_to_class"][cluster_id])

        result = {
            "orig_size": orig_size,
            "resized_pil": pil_rgb,
            "Logistic Regression": {
                "label": self.classes[lr_idx],
                "confidence": float(lr_probs[lr_idx]),
                "probs": {cls: float(p) for cls, p in zip(self.classes, lr_probs)},
            },
            "KNN": {
                "label": self.classes[knn_idx],
                "confidence": float(knn_probs[knn_idx]),
                "probs": {cls: float(p) for cls, p in zip(self.classes, knn_probs)},
            },
            "K-Means": {
                "label": self.classes[km_idx],
                "cluster_id": cluster_id,
            },
        }
        if self.bonus_bundle is not None:
            result["Bonus Ensemble"] = self._predict_bonus(
                s_orig, s_flip, p_raw, lr_probs, knn_probs
            )
        return result
