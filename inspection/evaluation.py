"""Pixel-level localization metrics shared by preparation and research."""
import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def localization(path):
    with np.load(path) as source:
        maps, masks = source["maps"], source["masks"]
    weights = np.ones(masks.shape, dtype=np.float32)
    for index, mask in enumerate(masks):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        areas = np.r_[1, stats[1:count, cv2.CC_STAT_AREA]]
        weights[index] = 1 / areas[labels]
    y, s = masks.ravel(), maps.ravel()
    fpr, pro, _ = roc_curve(y, s, sample_weight=weights.ravel())
    limit = .3
    boundary = np.searchsorted(fpr, limit, side="right")
    xx = np.r_[fpr[:boundary], limit]
    yy = np.r_[pro[:boundary], np.interp(limit, fpr, pro)]
    return dict(pixel_auroc=roc_auc_score(y, s), pixel_ap=average_precision_score(y, s),
                aupro_0_30=np.trapezoid(yy, xx)/limit, regions=round(weights[masks].sum()))
