import numpy as np
from sklearn.metrics import confusion_matrix

def _metrics_from_cm(cm):
    pa = np.diag(cm).sum() / (cm.sum() + 1e-8)
    mpa = np.nanmean(np.diag(cm) / (cm.sum(axis=1) + 1e-8))
    iou_per = np.diag(cm) / (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm) + 1e-8)
    miou = np.nanmean(iou_per)
    dice_per = 2*np.diag(cm) / (cm.sum(axis=1) + cm.sum(axis=0) + 1e-8)
    mdice = np.nanmean(dice_per)
    # foreground only: a ~0.99 background IoU inflates the two-class mean on sparse foregrounds
    miou_fg = float(np.nanmean(iou_per[1:])) if len(iou_per) > 1 else float(miou)
    mdice_fg = float(np.nanmean(dice_per[1:])) if len(dice_per) > 1 else float(mdice)
    return dict(pa=float(pa), mpa=float(mpa), miou=float(miou), mdice=float(mdice),
                miou_fg=miou_fg, mdice_fg=mdice_fg)

def batch_segmentation_metrics(predictions, targets, num_classes=2):
    flat_p = predictions.reshape(-1)
    flat_t = targets.reshape(-1)
    cm = confusion_matrix(flat_t, flat_p, labels=list(range(num_classes)))
    return _metrics_from_cm(cm)