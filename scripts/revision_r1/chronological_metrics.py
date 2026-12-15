"""Chronological score-metric definitions. Scientific definitions retained from the recorded implementation.
No private job orchestration or fitted inputs are included.
"""
import numpy as np
from sklearn.metrics import average_precision_score

def metrics(y, scores, class_names, benign_index=6):
    y = np.asarray(y, dtype='int64')
    s = np.asarray(scores, dtype='float64')
    if s.shape != (len(y), len(class_names)):
        raise ValueError('score shape/class order mismatch')
    if not np.isfinite(s).all() or (s < 0).any() or (not np.allclose(s.sum(1), 1, atol=1e-05)):
        raise ValueError('require full normalized multiclass probabilities')
    if len(y) == 0 or (y < 0).any() or (y >= len(class_names)).any():
        raise ValueError('invalid/empty truth labels')
    pred = s.argmax(1)
    rows = []
    for k, name in enumerate(class_names):
        truth = y == k
        called = pred == k
        pos = int(truth.sum())
        neg = len(y) - pos
        tp = int((truth & called).sum())
        pp = int(called.sum())
        precision = tp / pp if pp else None
        recall = tp / pos if pos else None
        f1 = 2 * tp / (pos + pp) if pos else None
        ap = float(average_precision_score(truth, s[:, k])) if pos and neg else None
        rows.append(dict(class_id=k, class_name=name, support=pos, negative_support=neg, predicted_support=pp, precision=precision, recall=recall, f1=f1, average_precision=ap, ap_status='estimable' if pos and neg else 'no_positives' if not pos else 'no_negatives'))
    present = [r['f1'] for r in rows if r['support'] > 0]
    aps = [r['average_precision'] for r in rows if r['average_precision'] is not None]
    normal = y == benign_index
    attack = ~normal
    return dict(records=len(y), classes=rows, macro_f1_truth_present=float(np.mean(present)) if present else None, macro_f1_denominator=len(present), macro_average_precision=float(np.mean(aps)) if aps else None, macro_ap_denominator=len(aps), benign_false_positive_rate=float(np.mean(pred[normal] != benign_index)) if normal.any() else None, binary_attack_average_precision=float(average_precision_score(attack, 1 - s[:, benign_index])) if normal.any() and attack.any() else None, binary_status='estimable' if normal.any() and attack.any() else 'no_benign' if not normal.any() else 'no_attacks')
