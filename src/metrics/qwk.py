from sklearn.metrics import cohen_kappa_score
import numpy as np
# Evaluation metric (Quadratic Weighted Kappa)
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {"quadratic_weighted_kappa": cohen_kappa_score(labels, predictions, weights='quadratic')}