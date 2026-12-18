import os
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.metrics import (roc_auc_score, classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)
from .common import CV


def validate(models, X, y):
    rows = {}
    for key, model in models.items():
        print(key, flush=True)
        scores = cross_validate(model, X, y, cv=CV, scoring=['roc_auc', 'f1', 'recall'],
                                n_jobs=int(os.getenv('LAB_JOBS', '2')),
                                return_train_score=True, error_score='raise')
        row = {}
        for metric, name in [('roc_auc', 'ROC-AUC'), ('f1', 'F1'), ('recall', 'Recall')]:
            values = scores['test_' + metric]
            row['Train ' + name] = scores['train_' + metric].mean()
            row['CV ' + name] = values.mean()
            row['SD ' + name] = values.std()
        rows[key] = row
    return pd.DataFrame.from_dict(rows, orient='index')


def best(scores, prefix):
    return scores.loc[scores.index.str.startswith(prefix)].sort_values(
        ['CV ROC-AUC', 'CV F1'], ascending=False).index[0]


def gain(tree):
    # В корне дерева с entropy это информационный выигрыш в битах.
    t = tree.tree_
    kids = [t.children_left[0], t.children_right[0]]
    if kids[0] == -1:
        return 0.
    return t.impurity[0] - np.dot(t.weighted_n_node_samples[kids],
                                 t.impurity[kids]) / t.weighted_n_node_samples[0]


def gmean(cm):
    tn, fp, fn, tp = cm.ravel()
    return np.sqrt((tp / (tp + fn)) * (tn / (tn + fp)))


def evaluate(fitted, X_test, y_test, y_train):
    results, cms = {}, {}
    for name, model in fitted.items():
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob > .5).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        cms[name] = cm
        oob = np.nan
        if name.startswith('RF'):
            p = model[-1].oob_decision_function_
            valid = p.sum(axis=1) > 0
            oob = roc_auc_score(y_train.to_numpy()[valid], p[valid, 1])
        results[name] = {'OOB ROC-AUC': oob, 'Test ROC-AUC': roc_auc_score(y_test, prob),
                         'Accuracy': accuracy_score(y_test, pred),
                         'Precision': precision_score(y_test, pred, zero_division=0),
                         'Test F1': f1_score(y_test, pred, zero_division=0),
                         'Test Recall': recall_score(y_test, pred), 'G-mean': gmean(cm),
                         **dict(zip(['TN','FP','FN','TP'], cm.ravel()))}
        print(name, classification_report(y_test, pred, digits=4, zero_division=0), sep='\n')
    return pd.DataFrame(results).T, cms
