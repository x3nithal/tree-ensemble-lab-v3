"""Кандидаты задаются заранее. Все преобразования обучаются внутри фолдов."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from .common import processor, SEED


class BalancedGB(GradientBoostingClassifier):
    """Аналог balanced для бустинга без параметра class_weight."""
    def fit(self, X, y, sample_weight=None, monitor=None):
        weights = compute_sample_weight('balanced', y)
        if sample_weight is not None:
            weights *= sample_weight
        return super().fit(X, y, sample_weight=weights, monitor=monitor)


def pipe(X, model):
    return Pipeline([('prep', processor(X)), ('model', model)])


def candidates(X):
    models = {}
    for d, leaf in [(3, 1), (None, 10)]:
        for criterion in ['gini', 'entropy']:
            key = f'DT {d or "deep"} {criterion}'
            models[key] = pipe(X, DecisionTreeClassifier(
                max_depth=d, min_samples_leaf=leaf, criterion=criterion,
                class_weight='balanced', random_state=SEED))
    for n in (50, 100):
        for d in (5, 10):
            models[f'RF {n} d{d}'] = pipe(X, RandomForestClassifier(
                n_estimators=n, max_depth=d, min_samples_leaf=5, max_features='sqrt',
                bootstrap=True, oob_score=True, class_weight='balanced',
                random_state=SEED, n_jobs=1))
        for rate in (.05, .1):
            models[f'GB {n} lr{rate}'] = pipe(X, BalancedGB(
                n_estimators=n, learning_rate=rate, max_depth=2,
                min_samples_leaf=10, random_state=SEED))
    # Фиксированные базовые модели. Метаобучение по вневыборочным вероятностям.
    for C in (.1, 1.):
        models[f'ST C{C}'] = StackingClassifier(
            estimators=[('forest', models['RF 100 d5']), ('boost', models['GB 50 lr0.1'])],
            final_estimator=LogisticRegression(C=C, class_weight='balanced', max_iter=1000),
            cv=5, stack_method='predict_proba', passthrough=False, n_jobs=1)
    return models
