"""Данные, преобразования и общие функции визуализации."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import plot_tree

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / 'data' / 'credit_card_fraud_2026.csv'
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
CLASSES = ['Обычная', 'Мошенничество']


def load():
    if not FILE.exists():
        raise FileNotFoundError(f'Поместите CSV из задания в {FILE}')
    df = pd.read_csv(FILE)
    if set(df.is_fraud.unique()) != {0, 1} or df.isna().any().any():
        raise ValueError('Проверьте версию CSV, целевой столбец и пропуски')
    return df


def split(df):
    # ID уникален. Для флага ИИ-атаки неизвестно время получения разметки.
    X = df.drop(columns=['transaction_id', 'is_fraud', 'is_ai_generated_scam_attempt'])
    return train_test_split(X, df.is_fraud, test_size=.2, stratify=df.is_fraud,
                            random_state=SEED)


def processor(X):
    cat = X.select_dtypes(include=['object', 'category']).columns.tolist()
    num = [c for c in X if c not in cat]
    return ColumnTransformer([
        ('num', 'passthrough', num),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)
    ], verbose_feature_names_out=False)


def save(fig, name):
    (ROOT / 'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT / 'figures' / (name + '.png'), dpi=160, bbox_inches='tight')
    from IPython.display import display, Image
    display(Image(filename=str(ROOT / "figures" / (name+".png")), width=min(1250, int(fig.get_figwidth()*90))))
    plt.close(fig)


def draw_tree(pipe):
    fig, ax = plt.subplots(figsize=(24, 10))
    plot_tree(pipe[-1], feature_names=pipe[0].get_feature_names_out().tolist(),
              class_names=CLASSES, filled=True, rounded=True, fontsize=9, ax=ax)
    save(fig, 'tree')


def matrices(items, name):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    for ax, (title, cm) in zip(axes.flat, items.items()):
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
            ax=ax, cmap='Blues', colorbar=False, values_format='d')
        ax.set(title=title, xlabel='Прогноз', ylabel='Фактический класс')
    save(fig, name)
