"""Reproduce the two image experiments and the numbers used by XeLaTeX."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, confusion_matrix, normalized_mutual_info_score,
    precision_recall_fscore_support, roc_auc_score, roc_curve, silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'work/data'
OUT = HERE / 'results'
CATEGORIES = ('hazelnut', 'zipper')


def feat(path):
    with Image.open(path) as image:
        rgb = image.convert('RGB').resize((32, 32), Image.Resampling.BILINEAR)
    a = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = 0.299*a[:, :, 0] + 0.587*a[:, :, 1] + 0.114*a[:, :, 2]
    gx, gy = np.diff(gray, axis=1), np.diff(gray, axis=0)
    gradient = np.sqrt(gx[:-1, :]**2 + gy[:, :-1]**2)
    hist = [np.histogram(a[:, :, c], bins=16, range=(0, 1), density=True)[0]
            for c in range(3)]
    hist.append(np.histogram(gradient, bins=16, range=(0, 0.5), density=True)[0])
    return np.concatenate([a[::2, ::2].ravel(), *hist]).astype(np.float32)


def features(paths):
    return np.vstack([feat(p) for p in paths])


def cluster():
    base = ROOT / 'Cluster'
    paths = sorted((base / 'dataset').glob('*.png'))
    x = StandardScaler().fit_transform(features(paths))
    pca = PCA(n_components=50, random_state=0)
    z = pca.fit_transform(x)
    pred = KMeans(n_clusters=6, init='k-means++', n_init=20, random_state=42).fit_predict(z)

    # Ground truth is used only after fitting, including for naming the clusters.
    labels = json.loads((base / 'cluster_labels.json').read_text())
    y = np.array([labels[p.name] for p in paths])
    classes = sorted(set(y))
    names = {k: max(classes, key=lambda c: np.sum(y[pred == k] == c)) for k in set(pred)}
    cm = confusion_matrix(y, [names[k] for k in pred], labels=classes)
    pd.DataFrame(cm, columns=classes).to_csv(OUT / 'task1_confusion.csv', index=False)
    metrics = dict(n=len(y), feature_dim=x.shape[1], pca_dim=z.shape[1],
                   explained_variance=float(pca.explained_variance_ratio_.sum()),
                   ARI=adjusted_rand_score(y, pred), NMI=normalized_mutual_info_score(y, pred),
                   Silhouette=silhouette_score(z, pred))
    (OUT / 'task1_metrics.txt').write_text(
        ('n={n} feature_dim={feature_dim} pca_dim={pca_dim} explained_variance={explained_variance:.4f}\n'
         'ARI={ARI:.4f}\nNMI={NMI:.4f}\nSilhouette={Silhouette:.4f}\n').format(**metrics))
    fig, ax = plt.subplots(figsize=(5, 3.1), layout='constrained')
    for k in sorted(names, key=names.get):
        ax.scatter(*z[pred == k, :2].T, s=10, alpha=.75, label=names[k])
    ax.set(xlabel='PC 1', ylabel='PC 2')
    ax.legend(fontsize=9, frameon=False, loc='center left', bbox_to_anchor=(1, .5))
    fig.savefig(OUT / 'task1_clusters.png', dpi=220)
    plt.close(fig)
    return metrics


def calibrate(folder):
    good = sorted((folder / 'train/good').glob('*.png'))
    bad = sorted((folder / 'train/bad').glob('*.png'))
    fit, held = train_test_split(good, test_size=.2, random_state=42)
    scaler = StandardScaler()
    pca = PCA(n_components=80, svd_solver='full')
    train = pca.fit_transform(scaler.fit_transform(features(fit)))
    val = pca.transform(scaler.transform(features(held + bad)))
    labels = np.repeat([0, 1], [len(held), len(bad)])
    choices = []
    for gamma in (.0001, .001, .01):
        model = OneClassSVM(kernel='rbf', gamma=gamma, nu=.1).fit(train)
        scores = -model.decision_function(val)
        fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
        # Thresholds descend: among equal maxima prefer the lower false-positive rate.
        balanced = (tpr + 1 - fpr) / 2
        i = np.argmax(balanced.round(12))
        choices.append((balanced[i], gamma, thresholds[i], model, scores))
    best, gamma, threshold, model, scores = max(choices, key=lambda item: round(item[0], 12))
    if not np.isfinite(threshold):
        raise ValueError(f'No useful validation threshold for {folder.name}')
    pd.DataFrame({'path': [str(p.relative_to(ROOT)) for p in held + bad], 'label': labels,
                  'score': scores, 'pred': (scores >= threshold).astype(int)}).to_csv(
        OUT / f'task2_{folder.name}_validation.csv', index=False)
    params = dict(category=folder.name, n_train_good=len(good), n_fit=len(fit),
                  n_val_good=len(held), n_val_bad=len(bad), pca_dim=pca.n_components_,
                  variance=float(pca.explained_variance_ratio_.sum()), gamma=gamma,
                  nu=model.nu, threshold=threshold, val_balanced_accuracy=best)
    return scaler, pca, model, params


def evaluate(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    return dict(n_test=len(y), n_bad=int(y.sum()), tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=accuracy_score(y, pred), precision=pr, recall=rc, f1=f1,
                specificity=tn/(tn+fp))


def detect():
    base = ROOT / 'Image_Anomaly_Detection'
    # Freeze both models and thresholds before opening the test labels.
    models = [calibrate(base / name) for name in CATEGORIES]
    labels = json.loads((base / 'image_anomaly_labels.json').read_text())
    rows, predictions = [], []
    fig, axes = plt.subplots(2, 1, figsize=(5, 4.2), layout='constrained')
    for ax, (scaler, pca, model, params) in zip(axes, models):
        name, threshold = params['category'], params['threshold']
        paths = sorted((base / name / 'test').glob('*.png'))
        z = pca.transform(scaler.transform(features(paths)))
        scores = -model.decision_function(z)
        pred = (scores >= threshold).astype(int)
        y = np.array([int(labels[p.relative_to(base).as_posix()]['label'] == 'bad') for p in paths])
        df = pd.DataFrame({'path': [str(p.relative_to(ROOT)) for p in paths],
                           'label': y, 'score': scores, 'pred': pred})
        df.to_csv(OUT / f'task2_{name}_scores.csv', index=False)
        predictions.append(df)
        rows.append({**params, **evaluate(y, pred), 'auc': roc_auc_score(y, scores)})
        for j, color in enumerate(('#007D82', '#C15322')):
            values = scores[y == j]
            ax.scatter(values, j + np.random.default_rng(j).uniform(-.21, .21, len(values)),
                       s=22, alpha=.75, color=color)
        ax.axvline(threshold, ls='--', color='#263449', lw=1.3)
        ax.set(yticks=[0, 1], yticklabels=['Normal', 'Defect'], ylim=(-.5, 1.5), title=name)
        ax.grid(axis='x', alpha=.2)
    axes[-1].set_xlabel('Anomaly score (dashed line: validation threshold)')
    fig.savefig(OUT / 'task2_scores.png', dpi=220)
    plt.close(fig)
    # Only combine binary predictions. The two SVM score scales are not comparable.
    all_test = pd.concat(predictions, ignore_index=True)
    rows.append(dict(category='pooled', **evaluate(all_test.label, all_test.pred)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'task2_metrics.csv', index=False)
    (OUT / 'task2_metrics.txt').write_text(table.to_string(index=False, na_rep='-') + '\n')
    return rows


def write_report_values(clustering, detection):
    lines = ['% Generated by run_experiments.py.']
    for prefix, row in zip(('Cluster', 'Hazel', 'Zipper', 'Total'), [clustering, *detection]):
        for key, value in row.items():
            if key == 'category':
                continue
            suffix = key.replace('1', 'one').replace('_', '')
            fmt = {'threshold': '.6f', 'gamma': '.4f', 'explained_variance': '.4f',
                   'variance': '.4f', 'Silhouette': '.4f',
                   'val_balanced_accuracy': '.4f'}.get(key, '.3f')
            text = str(value) if isinstance(value, (int, np.integer)) else format(value, fmt)
            lines.append(r'\newcommand{\%s%s}{%s}' % (prefix, suffix, text))
    (OUT / 'metrics.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    write_report_values(cluster(), detect())
    print((OUT / 'task1_metrics.txt').read_text())
    print((OUT / 'task2_metrics.txt').read_text())
