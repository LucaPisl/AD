import numpy as np
import matplotlib.pyplot as plt
import torch
from joblib import Parallel, delayed
from scipy.io import loadmat
from sklearn.datasets import make_blobs
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA
from pyod.utils.utility import standardizer


# Ex 1
np.random.seed(42)
X, _ = make_blobs(n_samples=500, n_features=2, centers=[(0, 0)], cluster_std=1)
X_test = np.random.uniform(-3, 3, (500, 2))

# 5 random directions, normalized to length 1
n_proj = 5
W = np.random.multivariate_normal([0, 0], np.eye(2), n_proj)
W = W / np.linalg.norm(W, axis=1, keepdims=True)


def loda_scores(X_train, X_new, n_bins):
    scores = np.zeros(len(X_new))
    for w in W:
        # the range is bigger than the projected values
        hist, edges = np.histogram(X_train @ w, bins=n_bins, range=(-5, 5))
        prob = hist / len(X_train)
        idx = np.digitize(X_new @ w, edges) - 1
        idx = np.clip(idx, 0, n_bins - 1)
        scores += prob[idx]
    return scores / n_proj


fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for ax, n_bins in zip(axes.ravel(), [5, 10, 20, 50]):
    scores = loda_scores(X, X_test, n_bins)
    points = ax.scatter(X_test[:, 0], X_test[:, 1], c=scores, cmap="viridis", s=15)
    fig.colorbar(points, ax=ax)
    ax.set_title("n_bins = " + str(n_bins))
fig.suptitle("Ex 1 - simple LODA score map")

# Score is high in the middle and low on the edges (low score = anomaly). With
# more bins the map gets more detailed and you can see the stripes along the 5
# directions, and the values get smaller because each bin has less points.


# Ex 2
def plot_maps(models, X, X_test, title):
    kw = {"projection": "3d"} if X.shape[1] == 3 else {}
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), subplot_kw=kw)
    for ax, (name, model) in zip(np.ravel(axes), models.items()):
        model.fit(X)
        scores = model.decision_function(X_test)
        points = ax.scatter(*X_test.T, c=scores, cmap="viridis", s=8)
        fig.colorbar(points, ax=ax, shrink=0.7)
        ax.set_title(name)
    fig.suptitle(title)


X, _ = make_blobs(n_samples=[500, 500], centers=[(10, 0), (0, 10)],
                  cluster_std=1, random_state=42)
X_test = np.random.uniform(-10, 20, (1000, 2))

models = {
    "IForest": IForest(contamination=0.02),
    "DIF": DIF(contamination=0.02),
    "LODA": LODA(contamination=0.02),
}
plot_maps(models, X, X_test, "Ex 2 - score maps, 2D")

# IForest cuts only along the axes, so its map is made of horizontal and vertical
# bands that follow the clusters (artifacts). DIF uses random neural network
# projections, so the regions are smooth and not parallel with the axes.

# different number of neurons for DIF and different number of bins for LODA
dif_models = {
    "DIF " + str(neurons): DIF(contamination=0.02, hidden_neurons=neurons)
    for neurons in [[8], [32, 16], [256, 128]]
}
plot_maps(dif_models, X, X_test, "Ex 2 - DIF with different hidden layers, 2D")

loda_models = {
    "LODA " + str(n_bins) + " bins": LODA(contamination=0.02, n_bins=n_bins)
    for n_bins in [5, 20, 100]
}
plot_maps(loda_models, X, X_test, "Ex 2 - LODA with different bins, 2D")

# The number of neurons doesn't change DIF much, the maps are all smooth and
# tilted. LODA looks strange because in 2D the projections of pyod have only one
# non zero value, so they are just the x and y axes. The score is made from 2
# histograms, so we get stripes, and the gap between the clusters (around 5, 5)
# is the most anomalous part. Points far away fall in the last bin of the
# histograms and get a small score, even (-500, -500). More bins only make the
# stripes thinner.


# Ex 2 - 3D
X, _ = make_blobs(n_samples=[500, 500], centers=[(0, 10, 0), (10, 0, 10)],
                  cluster_std=1, random_state=42)
X_test = np.random.uniform(-10, 20, (1000, 3))

models = {
    "IForest": IForest(contamination=0.02),
    "DIF": DIF(contamination=0.02),
    "LODA": LODA(contamination=0.02),
}
plot_maps(models, X, X_test, "Ex 2 - score maps, 3D")

dif_models = {
    "DIF " + str(neurons): DIF(contamination=0.02, hidden_neurons=neurons)
    for neurons in [[8], [32, 16], [256, 128]]
}
plot_maps(dif_models, X, X_test, "Ex 2 - DIF with different hidden layers, 3D")

loda_models = {
    "LODA " + str(n_bins) + " bins": LODA(contamination=0.02, n_bins=n_bins)
    for n_bins in [5, 20, 100]
}
plot_maps(loda_models, X, X_test, "Ex 2 - LODA with different bins, 3D")

# Same as in 2D, but harder to see. In 3D the LODA projections still have only
# one non zero value, so it is still made from the 3 axes.


# Ex 3
data = loadmat("shuttle.mat")
X = data["X"]
y = data["y"].ravel()


def run_split(seed):
    # DIF is the slow one, so each split runs in its own process
    torch.set_num_threads(2)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=seed)
    X_train, X_test = standardizer(X_train, X_test)
    contamination = np.mean(y_train)

    models = {
        "IForest": IForest(contamination=contamination, n_jobs=2),
        "LODA": LODA(contamination=contamination),
        "DIF": DIF(contamination=contamination, device="cuda"),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train)
        results[name] = (balanced_accuracy_score(y_test, model.predict(X_test)),
                         roc_auc_score(y_test, model.decision_function(X_test)))
    return results


all_results = Parallel(n_jobs=10)(delayed(run_split)(seed) for seed in range(10))

print("\nEx 3 - mean over 10 splits")
for name in ["IForest", "LODA", "DIF"]:
    ba = np.mean([r[name][0] for r in all_results])
    auc = np.mean([r[name][1] for r in all_results])
    print(name, "- BA:", round(ba, 4), "ROC AUC:", round(auc, 4))

# IForest is the best here (BA 0.97, AUC 0.997), DIF is ok on AUC (0.97) but its
# BA is lower (0.79). LODA is almost random (AUC 0.56), shuttle probably has the
# anomalies in combinations of features that the 1D histograms don't see.

plt.show()
