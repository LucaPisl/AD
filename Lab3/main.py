import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA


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

plt.show()
