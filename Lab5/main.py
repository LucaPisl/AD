import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA
from pyod.utils.utility import standardizer


# Ex 1
np.random.seed(42)
mean = [5, 10, 2]
cov = [[3, 2, 2], [2, 10, 1], [2, 1, 2]]
X = np.random.multivariate_normal(mean, cov, 500)

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=8)
ax.set_title("Ex 1 - the generated data")

# PCA steps: center, covariance matrix, EVD
X_centered = X - X.mean(axis=0)
cov_matrix = X_centered.T @ X_centered / len(X)
eigenvalues, P = np.linalg.eigh(cov_matrix)

# eigh gives them in ascending order, so I flip them
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
P = P[:, order]

explained = eigenvalues / eigenvalues.sum()
plt.figure()
plt.bar(range(1, 4), explained, label="individual variance")
plt.step(range(1, 4), np.cumsum(explained), where="mid", label="cumulative variance")
plt.xticks([1, 2, 3])
plt.xlabel("principal component")
plt.ylabel("explained variance ratio")
plt.legend()
plt.title("Ex 1 - explained variance")

# project the data in the new space
X_pca = X_centered @ P
contamination = 0.1


def plot_labels(labels, title):
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    normal = X[labels == 0]
    outliers = X[labels == 1]
    ax.scatter(normal[:, 0], normal[:, 1], normal[:, 2], s=8, color="blue")
    ax.scatter(outliers[:, 0], outliers[:, 1], outliers[:, 2], s=15, color="red")
    ax.set_title(title)


# outliers from the deviation on one component (3rd and then 2nd)
for k in [2, 1]:
    deviation = np.abs(X_pca[:, k] - X_pca[:, k].mean())
    threshold = np.quantile(deviation, 1 - contamination)
    labels = (deviation > threshold).astype(int)
    plot_labels(labels, "Ex 1 - outliers on component " + str(k + 1))

# distance from the center on all components, divided by the std of each one
# (the std is the square root of the eigenvalue)
X_normalized = X_pca / np.sqrt(eigenvalues)
distance = np.sum(X_normalized ** 2, axis=1)
threshold = np.quantile(distance, 1 - contamination)
plot_labels((distance > threshold).astype(int), "Ex 1 - normalized distance on all components")

# On the 3rd component the outliers are the points far from the plane of the
# data, on the 2nd they are far on the other direction. With the normalized
# distance we get the points that are far in general, and because of the
# division the small components count as much as the big ones.


# Ex 2
data = loadmat("shuttle.mat")
X = data["X"]
y = data["y"].ravel()
# the text says 60% of the data, I took it as the test size
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6, random_state=42)
X_train, X_test = standardizer(X_train, X_test)
contamination = np.mean(y_train)

model = PCA(contamination=contamination)
model.fit(X_train)

variances = model.explained_variance_
plt.figure()
plt.bar(range(1, len(variances) + 1), variances, label="individual variance")
plt.step(range(1, len(variances) + 1), np.cumsum(variances), where="mid",
         label="cumulative variance")
plt.xlabel("principal component")
plt.ylabel("explained variance")
plt.legend()
plt.title("Ex 2 - PCA explained variance on shuttle")

print("\nEx 2 - PCA")
print("Train BA:", round(balanced_accuracy_score(y_train, model.labels_), 4))
print("Test BA:", round(balanced_accuracy_score(y_test, model.predict(X_test)), 4))

# KPCA on the full train set (19k points) is too slow, the EVD of the kernel
# matrix grows with n^3, so I fit it on 5000 train points. n_jobs is left as
# None, with n_jobs=-1 it was much slower because pyod calls the kernel once
# for every sample.
rng = np.random.RandomState(42)
subset = rng.choice(len(X_train), 5000, replace=False)
X_sub, y_sub = X_train[subset], y_train[subset]

kpca = KPCA(contamination=np.mean(y_sub))
kpca.fit(X_sub)

print("\nEx 2 - KPCA (5000 train points)")
print("Train BA:", round(balanced_accuracy_score(y_sub, kpca.labels_), 4))
print("Test BA:", round(balanced_accuracy_score(y_test, kpca.predict(X_test)), 4))

# PCA is much better here (BA 0.97 on both sets) than KPCA with the default rbf
# kernel (0.53 train, 0.80 test). I didn't tune gamma, so it could get better.

plt.show()
