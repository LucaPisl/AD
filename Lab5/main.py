import numpy as np
import matplotlib.pyplot as plt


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

plt.show()
