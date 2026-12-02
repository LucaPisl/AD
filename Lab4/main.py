import numpy as np
import matplotlib.pyplot as plt
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


# Ex 1
X_train, X_test, y_train, y_test = generate_data(
    n_train=300,
    n_test=200,
    n_features=3,
    contamination=0.15,
    random_state=42,
)


def plot_3d(ax, X, labels, title):
    # 0 means normal, 1 means anomaly
    for label, color in [(0, "blue"), (1, "red")]:
        points = X[labels == label]
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=10, color=color)
    ax.set_title(title)


def evaluate(name, model):
    model.fit(X_train)
    train_prediction = model.labels_
    test_prediction = model.predict(X_test)
    test_scores = model.decision_function(X_test)

    print("\nEx 1 -", name)
    print("Test BA:", round(balanced_accuracy_score(y_test, test_prediction), 4))
    print("Test ROC AUC:", round(roc_auc_score(y_test, test_scores), 4))

    fig = plt.figure(figsize=(12, 10))
    data = [
        (X_train, y_train, "Train - ground truth"),
        (X_train, train_prediction, "Train - predicted"),
        (X_test, y_test, "Test - ground truth"),
        (X_test, test_prediction, "Test - predicted"),
    ]
    for i, (X, labels, title) in enumerate(data):
        plot_3d(fig.add_subplot(2, 2, i + 1, projection="3d"), X, labels, title)
    fig.suptitle("Ex 1 - " + name)


evaluate("OCSVM linear", OCSVM(kernel="linear", contamination=0.15))
evaluate("OCSVM rbf", OCSVM(kernel="rbf", contamination=0.15))

# The rbf kernel gives almost the same labels as the linear one (BA 0.980 vs
# 0.983). The data is one compact cluster with the outliers spread far away, so
# it is easy for both.

evaluate("DeepSVDD", DeepSVDD(n_features=3, contamination=0.15, verbose=0, random_state=42))

# DeepSVDD is worse than OCSVM here (BA 0.75, AUC 0.91), with the default
# parameters it labels some of the cluster edge as anomalies.


# Ex 2
data = loadmat("cardio.mat")
X = data["X"]
y = data["y"].ravel()
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.4, random_state=42)
contamination = np.mean(y_train)

# sklearn uses -1 for outliers and 1 for inliers, pyod uses 1 and 0
y_train_sk = 1 - 2 * y_train
y_test_sk = 1 - 2 * y_test

pipeline = Pipeline([("scaler", StandardScaler()), ("svm", OneClassSVM())])
param_grid = {
    "svm__kernel": ["linear", "rbf", "poly", "sigmoid"],
    "svm__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    "svm__nu": [0.05, 0.1, contamination, 0.2, 0.3, 0.5],
}
grid = GridSearchCV(pipeline, param_grid, scoring="balanced_accuracy", cv=5, n_jobs=-1)
grid.fit(X_train, y_train_sk)

test_prediction = grid.best_estimator_.predict(X_test)
print("\nEx 2")
print("Train contamination:", round(contamination, 4))
print("Best parameters:", grid.best_params_)
print("Best CV BA:", round(grid.best_score_, 4))
print("Test BA:", round(balanced_accuracy_score(y_test_sk, test_prediction), 4))

# Best is rbf with a small gamma and nu = 0.2. The test BA (0.856) is a bit
# lower than the CV one (0.879), so there is a little overfit on the grid.


# Ex 3
data = loadmat("shuttle.mat")
X = data["X"]
y = data["y"].ravel()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
X_train, X_test = standardizer(X_train, X_test)
contamination = np.mean(y_train)

models = {
    "OCSVM": OCSVM(kernel="rbf", contamination=contamination),
    "DeepSVDD [32, 16]": DeepSVDD(n_features=X.shape[1], hidden_neurons=[32, 16],
                                  contamination=contamination, verbose=0, random_state=42),
    "DeepSVDD [64, 32]": DeepSVDD(n_features=X.shape[1], hidden_neurons=[64, 32],
                                  contamination=contamination, verbose=0, random_state=42),
    "DeepSVDD [128, 64, 32]": DeepSVDD(n_features=X.shape[1], hidden_neurons=[128, 64, 32],
                                       contamination=contamination, verbose=0, random_state=42),
}

print("\nEx 3")
for name, model in models.items():
    model.fit(X_train)
    test_prediction = model.predict(X_test)
    test_scores = model.decision_function(X_test)
    print(name, "- BA:", round(balanced_accuracy_score(y_test, test_prediction), 4),
          "ROC AUC:", round(roc_auc_score(y_test, test_scores), 4))

# OCSVM is very good on shuttle (BA 0.977, AUC 0.992) but it is slow, the fit
# took most of the 14 minutes. DeepSVDD is close to random (BA ~0.5, AUC 0.35 -
# 0.60) for all 3 architectures, and a bigger network doesn't help.

plt.show()
