import numpy as np
import matplotlib.pyplot as plt
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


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

plt.show()
