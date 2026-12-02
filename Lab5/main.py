import numpy as np
import matplotlib.pyplot as plt
import keras
import tensorflow as tf
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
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


# Ex 3
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
contamination = np.mean(y_train)


class Autoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(5, activation="relu"),
            keras.layers.Dense(3, activation="relu"),
        ])
        self.decoder = keras.Sequential([
            keras.layers.Dense(5, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(9, activation="sigmoid"),
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


autoencoder = Autoencoder()
autoencoder.compile(optimizer="adam", loss="mse")
history = autoencoder.fit(X_train, X_train, epochs=100, batch_size=1024,
                          validation_data=(X_test, X_test), verbose=0)

plt.figure()
plt.plot(history.history["loss"], label="train loss")
plt.plot(history.history["val_loss"], label="validation loss")
plt.xlabel("epoch")
plt.ylabel("mse")
plt.legend()
plt.title("Ex 3 - autoencoder loss")


def reconstruction_error(data):
    return np.mean((data - autoencoder.predict(data, verbose=0)) ** 2, axis=1)


train_scores = reconstruction_error(X_train)
test_scores = reconstruction_error(X_test)
threshold = np.quantile(train_scores, 1 - contamination)

print("\nEx 3 - Autoencoder")
print("Threshold:", threshold)
print("Train BA:", round(balanced_accuracy_score(y_train, train_scores > threshold), 4))
print("Test BA:", round(balanced_accuracy_score(y_test, test_scores > threshold), 4))

# The loss stops going down after about 30 epochs and train and validation are
# the same, so no overfit. The BA (0.97) is almost the same as with PCA.


# Ex 4
keras.utils.set_random_seed(42)
(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
x_train = (x_train / 255.0).astype("float32")[..., np.newaxis]
x_test = (x_test / 255.0).astype("float32")[..., np.newaxis]


def add_noise(images):
    noise = tf.random.normal(shape=images.shape)
    return tf.clip_by_value(images + 0.35 * noise, 0.0, 1.0).numpy()


x_train_noisy = add_noise(x_train)
x_test_noisy = add_noise(x_test)


class ConvAutoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            keras.layers.Conv2D(8, (3, 3), activation="relu", strides=2, padding="same"),
            keras.layers.Conv2D(4, (3, 3), activation="relu", strides=2, padding="same"),
        ])
        self.decoder = keras.Sequential([
            keras.layers.Conv2DTranspose(4, (3, 3), activation="relu", strides=2, padding="same"),
            keras.layers.Conv2DTranspose(8, (3, 3), activation="relu", strides=2, padding="same"),
            keras.layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same"),
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


conv_ae = ConvAutoencoder()
conv_ae.compile(optimizer="adam", loss="mse")
conv_ae.fit(x_train, x_train, epochs=10, batch_size=64,
            validation_data=(x_test, x_test), verbose=0)


def image_errors(model, images):
    reconstructed = model.predict(images, batch_size=256, verbose=0)
    return np.mean((images - reconstructed) ** 2, axis=(1, 2, 3))


train_errors = image_errors(conv_ae, x_train)
threshold = train_errors.mean() + train_errors.std()

# original test images should be normal, the noisy ones should be anomalies
test_pred = image_errors(conv_ae, x_test) > threshold
noisy_pred = image_errors(conv_ae, x_test_noisy) > threshold
print("\nEx 4 - Convolutional autoencoder")
print("Threshold:", threshold)
print("Accuracy on original test images:", round(np.mean(test_pred == 0), 4))
print("Accuracy on noisy test images:", round(np.mean(noisy_pred == 1), 4))
print("Accuracy on both:", round((np.sum(test_pred == 0) + np.sum(noisy_pred == 1)) / (2 * len(x_test)), 4))


def plot_reconstructions(model, title, n=5):
    rows = [
        ("original", x_test[:n]),
        ("noisy", x_test_noisy[:n]),
        ("reconstructed original", model.predict(x_test[:n], verbose=0)),
        ("reconstructed noisy", model.predict(x_test_noisy[:n], verbose=0)),
    ]
    fig, axes = plt.subplots(4, n, figsize=(2 * n, 8))
    for r, (name, images) in enumerate(rows):
        for c in range(n):
            axes[r, c].imshow(images[c].squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
        axes[r, 0].set_title(name, loc="left", fontsize=9)
    fig.suptitle(title)


plot_reconstructions(conv_ae, "Ex 4 - convolutional autoencoder")

# The reconstruction of the noisy images still has the noise, because the model
# only saw clean images. This is why the error is bigger on them and all the
# noisy images are above the threshold. Some clean images (12%) are also above it
# because the threshold is just mean + std of the train errors.

# Denoising autoencoder: the input is the noisy image, the target is the clean one
keras.utils.set_random_seed(1)
denoising_ae = ConvAutoencoder()
denoising_ae.compile(optimizer="adam", loss="mse")
history = denoising_ae.fit(x_train_noisy, x_train, epochs=10, batch_size=64,
                           validation_data=(x_test_noisy, x_test), verbose=0)
print("Denoising final loss:", round(history.history["loss"][-1], 4))
plot_reconstructions(denoising_ae, "Ex 4 - denoising autoencoder")

# Now the noisy images are reconstructed clean. With the first seed I tried the
# network gave only black images (loss stuck), so I changed the seed. It looks like
# a bad init of the relu layers, other seeds trained fine.

plt.show()
