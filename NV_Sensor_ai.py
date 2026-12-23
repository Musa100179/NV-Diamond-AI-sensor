# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def nv_odmr(magnetic_field_uT, noise=0.01):
  freq = np.linspace(2.86e9, 2.88e9, 2000)
  zero_field = 2.87e9
  zeeman_shift = 200e3 * magnetic_field_uT

  dip1 = zero_field + zeeman_shift
  dip2 = zero_field - zeeman_shift

  signal = 1.0
  signal -= 0.15 * np.exp(-(((freq - dip1) / 1e6) ** 2))
  signal -= 0.15 * np.exp(-(((freq - dip2) / 1e6) ** 2))
  signal += np.random.normal(0, noise, len(signal))
  return freq, signal


def field_to_class(b):
  if b < 20.0:
    return 0
  elif b < 30.0:
    return 1
  else:
    return 2


# 1. Dataset (5000 samples — fast aur enough)
num_samples = 5000
noise_level = 0.015

B_values = np.random.uniform(10.0, 40.0, num_samples)
X_signals = []
y_labels = []

for b in B_values:
  _, sig = nv_odmr(b, noise=noise_level)
  X_signals.append(sig)
  y_labels.append(field_to_class(b))

X = np.array(X_signals, dtype=np.float32)
y = np.array(y_labels, dtype=np.int32)

# 2. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling for classical models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# Model 1: Minimum Distance
# ---------------------------------------------------------
class_means = np.array(
    [X_train_scaled[y_train == c].mean(axis=0) for c in range(3)]
)
distances = np.linalg.norm(X_test_scaled[:, None, :] - class_means[None, :, :], axis=2)
y_pred_mdc = np.argmin(distances, axis=1)
acc_mdc = accuracy_score(y_test, y_pred_mdc) * 100

# ---------------------------------------------------------
# Model 2: Bayesian (GNB)
# ---------------------------------------------------------
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
y_pred_nb = nb_model.predict(X_test_scaled)
acc_nb = accuracy_score(y_test, y_pred_nb) * 100

# ---------------------------------------------------------
# Model 3: KNN
# ---------------------------------------------------------
knn_model = KNeighborsClassifier(n_neighbors=7)
knn_model.fit(X_train_scaled, y_train)
y_pred_knn = knn_model.predict(X_test_scaled)
acc_knn = accuracy_score(y_test, y_pred_knn) * 100

# ---------------------------------------------------------
# Model 4: 1D CNN 
# ---------------------------------------------------------
# Per-sample mean centering + std scaling (har signal apne aap normalize ho)
X_train_cnn_raw = X_train.copy()
X_test_cnn_raw = X_test.copy()

# Subtract per-sample mean to center around 0 (dips clear dikhenge)
X_train_cnn_raw -= X_train_cnn_raw.mean(axis=1, keepdims=True)
X_test_cnn_raw -= X_test_cnn_raw.mean(axis=1, keepdims=True)

# Add channel dimension
X_train_cnn = X_train_cnn_raw[..., np.newaxis]
X_test_cnn = X_test_cnn_raw[..., np.newaxis]

cnn_model = models.Sequential([
    layers.Input(shape=(2000, 1)),
    layers.Conv1D(filters=32, kernel_size=15, strides=2, padding='same'),
    layers.LeakyReLU(negative_slope=0.1),   # LeakyReLU -> no dead neurons
    layers.MaxPooling1D(pool_size=2),
    layers.Conv1D(filters=64, kernel_size=11, strides=2, padding='same'),
    layers.LeakyReLU(negative_slope=0.1),
    layers.MaxPooling1D(pool_size=2),
    layers.Conv1D(filters=64, kernel_size=7, strides=2, padding='same'),
    layers.LeakyReLU(negative_slope=0.1),
    layers.GlobalMaxPooling1D(),            # Max preserve karta hai peak positions
    layers.Dense(64),
    layers.LeakyReLU(negative_slope=0.1),
    layers.Dense(3, activation="softmax"),
])

cnn_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
)

print("Training 1D CNN...")
cnn_model.fit(
    X_train_cnn,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=1,
)

y_pred_cnn = np.argmax(cnn_model.predict(X_test_cnn, verbose=0), axis=1)
acc_cnn = accuracy_score(y_test, y_pred_cnn) * 100

# ---------------------------------------------------------
# Results
# ---------------------------------------------------------
model_names = ["Minimum Distance", "Bayesian (GNB)", "KNN (k=7)", "1D CNN"]
accuracies = [acc_mdc, acc_nb, acc_knn, acc_cnn]

print("\n--- Test Accuracy Summary ---")
for name, acc in zip(model_names, accuracies):
  print(f"{name:18s}: {acc:.2f}%")

plt.figure(figsize=(8, 4.5))
bars = plt.bar(model_names, accuracies)
plt.ylim(0, 105)
plt.ylabel("Accuracy (%)")
plt.title(f"ODMR Pattern Classification (Noise = {noise_level})")
plt.grid(axis="y", linestyle="--", alpha=0.6)

for bar, acc in zip(bars, accuracies):
  plt.text(
      bar.get_x() + bar.get_width() / 2,
      bar.get_height() + 1.5,
      f"{acc:.1f}%",
      ha="center",
      va="bottom",
      fontweight="bold",
  )

plt.tight_layout()
plt.show()
