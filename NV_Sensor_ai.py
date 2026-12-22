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
  # 0: Low (10-20 uT), 1: Medium (20-30 uT), 2: High (30-40 uT)
  if b < 20.0:
    return 0
  elif b < 30.0:
    return 1
  else:
    return 2


# 1. Generate dataset of noisy ODMR signals
num_samples = 1800
noise_level = 0.015  # Try changing this (e.g., 0.005, 0.02, 0.05) to test noise

B_values = np.random.uniform(10.0, 40.0, num_samples)
X_signals = []
y_labels = []

for b in B_values:
  _, sig = nv_odmr(b, noise=noise_level)
  X_signals.append(sig)
  y_labels.append(field_to_class(b))

X = np.array(X_signals, dtype=np.float32)  # shape: (1800, 2000)
y = np.array(y_labels, dtype=np.int32)  # shape: (1800,)

# 2. Train / Test split (stratified so classes stay balanced)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features for KNN and Bayesian
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# Model 1: Minimum Distance Classifier (Euclidean to Class Mean)
# ---------------------------------------------------------
class_means = np.array(
    [X_train_scaled[y_train == c].mean(axis=0) for c in range(3)]
)
# Distance from each test sample to each class centroid: shape (N_test, 3)
distances = np.linalg.norm(X_test_scaled[:, None, :] - class_means[None, :, :], axis=2)
y_pred_mdc = np.argmin(distances, axis=1)
acc_mdc = accuracy_score(y_test, y_pred_mdc) * 100

# ---------------------------------------------------------
# Model 2: Bayesian Classifier (Gaussian Naive Bayes)
# ---------------------------------------------------------
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
y_pred_nb = nb_model.predict(X_test_scaled)
acc_nb = accuracy_score(y_test, y_pred_nb) * 100

# ---------------------------------------------------------
# Model 3: KNN Classifier
# ---------------------------------------------------------
knn_model = KNeighborsClassifier(n_neighbors=7)
knn_model.fit(X_train_scaled, y_train)
y_pred_knn = knn_model.predict(X_test_scaled)
acc_knn = accuracy_score(y_test, y_pred_knn) * 100

# ---------------------------------------------------------
# Model 4: 1D CNN Classifier
# ---------------------------------------------------------
X_train_cnn = X_train[..., np.newaxis]  # shape: (N_train, 2000, 1)
X_test_cnn = X_test[..., np.newaxis]  # shape: (N_test, 2000, 1)

cnn_model = models.Sequential([
    layers.Input(shape=(2000, 1)),
    layers.Conv1D(filters=16, kernel_size=15, strides=2, activation="relu"),
    layers.MaxPooling1D(pool_size=2),
    layers.Conv1D(filters=32, kernel_size=11, strides=2, activation="relu"),
    layers.GlobalAveragePooling1D(),
    layers.Dense(32, activation="relu"),
    layers.Dense(3, activation="softmax"),
])

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("Training 1D CNN...")
cnn_model.fit(
    X_train_cnn,
    y_train,
    epochs=12,
    batch_size=32,
    validation_split=0.15,
    verbose=1,
)

y_pred_cnn = np.argmax(cnn_model.predict(X_test_cnn, verbose=0), axis=1)
acc_cnn = accuracy_score(y_test, y_pred_cnn) * 100

# ---------------------------------------------------------
# Results & Comparison Bar Chart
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
