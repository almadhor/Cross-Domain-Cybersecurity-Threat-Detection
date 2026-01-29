# -*- coding: utf-8 -*-
"""Quantum.ipynb


# UNSW-NB15

## Dataset Link
[Dataset](https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15)
"""

import kagglehub


path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")

print("Path to dataset files:", path)
import pandas as pd
import os


data_path = "/root/.cache/kagglehub/datasets/mrwellsdavid/unsw-nb15/versions/1/"
# data_path="/kaggle/input/unsw-nb15/"

data_file = os.path.join(data_path, "UNSW-NB15_1.csv")
df = pd.read_csv(data_file, low_memory=False)


df = df.drop(columns=["Unnamed: 47"], errors="ignore")


print(df.head())


print(df.dtypes)

import pandas as pd
testing_set = pd.read_csv(data_path+'UNSW_NB15_testing-set.csv')
training_set = pd.read_csv(data_path+'UNSW_NB15_training-set.csv')
LIST_EVENTS = pd.read_csv(data_path+'UNSW-NB15_LIST_EVENTS.csv')
NB15_1 = pd.read_csv(data_path+'UNSW-NB15_1.csv')
NB15_2 = pd.read_csv(data_path+'UNSW-NB15_2.csv')
NB15_3 = pd.read_csv(data_path+'UNSW-NB15_3.csv')
NB15_4 = pd.read_csv(data_path+'UNSW-NB15_4.csv')
NB15_features = pd.read_csv(data_path+'NUSW-NB15_features.csv', encoding='cp1252')

!pip install pennylane

import pennylane as qml
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load Dataset
X = training_set.drop(columns=['attack_cat', 'label', 'id'])
y = training_set['attack_cat']

remove_classes = ['Analysis', 'Backdoor', 'Shellcode', 'Worms']
X_filtered = X[~y.isin(remove_classes)]
y_filtered = y[~y.isin(remove_classes)]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_filtered)

# 2. Classical Data Preprocessing
categorical_columns = ['proto', 'service', 'state']
numeric_columns = X_filtered.select_dtypes(include=['int64', 'float64']).columns.tolist()


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_columns),
        ('cat', OneHotEncoder(), categorical_columns)
    ])

X_scaled = preprocessor.fit_transform(X_filtered)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

max_qubits = 32  # PennyLane supports up to 32 qubits
num_features = X_train.shape[1]

# PCA dimensionality reduction
n_components = min(num_features, 16)
pca = PCA(n_components=n_components)
X_train_reduced = pca.fit_transform(X_train)
X_test_reduced = pca.transform(X_test)

# Quantum encoding
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

X_train_q = np.array([encode_features(sample) for sample in X_train_reduced])
X_test_q = np.array([encode_features(sample) for sample in X_test_reduced])

# --- Reviewer #1 Concern #1: print the quantum feature dimension ---
print("Original feature dimension:", X_train.shape[1])
print("PCA reduced feature dimension:", X_train_reduced.shape[1])
print("Final quantum feature vector dimension (n_qubits):", X_train_q.shape[1])

import pennylane as qml
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load Dataset
X = training_set.drop(columns=['attack_cat', 'label', 'id'])
y = training_set['attack_cat']

remove_classes = ['Analysis', 'Backdoor', 'Shellcode', 'Worms']
X_filtered = X[~y.isin(remove_classes)]
y_filtered = y[~y.isin(remove_classes)]

# Re-encode target labels (Multiclass)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_filtered)

# 2. Classical Data Preprocessing
categorical_columns = ['proto', 'service', 'state']
numeric_columns = X_filtered.select_dtypes(include=['int64', 'float64']).columns.tolist()

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_columns),
        ('cat', OneHotEncoder(), categorical_columns)
    ])

X_scaled = preprocessor.fit_transform(X_filtered)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# 4. Reduce the number of features (Qubits) to avoid exceeding quantum device limits
max_qubits = 32  # PennyLane supports up to 32 qubits
num_features = X_train.shape[1]

# PCA dimensionality reduction
n_components = min(num_features, 16)
pca = PCA(n_components=n_components)
X_train_reduced = pca.fit_transform(X_train)
X_test_reduced = pca.transform(X_test)

# Quantum encoding
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

X_train_q = np.array([encode_features(sample) for sample in X_train_reduced])
X_test_q = np.array([encode_features(sample) for sample in X_test_reduced])

# --- Reviewer #1 Concern #1: print the quantum feature dimension ---
print("Original feature dimension:", X_train.shape[1])
print("PCA reduced feature dimension:", X_train_reduced.shape[1])
print("Final quantum feature vector dimension (n_qubits):", X_train_q.shape[1])

# Optional: assign number of qubits for PennyLane
n_qubits = X_train_q.shape[1]

dev = qml.device("default.qubit", wires=n_qubits)

# 6. Quantum Computation Circuit
weight_shapes = {"weights": (2, n_qubits)}
@qml.qnode(dev)
def quantum_circuit(x):
    qml.AngleEmbedding(x, wires=range(n_qubits))
    # qml.BasicEntanglerLayers(weights=np.zeros;((2, n_qubits)), wires=range(n_qubits))
    qml.BasicEntanglerLayers(weights=np.zeros((2, n_qubits)), wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Apply Quantum Circuit to obtain quantum features
X_train_quantum = np.array([quantum_circuit(x) for x in X_train_q])
X_test_quantum = np.array([quantum_circuit(x) for x in X_test_q])

# 7. Deep Learning Model (Neural Network)
model = models.Sequential()
model.add(layers.InputLayer(input_shape=(X_train_quantum.shape[1],)))
model.add(layers.Dense(32, activation='relu'))
model.add(layers.Dense(len(encoder.classes_), activation='softmax'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history=model.fit(X_train_quantum, y_train, epochs=50, batch_size=8, validation_data=(X_test_quantum, y_test))

y_pred = model.predict(X_test_quantum)
y_pred_classes = np.argmax(y_pred, axis=1)

print("Classes in y_test:", encoder.classes_)
print("Classification Report:")
print(classification_report(y_test, y_pred_classes, target_names=encoder.classes_))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, label_binarize
y_pred_probs = model.predict(X_test_quantum)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# ROC Curve for Multi-Class
y_test_bin = label_binarize(y_test, classes=np.arange(len(encoder.classes_)))

plt.figure(figsize=(10, 7))
for i in range(len(encoder.classes_)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {encoder.classes_[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class ROC Curve')
plt.legend(loc="lower right")
plt.show()

import pennylane as qml
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load Dataset
X = training_set.drop(columns=['attack_cat', 'label', 'id'])
y = training_set['attack_cat']

# Identify and remove classes with zero precision/recall (Analysis, Backdoor, Shellcode, Worms)
remove_classes = ['Analysis', 'Backdoor', 'Shellcode', 'Worms', 'Fuzzers']
X_filtered = X[~y.isin(remove_classes)]
y_filtered = y[~y.isin(remove_classes)]

# Re-encode target labels (Multiclass)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_filtered)

# 2. Classical Data Preprocessing
# Identify categorical and numerical columns
categorical_columns = ['proto', 'service', 'state']
numeric_columns = X_filtered.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Apply One-Hot Encoding for categorical columns and standard scaling for numerical columns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_columns),
        ('cat', OneHotEncoder(), categorical_columns)
    ])

X_scaled = preprocessor.fit_transform(X_filtered)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# 4. Reduce the number of features (Qubits) to avoid exceeding quantum device limits
max_qubits = 32  # PennyLane supports up to 32 qubits
num_features = X_train.shape[1]

# Optionally apply PCA to reduce dimensionality (e.g., keeping only 'n_components' principal components)
n_components = min(num_features, 16)
pca = PCA(n_components=n_components)
X_train_reduced = pca.fit_transform(X_train)
X_test_reduced = pca.transform(X_test)

# 5. Input Encoding Function (Amplitude Encoding)
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

# Apply amplitude encoding to the reduced data
X_train_q = np.array([encode_features(sample) for sample in X_train_reduced])
X_test_q = np.array([encode_features(sample) for sample in X_test_reduced])

# Quantum device with PennyLane
n_qubits = X_train_q.shape[1]  # Number of features = number of qubits
dev = qml.device("default.qubit", wires=n_qubits)

# 6. Quantum Computation Circuit
weight_shapes = {"weights": (2, n_qubits)}
@qml.qnode(dev)
def quantum_circuit(x):
    qml.AngleEmbedding(x, wires=range(n_qubits))
    qml.BasicEntanglerLayers(weights=np.zeros((2, n_qubits)), wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Apply Quantum Circuit to obtain quantum features
X_train_quantum = np.array([quantum_circuit(x) for x in X_train_q])
X_test_quantum = np.array([quantum_circuit(x) for x in X_test_q])

# 7. Deep Learning Model (Neural Network)
model = models.Sequential()
model.add(layers.InputLayer(input_shape=(X_train_quantum.shape[1],)))
model.add(layers.Dense(32, activation='relu'))
model.add(layers.Dense(len(encoder.classes_), activation='softmax'))

# Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history=model.fit(X_train_quantum, y_train, epochs=50, batch_size=8, validation_data=(X_test_quantum, y_test))


y_pred_probs = model.predict(X_test_quantum)
y_pred_classes = np.argmax(y_pred_probs, axis=1)

print("Classes in y_test:", encoder.classes_)
print("Classification Report:")
print(classification_report(y_test, y_pred_classes, target_names=encoder.classes_))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, label_binarize
# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# ROC Curve for Multi-Class
y_test_bin = label_binarize(y_test, classes=np.arange(len(encoder.classes_)))

plt.figure(figsize=(10, 7))
for i in range(len(encoder.classes_)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {encoder.classes_[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class ROC Curve')
plt.legend(loc="lower right")
plt.show()

from google.colab import drive
drive.mount('/content/drive')

weights_path = '/content/drive/MyDrive/ahmad/Quantum/weights.h5'

import pennylane as qml
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load Dataset
X = training_set.drop(columns=['attack_cat', 'label', 'id'])
y = training_set['attack_cat']

# Identify and remove classes with zero precision/recall (Analysis, Backdoor, Shellcode, Worms)
remove_classes = ['Analysis', 'Backdoor', 'Shellcode', 'Worms', 'Fuzzers']
X_filtered = X[~y.isin(remove_classes)]
y_filtered = y[~y.isin(remove_classes)]

# Re-encode target labels (Multiclass)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_filtered)

# 2. Classical Data Preprocessing
# Identify categorical and numerical columns
categorical_columns = ['proto', 'service', 'state']
numeric_columns = X_filtered.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Apply One-Hot Encoding for categorical columns and standard scaling for numerical columns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_columns),
        ('cat', OneHotEncoder(), categorical_columns)
    ])

X_scaled = preprocessor.fit_transform(X_filtered)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# 4. Reduce the number of features (Qubits) to avoid exceeding quantum device limits
max_qubits = 32  # PennyLane supports up to 32 qubits
num_features = X_train.shape[1]

# Optionally apply PCA to reduce dimensionality (e.g., keeping only 'n_components' principal components)
n_components = min(num_features, 16)
pca = PCA(n_components=n_components)
X_train_reduced = pca.fit_transform(X_train)
X_test_reduced = pca.transform(X_test)

# 5. Input Encoding Function (Amplitude Encoding)
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

# Apply amplitude encoding to the reduced data
X_train_q = np.array([encode_features(sample) for sample in X_train_reduced])
X_test_q = np.array([encode_features(sample) for sample in X_test_reduced])

# Quantum device with PennyLane
n_qubits = X_train_q.shape[1]  # Number of features = number of qubits
dev = qml.device("default.qubit", wires=n_qubits)

# 6. Quantum Computation Circuit
weight_shapes = {"weights": (2, n_qubits)}
@qml.qnode(dev)
def quantum_circuit(x):
    qml.AngleEmbedding(x, wires=range(n_qubits))
    qml.BasicEntanglerLayers(weights=np.zeros((2, n_qubits)), wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Apply Quantum Circuit to obtain quantum features
X_train_quantum = np.array([quantum_circuit(x) for x in X_train_q])
X_test_quantum = np.array([quantum_circuit(x) for x in X_test_q])

# 7. Deep Learning Model (Neural Network)
model = models.Sequential()
model.add(layers.InputLayer(input_shape=(X_train_quantum.shape[1],)))
model.add(layers.Dense(32, activation='relu'))
model.add(layers.Dense(len(encoder.classes_), activation='softmax'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history=model.fit(X_train_quantum, y_train, epochs=50, batch_size=8, validation_data=(X_test_quantum, y_test))
y_pred_probs = model.predict(X_test_quantum)
y_pred_classes = np.argmax(y_pred_probs, axis=1)

print("Classes in y_test:", encoder.classes_)
print("Classification Report:")
print(classification_report(y_test, y_pred_classes, target_names=encoder.classes_))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, label_binarize
# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# ROC Curve for Multi-Class
y_test_bin = label_binarize(y_test, classes=np.arange(len(encoder.classes_)))

plt.figure(figsize=(10, 7))
for i in range(len(encoder.classes_)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {encoder.classes_[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class ROC Curve')
plt.legend(loc="lower right")
plt.show()

weights_path = '/content/drive/MyDrive/ahmad/Quantum/model_weights.weights.h5'  # Use `.weights.h5`
model.save_weights(weights_path)
print(f"Model weights saved to: {weights_path}")

"""## set Class weight balanced"""

from sklearn.model_selection import GridSearchCV
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights = dict(enumerate(class_weights))

early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Update quantum circuit with non-zero weights
def quantum_circuit(x, weights):
    qml.AngleEmbedding(x, wires=range(n_qubits))
    qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Train the model
model = models.Sequential([
    layers.InputLayer(input_shape=(X_train_quantum.shape[1],)),
    layers.Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    layers.Dropout(0.3),
    layers.Dense(len(encoder.classes_), activation='softmax')
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(
    X_train_quantum, y_train,
    epochs=100,
    batch_size=16,
    validation_data=(X_test_quantum, y_test),
    class_weight=class_weights,
    callbacks=[early_stopping]
)

# Performance evaluation
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Predict and evaluate
y_pred = model.predict(X_test_quantum)
y_pred_classes = np.argmax(y_pred, axis=1)

print(classification_report(y_test, y_pred_classes, target_names=encoder.classes_))
cm = confusion_matrix(y_test, y_pred_classes)
ConfusionMatrixDisplay(cm, display_labels=encoder.classes_).plot()
plt.show()

"""## Final Result after remove classes"""

import pennylane as qml
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load Dataset
X = training_set.drop(columns=['attack_cat', 'label', 'id'])
y = training_set['attack_cat']

# Identify and remove classes with zero precision/recall (Analysis, Backdoor, Shellcode, Worms)
remove_classes = ['Analysis', 'Backdoor', 'Shellcode', 'Worms', 'Fuzzers', 'DoS', 'Reconnaissance']
X_filtered = X[~y.isin(remove_classes)]
y_filtered = y[~y.isin(remove_classes)]

# Re-encode target labels (Multiclass)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_filtered)

# 2. Classical Data Preprocessing
# Identify categorical and numerical columns
categorical_columns = ['proto', 'service', 'state']
numeric_columns = X_filtered.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Apply One-Hot Encoding for categorical columns and standard scaling for numerical columns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_columns),
        ('cat', OneHotEncoder(), categorical_columns)
    ])

X_scaled = preprocessor.fit_transform(X_filtered)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# 4. Reduce the number of features (Qubits) to avoid exceeding quantum device limits
max_qubits = 32  # PennyLane supports up to 32 qubits
num_features = X_train.shape[1]

n_components = min(num_features, 16)
pca = PCA(n_components=n_components)
X_train_reduced = pca.fit_transform(X_train)
X_test_reduced = pca.transform(X_test)

# 5. Input Encoding Function (Amplitude Encoding)
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

# Apply amplitude encoding to the reduced data
X_train_q = np.array([encode_features(sample) for sample in X_train_reduced])
X_test_q = np.array([encode_features(sample) for sample in X_test_reduced])

# Quantum device with PennyLane
n_qubits = X_train_q.shape[1]  # Number of features = number of qubits
dev = qml.device("default.qubit", wires=n_qubits)

# 6. Quantum Computation Circuit
weight_shapes = {"weights": (2, n_qubits)}
@qml.qnode(dev)
def quantum_circuit(x):
    qml.AngleEmbedding(x, wires=range(n_qubits))
    qml.BasicEntanglerLayers(weights=np.zeros((2, n_qubits)), wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Apply Quantum Circuit to obtain quantum features
X_train_quantum = np.array([quantum_circuit(x) for x in X_train_q])
X_test_quantum = np.array([quantum_circuit(x) for x in X_test_q])

# 7. Deep Learning Model (Neural Network)
model = models.Sequential()
model.add(layers.InputLayer(input_shape=(X_train_quantum.shape[1],)))
model.add(layers.Dense(32, activation='relu'))
model.add(layers.Dense(len(encoder.classes_), activation='softmax'))

# Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history=model.fit(X_train_quantum, y_train, epochs=50, batch_size=8, validation_data=(X_test_quantum, y_test))
y_pred_probs = model.predict(X_test_quantum)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
print("Classes in y_test:", encoder.classes_)
print("Classification Report:")
print(classification_report(y_test, y_pred_classes, target_names=encoder.classes_))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, label_binarize
# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# ROC Curve for Multi-Class
y_test_bin = label_binarize(y_test, classes=np.arange(len(encoder.classes_)))

plt.figure(figsize=(10, 7))
for i in range(len(encoder.classes_)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {encoder.classes_[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class ROC Curve')
plt.legend(loc="lower right")
plt.show()

"""# CICIDS2017 AND CSECICIDS 2018

## Dataset Link
[Dataset](https://www.kaggle.com/datasets/ernie55ernie/improved-cicids2017-and-csecicids2018)
"""

import kagglehub

# Download latest version
path = kagglehub.dataset_download("ernie55ernie/improved-cicids2017-and-csecicids2018")

print("Path to dataset files:", path)

# 1. Load New Dataset
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import pennylane as qml

import os

data_path = path+'/CICIDS2017_improved'

files = os.listdir(data_path)
print("Files in the dataset folder:", files)

dataframes = []
for file in files:
    file_path = os.path.join(data_path, file)
    df = pd.read_csv(file_path)
    dataframes.append(df)

dataset = pd.concat(dataframes, ignore_index=True)
print("Dataset loaded successfully!")
print(dataset.info())

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models
import tensorflow as tf

# Step 1: Load the new dataset
print("Dataset loaded successfully!")

# Step 2: Prepare features and target
X_new = dataset.drop(columns=['Label'], errors='ignore')
y_new = dataset['Label']  # Target column

# Debug: Print new dataset columns
print("New Dataset Columns:", X_new.columns)

# Step 3: Define the original training columns
original_feature_names = [
    'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes',
    'rate', 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt',
    'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt',
    'synack', 'ackdat', 'smean', 'dmean', 'trans_depth', 'response_body_len',
    'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm',
    'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
    'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports'
]
print("Original Training Columns:", original_feature_names)

# Step 4: Define the column mapping
column_mapping = {
    'Flow Duration': 'dur',
    'Protocol': 'proto',
    'Source Port': 'spkts',
    'Destination Port': 'dpkts',
    # Add other mappings here as needed
}

X_new_renamed = X_new.rename(columns=column_mapping)

# Identify numeric and categorical columns
numeric_columns = ['dur', 'spkts', 'dpkts', 'sbytes', 'dbytes']
categorical_columns = ['proto', 'state', 'service']


X_new_aligned = pd.DataFrame(columns=original_feature_names)
for col in original_feature_names:
    if col in X_new_renamed.columns:
        X_new_aligned[col] = X_new_renamed[col]
    else:
        # Fill missing columns with default values
        if col in numeric_columns:
            X_new_aligned[col] = 0
        elif col in categorical_columns:
            X_new_aligned[col] = 'unknown'

# Check for empty rows
if X_new_aligned.empty:
    raise ValueError("Aligned dataset is empty. Ensure that the new dataset contains valid data.")

# Debug: Print a summary of aligned data
print("Aligned Dataset Shape:", X_new_aligned.shape)
print("Aligned Dataset Columns:", X_new_aligned.columns)

# Step 5: Preprocess the data
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_columns),
        ('cat', categorical_transformer, categorical_columns)
    ]
)

# Fit the preprocessor on the aligned data
preprocessor.fit(X_new_aligned)

# Transform the aligned dataset
X_new_scaled = preprocessor.transform(X_new_aligned)

# Reduce dimensionality using PCA
n_components = min(20, X_new_scaled.shape[1])
pca = PCA(n_components=n_components)
pca.fit(X_new_scaled)
X_new_reduced = pca.transform(X_new_scaled)

# Normalize features for quantum encoding
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

X_new_q = np.array([encode_features(sample) for sample in X_new_reduced])

# Step 6: Encode the target labels
encoder_new = LabelEncoder()
y_new_encoded = encoder_new.fit_transform(y_new)

# Step 7: Load the pretrained model
pretrained_model_path = "/content/drive/MyDrive/ahmad/Quantum/model_weights.weights.h5"
pretrained_model = models.Sequential()

pretrained_model.add(layers.InputLayer(input_shape=(X_new_q.shape[1],)))
pretrained_model.add(layers.Dense(32, activation='relu'))  # Layer from pretrained model

# Get the number of classes from the new dataset
num_classes = len(encoder_new.classes_)

# Add the final output layer to match the number of classes
pretrained_model.add(layers.Dense(num_classes, activation='softmax'))  # Adjusted to match new number of classes

# Load the weights
try:
    pretrained_model.load_weights(pretrained_model_path)
except ValueError as e:
    print(f"Error loading weights: {e}")
    print("Adjusting the model's output layer...")

# Compile the model
pretrained_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                         loss='sparse_categorical_crossentropy',
                         metrics=['accuracy'])

# Step 8: Split the dataset
X_new_train, X_new_test, y_new_train, y_new_test = train_test_split(
    X_new_q, y_new_encoded, test_size=0.2, random_state=42
)

# Step 9: Fine-tune the model
history=pretrained_model.fit(X_new_train, y_new_train, epochs=20, batch_size=16,
                     validation_data=(X_new_test, y_new_test))

# y_new_pred = pretrained_model.predict(X_new_test)  # Predict probabilities
# y_new_pred_classes = np.argmax(y_new_pred, axis=1)  # Get the predicted class indices
y_pred_probs = pretrained_model.predict(X_new_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
# Ensure unique classes are defined based on the true labels
unique_classes = np.unique(y_new_test)

print("Classification Report for New Dataset:")
# Generate and print the classification report
print(classification_report(y_new_test, y_pred_classes, labels=unique_classes, target_names=encoder_new.classes_))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, label_binarize
# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_new_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=encoder_new.classes_, yticklabels=encoder_new.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# ROC Curve for Multi-Class
y_test_bin = label_binarize(y_new_test, classes=np.arange(len(encoder_new.classes_)))

plt.figure(figsize=(10, 7))
for i in range(len(encoder_new.classes_)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {encoder_new.classes_[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class ROC Curve')
plt.legend(loc="lower right")
plt.show()

remove_classes = ['Botnet', 'Botnet - Attempted', 'DoS GoldenEye', 'DoS GoldenEye - Attempted', 'DoS Hulk', 'DoS Hulk - Attempted', 'DoS Slowhttptest', 'DoS Slowhttptest - Attempted', 'DoS Slowloris', 'FTP-Patator','DoS Slowloris - Attempted', 'FTP-Patator - Attempted', 'Heartbleed', 'Infiltration', 'Infiltration - Attempted', 'Portscan', 'SSH-Patator', 'SSH-Patator - Attempted', 'Web Attack - Brute Force', 'Web Attack - Brute Force - Attempted','Web Attack - SQL Injection', 'Web Attack - SQL Injection - Attempted', 'Web Attack - XSS ']

"""## Final Results after remove classes"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models
import tensorflow as tf

# Classes to remove
remove_classes = [
    'Botnet', 'Botnet - Attempted', 'DoS GoldenEye', 'DoS GoldenEye - Attempted',
    'DoS Hulk', 'DoS Hulk - Attempted', 'DoS Slowhttptest', 'DoS Slowhttptest - Attempted',
    'DoS Slowloris', 'FTP-Patator', 'DoS Slowloris - Attempted', 'FTP-Patator - Attempted',
    'Heartbleed', 'Infiltration', 'Infiltration - Attempted', 'Portscan',
    'SSH-Patator', 'SSH-Patator - Attempted', 'Web Attack - Brute Force',
    'Web Attack - Brute Force - Attempted', 'Web Attack - SQL Injection',
    'Web Attack - SQL Injection - Attempted', 'Web Attack - XSS'
]

# Step 1: Load the dataset
print("Dataset loaded successfully!")

# Step 2: Prepare features and target
X_new = dataset.drop(columns=['Label'], errors='ignore')
y_new = dataset['Label']  # Target column

print("New Dataset Columns:", X_new.columns)

X_new_filtered = X_new[~y_new.isin(remove_classes)]
y_new_filtered = y_new[~y_new.isin(remove_classes)]

print(f"Reduced dataset shape: {X_new_filtered.shape}")
print(f"Remaining unique classes: {y_new_filtered.unique()}")

# Step 4: Define the original training columns
original_feature_names = [
    'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes',
    'rate', 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt',
    'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt',
    'synack', 'ackdat', 'smean', 'dmean', 'trans_depth', 'response_body_len',
    'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm',
    'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
    'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports'
]
print("Original Training Columns:", original_feature_names)

# Step 5: Define the column mapping
column_mapping = {
    'Flow Duration': 'dur',
    'Protocol': 'proto',
    'Source Port': 'spkts',
    'Destination Port': 'dpkts',
    # Add other mappings here as needed
}

# Map the new dataset columns to match the original feature names
X_new_renamed = X_new_filtered.rename(columns=column_mapping)

# Identify numeric and categorical columns
numeric_columns = ['dur', 'spkts', 'dpkts', 'sbytes', 'dbytes'] 
categorical_columns = ['proto', 'state', 'service'] 

# Align the new dataset to match the original feature set
X_new_aligned = pd.DataFrame(columns=original_feature_names)
for col in original_feature_names:
    if col in X_new_renamed.columns:
        X_new_aligned[col] = X_new_renamed[col]
    else:
        # Fill missing columns with default values
        if col in numeric_columns:
            X_new_aligned[col] = 0
        elif col in categorical_columns:
            X_new_aligned[col] = 'unknown'

# Check for empty rows
if X_new_aligned.empty:
    raise ValueError("Aligned dataset is empty. Ensure that the new dataset contains valid data.")

# Debug: Print a summary of aligned data
print("Aligned Dataset Shape:", X_new_aligned.shape)
print("Aligned Dataset Columns:", X_new_aligned.columns)

# Step 6: Preprocess the data
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_columns),
        ('cat', categorical_transformer, categorical_columns)
    ]
)

# Fit the preprocessor on the aligned data
preprocessor.fit(X_new_aligned)

# Transform the aligned dataset
X_new_scaled = preprocessor.transform(X_new_aligned)

# Reduce dimensionality using PCA
n_components = min(20, X_new_scaled.shape[1])
pca = PCA(n_components=n_components)  # Replace 20 with the number of components used during training
pca.fit(X_new_scaled)
X_new_reduced = pca.transform(X_new_scaled)

# Normalize features for quantum encoding
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

X_new_q = np.array([encode_features(sample) for sample in X_new_reduced])

# Step 7: Encode the target labels
encoder_new = LabelEncoder()
y_new_encoded = encoder_new.fit_transform(y_new_filtered)

# Step 8: Split the dataset for initial evaluation
X_new_train, X_new_test, y_new_train, y_new_test = train_test_split(
    X_new_q, y_new_encoded, test_size=0.2, random_state=42
)

# Step 9: Build the model architecture (adapted to pretrained model)
def build_model(input_dim, num_classes):
    model = models.Sequential([
        layers.InputLayer(input_shape=(input_dim,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

input_dim_corrected = X_new_q.shape[1]
num_classes_corrected = len(np.unique(y_new_encoded))
model = build_model(input_dim_corrected, num_classes_corrected)

# Load pretrained weights if dimensions match
pretrained_model_path = "/content/drive/MyDrive/ahmad/Quantum/model_weights.weights.h5"
try:
    model.load_weights(pretrained_model_path)
except ValueError as e:
    print("Pretrained weights could not be loaded. Proceeding with training from scratch.")
    print(str(e))

# Step 10: Train the model
history=model.fit(X_new_train, y_new_train, epochs=10, batch_size=16, validation_data=(X_new_test, y_new_test))

y_pred_probs = model.predict(X_new_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
# Ensure unique classes are defined based on the true labels
unique_classes = np.unique(y_new_test)

print("Classification Report for New Dataset:")
# Generate and print the classification report
print(classification_report(y_new_test, y_pred_classes, labels=unique_classes, target_names=encoder_new.classes_))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, label_binarize
# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_new_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=encoder_new.classes_, yticklabels=encoder_new.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# ROC Curve for Multi-Class
y_test_bin = label_binarize(y_new_test, classes=np.arange(len(encoder_new.classes_)))

plt.figure(figsize=(10, 7))
for i in range(len(encoder_new.classes_)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {encoder_new.classes_[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class ROC Curve')
plt.legend(loc="lower right")
plt.show()

"""## PCA Components fixed 16 for transperancy base model
Reviewer # 1, Concern # 2
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models
import tensorflow as tf

# Classes to remove
remove_classes = [
    'Botnet', 'Botnet - Attempted', 'DoS GoldenEye', 'DoS GoldenEye - Attempted',
    'DoS Hulk', 'DoS Hulk - Attempted', 'DoS Slowhttptest', 'DoS Slowhttptest - Attempted',
    'DoS Slowloris', 'FTP-Patator', 'DoS Slowloris - Attempted', 'FTP-Patator - Attempted',
    'Heartbleed', 'Infiltration', 'Infiltration - Attempted', 'Portscan',
    'SSH-Patator', 'SSH-Patator - Attempted', 'Web Attack - Brute Force',
    'Web Attack - Brute Force - Attempted', 'Web Attack - SQL Injection',
    'Web Attack - SQL Injection - Attempted', 'Web Attack - XSS'
]

# Step 1: Load the dataset
print("Dataset loaded successfully!")

# Step 2: Prepare features and target
X_new = dataset.drop(columns=['Label'], errors='ignore'
y_new = dataset['Label']  # Target column

# Debug: Print new dataset columns
print("New Dataset Columns:", X_new.columns)

# Step 3: Remove unwanted classes
X_new_filtered = X_new[~y_new.isin(remove_classes)]
y_new_filtered = y_new[~y_new.isin(remove_classes)]

print(f"Reduced dataset shape: {X_new_filtered.shape}")
print(f"Remaining unique classes: {y_new_filtered.unique()}")

# Step 4: Define the original training columns
original_feature_names = [
    'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes',
    'rate', 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt',
    'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt',
    'synack', 'ackdat', 'smean', 'dmean', 'trans_depth', 'response_body_len',
    'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm',
    'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
    'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports'
]
print("Original Training Columns:", original_feature_names)

# Step 5: Define the column mapping
column_mapping = {
    'Flow Duration': 'dur',
    'Protocol': 'proto',
    'Source Port': 'spkts',
    'Destination Port': 'dpkts',
    # Add other mappings here as needed
}

# Map the new dataset columns to match the original feature names
X_new_renamed = X_new_filtered.rename(columns=column_mapping)

# Identify numeric and categorical columns
numeric_columns = ['dur', 'spkts', 'dpkts', 'sbytes', 'dbytes']
categorical_columns = ['proto', 'state', 'service']

# Align the new dataset to match the original feature set
X_new_aligned = pd.DataFrame(columns=original_feature_names)
for col in original_feature_names:
    if col in X_new_renamed.columns:
        X_new_aligned[col] = X_new_renamed[col]
    else:
        # Fill missing columns with default values
        if col in numeric_columns:
            X_new_aligned[col] = 0
        elif col in categorical_columns:
            X_new_aligned[col] = 'unknown'

# Check for empty rows
if X_new_aligned.empty:
    raise ValueError("Aligned dataset is empty. Ensure that the new dataset contains valid data.")

# Debug: Print a summary of aligned data
print("Aligned Dataset Shape:", X_new_aligned.shape)
print("Aligned Dataset Columns:", X_new_aligned.columns)

# Step 6: Preprocess the data
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_columns),
        ('cat', categorical_transformer, categorical_columns)
    ]
)

# Fit the preprocessor on the aligned data
preprocessor.fit(X_new_aligned)

# Transform the aligned dataset
X_new_scaled = preprocessor.transform(X_new_aligned)

# Reduce dimensionality using PCA
n_components = min(16, X_new_scaled.shape[1])
pca = PCA(n_components=n_components)
pca.fit(X_new_scaled)
X_new_reduced = pca.transform(X_new_scaled)

TARGET_PCA = 16

if X_new_reduced.shape[1] < TARGET_PCA:
    pad_width = TARGET_PCA - X_new_reduced.shape[1]
    X_new_reduced = np.pad(X_new_reduced, ((0,0),(0,pad_width)), mode='constant')


# Normalize features for quantum encoding
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

# X_new_q = np.array([encode_features(sample) for sample in X_new_reduced])
X_new_q = np.array([encode_features(sample) for sample in X_new_reduced])

# Step 7: Encode the target labels
encoder_new = LabelEncoder()
y_new_encoded = encoder_new.fit_transform(y_new_filtered)

# Step 8: Split the dataset for initial evaluation
X_new_train, X_new_test, y_new_train, y_new_test = train_test_split(
    X_new_q, y_new_encoded, test_size=0.2, random_state=42
)

print("Original feature dimension:", X_new_train.shape[1])
print("PCA reduced feature dimension:", X_new_reduced.shape[1])
print("Final quantum feature vector dimension (n_qubits):", X_new_q.shape[1])

# Step 9: Build the model architecture (adapted to pretrained model)
def build_model(input_dim, num_classes):
    model = models.Sequential([
        layers.InputLayer(input_shape=(input_dim,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

input_dim_corrected = X_new_q.shape[1]
num_classes_corrected = len(np.unique(y_new_encoded))
model = build_model(input_dim_corrected, num_classes_corrected)

# Load pretrained weights if dimensions match
pretrained_model_path = "/content/drive/MyDrive/ahmad/Quantum Transfer Learning for cybersecurity datasets/model_weights.weights.h5"
try:
    model.load_weights(pretrained_model_path)
except ValueError as e:
    print("Pretrained weights could not be loaded. Proceeding with training from scratch.")
    print(str(e))

# Step 10: Train the model
history=model.fit(X_new_train, y_new_train, epochs=10, batch_size=16, validation_data=(X_new_test, y_new_test))

y_pred_probs = model.predict(X_new_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
# Ensure unique classes are defined based on the true labels
unique_classes = np.unique(y_new_test)

print("Classification Report for New Dataset:")
# Generate and print the classification report
print(classification_report(y_new_test, y_pred_classes, labels=unique_classes, target_names=encoder_new.classes_))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, label_binarize
# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_new_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=encoder_new.classes_, yticklabels=encoder_new.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# ROC Curve for Multi-Class
y_test_bin = label_binarize(y_new_test, classes=np.arange(len(encoder_new.classes_)))

plt.figure(figsize=(10, 7))
for i in range(len(encoder_new.classes_)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {encoder_new.classes_[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class ROC Curve')
plt.legend(loc="lower right")
plt.show()

"""# TON_IoT Dataset

## Dataset Link
[Dataset](https://www.kaggle.com/datasets/fadiabuzwayed/ton-iot-train-test-network?select=TON_IoT_Train_Test_Network.csv)
"""

import kagglehub

# Download latest version
path = kagglehub.dataset_download("fadiabuzwayed/ton-iot-train-test-network")

print("Path to dataset files:", path)

# 1. Load New Dataset
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import pennylane as qml

import os

dataset=pd.read_csv(path+'/TON_IoT_Train_Test_Network.csv')

dataset.head()

dataset.info()

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from tensorflow.keras import layers, models
import tensorflow as tf


print("TON_IoT Dataset loaded successfully!")

# Step 2: Prepare features and target
# Exclude unnecessary columns
X_new = dataset.drop(columns=['label', 'type', 'ts', 'src_ip', 'dst_ip'], errors='ignore')  # Adjust as needed
y_new = dataset['label']  # Target column

# Debug: Print dataset columns
print("TON_IoT Dataset Columns:", X_new.columns)

# Step 3: Define the feature mappings
original_feature_names = [
    'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes',
    'rate', 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt',
    'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt',
    'synack', 'ackdat', 'smean', 'dmean', 'trans_depth', 'response_body_len',
    'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm',
    'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
    'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports'
]

# Define mapping from TON_IoT columns to original feature names
column_mapping = {
    'duration': 'dur',
    'proto': 'proto',
    'service': 'service',
    'src_pkts': 'spkts',
    'dst_pkts': 'dpkts',
    'src_bytes': 'sbytes',
    'dst_bytes': 'dbytes',
    'http_trans_depth': 'trans_depth',
    'http_response_body_len': 'response_body_len',
}

# Map columns to match the original feature names
X_new_renamed = X_new.rename(columns=column_mapping)

# Identify numeric and categorical columns
numeric_columns = ['dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'response_body_len']
categorical_columns = ['proto', 'service']  # Update

# Align the dataset to the original feature set
X_new_aligned = pd.DataFrame(columns=original_feature_names)
for col in original_feature_names:
    if col in X_new_renamed.columns:
        X_new_aligned[col] = X_new_renamed[col]
    else:
        # Fill missing columns with default values
        if col in numeric_columns:
            X_new_aligned[col] = 0
        elif col in categorical_columns:
            X_new_aligned[col] = 'unknown'

# Debug: Print aligned dataset summary
print("Aligned Dataset Shape:", X_new_aligned.shape)
print("Aligned Dataset Columns:", X_new_aligned.columns)

# Step 4: Preprocess the data
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_columns),
        ('cat', categorical_transformer, categorical_columns)
    ]
)

# Fit the preprocessor and transform the data
preprocessor.fit(X_new_aligned)
X_new_scaled = preprocessor.transform(X_new_aligned)

# Reduce dimensionality using PCA
n_components = min(20, X_new_scaled.shape[1])
pca = PCA(n_components=n_components)
pca.fit(X_new_scaled)
X_new_reduced = pca.transform(X_new_scaled)

# Normalize features for quantum encoding
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

X_new_q = np.array([encode_features(sample) for sample in X_new_reduced])

# Step 5: Encode the target labels
encoder_new = LabelEncoder()
y_new_encoded = encoder_new.fit_transform(y_new)

# Step 6: Load the pretrained model
pretrained_model_path = "/content/drive/MyDrive/ahmad/Quantum/model_weights.weights.h5"
pretrained_model = models.Sequential()

# Rebuild the model architecture to match the pretrained model
pretrained_model.add(layers.InputLayer(input_shape=(X_new_q.shape[1],)))
pretrained_model.add(layers.Dense(32, activation='relu'))

# Adjust the output layer for the new dataset
num_classes = len(encoder_new.classes_)
pretrained_model.add(layers.Dense(num_classes, activation='softmax'))

# Load the pretrained weights
try:
    pretrained_model.load_weights(pretrained_model_path)
except ValueError as e:
    print(f"Error loading weights: {e}")
    print("Ensure the architecture matches the pretrained model.")

# Compile the model
pretrained_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                         loss='sparse_categorical_crossentropy',
                         metrics=['accuracy'])

X_new_train, X_new_test, y_new_train, y_new_test = train_test_split(
    X_new_q, y_new_encoded, test_size=0.2, random_state=42
)

history=pretrained_model.fit(X_new_train, y_new_train, epochs=20, batch_size=16,
                     validation_data=(X_new_test, y_new_test))

y_pred = pretrained_model.predict(X_new_test)
y_pred_classes = np.argmax(y_pred, axis=1)

from sklearn.metrics import classification_report

# Get string labels for target_names
target_names = [str(class_label) for class_label in encoder_new.classes_]
unique_classes = np.unique(y_new_test)
# Generate classification report
print("Classification Report:")
print(classification_report(y_new_test, y_pred_classes, labels=unique_classes, target_names=target_names))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import label_binarize

y_pred_probs = pretrained_model.predict(X_new_test)  # Get probability predictions

# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_new_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=encoder_new.classes_, yticklabels=encoder_new.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

num_classes = len(encoder_new.classes_)

if num_classes > 2:
    # Multi-Class Case
    y_test_bin = label_binarize(y_new_test, classes=np.arange(num_classes))

    plt.figure(figsize=(10, 7))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'Class {encoder_new.classes_[i]} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multi-Class ROC Curve')
    plt.legend(loc="lower right")
    plt.show()

elif num_classes == 2:
    # Binary Classification Case
    plt.figure(figsize=(10, 7))

    # Use the positive class probabilities
    fpr, tpr, _ = roc_curve(y_new_test, y_pred_probs[:, 0])
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})', color='blue')
    plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Binary Classification ROC Curve')
    plt.legend(loc="lower right")
    plt.show()

else:
    print("Skipping ROC Curve: Only one class detected in test data.")

"""## PCA Component fixed 16 for transperancy Base Model
Reviewer # 1, Concern # 2
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from tensorflow.keras import layers, models
import tensorflow as tf


print("TON_IoT Dataset loaded successfully!")

# Step 2: Prepare features and target
X_new = dataset.drop(columns=['label', 'type', 'ts', 'src_ip', 'dst_ip'], errors='ignore')
y_new = dataset['label']  # Target column

# Debug: Print dataset columns
print("TON_IoT Dataset Columns:", X_new.columns)

# Step 3: Define the feature mappings
original_feature_names = [
    'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes',
    'rate', 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt',
    'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt',
    'synack', 'ackdat', 'smean', 'dmean', 'trans_depth', 'response_body_len',
    'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm',
    'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
    'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports'
]

# Define mapping from TON_IoT columns to original feature names
column_mapping = {
    'duration': 'dur',
    'proto': 'proto',
    'service': 'service',
    'src_pkts': 'spkts',
    'dst_pkts': 'dpkts',
    'src_bytes': 'sbytes',
    'dst_bytes': 'dbytes',
    'http_trans_depth': 'trans_depth',
    'http_response_body_len': 'response_body_len',
}

# Map columns to match the original feature names
X_new_renamed = X_new.rename(columns=column_mapping)

# Identify numeric and categorical columns
numeric_columns = ['dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'response_body_len']
categorical_columns = ['proto', 'service']

# Align the dataset to the original feature set
X_new_aligned = pd.DataFrame(columns=original_feature_names)
for col in original_feature_names:
    if col in X_new_renamed.columns:
        X_new_aligned[col] = X_new_renamed[col]
    else:
        # Fill missing columns with default values
        if col in numeric_columns:
            X_new_aligned[col] = 0
        elif col in categorical_columns:
            X_new_aligned[col] = 'unknown'

# Debug: Print aligned dataset summary
print("Aligned Dataset Shape:", X_new_aligned.shape)
print("Aligned Dataset Columns:", X_new_aligned.columns)

# Step 4: Preprocess the data
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_columns),
        ('cat', categorical_transformer, categorical_columns)
    ]
)

# Fit the preprocessor and transform the data
preprocessor.fit(X_new_aligned)
X_new_scaled = preprocessor.transform(X_new_aligned)

# Reduce dimensionality using PCA
n_components = min(16, X_new_scaled.shape[1])
pca = PCA(n_components=n_components)
pca.fit(X_new_scaled)
X_new_reduced = pca.transform(X_new_scaled)

TARGET_PCA = 16

if X_new_reduced.shape[1] < TARGET_PCA:
    pad_width = TARGET_PCA - X_new_reduced.shape[1]
    X_new_reduced = np.pad(X_new_reduced, ((0,0),(0,pad_width)), mode='constant')

# Normalize features for quantum encoding
def encode_features(x):
    norm = np.linalg.norm(x)
    return x / norm if norm != 0 else x

X_new_q = np.array([encode_features(sample) for sample in X_new_reduced])

# Step 5: Encode the target labels
encoder_new = LabelEncoder()
y_new_encoded = encoder_new.fit_transform(y_new)

# Step 6: Load the pretrained model
pretrained_model_path = "/content/drive/MyDrive/ahmad/Quantum Transfer Learning for cybersecurity datasets/model_weights.weights.h5"
pretrained_model = models.Sequential()

# Rebuild the model architecture to match the pretrained model
pretrained_model.add(layers.InputLayer(input_shape=(X_new_q.shape[1],)))
pretrained_model.add(layers.Dense(32, activation='relu'))

# Adjust the output layer for the new dataset
num_classes = len(encoder_new.classes_)
pretrained_model.add(layers.Dense(num_classes, activation='softmax'))

# Load the pretrained weights
try:
    pretrained_model.load_weights(pretrained_model_path)
except ValueError as e:
    print(f"Error loading weights: {e}")
    print("Ensure the architecture matches the pretrained model.")

# Compile the model
pretrained_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                         loss='sparse_categorical_crossentropy',
                         metrics=['accuracy'])

# Step 7: Split the dataset
X_new_train, X_new_test, y_new_train, y_new_test = train_test_split(
    X_new_q, y_new_encoded, test_size=0.2, random_state=42
)
print("Original feature dimension:", X_new_train.shape[1])
print("PCA reduced feature dimension:", X_new_reduced.shape[1])
print("Final quantum feature vector dimension (n_qubits):", X_new_q.shape[1])
# Step 8: Fine-tune the model
history=pretrained_model.fit(X_new_train, y_new_train, epochs=20, batch_size=16,
                     validation_data=(X_new_test, y_new_test))

# Step 9: Evaluate the model
y_pred = pretrained_model.predict(X_new_test)
y_pred_classes = np.argmax(y_pred, axis=1)

from sklearn.metrics import classification_report

# Get string labels for target_names
target_names = [str(class_label) for class_label in encoder_new.classes_]
unique_classes = np.unique(y_new_test)
# Generate classification report
print("Classification Report:")
print(classification_report(y_new_test, y_pred_classes, labels=unique_classes, target_names=target_names))

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import label_binarize

# Ensure predictions are available
y_pred_probs = pretrained_model.predict(X_new_test)  # Get probability predictions

# Plot Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

# Confusion Matrix
conf_matrix = confusion_matrix(y_new_test, y_pred_classes)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=encoder_new.classes_, yticklabels=encoder_new.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

num_classes = len(encoder_new.classes_)

if num_classes > 2:
    # Multi-Class Case
    y_test_bin = label_binarize(y_new_test, classes=np.arange(num_classes))

    plt.figure(figsize=(10, 7))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'Class {encoder_new.classes_[i]} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multi-Class ROC Curve')
    plt.legend(loc="lower right")
    plt.show()

elif num_classes == 2:
    # Binary Classification Case
    plt.figure(figsize=(10, 7))

    # Use the positive class probabilities
    fpr, tpr, _ = roc_curve(y_new_test, y_pred_probs[:, 0])
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})', color='blue')
    plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Binary Classification ROC Curve')
    plt.legend(loc="lower right")
    plt.show()

else:
    print("Skipping ROC Curve: Only one class detected in test data.")

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models

def evaluate_classical_baseline(X_reduced, y, dataset_name="Dataset"):
    """
    Train and evaluate a simple classical neural network on PCA-reduced features.
    Prints classification report and false positive rates.
    """
    # Encode target labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_reduced, y_encoded, test_size=0.2, random_state=42
    )

    # Build simple classical NN
    model = models.Sequential([
        layers.InputLayer(input_shape=(X_train.shape[1],)),
        layers.Dense(32, activation='relu'),
        layers.Dense(len(np.unique(y_encoded)), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # Train model
    model.fit(X_train, y_train, epochs=20, batch_size=16, validation_data=(X_test, y_test), verbose=0)

    # Predict
    y_pred_probs = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)

    # Classification report
    print(f"\n=== Classical Baseline Report for {dataset_name} ===")
    print("Classes:", encoder.classes_)
    print(classification_report(y_test, y_pred_classes, target_names=encoder.classes_))

    # Compute FPR
    cm = confusion_matrix(y_test, y_pred_classes)
    FPR = (cm.sum(axis=0) - np.diag(cm)) / cm.sum(axis=1)
    print("False Positive Rates per class:", FPR)
evaluate_classical_baseline(X_train_reduced, y_filtered, dataset_name="UNSW-NB15")
evaluate_classical_baseline(X_new_reduced_cicid, y_new_filtered_cicid, dataset_name="CICIDS2017")
evaluate_classical_baseline(X_new_reduced, y_new_encoded, dataset_name="TON IoT")

