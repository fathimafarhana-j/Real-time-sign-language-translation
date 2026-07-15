import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ---------- LOAD DATA ----------
data = pd.read_csv("asl_data.csv", header=None)

X = data.iloc[:, 1:].values   # Features (63 values)
y = data.iloc[:, 0].values    # Labels

# ---------- ENCODE LABELS ----------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Save labels for prediction later
np.save("labels.npy", label_encoder.classes_)

# ---------- NORMALIZE DATA (IMPORTANT) ----------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Save scaler (important for real-time prediction)
import joblib
joblib.dump(scaler, "scaler.save")

# ---------- TRAIN TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_categorical,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

# ---------- BUILD MODEL ----------
model = Sequential([
    Dense(256, activation="relu", input_shape=(63,)),
    Dropout(0.3),

    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(64, activation="relu"),

    Dense(y_categorical.shape[1], activation="softmax")
])

# ---------- COMPILE ----------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------- TRAIN ----------
model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# ---------- EVALUATE ----------
loss, accuracy = model.evaluate(X_test, y_test)
print(f"✅ Test Accuracy: {accuracy * 100:.2f}%")

# ---------- SAVE MODEL ----------
model.save("asl_model.h5")

print("✅ Model trained and saved successfully")