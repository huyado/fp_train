import pandas as pd
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

# =====================================
# PATH
# =====================================

df = pd.read_csv(
    "D:/University/Seminar 10/Final project/Code/pose_estimate/csv_final/full_dataset.csv"
)
print("Dataset shape:", df.shape)

train_dataset = pd.read_csv(
    "D:/University/Seminar 10/Final project/Code/pose_estimate/csv_final/train_isolated_no_cont_full_22_8.csv",
    low_memory=False
)
print("Train dataset shape:", train_dataset.shape)

test_dataset = pd.read_csv(
    "D:/University/Seminar 10/Final project/Code/pose_estimate/csv_final/test_isolated_no_cont_full_22_8.csv",
    low_memory=False
)
print("Test dataset shape:", test_dataset.shape)

out_model_path = (
    "D:/University/Seminar 10/Final project/Code/train_model/features_based/output/models/model_pose_only_22_8_center_no_normalize.keras"
)

# =====================================
# CREATE SEQUENCES
# pose + velocity + acceleration
# =====================================

# =====================================
# CREATE SEQUENCES
# pose only
# =====================================

def create_sequences(df, window_size=30, stride=5):
    X = []
    y = []

    # Lấy 132 cột đầu: 33 keypoints * 4 giá trị
    features = df.drop(columns=["label", "video"], errors="ignore")
    features = features.iloc[:, :132].values

    labels = df["label"].values.astype(int)
    videos = df["video"].values

    processed_features = []

    for frame, video in zip(features, videos):
        pose = frame.reshape(33, 4)

        # Chỉ lấy x, y, z. Bỏ visibility
        pose_xyz = pose[:, :3]

        # =====================================
        # 1. Center pose theo hông
        # =====================================
        # left_hip = pose_xyz[23]
        # right_hip = pose_xyz[24]
        # hip_center = (left_hip + right_hip) / 2
        #
        # pose_xyz = pose_xyz - hip_center

        # =====================================
        # 2. Normalize theo khoảng cách hai vai
        # =====================================
        # left_shoulder = pose_xyz[11]
        # right_shoulder = pose_xyz[12]
        # shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
        #
        # if shoulder_dist > 1e-6:
        #     pose_xyz = pose_xyz / shoulder_dist

        # =====================================
        # 3. Chỉ dùng pose
        # pose_xyz: 33 * 3 = 99
        # =====================================
        feature = pose_xyz.flatten()

        processed_features.append(feature)

    processed_features = np.array(processed_features)

    # =====================================
    # 4. Tạo sequence
    # Không cho window cắt qua 2 video khác nhau
    # =====================================
    for i in range(0, len(df) - window_size + 1, stride):

        if videos[i] != videos[i + window_size - 1]:
            continue

        sequence = processed_features[i:i + window_size]
        X.append(sequence)

        center_label = labels[i + window_size // 2]
        y.append(center_label)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# =====================================
# DATASET
# =====================================

train_df = train_dataset
test_df = test_dataset

print("Train dataset:", train_df.shape)
print("Test dataset:", test_df.shape)

# =====================================
# CREATE DATA
# =====================================

X_train, y_train = create_sequences(
    train_df,
    window_size=30,
    stride=5
)

X_test, y_test = create_sequences(
    test_df,
    window_size=30,
    stride=5
)

print("\nInput shape:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)

if len(X_train) > 0:
    print("Feature size per frame:", X_train.shape[2])

# Kiểm tra đúng feature acceleration chưa
# Kết quả đúng phải là 297
if X_train.shape[2] != 99:
    raise ValueError(
        f"Sai số feature. Đang là {X_train.shape[2]}, nhưng phải là 99."
    )

# =====================================
# TÁCH VALIDATION RIÊNG TỪ TRAIN
# Không dùng test làm validation
# =====================================

X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("\nAfter train/val split:")
print("X_train_final:", X_train_final.shape)
print("X_val        :", X_val.shape)
print("X_test       :", X_test.shape)

# =====================================
# CLASS WEIGHT
# Tính trên y_train_final, không tính trên toàn bộ train ban đầu
# =====================================

classes = np.unique(y_train_final)

class_weights_values = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train_final
)

class_weights = dict(zip(classes, class_weights_values))

print("\nClass weights:")
print(class_weights)

# =====================================
# MODEL
# Input shape = 30 frame, 297 feature/frame
# =====================================

model = tf.keras.Sequential([
    layers.Input(shape=(30, 99)),

    layers.Bidirectional(layers.LSTM(64)),
    layers.Dropout(0.3),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),

    layers.Dense(7, activation="softmax")
])

# =====================================
# COMPILE
# =====================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# CALLBACKS
# =====================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )
]

# =====================================
# TRAIN
# =====================================

history = model.fit(
    X_train_final,
    y_train_final,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# EVALUATE ON TEST SET
# =====================================

y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(y_test, y_pred)

cm_percent = (cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]) * 100

class_names = [
    "walking",
    "standing",
    "standing up",
    "sitting",
    "sitting down",
    "lying",
    "fall"
]

# =====================================
# SAVE MODEL
# =====================================

model.save(out_model_path)
print("\n===== MODEL SAVED =====")
print("Saved to:", out_model_path)

# =====================================
# PLOT CONFUSION MATRIX
# =====================================

plt.figure(figsize=(9, 7))
plt.imshow(cm_percent, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix (%)")
plt.colorbar()

tick_marks = np.arange(len(class_names))

plt.xticks(tick_marks, class_names, rotation=45)
plt.yticks(tick_marks, class_names)

for i in range(cm_percent.shape[0]):
    for j in range(cm_percent.shape[1]):
        plt.text(
            j,
            i,
            f"{cm_percent[i, j]:.1f}%",
            ha="center",
            va="center"
        )

plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.show()