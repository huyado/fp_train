import pandas as pd
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report


# =====================================
# PATH
# =====================================

TEST_CSV = (
    "D:/University/Seminar 10/Final project/Code/pose_estimate/"
    "csv_final/test_isolated_no_cont_full_22_8.csv"
)

MODEL_PATH = (
    "D:/University/Seminar 10/Final project/Code/train_model/"
    "models_01/model_22_8_center.keras"
)

# =====================================
# LOAD DATASET
# =====================================

test_dataset = pd.read_csv(TEST_CSV, low_memory=False)
print("Test dataset shape:", test_dataset.shape)

# =====================================
# LOAD MODEL
# =====================================

print("\nĐang load model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Load model xong.")

model.summary()


# =====================================
# LABEL MAP
# =====================================

label_map = {
    0: "walking",
    1: "standing",
    2: "standing up",
    3: "sitting",
    4: "sitting down",
    5: "lying",
    6: "fall"
}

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
# CREATE SEQUENCES
# pose + velocity + acceleration
# giống pipeline train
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

    prev_pose = None
    prev_velocity = None
    prev_video = None

    for frame, video in zip(features, videos):
        pose = frame.reshape(33, 4)

        # Chỉ lấy x, y, z. Bỏ visibility
        pose_xyz = pose[:, :3]

        # =====================================
        # 1. Center pose theo hông
        # =====================================
        left_hip = pose_xyz[23]
        right_hip = pose_xyz[24]
        hip_center = (left_hip + right_hip) / 2.0

        pose_xyz = pose_xyz - hip_center

        # =====================================
        # 2. Normalize theo khoảng cách hai vai
        # =====================================
        left_shoulder = pose_xyz[11]
        right_shoulder = pose_xyz[12]
        shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)

        if shoulder_dist > 1e-6:
            pose_xyz = pose_xyz / shoulder_dist

        # =====================================
        # 3. Velocity + Acceleration
        # Reset khi sang video mới
        # =====================================
        if prev_pose is None or video != prev_video:
            velocity = np.zeros_like(pose_xyz)
            acceleration = np.zeros_like(pose_xyz)
        else:
            velocity = pose_xyz - prev_pose

            if prev_velocity is None or video != prev_video:
                acceleration = np.zeros_like(pose_xyz)
            else:
                acceleration = velocity - prev_velocity

        prev_pose = pose_xyz.copy()
        prev_velocity = velocity.copy()
        prev_video = video

        # =====================================
        # 4. Gộp feature
        # pose_xyz:      33 * 3 = 99
        # velocity:      33 * 3 = 99
        # acceleration:  33 * 3 = 99
        # total = 297
        # =====================================
        feature = np.concatenate([
            pose_xyz.flatten(),
            velocity.flatten(),
            acceleration.flatten()
        ])

        processed_features.append(feature)

    processed_features = np.array(processed_features)

    # =====================================
    # 5. Tạo sequence
    # Không cho window cắt qua 2 video khác nhau
    # =====================================
    for i in range(0, len(df) - window_size + 1, stride):

        if videos[i] != videos[i + window_size - 1]:
            continue

        sequence = processed_features[i:i + window_size]
        X.append(sequence)

        # Dùng center label giống code train
        center_label = labels[i + window_size // 2]
        y.append(center_label)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# =====================================
# CREATE TEST DATA
# =====================================

X_test, y_test = create_sequences(
    test_dataset,
    window_size=30,
    stride=5
)

print("\nInput shape:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

if len(X_test) == 0:
    raise ValueError(
        "Không tạo được sequence nào. Kiểm tra lại dữ liệu test hoặc window_size."
    )

if X_test.shape[2] != 297:
    raise ValueError(
        f"Sai số feature. Đang là {X_test.shape[2]}, nhưng model pipeline mới cần 297."
    )


# =====================================
# CHECK MODEL INPUT SHAPE
# =====================================

print("\nModel input shape:")
print(model.input_shape)

expected_shape = (None, 30, 297)

if model.input_shape != expected_shape:
    print("\nCẢNH BÁO:")
    print(f"Model đang có input shape: {model.input_shape}")
    print(f"Pipeline test đang tạo input shape: {expected_shape}")
    print("Nếu model này được train bằng pipeline cũ 198 feature thì sẽ lỗi hoặc kết quả sai.")


# =====================================
# EVALUATE
# =====================================

y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)

print("\n=== CLASSIFICATION REPORT ===")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)


# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(class_names)))
)

# Tránh lỗi chia cho 0 nếu lớp nào đó không có trong test
row_sum = cm.sum(axis=1, keepdims=True)
cm_percent = np.divide(
    cm.astype("float"),
    row_sum,
    out=np.zeros_like(cm, dtype=float),
    where=row_sum != 0
) * 100

print("\n=== CONFUSION MATRIX RAW ===")
print(cm)

print("\n=== CONFUSION MATRIX (%) ===")
print(np.round(cm_percent, 2))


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