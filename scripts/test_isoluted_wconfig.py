# scripts/evaluate_isolated_wconfig.py

import os
import argparse
import importlib

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix


# =====================================
# LOAD CONFIG
# =====================================

def load_config(config_path):
    config_module = importlib.import_module(config_path)
    return config_module.CONFIG


# =====================================
# EXPECTED INPUT DIM
# =====================================

def get_expected_input_dim(feature_type):
    if feature_type == "pose_only":
        return 99

    if feature_type == "pose_velocity":
        return 198

    if feature_type == "pose_acceleration":
        return 198

    if feature_type == "pose_velocity_acceleration":
        return 297

    raise ValueError(f"feature_type không hợp lệ: {feature_type}")


# =====================================
# NORMALIZE POSE
# =====================================

def normalize_pose(pose_xyz, scale_type="shoulder"):
    # 1. Center pose theo trung điểm hai hông
    left_hip = pose_xyz[23]
    right_hip = pose_xyz[24]
    hip_center = (left_hip + right_hip) / 2.0

    pose_xyz = pose_xyz - hip_center

    # 2. Scale
    if scale_type == "shoulder":
        left_point = pose_xyz[11]
        right_point = pose_xyz[12]

    elif scale_type == "hip":
        left_point = pose_xyz[23]
        right_point = pose_xyz[24]

    else:
        raise ValueError(f"scale_type không hợp lệ: {scale_type}")

    scale_dist = np.linalg.norm(left_point - right_point)

    if scale_dist > 1e-6:
        pose_xyz = pose_xyz / scale_dist

    return pose_xyz


# =====================================
# BUILD FEATURE
# =====================================

def build_feature(pose_xyz, velocity, acceleration, feature_type):
    if feature_type == "pose_only":
        feature = pose_xyz.flatten()

    elif feature_type == "pose_velocity":
        feature = np.concatenate([
            pose_xyz.flatten(),
            velocity.flatten()
        ])

    elif feature_type == "pose_acceleration":
        feature = np.concatenate([
            pose_xyz.flatten(),
            acceleration.flatten()
        ])

    elif feature_type == "pose_velocity_acceleration":
        feature = np.concatenate([
            pose_xyz.flatten(),
            velocity.flatten(),
            acceleration.flatten()
        ])

    else:
        raise ValueError(f"feature_type không hợp lệ: {feature_type}")

    return feature.astype(np.float32)


# =====================================
# CREATE SEQUENCES
# CSV mới: x0,y0,z0,...,x32,y32,z32,label,video,class,frame
# =====================================

def create_sequences(df, config):
    window_size = config["window_size"]
    stride = config["stride"]
    label_strategy = config["label_strategy"]

    feature_type = config["feature_type"]
    use_normalization = config["use_normalization"]
    scale_type = config["scale_type"]

    X = []
    y = []
    sequence_videos = []
    sequence_frames = []

    # =====================================
    # 1. Lấy đúng 99 cột xyz
    # =====================================

    keypoint_cols = []

    for i in range(33):
        keypoint_cols.extend([
            f"x{i}",
            f"y{i}",
            f"z{i}"
        ])

    missing_cols = [
        col for col in keypoint_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"CSV thiếu cột keypoint: {missing_cols}"
        )

    if "label" not in df.columns:
        raise ValueError("CSV thiếu cột label.")

    if "video" not in df.columns:
        raise ValueError("CSV thiếu cột video.")

    features = df[keypoint_cols].values.astype(np.float32)
    labels = df["label"].values.astype(int)
    videos = df["video"].values

    if "frame" in df.columns:
        frames = df["frame"].values.astype(int)
    else:
        frames = np.arange(len(df), dtype=np.int32)

    print("\nRaw feature shape:", features.shape)

    # =====================================
    # 2. Xử lý từng frame
    # =====================================

    processed_features = []

    prev_pose = None
    prev_velocity = None
    prev_video = None

    for frame, video in zip(features, videos):
        pose_xyz = frame.reshape(33, 3)

        if use_normalization:
            pose_xyz = normalize_pose(
                pose_xyz,
                scale_type=scale_type
            )

        # Velocity + acceleration
        if prev_pose is None or video != prev_video:
            velocity = np.zeros_like(pose_xyz, dtype=np.float32)
            acceleration = np.zeros_like(pose_xyz, dtype=np.float32)

        else:
            velocity = pose_xyz - prev_pose

            if prev_velocity is None or video != prev_video:
                acceleration = np.zeros_like(pose_xyz, dtype=np.float32)
            else:
                acceleration = velocity - prev_velocity

        prev_pose = pose_xyz.copy()
        prev_velocity = velocity.copy()
        prev_video = video

        feature = build_feature(
            pose_xyz=pose_xyz,
            velocity=velocity,
            acceleration=acceleration,
            feature_type=feature_type
        )

        processed_features.append(feature)

    processed_features = np.array(
        processed_features,
        dtype=np.float32
    )

    print("Processed feature shape:", processed_features.shape)

    # =====================================
    # 3. Tạo sequence
    # Không cho window cắt qua 2 video khác nhau
    # =====================================

    for i in range(0, len(df) - window_size + 1, stride):
        if videos[i] != videos[i + window_size - 1]:
            continue

        sequence = processed_features[i:i + window_size]
        X.append(sequence)

        if label_strategy == "center":
            target_index = i + window_size // 2

        elif label_strategy == "last":
            target_index = i + window_size - 1

        elif label_strategy == "majority":
            window_labels = labels[i:i + window_size]
            label = np.bincount(window_labels).argmax()

            target_index = i + window_size // 2
            y.append(label)
            sequence_videos.append(videos[target_index])
            sequence_frames.append(frames[target_index])
            continue

        else:
            raise ValueError(
                f"label_strategy không hợp lệ: {label_strategy}"
            )

        y.append(labels[target_index])
        sequence_videos.append(videos[target_index])
        sequence_frames.append(frames[target_index])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    sequence_videos = np.array(sequence_videos)
    sequence_frames = np.array(sequence_frames, dtype=np.int32)

    return X, y, sequence_videos, sequence_frames


# =====================================
# SAVE CLASSIFICATION REPORT
# =====================================

def save_classification_report(y_true, y_pred, class_names, output_path):
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print("\nĐã lưu classification report tại:")
    print(output_path)


# =====================================
# PLOT CONFUSION MATRIX
# =====================================

def plot_confusion_matrix(y_true, y_pred, class_names, config):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    row_sum = cm.sum(axis=1, keepdims=True)

    cm_percent = np.divide(
        cm.astype("float"),
        row_sum,
        out=np.zeros_like(cm, dtype=float),
        where=row_sum != 0
    )

    print("\n===== CONFUSION MATRIX RAW =====")
    print(cm)

    print("\n===== CONFUSION MATRIX (%) =====")
    print(np.round(cm_percent, 2))

    plt.figure(figsize=(9, 7))
    plt.imshow(cm_percent, interpolation="nearest", cmap="Blues")
    plt.title("Ma trận nhầm lẫn")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))

    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    for i in range(cm_percent.shape[0]):
        for j in range(cm_percent.shape[1]):
            value = cm_percent[i, j]

            # Ô xanh đậm thì chữ trắng, ô nhạt thì chữ đen
            text_color = "white" if value >= 0.5 else "black"

            plt.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold"
            )

    plt.ylabel("Nhãn thực tế")
    plt.xlabel("Nhãn dự đoán")
    plt.tight_layout()

    if config["save_confusion_matrix"]:
        output_path = os.path.join(
            config["output_dir"],
            config["confusion_matrix_name"]
        )

        plt.savefig(output_path, dpi=300)

        print("\nĐã lưu confusion matrix tại:")
        print(output_path)

    if config["show_confusion_matrix"]:
        plt.show()
    else:
        plt.close()


# =====================================
# MAIN
# =====================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Ví dụ: configs.isolated_eval_config"
    )

    args = parser.parse_args()

    config = load_config(args.config)

    os.makedirs(config["output_dir"], exist_ok=True)

    print("\n===== ISOLATED EVALUATION CONFIG =====")
    print("Test CSV      :", config["test_csv"])
    print("Model path    :", config["model_path"])
    print("Output dir    :", config["output_dir"])
    print("Window size   :", config["window_size"])
    print("Stride        :", config["stride"])
    print("Feature type  :", config["feature_type"])
    print("Input dim     :", config["input_dim"])
    print("Normalize     :", config["use_normalization"])
    print("Scale type    :", config["scale_type"])

    expected_dim = get_expected_input_dim(config["feature_type"])

    if config["input_dim"] != expected_dim:
        raise ValueError(
            f"Config sai input_dim. "
            f"{config['feature_type']} cần {expected_dim}, "
            f"nhưng config đang là {config['input_dim']}."
        )

    # =====================================
    # LOAD DATASET
    # =====================================

    test_dataset = pd.read_csv(
        config["test_csv"],
        low_memory=False
    )

    print("\nTest dataset shape:", test_dataset.shape)

    # =====================================
    # LOAD MODEL
    # =====================================

    print("\nĐang load model...")
    model = tf.keras.models.load_model(config["model_path"])
    print("Load model xong.")

    print("\nModel input shape:")
    print(model.input_shape)

    model_window_size = model.input_shape[1]
    model_input_dim = model.input_shape[2]

    if model_window_size != config["window_size"]:
        raise ValueError(
            f"Model nhận window_size={model_window_size}, "
            f"nhưng config đang là {config['window_size']}."
        )

    if model_input_dim != config["input_dim"]:
        raise ValueError(
            f"Model nhận input_dim={model_input_dim}, "
            f"nhưng config đang là {config['input_dim']}."
        )

    # =====================================
    # CREATE TEST DATA
    # =====================================

    X_test, y_test, sequence_videos, sequence_frames = create_sequences(
        test_dataset,
        config
    )

    print("\n===== INPUT SHAPE =====")
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    if len(X_test) == 0:
        raise ValueError(
            "Không tạo được sequence nào. Kiểm tra lại dữ liệu test hoặc window_size."
        )

    if X_test.shape[2] != config["input_dim"]:
        raise ValueError(
            f"Sai số feature. Đang là {X_test.shape[2]}, "
            f"nhưng config yêu cầu {config['input_dim']}."
        )

    # =====================================
    # EVALUATE
    # =====================================

    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_confidence = np.max(y_pred_prob, axis=1)

    print("\n===== CLASSIFICATION REPORT =====")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(range(len(config["class_names"]))),
            target_names=config["class_names"],
            digits=4,
            zero_division=0
        )
    )

    # =====================================
    # SAVE REPORT
    # =====================================

    if config["save_report"]:
        report_path = os.path.join(
            config["output_dir"],
            config["classification_report_name"]
        )

        save_classification_report(
            y_true=y_test,
            y_pred=y_pred,
            class_names=config["class_names"],
            output_path=report_path
        )

    # =====================================
    # SAVE PREDICTIONS
    # =====================================

    if config["save_predictions"]:
        pred_df = pd.DataFrame({
            "video": sequence_videos,
            "frame": sequence_frames,
            "y_true": y_test,
            "y_pred": y_pred,
            "confidence": y_confidence,
            "true_label": [
                config["class_names"][i]
                for i in y_test
            ],
            "pred_label": [
                config["class_names"][i]
                for i in y_pred
            ]
        })

        pred_path = os.path.join(
            config["output_dir"],
            config["prediction_output_name"]
        )

        pred_df.to_csv(pred_path, index=False)

        print("\nĐã lưu prediction tại:")
        print(pred_path)

    # =====================================
    # CONFUSION MATRIX
    # =====================================

    plot_confusion_matrix(
        y_true=y_test,
        y_pred=y_pred,
        class_names=config["class_names"],
        config=config
    )


if __name__ == "__main__":
    main()