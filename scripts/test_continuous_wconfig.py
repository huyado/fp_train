# evaluation/scripts/evaluate_continuous.py

import os
import argparse
import importlib
from collections import Counter

import numpy as np
import pandas as pd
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
# FEATURE DIM
# =====================================

def get_expected_input_dim(feature_type):
    if feature_type == "pose_only":
        return 99

    if feature_type == "pose_velocity":
        return 198

    if feature_type == "pose_velocity_acceleration":
        return 297

    if feature_type == "pose_acceleration":
        return 198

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

    # 2. Scale theo vai hoặc hông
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
        return pose_xyz.flatten()

    if feature_type == "pose_velocity":
        return np.concatenate([
            pose_xyz.flatten(),
            velocity.flatten()
        ])

    if feature_type == "pose_velocity_acceleration":
        return np.concatenate([
            pose_xyz.flatten(),
            velocity.flatten(),
            acceleration.flatten()
        ])

    if feature_type == "pose_acceleration":
        return np.concatenate([
            pose_xyz.flatten(),
            acceleration.flatten()
        ])

    raise ValueError(f"feature_type không hợp lệ: {feature_type}")


# =====================================
# PROCESS FEATURES
# CSV mới: x0,y0,z0,...,x32,y32,z32,label,video,class,frame
# =====================================

def process_features(df, config):
    num_keypoints = config["num_keypoints"]
    use_normalization = config["use_normalization"]
    scale_type = config["scale_type"]
    feature_type = config["feature_type"]

    keypoint_cols = []

    for i in range(num_keypoints):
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
            f"CSV thiếu các cột keypoint: {missing_cols}"
        )

    features = df[keypoint_cols].values.astype(np.float32)
    videos = df["video"].values

    processed_features = []

    prev_pose = None
    prev_velocity = None
    prev_video = None

    for frame, video in zip(features, videos):
        # 33 keypoints × 3 giá trị x, y, z
        pose_xyz = frame.reshape(num_keypoints, 3)

        if use_normalization:
            pose_xyz = normalize_pose(
                pose_xyz=pose_xyz,
                scale_type=scale_type
            )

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

        processed_features.append(feature.astype(np.float32))

    processed_features = np.array(processed_features, dtype=np.float32)

    return processed_features


# =====================================
# CREATE CONTINUOUS WINDOWS
# =====================================

def create_continuous_windows(df, config):
    window_size = config["window_size"]
    target_strategy = config["target_strategy"]

    X = []
    y_true = []
    video_ids = []
    frame_ids = []

    processed_features = process_features(df, config)

    labels = df["label"].values.astype(np.int32)
    videos = df["video"].values
    frames = df["frame"].values.astype(np.int32)

    for i in range(len(df) - window_size + 1):
        # Không cho window vượt qua hai video khác nhau
        if videos[i] != videos[i + window_size - 1]:
            continue

        sequence = processed_features[i:i + window_size]

        if target_strategy == "center":
            target_index = i + window_size // 2
        elif target_strategy == "last":
            target_index = i + window_size - 1
        else:
            raise ValueError(
                f"target_strategy không hợp lệ: {target_strategy}. "
                f"Chỉ hỗ trợ 'center' hoặc 'last'."
            )

        X.append(sequence)
        y_true.append(labels[target_index])
        video_ids.append(videos[target_index])
        frame_ids.append(frames[target_index])

    return (
        np.array(X, dtype=np.float32),
        np.array(y_true, dtype=np.int32),
        np.array(video_ids),
        np.array(frame_ids, dtype=np.int32)
    )


# =====================================
# MAJORITY VOTE SMOOTHING
# =====================================

def majority_vote_smoothing(y_pred, video_ids, window=15):
    y_smooth = y_pred.copy()
    half = window // 2

    for video in np.unique(video_ids):
        idxs = np.where(video_ids == video)[0]
        preds_video = y_pred[idxs]

        smooth_video = []

        for i in range(len(preds_video)):
            start = max(0, i - half)
            end = min(len(preds_video), i + half + 1)

            labels_window = preds_video[start:end]
            majority_label = Counter(labels_window).most_common(1)[0][0]

            smooth_video.append(majority_label)

        y_smooth[idxs] = smooth_video

    return y_smooth


# =====================================
# FRAMES TO SEGMENTS
# =====================================

def frames_to_segments(frame_df, label_col, ignore_label=None):
    segments = []

    for video, df_vid in frame_df.groupby("video"):
        df_vid = df_vid.sort_values("frame").reset_index(drop=True)

        current_label = None
        start_frame = None
        prev_frame = None

        for _, row in df_vid.iterrows():
            label = int(row[label_col])
            frame = int(row["frame"])

            if ignore_label is not None and label == ignore_label:
                if current_label is not None:
                    segments.append({
                        "video": video,
                        "ID": current_label,
                        "start": start_frame,
                        "stop": prev_frame
                    })

                    current_label = None
                    start_frame = None

                prev_frame = frame
                continue

            if current_label is None:
                current_label = label
                start_frame = frame

            elif label != current_label or frame != prev_frame + 1:
                segments.append({
                    "video": video,
                    "ID": current_label,
                    "start": start_frame,
                    "stop": prev_frame
                })

                current_label = label
                start_frame = frame

            prev_frame = frame

        if current_label is not None:
            segments.append({
                "video": video,
                "ID": current_label,
                "start": start_frame,
                "stop": prev_frame
            })

    return pd.DataFrame(segments)


# =====================================
# REMOVE SHORT SEGMENTS
# =====================================

def remove_short_segments(segments_df, min_len=15):
    cleaned_all = []

    if segments_df.empty:
        return segments_df.copy()

    for video, df_vid in segments_df.groupby("video"):
        segs = df_vid.sort_values("start").to_dict("records")

        changed = True

        while changed:
            changed = False
            new_segs = []
            i = 0

            while i < len(segs):
                seg = segs[i]
                length = int(seg["stop"]) - int(seg["start"]) + 1

                if length < min_len and len(segs) > 1:
                    changed = True

                    # Có cả segment trước và sau
                    if i > 0 and i < len(segs) - 1:
                        prev_seg = new_segs[-1]
                        next_seg = segs[i + 1]

                        prev_len = int(prev_seg["stop"]) - int(prev_seg["start"]) + 1
                        next_len = int(next_seg["stop"]) - int(next_seg["start"]) + 1

                        if prev_len >= next_len:
                            prev_seg["stop"] = seg["stop"]
                            i += 1
                        else:
                            next_seg["start"] = seg["start"]
                            i += 1

                    # Segment ngắn ở đầu video
                    elif i == 0:
                        next_seg = segs[i + 1]
                        next_seg["start"] = seg["start"]
                        i += 1

                    # Segment ngắn ở cuối video
                    else:
                        prev_seg = new_segs[-1]
                        prev_seg["stop"] = seg["stop"]
                        i += 1

                else:
                    new_segs.append(seg)
                    i += 1

            segs = new_segs

        cleaned_all.extend(segs)

    return pd.DataFrame(cleaned_all)


# =====================================
# MERGE ADJACENT SAME LABEL
# =====================================

def merge_adjacent_same_label(segments_df):
    merged_all = []

    if segments_df.empty:
        return segments_df.copy()

    for video, df_vid in segments_df.groupby("video"):
        df_vid = df_vid.sort_values("start").reset_index(drop=True)

        current = None

        for _, row in df_vid.iterrows():
            seg = row.to_dict()

            if current is None:
                current = seg
                continue

            same_label = int(seg["ID"]) == int(current["ID"])
            adjacent = int(seg["start"]) <= int(current["stop"]) + 1

            if same_label and adjacent:
                current["stop"] = max(
                    int(current["stop"]),
                    int(seg["stop"])
                )
            else:
                merged_all.append(current)
                current = seg

        if current is not None:
            merged_all.append(current)

    return pd.DataFrame(merged_all)


# =====================================
# PLOT CONFUSION MATRIX
# =====================================

def plot_confusion_matrix(y_true, y_pred, class_names, output_path=None, show=True):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    cm_percent = cm.astype("float") / np.maximum(
        cm.sum(axis=1, keepdims=True),
        1
    )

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

    if output_path is not None:
        plt.savefig(output_path, dpi=300)
        print("Confusion matrix saved to:", output_path)

    if show:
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
        default="configs.continuous_eval_config",
        help="Ví dụ: configs.continuous_eval_config"
    )

    args = parser.parse_args()
    config = load_config(args.config)

    output_dir = config["output_dir"]
    frame_dir = os.path.join(output_dir, "frame_predictions")
    segment_dir = os.path.join(output_dir, "segments")
    report_dir = os.path.join(output_dir, "reports")
    cm_dir = os.path.join(output_dir, "confusion_matrices")

    for folder in [frame_dir, segment_dir, report_dir, cm_dir]:
        os.makedirs(folder, exist_ok=True)

    print("\n===== CONTINUOUS EVALUATION CONFIG =====")
    print("CSV path          :", config["csv_path"])
    print("Model path        :", config["model_path"])
    print("Output dir        :", output_dir)
    print("Window size       :", config["window_size"])
    print("Target strategy   :", config["target_strategy"])
    print("Feature type      :", config["feature_type"])
    print("Input dim         :", config["input_dim"])
    print("Use normalization :", config["use_normalization"])
    print("Scale type        :", config["scale_type"])

    expected_dim = get_expected_input_dim(config["feature_type"])

    if config["input_dim"] != expected_dim:
        raise ValueError(
            f"Config sai input_dim. "
            f"feature_type={config['feature_type']} cần {expected_dim}, "
            f"nhưng config đang là {config['input_dim']}."
        )

    # =====================================
    # LOAD
    # =====================================

    df = pd.read_csv(config["csv_path"], low_memory=False)
    model = tf.keras.models.load_model(config["model_path"])

    print("\n===== DATASET =====")
    print("CSV shape:", df.shape)
    print("Videos:", df["video"].nunique())
    print(df["video"].unique())

    print("\nLabel distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nModel input shape:")
    print(model.input_shape)

    model_window_size = model.input_shape[1]
    model_feature_size = model.input_shape[-1]

    if model_window_size is not None and model_window_size != config["window_size"]:
        raise ValueError(
            f"Model đang có window_size={model_window_size}, "
            f"nhưng config window_size={config['window_size']}."
        )

    if model_feature_size != config["input_dim"]:
        raise ValueError(
            f"Model đang có input_dim={model_feature_size}, "
            f"nhưng config input_dim={config['input_dim']}."
        )

    # =====================================
    # CREATE WINDOWS
    # =====================================

    X_cont, y_true, video_ids, frame_ids = create_continuous_windows(
        df=df,
        config=config
    )

    print("\n===== CONTINUOUS WINDOWS =====")
    print("X_cont:", X_cont.shape)
    print("X_cont dtype:", X_cont.dtype)
    print("y_true:", y_true.shape)

    if len(X_cont) == 0:
        raise ValueError(
            "X_cont rỗng. Kiểm tra lại window_size hoặc thứ tự frame/video trong CSV."
        )

    if X_cont.shape[2] != config["input_dim"]:
        raise ValueError(
            f"Sai số feature. X_cont.shape[2]={X_cont.shape[2]}, "
            f"nhưng config input_dim={config['input_dim']}."
        )

    # =====================================
    # PREDICT
    # =====================================

    y_prob = model.predict(X_cont)
    y_pred_raw = np.argmax(y_prob, axis=1).astype(np.int32)

    if config["use_smoothing"]:
        y_pred = majority_vote_smoothing(
            y_pred=y_pred_raw,
            video_ids=video_ids,
            window=config["smoothing_window"]
        ).astype(np.int32)
    else:
        y_pred = y_pred_raw

    # =====================================
    # FRAME PREDICTION DATAFRAME
    # =====================================

    pred_frame_df = pd.DataFrame({
        "video": video_ids,
        "frame": frame_ids,
        "gt_label": y_true,
        "pred_raw_label": y_pred_raw,
        "pred_label": y_pred
    })

    if config["save_frame_predictions"]:
        frame_output = os.path.join(
            frame_dir,
            "continuous_frame_predictions.csv"
        )
        pred_frame_df.to_csv(frame_output, index=False)
        print("\nFrame predictions saved to:", frame_output)

    # =====================================
    # EVALUATE ONLY LABELED FRAMES
    # =====================================

    ignore_label = config["ignore_label"]
    valid_mask = y_true != ignore_label

    y_true_valid = y_true[valid_mask].astype(int)
    y_pred_valid = y_pred[valid_mask].astype(int)

    print("\nValid frames:", len(y_true_valid))
    print("Ignored frames:", np.sum(~valid_mask))

    report_text = classification_report(
        y_true_valid,
        y_pred_valid,
        labels=list(range(len(config["class_names"]))),
        target_names=config["class_names"],
        digits=4,
        zero_division=0
    )

    print("\n===== CONTINUOUS FRAME-LEVEL REPORT =====")
    print(report_text)

    if config["save_report"]:
        report_output = os.path.join(
            report_dir,
            "continuous_classification_report.txt"
        )
        with open(report_output, "w", encoding="utf-8") as f:
            f.write(report_text)
        print("Classification report saved to:", report_output)

    # =====================================
    # CONFUSION MATRIX
    # =====================================

    cm_output = None

    if config["save_confusion_matrix"]:
        cm_output = os.path.join(
            cm_dir,
            "continuous_confusion_matrix.png"
        )

    plot_confusion_matrix(
        y_true=y_true_valid,
        y_pred=y_pred_valid,
        class_names=config["class_names"],
        output_path=cm_output,
        show=config["show_confusion_matrix"]
    )

    # =====================================
    # MAKE SEGMENTS
    # =====================================

    gt_segments = frames_to_segments(
        pred_frame_df.rename(columns={"gt_label": "label"}),
        label_col="label",
        ignore_label=ignore_label
    )

    pred_segments = frames_to_segments(
        pred_frame_df.rename(columns={"pred_label": "label"}),
        label_col="label",
        ignore_label=None
    )

    if config["remove_short_segments"]:
        pred_segments = remove_short_segments(
            pred_segments,
            min_len=config["min_segment_len"]
        )

    if config["merge_adjacent_same_label"]:
        pred_segments = merge_adjacent_same_label(pred_segments)

    if config["save_segments"]:
        gt_segment_output = os.path.join(
            segment_dir,
            "continuous_groundtruth_segments.csv"
        )

        pred_segment_output = os.path.join(
            segment_dir,
            "continuous_prediction_segments.csv"
        )

        gt_segments.to_csv(gt_segment_output, index=False)
        pred_segments.to_csv(pred_segment_output, index=False)

        print("\nSaved GT segments:")
        print(gt_segment_output)

        print("\nSaved prediction segments:")
        print(pred_segment_output)

    print("\nGT segments:")
    print(gt_segments.head())

    print("\nPred segments:")
    print(pred_segments.head())


if __name__ == "__main__":
    main()
