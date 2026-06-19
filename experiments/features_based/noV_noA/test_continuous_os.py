import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from collections import Counter

# =========================================
# PATH
# =========================================

CSV_PATH = (
    "D:/University/Seminar 10/Final project/Code/pose_estimate/"
    "csv_chia/continuous_test_keypoints_labeled_fix_p02cam1.csv"
)

MODEL_PATH = (
    "D:/University/Seminar 10/Final project/Code/train_model/"
    "models_01/model_22_8_center.keras"
)

GT_SEGMENT_OUTPUT = (
    "D:/University/Seminar 10/Final project/Code/train_model/"
    "csv_output/continuous_groundtruth_segments_22_8_center_15fr.csv"
)

PRED_SEGMENT_OUTPUT = (
    "D:/University/Seminar 10/Final project/Code/train_model/"
    "csv_output/continuous_prediction_segments_22_8_center_15fr.csv"
)

# Nếu muốn lưu bảng match chi tiết
MATCH_DETAIL_OUTPUT = (
    "D:/University/Seminar 10/Final project/Code/train_model/"
    "csv_output/overlap_match_detail_22_8_center_15fr.csv"
)

# =========================================
# PARAMETER
# =========================================

WINDOW_SIZE = 30
IGNORE_LABEL = -1

# Majority vote smoothing
SMOOTHING_WINDOW = 15

# Xóa/gộp segment dự đoán quá ngắn
MIN_SEGMENT_LEN = 14

# Overlap score parameter
FPS = 30
THETA_SEC = 2
THETA = FPS * THETA_SEC      # 60 frame

class_names = [
    "walking",
    "standing",
    "standing up",
    "sitting",
    "sitting down",
    "lying",
    "fall"
]

# =========================================
# LOAD DATA + MODEL
# =========================================

df = pd.read_csv(CSV_PATH, low_memory=False)

# Nên sort để velocity/acceleration đúng theo thứ tự frame
if "video" in df.columns and "frame" in df.columns:
    df = df.sort_values(["video", "frame"]).reset_index(drop=True)

model = tf.keras.models.load_model(MODEL_PATH)

print("CSV shape:", df.shape)
print("Videos:", df["video"].nunique())
print(df["video"].unique())

print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())

print("\nModel input shape:")
print(model.input_shape)

# =========================================
# FEATURE PROCESSING
# center hip + normalize shoulder + velocity + acceleration
# =========================================

def process_features(df):
    features = df.drop(
        columns=["label", "video", "class", "frame"],
        errors="ignore"
    )

    # 33 keypoints * 4 = 132
    features = features.iloc[:, :132].astype(np.float32).values

    videos = df["video"].values

    processed_features = []

    prev_pose = None
    prev_velocity = None
    prev_video = None

    for frame, video in zip(features, videos):

        pose = frame.reshape(33, 4)

        # Chỉ lấy x, y, z. Bỏ visibility
        pose_xyz = pose[:, :3].astype(np.float32)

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

        shoulder_dist = np.linalg.norm(
            left_shoulder - right_shoulder
        )

        if shoulder_dist > 1e-6:
            pose_xyz = pose_xyz / shoulder_dist

        # =====================================
        # 3. Velocity + Acceleration
        # =====================================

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

        # =====================================
        # 4. Gộp feature
        # pose_xyz:      33 * 3 = 99
        # velocity:      33 * 3 = 99
        # acceleration:  33 * 3 = 99
        # tổng = 297
        # =====================================

        feature = np.concatenate([
            pose_xyz.flatten(),
            velocity.flatten(),
            acceleration.flatten()
        ]).astype(np.float32)

        processed_features.append(feature)

    return np.array(processed_features, dtype=np.float32)

# =========================================
# CREATE CONTINUOUS WINDOWS
# label tại frame giữa window
# =========================================

def create_continuous_windows(df, window_size=30):
    X = []
    y_true = []
    frame_ids = []
    video_ids = []

    processed_features = process_features(df)

    labels = df["label"].values
    videos = df["video"].values
    frames = df["frame"].values

    for i in range(len(df) - window_size + 1):

        # Không cho window vượt qua 2 video
        if videos[i] != videos[i + window_size - 1]:
            continue

        sequence = processed_features[i:i + window_size]

        # Lấy nhãn tại frame giữa window
        target_index = i + window_size // 2

        X.append(sequence)
        y_true.append(labels[target_index])
        frame_ids.append(frames[target_index])
        video_ids.append(videos[target_index])

    return (
        np.array(X, dtype=np.float32),
        np.array(y_true, dtype=np.int32),
        np.array(video_ids),
        np.array(frame_ids, dtype=np.int32)
    )

X_cont, y_true, video_ids, frame_ids = create_continuous_windows(
    df,
    window_size=WINDOW_SIZE
)

print("\nX_cont:", X_cont.shape)
print("X_cont dtype:", X_cont.dtype)
print("y_true:", y_true.shape)

if len(X_cont) == 0:
    raise ValueError(
        "Không tạo được window nào. Kiểm tra lại dữ liệu video/frame hoặc WINDOW_SIZE."
    )

# Kiểm tra feature đúng chưa
if X_cont.shape[2] != 297:
    raise ValueError(
        f"Sai số feature. X_cont.shape[2] = {X_cont.shape[2]}, "
        f"nhưng model acceleration cần 297."
    )

# Kiểm tra model có đúng input 297 không
model_feature_size = model.input_shape[-1]

if model_feature_size != 297:
    raise ValueError(
        f"MODEL_PATH đang trỏ tới model input {model.input_shape}, "
        f"không phải model acceleration input (None, 30, 297)."
    )

# =========================================
# PREDICT
# =========================================

y_prob = model.predict(X_cont)
y_pred_raw = np.argmax(y_prob, axis=1)

# =========================================
# MAJORITY VOTE SMOOTHING
# =========================================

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

y_pred = majority_vote_smoothing(
    y_pred_raw,
    video_ids,
    window=SMOOTHING_WINDOW
)

# =========================================
# EVALUATE ONLY LABELED FRAMES
# bỏ label = -1
# =========================================

valid_mask = y_true != IGNORE_LABEL

y_true_valid = y_true[valid_mask].astype(int)
y_pred_valid = y_pred[valid_mask].astype(int)

print("\nValid frames:", len(y_true_valid))
print("Ignored frames:", np.sum(~valid_mask))

print("\n=== CONTINUOUS FRAME-LEVEL REPORT ===")
print(
    classification_report(
        y_true_valid,
        y_pred_valid,
        labels=list(range(7)),
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)

# =========================================
# CONFUSION MATRIX
# =========================================

cm = confusion_matrix(
    y_true_valid,
    y_pred_valid,
    labels=list(range(7))
)

cm_percent = cm.astype("float") / np.maximum(
    cm.sum(axis=1, keepdims=True),
    1
) * 100

plt.figure(figsize=(9, 7))
plt.imshow(cm_percent, interpolation="nearest", cmap="Blues")
plt.title("Continuous Test - Confusion Matrix (%)")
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

# =========================================
# FRAME PREDICTION DATAFRAME
# =========================================

pred_frame_df = pd.DataFrame({
    "video": video_ids,
    "frame": frame_ids,
    "gt_label": y_true,
    "pred_label": y_pred
})

# =========================================
# CONVERT FRAME LABELS TO SEGMENTS
# =========================================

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

# =========================================
# REMOVE SHORT SEGMENTS
# =========================================

def remove_short_segments(segments_df, min_len=15):
    """
    Gộp các segment dự đoán quá ngắn vào segment liền kề.
    Chỉ dùng cho prediction, không dùng cho ground truth.
    """

    cleaned_all = []

    if len(segments_df) == 0:
        return segments_df

    for video, df_vid in segments_df.groupby("video"):

        segs = df_vid.sort_values("start").to_dict("records")

        changed = True

        while changed:
            changed = False
            new_segs = []
            i = 0

            while i < len(segs):

                seg = segs[i]
                length = seg["stop"] - seg["start"] + 1

                if length < min_len and len(segs) > 1:
                    changed = True

                    # Nếu có cả segment trước và sau
                    if i > 0 and i < len(segs) - 1:

                        prev_seg = new_segs[-1]
                        next_seg = segs[i + 1]

                        prev_len = prev_seg["stop"] - prev_seg["start"] + 1
                        next_len = next_seg["stop"] - next_seg["start"] + 1

                        # Gộp vào segment dài hơn
                        if prev_len >= next_len:
                            prev_seg["stop"] = seg["stop"]
                            i += 1
                        else:
                            next_seg["start"] = seg["start"]
                            i += 1

                    # Nếu segment ngắn ở đầu video
                    elif i == 0:

                        next_seg = segs[i + 1]
                        next_seg["start"] = seg["start"]
                        i += 1

                    # Nếu segment ngắn ở cuối video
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

# =========================================
# MERGE ADJACENT SAME LABEL
# =========================================

def merge_adjacent_same_label(segments_df):
    """
    Gộp các segment liền kề có cùng nhãn.
    Chỉ dùng cho prediction sau remove_short_segments.
    """

    merged_all = []

    if len(segments_df) == 0:
        return segments_df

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

# =========================================
# MAKE SEGMENTS
# =========================================

# GT segment: bỏ đoạn unknown = -1
gt_segments = frames_to_segments(
    pred_frame_df.rename(columns={"gt_label": "label"}),
    label_col="label",
    ignore_label=IGNORE_LABEL
)

# Pred segment: model chỉ dự đoán 0-6, không có unknown
pred_segments = frames_to_segments(
    pred_frame_df.rename(columns={"pred_label": "label"}),
    label_col="label",
    ignore_label=None
)

pred_segments = remove_short_segments(
    pred_segments,
    min_len=MIN_SEGMENT_LEN
)

pred_segments = merge_adjacent_same_label(
    pred_segments
)

gt_segments.to_csv(GT_SEGMENT_OUTPUT, index=False)
pred_segments.to_csv(PRED_SEGMENT_OUTPUT, index=False)

print("\nSaved GT segments:")
print(GT_SEGMENT_OUTPUT)

print("\nSaved prediction segments:")
print(PRED_SEGMENT_OUTPUT)

print("\nGT segments:")
print(gt_segments.head())

print("\nPred segments:")
print(pred_segments.head())

# =========================================
# OVERLAP SCORE
# =========================================

def overlap_score(gs, ge, ps, pe):
    """
    Overlap Score = phần giao / phần hợp.

    Giữ đúng công thức code cũ của bạn:
    intersection = min(ge, pe) - max(gs, ps)
    union = max(ge, pe) - min(gs, ps)

    Nếu muốn tính kiểu frame inclusive tuyệt đối,
    có thể cộng +1 cho cả intersection và union.
    """

    numerator = max(
        min(ge, pe) - max(gs, ps),
        0
    )

    denominator = (
        max(ge, pe) -
        min(gs, ps)
    )

    if denominator <= 0:
        return 0.0

    return numerator / denominator

def evaluate_overlap(gt_df, pred_df, theta):
    matched_scores = []
    match_details = []

    TP = 0
    FN = 0

    used_pred = set()

    for gt_idx, gt_row in gt_df.iterrows():

        video = gt_row["video"]
        gt_label = int(gt_row["ID"])

        gs = int(gt_row["start"])
        ge = int(gt_row["stop"])

        candidates = pred_df[
            (pred_df["video"] == video) &
            (pred_df["ID"] == gt_label)
        ]

        best_os = 0.0
        best_pred_idx = None
        best_pred_row = None

        for pred_idx, pred_row in candidates.iterrows():

            if pred_idx in used_pred:
                continue

            ps = int(pred_row["start"])
            pe = int(pred_row["stop"])

            # =================================
            # THETA CONDITION
            # start và stop của pred phải nằm trong
            # khoảng lệch cho phép so với ground truth
            # =================================

            start_ok = gs - theta <= ps <= gs + theta
            end_ok = ge - theta <= pe <= ge + theta

            if not (start_ok and end_ok):
                continue

            os_score = overlap_score(
                gs, ge,
                ps, pe
            )

            if os_score > best_os:
                best_os = os_score
                best_pred_idx = pred_idx
                best_pred_row = pred_row

        if best_pred_idx is not None:

            TP += 1
            used_pred.add(best_pred_idx)
            matched_scores.append(best_os)

            match_details.append({
                "video": video,
                "label": gt_label,
                "gt_start": gs,
                "gt_stop": ge,
                "pred_start": int(best_pred_row["start"]),
                "pred_stop": int(best_pred_row["stop"]),
                "overlap_score": best_os,
                "match_status": "TP"
            })

        else:

            FN += 1

            match_details.append({
                "video": video,
                "label": gt_label,
                "gt_start": gs,
                "gt_stop": ge,
                "pred_start": None,
                "pred_stop": None,
                "overlap_score": 0.0,
                "match_status": "FN"
            })

    FP = len(pred_df) - len(used_pred)

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0

    recall = TP / (TP + FN) if (TP + FN) > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    mean_os = (
        np.mean(matched_scores)
        if len(matched_scores) > 0
        else 0
    )

    min_os = (
        np.min(matched_scores)
        if len(matched_scores) > 0
        else 0
    )

    max_os = (
        np.max(matched_scores)
        if len(matched_scores) > 0
        else 0
    )

    result = {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_os": mean_os,
        "min_os": min_os,
        "max_os": max_os,
        "matched_scores": matched_scores,
        "match_details": pd.DataFrame(match_details)
    }

    return result

overlap_result = evaluate_overlap(
    gt_segments,
    pred_segments,
    theta=THETA
)

# Lưu chi tiết match để kiểm tra từng segment
overlap_result["match_details"].to_csv(
    MATCH_DETAIL_OUTPUT,
    index=False
)

# =========================================
# RESULT
# =========================================

print("\n===== OVERLAP SCORE RESULT =====")

print("Theta second:", THETA_SEC)
print("Theta frame:", THETA)

print("\nTP:", overlap_result["TP"])
print("FP:", overlap_result["FP"])
print("FN:", overlap_result["FN"])

print("\nPrecision:", round(overlap_result["precision"], 4))
print("Recall:", round(overlap_result["recall"], 4))
print("F1-score:", round(overlap_result["f1"], 4))

print("\nMean Overlap Score:", round(overlap_result["mean_os"], 4))
print("Min OS:", round(overlap_result["min_os"], 4))
print("Max OS:", round(overlap_result["max_os"], 4))

print("\nSaved overlap match detail:")
print(MATCH_DETAIL_OUTPUT)