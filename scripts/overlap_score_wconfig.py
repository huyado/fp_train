# scripts/evaluate_overlap_wconfig.py

import os
import argparse
import importlib

import pandas as pd
import numpy as np


# =====================================
# LOAD CONFIG
# =====================================

def load_config(config_path):
    config_module = importlib.import_module(config_path)
    return config_module.CONFIG


# =====================================
# OVERLAP SCORE
# =====================================

def overlap_score(gs, ge, ps, pe, inclusive_frame=True):
    """
    Tính overlap score giữa ground truth segment và prediction segment.

    gs, ge: start/end của ground truth
    ps, pe: start/end của prediction
    """

    if inclusive_frame:
        intersection = max(
            min(ge, pe) - max(gs, ps) + 1,
            0
        )

        union = (
            max(ge, pe) -
            min(gs, ps) +
            1
        )

    else:
        intersection = max(
            min(ge, pe) - max(gs, ps),
            0
        )

        union = (
            max(ge, pe) -
            min(gs, ps)
        )

    if union <= 0:
        return 0.0

    return intersection / union


# =====================================
# EVALUATE OVERLAP
# =====================================

def evaluate_overlap(gt_df, pred_df, config):
    fps = config["fps"]
    theta_sec = config["theta_sec"]
    theta = fps * theta_sec

    inclusive_frame = config.get("inclusive_frame", True)
    match_same_label = config.get("match_same_label", True)

    matched_scores = []
    matched_details = []

    tp = 0
    fn = 0

    used_pred = set()

    for gt_idx, gt_row in gt_df.iterrows():
        video = gt_row["video"]
        gt_label = int(gt_row["ID"])

        gs = int(gt_row["start"])
        ge = int(gt_row["stop"])

        if match_same_label:
            candidates = pred_df[
                (pred_df["video"] == video) &
                (pred_df["ID"] == gt_label)
            ]
        else:
            candidates = pred_df[
                pred_df["video"] == video
            ]

        best_os = 0.0
        best_pred_idx = None
        best_pred_row = None

        for pred_idx, pred_row in candidates.iterrows():
            if pred_idx in used_pred:
                continue

            pred_label = int(pred_row["ID"])

            ps = int(pred_row["start"])
            pe = int(pred_row["stop"])

            # =====================================
            # THETA CONDITION
            # Segment dự đoán được chấp nhận nếu
            # start và stop lệch không quá theta frame
            # =====================================

            start_ok = gs - theta <= ps <= gs + theta
            end_ok = ge - theta <= pe <= ge + theta

            if not (start_ok and end_ok):
                continue

            os_score = overlap_score(
                gs=gs,
                ge=ge,
                ps=ps,
                pe=pe,
                inclusive_frame=inclusive_frame
            )

            if os_score > best_os:
                best_os = os_score
                best_pred_idx = pred_idx
                best_pred_row = pred_row

        if best_pred_idx is not None:
            tp += 1
            used_pred.add(best_pred_idx)
            matched_scores.append(best_os)

            matched_details.append({
                "video": video,

                "gt_index": gt_idx,
                "gt_label": gt_label,
                "gt_start": gs,
                "gt_stop": ge,

                "pred_index": best_pred_idx,
                "pred_label": int(best_pred_row["ID"]),
                "pred_start": int(best_pred_row["start"]),
                "pred_stop": int(best_pred_row["stop"]),

                "overlap_score": best_os
            })

        else:
            fn += 1

            matched_details.append({
                "video": video,

                "gt_index": gt_idx,
                "gt_label": gt_label,
                "gt_start": gs,
                "gt_stop": ge,

                "pred_index": None,
                "pred_label": None,
                "pred_start": None,
                "pred_stop": None,

                "overlap_score": 0.0
            })

    fp = len(pred_df) - len(used_pred)

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    mean_os = (
        float(np.mean(matched_scores))
        if len(matched_scores) > 0
        else 0.0
    )

    min_os = (
        float(np.min(matched_scores))
        if len(matched_scores) > 0
        else 0.0
    )

    max_os = (
        float(np.max(matched_scores))
        if len(matched_scores) > 0
        else 0.0
    )

    result = {
        "theta_frame": theta,
        "theta_sec": theta_sec,
        "fps": fps,

        "TP": tp,
        "FP": fp,
        "FN": fn,

        "precision": precision,
        "recall": recall,
        "f1_score": f1,

        "mean_overlap_score": mean_os,
        "min_overlap_score": min_os,
        "max_overlap_score": max_os,

        "num_gt_segments": len(gt_df),
        "num_pred_segments": len(pred_df),
        "num_matched_segments": len(matched_scores)
    }

    matched_details_df = pd.DataFrame(matched_details)

    return result, matched_details_df


# =====================================
# MAIN
# =====================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Ví dụ: configs.overlap_eval_config"
    )

    args = parser.parse_args()

    config = load_config(args.config)

    gt_file = config["gt_file"]
    pred_file = config["pred_file"]
    output_dir = config["output_dir"]

    os.makedirs(output_dir, exist_ok=True)

    print("\n===== OVERLAP EVALUATION CONFIG =====")
    print("GT file      :", gt_file)
    print("Pred file    :", pred_file)
    print("Output dir   :", output_dir)
    print("FPS          :", config["fps"])
    print("Theta sec    :", config["theta_sec"])
    print("Inclusive    :", config.get("inclusive_frame", True))

    # =====================================
    # LOAD
    # =====================================

    gt_df = pd.read_csv(gt_file)
    pred_df = pd.read_csv(pred_file)

    required_cols = ["video", "ID", "start", "stop"]

    for col in required_cols:
        if col not in gt_df.columns:
            raise ValueError(f"GT file thiếu cột: {col}")

        if col not in pred_df.columns:
            raise ValueError(f"Prediction file thiếu cột: {col}")

    print("\n===== SEGMENT DATA =====")
    print("GT segments shape  :", gt_df.shape)
    print("Pred segments shape:", pred_df.shape)

    # =====================================
    # EVALUATE
    # =====================================

    result, matched_details_df = evaluate_overlap(
        gt_df=gt_df,
        pred_df=pred_df,
        config=config
    )

    # =====================================
    # PRINT RESULT
    # =====================================

    print("\n===== OVERLAP SCORE RESULT =====")

    print("Theta frame:", result["theta_frame"])
    print("Theta sec  :", result["theta_sec"])

    print("\nGT segments  :", result["num_gt_segments"])
    print("Pred segments:", result["num_pred_segments"])
    print("Matched      :", result["num_matched_segments"])

    print("\nTP:", result["TP"])
    print("FP:", result["FP"])
    print("FN:", result["FN"])

    print("\nPrecision:", round(result["precision"], 4))
    print("Recall   :", round(result["recall"], 4))
    print("F1-score :", round(result["f1_score"], 4))

    print("\nMean Overlap Score:", round(result["mean_overlap_score"], 4))
    print("Min OS            :", round(result["min_overlap_score"], 4))
    print("Max OS            :", round(result["max_overlap_score"], 4))

    # =====================================
    # SAVE RESULT
    # =====================================

    result_df = pd.DataFrame([result])

    result_path = os.path.join(
        output_dir,
        "overlap_score_result.csv"
    )

    result_df.to_csv(
        result_path,
        index=False
    )

    print("\nSaved result:")
    print(result_path)

    if config.get("save_matched_details", True):
        matched_path = os.path.join(
            output_dir,
            config.get(
                "matched_details_name",
                "matched_overlap_details.csv"
            )
        )

        matched_details_df.to_csv(
            matched_path,
            index=False
        )

        print("\nSaved matched details:")
        print(matched_path)


if __name__ == "__main__":
    main()