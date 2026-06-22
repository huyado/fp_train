# configs/overlap_eval_config.py

CONFIG = {
    # =====================================
    # INPUT FILES
    # =====================================

    "gt_file": r"D:/University/10th semester/Final project/Code/train/results/outputs/model_22_8/segments/continuous_groundtruth_segments.csv",
    #REPLACE IN model_22_8_og
    "pred_file": r"D:/University/10th semester/Final project/Code/train/results/outputs/model_22_8/segments/continuous_prediction_segments.csv",
    #REPLACE IN model_22_8_og

    # =====================================
    # OUTPUT
    # =====================================

    "output_dir": r"D:/University/10 semester/Final project/Code/train/results/overlap/model_22_8",
    #REPLACE IN model_22_8_og
    "save_matched_details": True,
    "matched_details_name": "matched_overlap_details.csv",

    # =====================================
    # PARAMETER
    # =====================================

    "fps": 30,
    "theta_sec": 2,

    # Nếu True: dùng công thức inclusive frame
    # intersection = min(end) - max(start) + 1
    # Phù hợp vì segment của bạn đang có start và stop là frame.
    "inclusive_frame": True,

    # Chỉ match segment cùng video và cùng nhãn ID
    "match_same_label": True
}