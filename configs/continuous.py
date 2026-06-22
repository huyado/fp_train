CONFIG = {
    "csv_path": r"D:/University/10th semester/Final project/Code/train/data/csv_dataset/continuous_test.csv",

    "model_path": r"D:/University/10th semester/Final project/Code/train/models/model_22_8/model.keras",

    "output_dir": r"D:/University/10th semester/Final project/Code/train/results/continuous_evalution/model_22_8",

    # =====================================
    # DATASET
    # =====================================

    "ignore_label": -1,

    "class_names": [
        "walking",
        "standing",
        "standing up",
        "sitting",
        "sitting down",
        "lying",
        "falling"
    ],

    # =====================================
    # SEQUENCE
    # =====================================

    "window_size": 30,
    "target_strategy": "center",  # center hoặc last

    # =====================================
    # FEATURE
    # =====================================

    # CSV mới của bạn chỉ có x,y,z:
    # x0,y0,z0,...,x32,y32,z32,label,video,class,frame
    "num_keypoints": 33,
    "coords_per_keypoint": 3,

    "use_normalization": True,
    "scale_type": "shoulder",  # shoulder hoặc hip

    # pose_only                  -> 99
    # pose_velocity              -> 198
    # pose_velocity_acceleration -> 297
    # pose_acceleration -> 198
    "feature_type": "pose_velocity_acceleration",
    "input_dim": 297,

    # =====================================
    # POST PROCESSING
    # =====================================

    "use_smoothing": True,
    "smoothing_window": 14,

    "remove_short_segments": True,
    "min_segment_len": 14,

    "merge_adjacent_same_label": True,

    # =====================================
    # SAVE / DISPLAY
    # =====================================

    "save_frame_predictions": True,
    "save_segments": True,
    "save_report": True,
    "save_confusion_matrix": True,
    "show_confusion_matrix": True,
}