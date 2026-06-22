# configs/isolated_eval_config.py

CONFIG = {
    # =====================================
    # INPUT
    # =====================================

    "test_csv": r"D:/University/10th semester/Final project/Code/feature_extraction/data/processed/test_isolated_no_cont_full_22_8.csv",

    "model_path": r"D:/University/10th semester/Final project/Code/train/models/model_22_8/model.keras",

    # =====================================
    # OUTPUT
    # =====================================

    "output_dir": r"D:/University/10th semester/Final project/Code/train/results/isolated_evaluation/models_22_8_01",

    "classification_report_name": "isolated_classification_report.txt",
    "confusion_matrix_name": "isolated_confusion_matrix.png",
    "prediction_output_name": "isolated_predictions.csv",

    # =====================================
    # SEQUENCE
    # =====================================

    "window_size": 30,
    "stride": 5,
    "label_strategy": "center",

    # =====================================
    # FEATURE
    # =====================================

    # Các lựa chọn:
    # "pose_only"
    # "pose_velocity"
    # "pose_acceleration"
    # "pose_velocity_acceleration"
    "feature_type": "pose_velocity_acceleration",

    # pose_only                  -> 99
    # pose_velocity              ->
    # pose_acceleration          -> 198
    # pose_velocity_acceleration -> 297
    "input_dim": 297,

    "use_normalization": True,
    "scale_type": "shoulder",

    # =====================================
    # LABEL
    # =====================================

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
    # SAVE
    # =====================================

    "save_report": True,
    "save_confusion_matrix": True,
    "save_predictions": True,
    "show_confusion_matrix": True
}