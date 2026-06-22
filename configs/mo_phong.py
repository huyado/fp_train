# configs/realtime_config.py

CONFIG = {
    # =====================================
    # MODEL
    # =====================================

    "model_path": r"D:/University/10th semester/Final project/Code/train/models/model_22_8/model.keras",

    # =====================================
    # OUTPUT
    # =====================================

    "base_output_dir": r"D:/University/10th semester/Final project/Code/train/results/realtime",

    "output_video_name": "output_realtime.mp4",
    "frame_prediction_name": "realtime_frame_predictions.csv",
    "segment_name": "realtime_segments.csv",
    "cleaned_segment_name": "realtime_segments_cleaned.csv",

    "save_video": True,
    "show_window": True,

    # =====================================
    # CAMERA
    # =====================================

    "camera_indices": [1, 0],
    "use_dshow": True,

    "fps": 30,
    "frame_width": 640,
    "frame_height": 480,

    # =====================================
    # MEDIAPIPE
    # =====================================

    "mediapipe_static_image_mode": False,
    "mediapipe_model_complexity": 1,
    "mediapipe_smooth_landmarks": True,
    "mediapipe_min_detection_confidence": 0.5,
    "mediapipe_min_tracking_confidence": 0.5,

    # =====================================
    # FEATURE + SEQUENCE
    # =====================================

    "window_size": 30,

    # "pose_only"                  -> 99
    # "pose_velocity"              -> 198
    # "pose_velocity_acceleration" -> 297
    "feature_type": "pose_velocity_acceleration",
    "input_dim": 297,

    "use_normalization": True,

    # "shoulder": scale theo khoảng cách hai vai
    # "hip"     : scale theo khoảng cách hai hông
    "scale_type": "shoulder",

    # Predict mỗi N frame để giảm tải realtime.
    "predict_every": 3,

    "video_name": "realtime_camera",

    # =====================================
    # LABEL
    # =====================================

    "label_map": {
        0: "walking",
        1: "standing",
        2: "standing up",
        3: "sitting",
        4: "sitting down",
        5: "lying",
        6: "fall"
        # 0: "DI",
        # 1: "DUNG",
        # 2: "DUNG LEN",
        # 3: "NGOI",
        # 4: "NGOI XUONG",
        # 5: "NAM",
        # 6: "NGA"
    },

    "class_names": [
        "walking",
        "standing",
        "standing up",
        "sitting",
        "sitting down",
        "lying",
        "fall"

        # "DI",
        # "DUNG",
        # "DUNG LEN",
        # "NGOI",
        # "NGOI XUONG",
        # "NAM",
        # "NGA"
    ],

    # =====================================
    # POST-PROCESSING
    # =====================================

    "smoothing_window": 15,
    "min_segment_len": 15,

    # =====================================
    # FALL ALERT
    # =====================================

    "walking_id": 0,
    "standing_id": 1,
    "standing_up_id": 2,
    "sitting_id": 3,
    "sitting_down_id": 4,
    "lying_id": 5,
    "fall_id": 6,

    "fall_check_seconds": 3,
    "lying_alert_seconds": 2,
    "recovery_labels": [0, 1, 2, 3, 4],

    "display_width": 1280,
    "display_height": 720,
    "resize_display": True,

    # =====================================
    # SOUND ALERT
    # =====================================

    "enable_beep": True,
    "beep_interval": 5.0,
    "beep_frequency": 1000,
    "beep_duration_ms": 300,

    "alert_sound_path": r"D:/University/10th semester/Final project/Code/train/tools/canh_bao_te_nga.wav"


}
