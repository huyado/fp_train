# configs/base_config.py

BASE_CONFIG = {
    # =====================================
    # DATA PATH
    # =====================================

    #"train_csv": r"D:/University/10 semester/Final project/Code/feature_extraction/data/processed/train_isolated_no_cont_full_22_8.csv",
    #"test_csv": r"D:/University/10 semester/Final project/Code/feature_extraction/data/processed/test_isolated_no_cont_full_22_8.csv",

    #"train_csv": r"D:/University/10 semester/Final project/Code/train/data/domain_split/huy_har/HUYHAR_train.csv",
    #"test_csv": r"D:/University/10 semester/Final project/Code/train/data/domain_split/huy_har/HUYHAR_test.csv",

    "train_csv": r"D:/University/10th semester/Final project/Code/train/data/domain_split/huy_har/DVFHAR_dataset_isoluted_full.csv",
    "test_csv": r"D:/University/10th semester/Final project/Code/train/data/domain_split/huy_har/HUYHAR_full.csv",

    # =====================================
    # OUTPUT
    # =====================================

    "output_dir": r"D:/University/10 semester/Final project/Code/train/models",

    "model_name": "model.keras",

    # =====================================
    # DATASET
    # =====================================

    "num_classes": 7,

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
    "stride": 5,
    "label_strategy": "center",

    # =====================================
    # FEATURE
    # =====================================

    # True  : chuẩn hóa pose trước khi tạo velocity, acceleration
    # False : dùng tọa độ raw x, y, z
    "use_normalization": True,

    # Các lựa chọn:
    # "pose_only"
    # "pose_velocity"
    # "pose_velocity_acceleration"
    "feature_type": "pose_velocity_acceleration",

    # pose_only                  -> 99
    # pose_velocity              -> 198
    # pose_velocity_acceleration -> 297
    "input_dim": 297,

    # Code gốc của bạn đang scale theo khoảng cách hai vai
    # Nếu báo cáo ghi scale theo hai hông thì phải sửa lại cho thống nhất.
    "scale_type": "shoulder",

    # =====================================
    # MODEL
    # =====================================

    "lstm_units": 64,
    "dense_units": 128,
    "dropout_lstm": 0.3,
    "dropout_dense": 0.4,

    # =====================================
    # TRAINING
    # =====================================

    "epochs": 50,
    "batch_size": 32,
    "learning_rate": 0.001,

    "validation_size": 0.2,
    "random_state": 42,

    "use_class_weight": True,

    # =====================================
    # CALLBACKS
    # =====================================

    "early_stopping_patience": 5,
    "reduce_lr_patience": 3,
    "reduce_lr_factor": 0.5,
    "min_lr": 1e-6,

    # =====================================
    # SAVE
    # =====================================

    "save_model": True,
    "save_report": True,
    "save_confusion_matrix": True,
    "show_confusion_matrix": True,

    "save_training_history": True,
    "save_training_plots": True,
    "show_training_plots": True,
}