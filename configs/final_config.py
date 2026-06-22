# configs/final_config.py

from configs.base_config import BASE_CONFIG

CONFIG = BASE_CONFIG.copy()

CONFIG.update({
    "experiment_name": "final_ws30_pva_norm",

    "window_size": 30,
    "stride": 5,

    "use_normalization": True,
    "feature_type": "pose_velocity_acceleration",
    "input_dim": 297,

    "lstm_units": 64,
    "dense_units": 128,
    "dropout_lstm": 0.3,
    "dropout_dense": 0.4,

    "epochs": 50,
    "batch_size": 32,
    "learning_rate": 0.001,

    "output_dir": r"D:/University/10th semester/Final project/Code/train/experiments/domain_split/model_DVFHAR_HUYHAR",
    "model_name": "model.keras"
})