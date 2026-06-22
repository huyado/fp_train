# configs/exp_window_30.py

from configs.base_config import BASE_CONFIG

CONFIG = BASE_CONFIG.copy()

CONFIG.update({
    "experiment_name": "exp_ws30_pva_norm",

    "window_size": 35,
    "stride": 5,

    "use_normalization": True,
    "feature_type": "pose_velocity_acceleration",
    "input_dim": 297,

    "output_dir": r"D:/University/10th semester/Final project/Code/train/experiments/window_size/ws_35",
    "model_name": "model.keras"
})