# configs/exp_pose_acceleration.py

from configs.base_config import BASE_CONFIG

CONFIG = BASE_CONFIG.copy()

CONFIG.update({
    "experiment_name": "exp_ws30_pose_acceleration_norm",

    "window_size": 30,
    "stride": 5,

    "use_normalization": True,
    "feature_type": "pose_acceleration",
    "input_dim": 198,

    "output_dir": r"D:/University/10th semester/Final project/Code/train/experiments/feature_combination/pose_acceleration",
    "model_name": "model.keras"
})