# configs/exp_pose_velocity.py

from configs.base_config import BASE_CONFIG

CONFIG = BASE_CONFIG.copy()

CONFIG.update({
    "experiment_name": "exp_ws30_pose_velocity_norm",

    "window_size": 30,
    "stride": 5,

    "use_normalization": True,
    "feature_type": "pose_velocity",
    "input_dim": 198,

    "output_dir": r"D:/University/10th semester/Final project/Code/train/experiments/feature_combination/pose_velocity",
    "model_name": "model.keras"
})