
import os
import argparse
import importlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

def load_config(config_path):
    config_module = importlib.import_module(config_path)
    return config_module.CONFIG

def get_expected_input_dim(feature_type):
    if feature_type == "pose_only":
        return 99
    if feature_type == "pose_velocity":
        return 198
    if feature_type == "pose_acceleration":
        return 198
    if feature_type == "pose_velocity_acceleration":
        return 297
    raise ValueError(f"Feature type không hợp lệ: {feature_type}")

def normalize_pose(pose_xyz, scale_type="shoulder"):
    left_hip = pose_xyz[23]
    right_hip = pose_xyz[24]
    hip_center = (left_hip + right_hip) / 2
    pose_xyz = pose_xyz - hip_center

    if scale_type == "shoulder":
        left_point = pose_xyz[11]
        right_point = pose_xyz[12]

    elif scale_type == "hip":
        left_point = pose_xyz[23]
        right_point = pose_xyz[24]

    else:
        raise ValueError(f"scale_type không hợp lệ: {scale_type}")

    scale_dist = np.linalg.norm(left_point - right_point)
    if scale_dist > 1e-6:
        pose_xyz = pose_xyz / scale_dist

    return pose_xyz

def build_feature(pose_xyz, velocity, acceleration, feature_type):
    if feature_type == "pose_only":
        feature = pose_xyz.flatten()

    elif feature_type == "pose_velocity":
        feature = np.concatenate([
            pose_xyz.flatten(),
            velocity.flatten()
        ])

    elif feature_type == "pose_acceleration":
        feature = np.concatenate([
            pose_xyz.flatten(),
            acceleration.flatten()
        ])

    elif feature_type == "pose_velocity_acceleration":
        feature = np.concatenate([
            pose_xyz.flatten(),
            velocity.flatten(),
            acceleration.flatten()
        ])

    else:
        raise ValueError(f"Feature type không hợp lệ: {feature_type}")

    return feature

def create_sequences(df, config):
    window_size = config["window_size"]
    stride = config["stride"]
    use_normalization = config["use_normalization"]
    feature_type = config["feature_type"]
    scale_type = config["scale_type"]
    label_strategy = config["label_strategy"]

    X = []
    y = []
    keypoint_cols = []
    for i in range(33):
        keypoint_cols.extend([
            f"x{i}",
            f"y{i}",
            f"z{i}"
        ])

    missing_cols = [
        col for col in keypoint_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Thiếu các cột keypoint trong CSV: {missing_cols}"
        )

    features = df[keypoint_cols].values.astype(np.float32)
    if "label" not in df.columns:
        raise ValueError("CSV thiếu cột label.")
    if "video" not in df.columns:
        raise ValueError("CSV thiếu cột video.")

    labels = df["label"].values.astype(int)
    videos = df["video"].values

    print("\nFeature columns:", len(keypoint_cols))
    print("Raw feature shape:", features.shape)

    processed_features = []

    prev_pose = None
    prev_velocity = None
    prev_video = None

    for frame, video in zip(features, videos):
        pose_xyz = frame.reshape(33, 3)
        if use_normalization:
            pose_xyz = normalize_pose(
                pose_xyz,
                scale_type=scale_type
            )
        if prev_pose is None or video != prev_video:
            velocity = np.zeros_like(pose_xyz)
            acceleration = np.zeros_like(pose_xyz)

        else:
            velocity = pose_xyz - prev_pose

            if prev_velocity is None or video != prev_video:
                acceleration = np.zeros_like(pose_xyz)
            else:
                acceleration = velocity - prev_velocity

        prev_pose = pose_xyz.copy()
        prev_velocity = velocity.copy()
        prev_video = video

        feature = build_feature(
            pose_xyz=pose_xyz,
            velocity=velocity,
            acceleration=acceleration,
            feature_type=feature_type
        )

        processed_features.append(feature)

    processed_features = np.array(
        processed_features,
        dtype=np.float32
    )

    print("Processed feature shape:", processed_features.shape)

    for i in range(0, len(df) - window_size + 1, stride):
        window_videos = videos[i:i + window_size]
        window_labels = labels[i:i + window_size]
        if len(np.unique(window_videos)) > 1:
            continue
        if len(np.unique(window_labels)) > 1:
            continue
        sequence = processed_features[i:i + window_size]
        X.append(sequence)
        label = window_labels[0]
        y.append(label)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print("Created sequences:", X.shape)
    print("Created labels   :", y.shape)

    return X, y

def build_model(config):
    window_size = config["window_size"]
    input_dim = config["input_dim"]
    num_classes = config["num_classes"]

    model = tf.keras.Sequential([
        layers.Input(shape=(window_size, input_dim)),

        layers.Bidirectional(
            layers.LSTM(config["lstm_units"])
        ),
        layers.Dropout(config["dropout_lstm"]),

        layers.Dense(
            config["dense_units"],
            activation="relu"
        ),
        layers.Dropout(config["dropout_dense"]),

        layers.Dense(
            num_classes,
            activation="softmax"
        )
    ])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=config["learning_rate"]
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def save_classification_report(y_test, y_pred, class_names, output_path):
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=class_names
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print("\nClassification report saved to:")
    print(output_path)


def plot_confusion_matrix(y_test, y_pred, class_names, config):
    cm = confusion_matrix(y_test, y_pred)

    cm_percent = np.divide(
        cm.astype("float"),
        cm.sum(axis=1, keepdims=True),
        out=np.zeros_like(cm, dtype=float),
        where=cm.sum(axis=1, keepdims=True) != 0
    ) * 100

    plt.figure(figsize=(9, 7))
    plt.imshow(cm_percent, interpolation="nearest", cmap="Blues")
    plt.title("Ma trận nhầm lẫn (%)")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))

    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    for i in range(cm_percent.shape[0]):
        for j in range(cm_percent.shape[1]):
            plt.text(
                j,
                i,
                f"{cm_percent[i, j]:.1f}%",
                ha="center",
                va="center"
            )

    plt.ylabel("Nhãn thực tế")
    plt.xlabel("Nhãn dự đoán")
    plt.tight_layout()

    if config["save_confusion_matrix"]:
        output_path = os.path.join(
            config["output_dir"],
            "confusion_matrix.png"
        )
        plt.savefig(output_path, dpi=300)
        print("\nConfusion matrix saved to:")
        print(output_path)

    if config["show_confusion_matrix"]:
        plt.show()
    else:
        plt.close()

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Ví dụ: configs.final_config"
    )

    args = parser.parse_args()

    config = load_config(args.config)

    os.makedirs(config["output_dir"], exist_ok=True)

    print("\n===== EXPERIMENT CONFIG =====")
    print("Experiment name   :", config["experiment_name"])
    print("Window size       :", config["window_size"])
    print("Stride            :", config["stride"])
    print("Feature type      :", config["feature_type"])
    print("Input dim         :", config["input_dim"])
    print("Use normalization :", config["use_normalization"])
    print("Scale type        :", config["scale_type"])
    print("Output dir        :", config["output_dir"])

    expected_dim = get_expected_input_dim(config["feature_type"])

    if config["input_dim"] != expected_dim:
        raise ValueError(
            f"Config sai input_dim. "
            f"feature_type={config['feature_type']} cần {expected_dim}, "
            f"nhưng config đang là {config['input_dim']}."
        )

    train_dataset = pd.read_csv(
        config["train_csv"],
        low_memory=False
    )

    test_dataset = pd.read_csv(
        config["test_csv"],
        low_memory=False
    )

    print("\n===== DATASET =====")
    print("Train dataset shape:", train_dataset.shape)
    print("Test dataset shape :", test_dataset.shape)

    X_train, y_train = create_sequences(
        train_dataset,
        config
    )

    X_test, y_test = create_sequences(
        test_dataset,
        config
    )

    print("\n===== INPUT SHAPE =====")
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)

    if len(X_train) == 0:
        raise ValueError("X_train rỗng. Kiểm tra lại window_size, stride hoặc dữ liệu video.")

    if len(X_test) == 0:
        raise ValueError("X_test rỗng. Kiểm tra lại window_size, stride hoặc dữ liệu video.")

    print("Feature size per frame:", X_train.shape[2])

    if X_train.shape[2] != config["input_dim"]:
        raise ValueError(
            f"Sai số feature. Đang là {X_train.shape[2]}, "
            f"nhưng config yêu cầu {config['input_dim']}."
        )

    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train,
        y_train,
        test_size=config["validation_size"],
        random_state=config["random_state"],
        stratify=y_train
    )

    print("\n===== TRAIN / VAL / TEST =====")
    print("X_train_final:", X_train_final.shape)
    print("X_val        :", X_val.shape)
    print("X_test       :", X_test.shape)

    class_weights = None

    if config["use_class_weight"]:
        classes = np.unique(y_train_final)

        class_weights_values = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_train_final
        )

        class_weights = {
            int(cls): float(weight)
            for cls, weight in zip(classes, class_weights_values)
        }

        print("\n===== CLASS WEIGHTS =====")
        print(class_weights)

    model = build_model(config)

    print("\n===== MODEL SUMMARY =====")
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config["early_stopping_patience"],
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config["reduce_lr_factor"],
            patience=config["reduce_lr_patience"],
            min_lr=config["min_lr"]
        )
    ]

    history = model.fit(
        X_train_final,
        y_train_final,
        validation_data=(X_val, y_val),
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        class_weight=class_weights,
        callbacks=callbacks
    )

    if config.get("save_training_history", True):
        save_training_history(
            history=history,
            config=config
        )

    if config.get("save_training_plots", True):
        plot_training_curves(
            history=history,
            config=config
        )

    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)

    print("\n===== CLASSIFICATION REPORT =====")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=config["class_names"]
        )
    )

    if config["save_report"]:
        report_path = os.path.join(
            config["output_dir"],
            "classification_report.txt"
        )

        save_classification_report(
            y_test=y_test,
            y_pred=y_pred,
            class_names=config["class_names"],
            output_path=report_path
        )

    if config["save_model"]:
        model_path = os.path.join(
            config["output_dir"],
            config["model_name"]
        )

        model.save(model_path)

        print("\n===== MODEL SAVED =====")
        print("Saved to:", model_path)


    plot_confusion_matrix(
        y_test=y_test,
        y_pred=y_pred,
        class_names=config["class_names"],
        config=config
    )

def save_training_history(history, config):
    history_df = pd.DataFrame(history.history)

    output_path = os.path.join(
        config["output_dir"],
        "training_history.csv"
    )

    history_df.to_csv(output_path, index=False)

    print("\nTraining history saved to:")
    print(output_path)

def plot_training_curves(history, config):
    history_dict = history.history

    plt.figure(figsize=(8, 6))
    plt.plot(
        history_dict["accuracy"],
        label="Độ chính xác huấn luyện"
    )
    plt.plot(
        history_dict["val_accuracy"],
        label="Độ chính xác validation"
    )

    plt.title("Độ chính xác huấn luyện và validation")
    plt.xlabel("Epoch")
    plt.ylabel("Độ chính xác")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if config["save_training_plots"]:
        acc_path = os.path.join(
            config["output_dir"],
            "do_chinh_xac_huan_luyen_validation.png"
        )

        plt.savefig(acc_path, dpi=300)

        print("\nĐã lưu biểu đồ độ chính xác tại:")
        print(acc_path)

    if config["show_training_plots"]:
        plt.show()
    else:
        plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(
        history_dict["loss"],
        label="Loss huấn luyện"
    )
    plt.plot(
        history_dict["val_loss"],
        label="Loss validation"
    )

    plt.title("Giá trị loss huấn luyện và validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if config["save_training_plots"]:
        loss_path = os.path.join(
            config["output_dir"],
            "loss_huan_luyen_validation.png"
        )

        plt.savefig(loss_path, dpi=300)

        print("\nĐã lưu biểu đồ loss tại:")
        print(loss_path)

    if config["show_training_plots"]:
        plt.show()
    else:
        plt.close()

if __name__ == "__main__":
    main()