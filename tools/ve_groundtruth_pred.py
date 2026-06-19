import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# =====================================
# PATH
# =====================================

GT_FILE = r"/results/outputs/model_22_8/segments/continuous_groundtruth_segments.csv"

PRED_FILE = r"/results/outputs/model_22_8/segments/continuous_prediction_segments.csv"

OUTPUT_DIR = r"D:/University/10 semester/Final project/Code/train/countinuous_output/timeline_output_22_8"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================
# CLASS INFO
# =====================================

CLASS_NAMES = {
    0: "walking",
    1: "standing",
    2: "standing up",
    3: "sitting",
    4: "sitting down",
    5: "lying",
    6: "fall"
}

CLASS_COLORS = {
    0: "tab:blue",
    1: "tab:orange",
    2: "tab:green",
    3: "tab:red",
    4: "tab:purple",
    5: "tab:brown",
    6: "tab:pink"
}

# =====================================
# LOAD
# =====================================

gt_df = pd.read_csv(GT_FILE)
pred_df = pd.read_csv(PRED_FILE)

# =====================================
# DRAW TIMELINE
# =====================================

def plot_timeline(gt_df, pred_df, video_name, output_dir):
    gt_v = gt_df[gt_df["video"] == video_name]
    pred_v = pred_df[pred_df["video"] == video_name]

    if len(gt_v) == 0:
        print("Không có GT cho video:", video_name)
        return

    max_frame = max(
        gt_v["stop"].max(),
        pred_v["stop"].max() if len(pred_v) else 0
    )

    fig, ax = plt.subplots(figsize=(18, 4))

    # Ground truth
    for _, row in gt_v.iterrows():
        label = int(row["ID"])
        start = int(row["start"])
        stop = int(row["stop"])
        width = stop - start + 1

        ax.add_patch(
            Rectangle(
                (start, 1.1),
                width,
                0.6,
                color=CLASS_COLORS[label],
                alpha=0.8
            )
        )

    # Prediction
    for _, row in pred_v.iterrows():
        label = int(row["ID"])
        start = int(row["start"])
        stop = int(row["stop"])
        width = stop - start + 1

        ax.add_patch(
            Rectangle(
                (start, 0.1),
                width,
                0.6,
                color=CLASS_COLORS[label],
                alpha=0.8
            )
        )

    ax.text(-20, 1.4, "Ground truth", ha="right", va="center", fontsize=11, fontweight="bold")
    ax.text(-20, 0.4, "Prediction", ha="right", va="center", fontsize=11, fontweight="bold")

    ax.set_xlim(0, max_frame + 20)
    ax.set_ylim(0, 2)
    ax.set_yticks([])
    ax.set_xlabel("Frame")
    ax.set_title(f"Timeline - {video_name}")

    # Legend
    handles = [
        Rectangle((0, 0), 1, 1, color=CLASS_COLORS[i], alpha=0.8)
        for i in CLASS_NAMES.keys()
    ]
    labels = [CLASS_NAMES[i] for i in CLASS_NAMES.keys()]

    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5))

    plt.tight_layout()

    save_path = os.path.join(
        output_dir,
        video_name.replace(".", "_") + "_timeline.png"
    )

    plt.savefig(save_path, dpi=300)
    plt.show()

    print("Saved:", save_path)

# =====================================
# VẼ TẤT CẢ VIDEO
# =====================================

for video_name in gt_df["video"].unique():
    plot_timeline(gt_df, pred_df, video_name, OUTPUT_DIR)