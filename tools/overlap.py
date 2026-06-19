import matplotlib.pyplot as plt

# ==============================
# DỮ LIỆU MINH HỌA
# ==============================

gt_start, gt_end = 2, 8
pred_start, pred_end = 5, 10

# ==============================
# TÍNH OVERLAP SCORE
# ==============================

intersection_start = max(gt_start, pred_start)
intersection_end = min(gt_end, pred_end)

intersection = max(intersection_end - intersection_start, 0)
union = max(gt_end, pred_end) - min(gt_start, pred_start)

overlap_score = intersection / union

# ==============================
# VẼ MINH HỌA
# ==============================

fig, ax = plt.subplots(figsize=(8, 2.9))

y_gt = 1.0
y_overlap = 0.85
y_pred = 0.7
bar_height = 0.08

# Đoạn thực tế
ax.barh(
    y=y_gt,
    width=gt_end - gt_start,
    left=gt_start,
    height=bar_height,
    label="Đoạn thực tế"
)

# Đoạn dự đoán
ax.barh(
    y=y_pred,
    width=pred_end - pred_start,
    left=pred_start,
    height=bar_height,
    label="Đoạn dự đoán"
)

# Phần chồng lấn
ax.barh(
    y=y_overlap,
    width=intersection,
    left=intersection_start,
    height=bar_height * 1.6,
    alpha=0.35,
    label="Phần chồng lấn"
)

# ==============================
# CÔNG THỨC DẠNG PHÂN SỐ
# ==============================

formula = (
    r"$\mathrm{Điểm\ chồng\ lấn} = "
    r"\frac{\mathrm{Đoạn\ dự\ đoán}\cap\mathrm{Đoạn\ thực\ tế}}"
    r"{\mathrm{Đoạn\ dự\ đoán}\cup\mathrm{Đoạn\ thực\ tế}}"
    rf" = \frac{{{intersection}}}{{{union}}} = {overlap_score:.2f}$"
)

fig.suptitle(
    formula,
    fontsize=15,
    y=0.95
)

# ==============================
# CẤU HÌNH TRỤC
# ==============================

ax.set_yticks([y_gt, y_pred])
ax.set_yticklabels(["Đoạn thực tế", "Đoạn dự đoán"])

ax.set_xlabel("Thời gian / Khung hình", labelpad=6)

ax.set_ylim(0.55, 1.15)
ax.set_xlim(1.8, 10.4)

ax.grid(axis="x", linestyle="--", alpha=0.4)

# Chú thích đặt dưới, cách nhãn trục x vừa đủ
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.45),
    ncol=3,
    frameon=True
)

# Tự chỉnh khoảng cách, KHÔNG dùng tight_layout
fig.subplots_adjust(
    top=0.72,
    bottom=0.36,
    left=0.15,
    right=0.97
)

plt.savefig(
    "overlap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()