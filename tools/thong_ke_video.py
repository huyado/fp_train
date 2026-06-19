import pandas as pd

# =========================================
# PATH FILE CSV
# =========================================
CSV_PATH = r"D:/University/10 semester/Final project/Code/train/data/csv_dataset/train_isolated_no_cont_full_22_8.csv"

# Nếu dữ liệu quay ở 30 FPS
FPS = 30

# =========================================
# LOAD DATA
# =========================================
df = pd.read_csv(CSV_PATH, low_memory=False)

# Kiểm tra cột cần thiết
required_cols = ["video", "frame"]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(
            f"Không tìm thấy cột '{col}' trong CSV. "
            f"Các cột hiện có: {list(df.columns)}"
        )

# =========================================
# THỐNG KÊ TỪNG VIDEO
# =========================================
video_stats = (
    df.groupby("video")
    .agg(
        so_frame=("frame", "count"),
        frame_dau=("frame", "min"),
        frame_cuoi=("frame", "max"),
        so_nhan=("label", "nunique") if "label" in df.columns else ("frame", "count")
    )
    .reset_index()
)

# Thời lượng video theo FPS
video_stats["thoi_luong_giay"] = video_stats["so_frame"] / FPS
video_stats["thoi_luong_phut"] = video_stats["thoi_luong_giay"] / 60

# Làm tròn cho dễ nhìn
video_stats["thoi_luong_giay"] = video_stats["thoi_luong_giay"].round(2)
video_stats["thoi_luong_phut"] = video_stats["thoi_luong_phut"].round(2)

# Nếu có cột label thì lấy danh sách nhãn trong từng video
if "label" in df.columns:
    labels_per_video = (
        df.groupby("video")["label"]
        .apply(lambda x: ", ".join(map(str, sorted(x.dropna().unique()))))
        .reset_index(name="cac_nhan")
    )

    video_stats = video_stats.merge(
        labels_per_video,
        on="video",
        how="left"
    )

# Sắp xếp theo tên video
video_stats = video_stats.sort_values("video").reset_index(drop=True)

# =========================================
# IN KẾT QUẢ
# =========================================
print("=" * 70)
print("THỐNG KÊ VIDEO TRONG FILE CSV")
print("=" * 70)

print(f"Tổng số frame: {len(df):,}")
print(f"Tổng số video: {df['video'].nunique()}")
print(f"Tổng thời lượng: {len(df) / FPS:.2f} giây")
print(f"Tổng thời lượng: {len(df) / FPS / 60:.2f} phút")

print("\nDanh sách video:")
print(video_stats.to_string(index=False))

# =========================================
# LƯU RA CSV
# =========================================
OUTPUT_PATH = r"D:/University/10 semester/Final project/Code/train/data/csv_dataset/thong_ke_video.csv"

video_stats.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print("\nĐã lưu bảng thống kê tại:")
print(OUTPUT_PATH)