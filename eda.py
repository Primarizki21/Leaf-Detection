import os
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from PIL import Image

# ── CONFIG ──────────────────────────────────────────────────────────────────
DATASET_ROOT   = "./dataset_plantvillage"   # sesuaikan dengan path kamu
SPLIT_DIR      = os.path.join(DATASET_ROOT, "splits")
RAW_DATA_DIR   = os.path.join(DATASET_ROOT, "raw", "segmented")
TRAIN_TXT      = os.path.join(SPLIT_DIR, "segmented_train.txt")
TEST_TXT       = os.path.join(SPLIT_DIR, "segmented_test.txt")

# Tanaman yang relevan di Indonesia (bisa ditambah/kurangi)
INDONESIA_RELEVANT_CROPS = {
    "Tomato", "Corn_(maize)", "Potato", "Pepper,_bell",
    "Apple", "Grape", "Strawberry", "Peach", "Squash", "Soybean"
}
# ─────────────────────────────────────────────────────────────────────────────


def parse_split_file(txt_path):
    """Baca .txt dan kembalikan list of dict dengan info tiap gambar."""
    records = []
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("/")
            # format: raw/segmented/<Class>/<filename>
            if len(parts) < 4:
                continue
            class_name = parts[2]
            sub = class_name.split("___")
            crop    = sub[0] if len(sub) > 0 else "unknown"
            disease = sub[1] if len(sub) > 1 else "unknown"
            records.append({
                "path"      : line,
                "class_name": class_name,
                "crop"      : crop,
                "disease"   : disease,
                "is_healthy": disease.lower() == "healthy",
            })
    return pd.DataFrame(records)


def load_full_df():
    df_train = parse_split_file(TRAIN_TXT)
    df_test  = parse_split_file(TEST_TXT)
    df_train["split"] = "train"
    df_test["split"]  = "test"
    df = pd.concat([df_train, df_test], ignore_index=True)
    df["is_relevant"] = df["crop"].isin(INDONESIA_RELEVANT_CROPS)
    return df


# ── PLOT 1 : Jumlah gambar per kelas (semua 38 kelas) ───────────────────────
def plot_class_distribution(df):
    counts = df["class_name"].value_counts().sort_values(ascending=True)
    colors = ["#2ecc71" if "healthy" in c.lower() else "#e74c3c" for c in counts.index]

    fig, ax = plt.subplots(figsize=(12, 14))
    bars = ax.barh(counts.index, counts.values, color=colors)
    ax.set_xlabel("Jumlah Gambar", fontsize=12)
    ax.set_title("Distribusi Gambar per Kelas (PlantVillage Segmented)", fontsize=14, fontweight="bold")
    ax.bar_label(bars, padding=3, fontsize=8)

    patch_h = mpatches.Patch(color="#2ecc71", label="Healthy")
    patch_d = mpatches.Patch(color="#e74c3c", label="Diseased")
    ax.legend(handles=[patch_h, patch_d], loc="lower right")

    plt.tight_layout()
    plt.savefig("eda_01_class_distribution.png", dpi=150)
    plt.show()
    print("✓ Saved: eda_01_class_distribution.png")


# ── PLOT 2 : Jumlah gambar per crop ─────────────────────────────────────────
def plot_crop_distribution(df):
    crop_counts = df.groupby(["crop", "is_healthy"]).size().unstack(fill_value=0)
    crop_counts.columns = ["Diseased", "Healthy"] if False in crop_counts.columns else crop_counts.columns
    crop_counts = crop_counts.rename(columns={True: "Healthy", False: "Diseased"})
    # pastikan kedua kolom ada
    for col in ["Healthy", "Diseased"]:
        if col not in crop_counts.columns:
            crop_counts[col] = 0
    crop_counts["Total"] = crop_counts["Healthy"] + crop_counts["Diseased"]
    crop_counts = crop_counts.sort_values("Total", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(crop_counts))
    w = 0.35
    ax.bar(x - w/2, crop_counts["Healthy"],  width=w, label="Healthy",  color="#2ecc71")
    ax.bar(x + w/2, crop_counts["Diseased"], width=w, label="Diseased", color="#e74c3c")
    ax.set_xticks(x)
    ax.set_xticklabels(crop_counts.index, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Jumlah Gambar")
    ax.set_title("Distribusi Healthy vs Diseased per Tanaman", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("eda_02_crop_distribution.png", dpi=150)
    plt.show()
    print("✓ Saved: eda_02_crop_distribution.png")


# ── PLOT 3 : Heatmap — jumlah gambar per (crop × disease) ───────────────────
def plot_crop_disease_heatmap(df):
    pivot = df.groupby(["crop", "disease"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(18, 8))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Jumlah Gambar"})
    ax.set_title("Heatmap Jumlah Gambar: Crop × Disease", fontsize=14, fontweight="bold")
    ax.set_xlabel("Disease")
    ax.set_ylabel("Crop")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig("eda_03_crop_disease_heatmap.png", dpi=150)
    plt.show()
    print("✓ Saved: eda_03_crop_disease_heatmap.png")


# ── PLOT 4 : Proporsi healthy vs diseased (pie) ──────────────────────────────
def plot_healthy_vs_diseased(df):
    counts = df["is_healthy"].value_counts()
    labels = ["Diseased", "Healthy"] if False in counts.index else ["Healthy"]
    sizes  = [counts.get(False, 0), counts.get(True, 0)]
    colors = ["#e74c3c", "#2ecc71"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Pie overall
    axes[0].pie(sizes, labels=["Diseased", "Healthy"], colors=colors,
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[0].set_title("Proporsi Keseluruhan Dataset", fontweight="bold")

    # Bar per crop
    crop_ratio = df.groupby("crop")["is_healthy"].mean().sort_values()
    bars = axes[1].barh(crop_ratio.index, crop_ratio.values,
                        color=["#2ecc71" if v > 0.3 else "#e74c3c" for v in crop_ratio.values])
    axes[1].axvline(0.5, color="gray", linestyle="--", alpha=0.7, label="50%")
    axes[1].set_xlabel("Rasio Healthy")
    axes[1].set_title("Rasio Healthy per Tanaman", fontweight="bold")
    axes[1].set_xlim(0, 1)
    axes[1].legend()

    plt.suptitle("Keseimbangan Kelas Dataset", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("eda_04_class_balance.png", dpi=150)
    plt.show()
    print("✓ Saved: eda_04_class_balance.png")


# ── PLOT 5 : Highlight tanaman relevan Indonesia ─────────────────────────────
def plot_indonesia_relevant(df):
    df_rel = df[df["is_relevant"]].copy()
    counts = df_rel.groupby(["crop", "disease"]).size().reset_index(name="count")
    counts["label"] = counts["crop"] + "\n" + counts["disease"]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["#2ecc71" if "healthy" in d.lower() else "#e74c3c"
              for d in counts["disease"]]
    bars = ax.bar(counts["label"], counts["count"], color=colors)
    ax.set_ylabel("Jumlah Gambar")
    ax.set_title("Tanaman & Penyakit Relevan untuk Indonesia", fontsize=14, fontweight="bold")
    ax.bar_label(bars, rotation=90, padding=3, fontsize=7)
    plt.xticks(rotation=45, ha="right", fontsize=7)

    patch_h = mpatches.Patch(color="#2ecc71", label="Healthy")
    patch_d = mpatches.Patch(color="#e74c3c", label="Diseased")
    ax.legend(handles=[patch_h, patch_d])
    plt.tight_layout()
    plt.savefig("eda_05_indonesia_relevant.png", dpi=150)
    plt.show()
    print("✓ Saved: eda_05_indonesia_relevant.png")


# ── PLOT 6 : Sample gambar per kelas (grid preview) ──────────────────────────
def plot_sample_images(df, n_classes=12, n_samples=3):
    """Tampilkan n_samples gambar dari n_classes kelas pertama."""
    selected_classes = df["class_name"].value_counts().head(n_classes).index.tolist()
    fig, axes = plt.subplots(n_classes, n_samples, figsize=(n_samples * 3, n_classes * 2.5))

    for row_idx, cls in enumerate(selected_classes):
        subset = df[df["class_name"] == cls].head(n_samples)
        for col_idx in range(n_samples):
            ax = axes[row_idx][col_idx]
            ax.axis("off")
            if col_idx >= len(subset):
                continue
            img_path = os.path.join(DATASET_ROOT, subset.iloc[col_idx]["path"])
            if not os.path.exists(img_path):
                ax.set_title("File\nnot found", fontsize=6)
                continue
            try:
                img = Image.open(img_path).convert("RGB")
                ax.imshow(img)
                if col_idx == 0:
                    short = cls.replace("___", "\n").replace("_", " ")
                    ax.set_ylabel(short, fontsize=6, rotation=0,
                                  labelpad=60, va="center")
            except Exception as e:
                ax.set_title(str(e)[:20], fontsize=6)

    plt.suptitle(f"Sample Gambar per Kelas ({n_classes} kelas teratas)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("eda_06_sample_images.png", dpi=120)
    plt.show()
    print("✓ Saved: eda_06_sample_images.png")


# ── SUMMARY STATISTIK ────────────────────────────────────────────────────────
def print_summary(df):
    print("=" * 55)
    print("  SUMMARY DATASET PlantVillage (segmented)")
    print("=" * 55)
    print(f"  Total gambar          : {len(df):,}")
    print(f"  Total kelas           : {df['class_name'].nunique()}")
    print(f"  Total jenis tanaman   : {df['crop'].nunique()}")
    print(f"  Total jenis penyakit  : {df['disease'].nunique()}")
    print(f"  Gambar healthy        : {df['is_healthy'].sum():,} ({df['is_healthy'].mean()*100:.1f}%)")
    print(f"  Gambar diseased       : {(~df['is_healthy']).sum():,} ({(~df['is_healthy']).mean()*100:.1f}%)")
    print(f"  Split train           : {(df['split']=='train').sum():,}")
    print(f"  Split test            : {(df['split']=='test').sum():,}")
    print("-" * 55)
    print(f"  Tanaman relevan Indo  : {df[df['is_relevant']]['crop'].nunique()}")
    print(f"  Gambar relevan Indo   : {df['is_relevant'].sum():,}")
    print("=" * 55)
    print("\nJumlah gambar per kelas (top 10):")
    print(df["class_name"].value_counts().head(10).to_string())
    print("\nJumlah gambar per kelas (bottom 10):")
    print(df["class_name"].value_counts().tail(10).to_string())


# ── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data dari split files...")
    df = load_full_df()

    print_summary(df)

    print("\nMembuat plot EDA...")
    plot_class_distribution(df)
    plot_crop_distribution(df)
    plot_crop_disease_heatmap(df)
    plot_healthy_vs_diseased(df)
    plot_indonesia_relevant(df)
    plot_sample_images(df)   # butuh akses file gambar aktual

    print("\n✓ Semua plot EDA selesai dibuat!")