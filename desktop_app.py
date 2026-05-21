"""
Image Similarity Desktop App
=============================
Compare two images side-by-side using Structural Similarity Index (SSIM).
Launches a Tkinter file dialog for image selection and renders a Matplotlib
comparison grid showing originals, processed views, difference heatmap,
and the computed similarity percentage.

Usage:
    python desktop_app.py
"""

import sys
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg")


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def select_images():
    """Open two file-picker dialogs and return the loaded BGR images."""
    root = tk.Tk()
    root.withdraw()

    img1_path = filedialog.askopenfilename(
        title="Select Image 1",
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp *.tiff"),
            ("All Files", "*.*"),
        ],
    )
    if not img1_path:
        messagebox.showinfo("Cancelled", "No image selected for Image 1.")
        sys.exit(0)

    img2_path = filedialog.askopenfilename(
        title="Select Image 2",
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp *.tiff"),
            ("All Files", "*.*"),
        ],
    )
    if not img2_path:
        messagebox.showinfo("Cancelled", "No image selected for Image 2.")
        sys.exit(0)

    image1 = cv2.imread(img1_path)
    image2 = cv2.imread(img2_path)

    if image1 is None:
        messagebox.showerror("Error", f"Failed to read:\n{img1_path}")
        sys.exit(1)
    if image2 is None:
        messagebox.showerror("Error", f"Failed to read:\n{img2_path}")
        sys.exit(1)

    root.destroy()
    return image1, image2


def normalize_sizes(img1, img2):
    """Resize both images to the smaller of the two dimensions."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    target_w = min(w1, w2)
    target_h = min(h1, h2)
    img1 = cv2.resize(img1, (target_w, target_h), interpolation=cv2.INTER_AREA)
    img2 = cv2.resize(img2, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return img1, img2


# ---------------------------------------------------------------------------
#  Core comparison
# ---------------------------------------------------------------------------

def compare_images(img1, img2):
    """
    Run the full SSIM comparison pipeline:
    1. Convert to grayscale.
    2. Compute SSIM score and per-pixel difference map.
    3. Threshold and clean both images (Otsu + morphological opening).
    4. Detect contour regions of difference, draw bounding boxes.
    5. Return all visual artifacts and the similarity percentage.
    """
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # ---- SSIM ----
    score, diff = ssim(gray1, gray2, full=True)
    similarity_pct = round(score * 100, 2)

    # ---- Binary threshold + morphological cleaning ----
    _, thresh1 = cv2.threshold(gray1, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, thresh2 = cv2.threshold(gray2, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean1 = cv2.morphologyEx(thresh1, cv2.MORPH_OPEN, kernel)
    clean2 = cv2.morphologyEx(thresh2, cv2.MORPH_OPEN, kernel)

    # ---- Difference highlighting ----
    diff_uint8 = (diff * 255).astype("uint8")
    _, diff_thresh = cv2.threshold(
        diff_uint8, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        diff_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    annotated1 = img1.copy()
    annotated2 = img2.copy()
    mask = np.zeros(img1.shape, dtype="uint8")
    filled = img2.copy()

    for c in contours:
        if cv2.contourArea(c) > 100:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(annotated1, (x, y), (x + w, y + h), (36, 255, 12), 2)
            cv2.rectangle(annotated2, (x, y), (x + w, y + h), (36, 255, 12), 2)
            cv2.drawContours(mask, [c], 0, (0, 255, 0), -1)
            cv2.drawContours(filled, [c], 0, (0, 255, 0), -1)

    return {
        "similarity": similarity_pct,
        "annotated1": annotated1,
        "annotated2": annotated2,
        "diff_map": diff,
        "clean1": clean1,
        "clean2": clean2,
        "mask": mask,
        "filled": filled,
    }


# ---------------------------------------------------------------------------
#  Visualization
# ---------------------------------------------------------------------------

def render_results(results):
    """Display a professional 2×3 Matplotlib grid with all comparison views."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle(
        f"Image Similarity Analysis  —  SSIM Score: {results['similarity']}%",
        fontsize=16,
        fontweight="bold",
        color="#e0e0e0",
        y=0.97,
    )

    panels = [
        (axes[0, 0], cv2.cvtColor(results["annotated1"], cv2.COLOR_BGR2RGB), "Image 1 (Annotated)"),
        (axes[0, 1], cv2.cvtColor(results["annotated2"], cv2.COLOR_BGR2RGB), "Image 2 (Annotated)"),
        (axes[0, 2], results["diff_map"], "SSIM Difference Map"),
        (axes[1, 0], results["clean1"], "Cleaned Binary — Image 1"),
        (axes[1, 1], results["clean2"], "Cleaned Binary — Image 2"),
        (axes[1, 2], cv2.cvtColor(results["filled"], cv2.COLOR_BGR2RGB), "Highlighted Differences"),
    ]

    for ax, data, title in panels:
        ax.set_facecolor("#16213e")
        if data.ndim == 2:
            ax.imshow(data, cmap="gray")
        else:
            ax.imshow(data)
        ax.set_title(title, fontsize=11, color="#e0e0e0", pad=8)
        ax.axis("off")

    # Score badge
    score = results["similarity"]
    badge_color = "#00e676" if score >= 80 else "#ffab00" if score >= 50 else "#ff1744"
    fig.text(
        0.5, 0.02,
        f"Similarity: {score}%",
        ha="center",
        fontsize=14,
        fontweight="bold",
        color=badge_color,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#0f3460", edgecolor=badge_color, linewidth=2),
    )

    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    plt.show()


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 55)
    print("  Image Similarity Desktop App  (SSIM Comparison)")
    print("=" * 55)

    image1, image2 = select_images()
    image1, image2 = normalize_sizes(image1, image2)

    print("Analyzing images...")
    results = compare_images(image1, image2)

    print(f"Similarity Score: {results['similarity']}%")
    render_results(results)
    print("Done.")


if __name__ == "__main__":
    main()
