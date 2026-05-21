"""
Image Similarity Web App
========================
A Flask web application that lets users upload two images, compares them
using Structural Similarity Index (SSIM), and displays annotated results
including difference heatmaps, cleaned binary views, and a similarity score.

Usage:
    python app.py
    # Then open http://127.0.0.1:5000 in your browser.
"""

import base64
import cv2
import numpy as np
from flask import Flask, request, render_template
from skimage.metrics import structural_similarity as compare_ssim

app = Flask(__name__)

# Maximum pixel count before down-scaling (Full HD)
MAX_PIXELS = 1920 * 1080


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def constrain_size(img):
    """Down-scale an image if it exceeds MAX_PIXELS while keeping aspect ratio."""
    h, w = img.shape[:2]
    if h * w > MAX_PIXELS:
        scale = np.sqrt(MAX_PIXELS / (h * w))
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img


def encode_image(img):
    """Encode a BGR image to a Base64 PNG data string for embedding in HTML."""
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")


# ---------------------------------------------------------------------------
#  Comparison engine
# ---------------------------------------------------------------------------

def run_comparison(img1, img2):
    """
    Execute the full SSIM pipeline:
    1. Constrain dimensions.
    2. Resize img2 to match img1 if shapes differ.
    3. Compute SSIM and extract difference regions.
    4. Return a dict of Base64-encoded result images and the score.
    """
    img1 = constrain_size(img1)
    img2 = constrain_size(img2)

    # Match dimensions
    if img1.shape[:2] != img2.shape[:2]:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), interpolation=cv2.INTER_AREA)

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # SSIM
    score, diff = compare_ssim(gray1, gray2, full=True)
    diff_uint8 = (diff * 255).astype("uint8")

    # Binary cleaning
    _, thresh1 = cv2.threshold(gray1, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, thresh2 = cv2.threshold(gray2, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean1 = cv2.morphologyEx(thresh1, cv2.MORPH_OPEN, kernel)
    clean2 = cv2.morphologyEx(thresh2, cv2.MORPH_OPEN, kernel)

    # Contour-based difference overlay
    _, diff_thresh = cv2.threshold(diff_uint8, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(diff_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated1 = img1.copy()
    annotated2 = img2.copy()
    filled = img2.copy()

    for c in contours:
        if cv2.contourArea(c) > 100:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(annotated1, (x, y), (x + w, y + h), (36, 255, 12), 2)
            cv2.rectangle(annotated2, (x, y), (x + w, y + h), (36, 255, 12), 2)
            cv2.drawContours(filled, [c], 0, (0, 255, 0), -1)

    # Heatmap
    heatmap = cv2.applyColorMap(diff_uint8, cv2.COLORMAP_JET)

    return {
        "score": f"{score * 100:.2f}",
        "score_raw": score * 100,
        "img1": encode_image(annotated1),
        "img2": encode_image(annotated2),
        "clean1": encode_image(clean1),
        "clean2": encode_image(clean2),
        "diff": encode_image(diff_uint8),
        "heatmap": encode_image(heatmap),
        "filled": encode_image(filled),
    }


# ---------------------------------------------------------------------------
#  Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compare", methods=["POST"])
def compare():
    try:
        if "image1" not in request.files or "image2" not in request.files:
            return render_template("index.html", error="Please upload both images.")

        f1, f2 = request.files["image1"], request.files["image2"]
        if f1.filename == "" or f2.filename == "":
            return render_template("index.html", error="Please select both images.")

        img1 = cv2.imdecode(np.frombuffer(f1.read(), np.uint8), cv2.IMREAD_COLOR)
        img2 = cv2.imdecode(np.frombuffer(f2.read(), np.uint8), cv2.IMREAD_COLOR)

        if img1 is None or img2 is None:
            return render_template("index.html", error="One or both files are not valid images.")

        results = run_comparison(img1, img2)
        return render_template("index.html", results=results)

    except Exception as e:
        return render_template("index.html", error=f"Processing error: {e}")


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("  Image Similarity Web App — http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True, host="0.0.0.0", port=5000)
