# 🔍 Image Similarity Suite

A professional **Image Similarity & Difference Detection** toolkit powered by the **Structural Similarity Index (SSIM)** algorithm. Ships with two interfaces — a **Flask web application** with a modern dark-mode UI and a **desktop application** using Tkinter + Matplotlib.

---

## ✨ Features

| Feature | Web App | Desktop App |
|---|:---:|:---:|
| SSIM structural comparison | ✅ | ✅ |
| Automatic image resizing | ✅ | ✅ |
| Binary threshold cleaning (Otsu) | ✅ | ✅ |
| Morphological noise removal | ✅ | ✅ |
| Contour-based difference detection | ✅ | ✅ |
| Bounding box annotations | ✅ | ✅ |
| JET heatmap visualization | ✅ | — |
| Drag & drop image upload | ✅ | — |
| Real-time image preview | ✅ | — |
| Matplotlib comparison grid | — | ✅ |
| File dialog image picker | — | ✅ |

---

## 🧠 How SSIM Works

The **Structural Similarity Index Measure (SSIM)** evaluates the perceived quality difference between two images. Unlike simple pixel-by-pixel comparison (MSE), SSIM considers three components that mirror human visual perception:

```
SSIM(x, y) = [l(x,y)]^α · [c(x,y)]^β · [s(x,y)]^γ
```

Where:
- **l(x, y)** — Luminance comparison: measures brightness similarity
- **c(x, y)** — Contrast comparison: measures dynamic range similarity  
- **s(x, y)** — Structure comparison: measures structural pattern correlation

The result is a score between **-1** and **1**, where **1** means identical images.

### Processing Pipeline

```
Input Images
    │
    ▼
┌──────────────┐
│  Resize to   │  ← Normalize to smallest common dimensions
│  match dims  │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Grayscale   │  ← cv2.cvtColor(BGR → GRAY)
│  Conversion  │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  SSIM Score  │  ← scikit-image structural_similarity()
│  + Diff Map  │     Returns per-pixel difference matrix
└──────┬───────┘
       │
       ├───────────────────────┐
       ▼                       ▼
┌──────────────┐       ┌──────────────┐
│  Otsu Binary │       │   Contour    │
│  Threshold   │       │  Detection   │
└──────┬───────┘       └──────┬───────┘
       │                       │
       ▼                       ▼
┌──────────────┐       ┌──────────────┐
│ Morphological│       │  Bounding    │
│   Opening    │       │  Box Drawing │
│ (noise clean)│       │  + Fill Mask │
└──────────────┘       └──────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/BnEhab2/image-similarity-suite.git
cd image-similarity-suite

# Install dependencies
pip install -r requirements.txt
```

### Run the Web App

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser, upload two images, and click **Compare**.

### Run the Desktop App

```bash
python desktop_app.py
```

Two file dialogs will open — select the images to compare. A Matplotlib window will display the full analysis grid.

---

## 📁 Project Structure

```
image-similarity-suite/
├── app.py              # Flask web application
├── desktop_app.py      # Tkinter + Matplotlib desktop application
├── templates/
│   └── index.html      # Premium dark-mode web interface
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules
├── LICENSE             # MIT License
└── README.md           # This file
```

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Computer Vision | OpenCV 4.x |
| Similarity Metric | scikit-image SSIM |
| Web Framework | Flask 3.x |
| Desktop GUI | Tkinter + Matplotlib |
| Image Processing | NumPy, Otsu Thresholding, Morphological Ops |
| Frontend | Vanilla HTML/CSS/JS, Glassmorphism UI |

---

## 📊 Output Panels

The comparison generates **6 visual panels**:

1. **Image 1 — Annotated**: Original image with green bounding boxes around detected differences
2. **Image 2 — Annotated**: Second image with matching bounding boxes
3. **Difference Heatmap (JET)**: Color-coded heatmap showing intensity of structural differences
4. **Binary Threshold — Image 1**: Otsu-thresholded + morphologically cleaned view
5. **Binary Threshold — Image 2**: Same processing applied to the second image
6. **Highlighted Differences**: Second image with difference regions filled in green

---

## 🎯 Use Cases

- **Quality Assurance**: Compare product images for manufacturing defects
- **Document Verification**: Detect alterations in scanned documents
- **Medical Imaging**: Identify changes between sequential MRI/X-ray scans
- **Security & Surveillance**: Detect scene changes in security camera feeds
- **Design Review**: Compare design mockups against final implementations
- **Version Control**: Visually diff UI screenshots between releases

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Abdalrahman Ehab** — [GitHub](https://github.com/BnEhab2)
