# 🎨 PrismaManga - Local Web App

A powerful, local web application for colorizing manga and black & white images using deep learning. Now featuring **Smart Auto-Color** with Anime Face Detection and **Magic Wand** hints for precise control.

> ⚠️ **Test Version Notice:** Currently, only the **Auto Coloring** mode is fully functional. Advanced features like **Hint Color** and **Click-to-Color** (Magic Wand) are under development and not yet working in this release.

## ✨ Features

*   **Smart Auto-Color:** Automatically detects anime faces, hair, and clothes to apply consistent color hints across pages.
*   **Manga V2 Model:** Uses the state-of-the-art `manga-colorization-v2` model (PyTorch) for high-quality results.
*   **Magic Wand Hints:** Click to colorize entire segments (hair, clothes) instantly. The algorithm respects manga lines!
*   **CPU Optimized:** Runs efficiently on standard CPUs thanks to lightweight detection models.
*   **Local & Private:** All processing happens on your machine. No data is uploaded to the cloud.

## 🖼️ Before & After

| Original (B&W) | Colorized (Auto) |
| :---: | :---: |
| ![Before 1](assets/before1.jpg) | ![After 1](assets/after1.png) |
| ![Before 2](assets/before2.png) | ![After 2](assets/after2.png) |


## 🚀 Getting Started

### Minimum Requirements
*   **OS:** Windows 10/11 (Tested), Linux, or macOS.
*   **CPU:** Modern Quad-Core CPU (Intel i5/Ryzen 5 or better recommended).
*   **RAM:** 8GB minimum (16GB recommended).
*   **GPU:** Optional but recommended (NVIDIA GTX 1060+ for faster processing).
*   **Python:** Python 3.8 or higher.

### Installation

1.  **Clone or Download** this repository.
2.  **Run the Installer:**
    Double-click `run.bat`.
    
    This script will automatically:
    *   Create a virtual environment.
    *   Install all necessary dependencies (`torch`, `opencv`, `fastapi`, etc.).
    *   Download the required lightweight models.
    *   Launch the application.

### 📥 Manual Model Setup (Required for V2 Model)

Because the model weights are too large for GitHub, you must download them manually to use the high-quality **Manga V2** mode.

1.  **Download Generator:** [generator.zip](https://drive.google.com/file/d/1qmxUEKADkEM4iYLp1fpPLLKnfZ6tcF-t/view?usp=sharing)
2.  **Download Extractor:** [extractor.pth](https://drive.google.com/file/d/161oyQcYpdkVdw8gKz_MA8RD-Wtg9XDp3/view?usp=sharing)
3.  **Place files in:** `vendor/manga_colorization_v2/networks/`

*Note: If these files are missing, the app may fail to load the V2 model.*

### Usage

1.  **Open the App:** The browser should open automatically to `http://localhost:8000`.
2.  **Upload Image:** Click "Upload Image" to select a manga page.
3.  **Auto-Color:** The app will automatically detect faces and apply base colors.
4.  **Refine:**
    *   Select a color from the palette.
    *   Click on the image to apply a "Smart Hint".
    *   The AI will re-colorize the image respecting your hint.
5.  **Save:** Right-click the image to save your result.

## 🧠 Models & Credits

This project stands on the shoulders of giants. Huge thanks to the authors of the following models and libraries:

*   **Manga Colorization V2:** [qweasdd/manga-colorization-v2](https://github.com/qweasdd/manga-colorization-v2) - The core generative model for amazing manga colorization.
*   **Colorful Image Colorization:** [richzhang/colorization](https://github.com/richzhang/colorization) - The foundational work on deep colorization.
*   **Anime Face Cascade:** [nagadomi/lbpcascade_animeface](https://github.com/nagadomi/lbpcascade_animeface) - Extremely fast and lightweight anime face detection.
*   **Anime Segmentation:** Inspired by [skytnt/anime-segmentation](https://github.com/skytnt/anime-segmentation) for semantic understanding.

## 📂 Project Structure

```text
MangaColorizer/
├── app/                        # Main Application Source Code
│   ├── main.py                 # Backend Server (FastAPI)
│   ├── core/                   # AI Engine & Logic
│   └── static/                 # Frontend (HTML/JS/CSS)
├── weights/                    # AI Model Weights
├── vendor/                     # External Libraries
├── scripts/                    # Utility Scripts
├── assets/                     # Images for Readme
├── requirements.txt            # Python Dependencies
└── run.bat                     # One-click Start Script
```

---
*Created for the Manga Colorization Community.*
