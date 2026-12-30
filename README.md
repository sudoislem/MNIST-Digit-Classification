# MNIST Digit Classification

An interactive desktop application built with **PyTorch** and **Tkinter** that recognizes handwritten digits (`0–9`) in real time using a Convolutional Neural Network (CNN).

## Preview

![Preview](preview/preview.png)

## After drawing a digit and clicking on Predict

![Prediction Preview](preview/previewPrediction.png)

## Features

- **Interactive Drawing Canvas:** Draw digits directly on a `280×280` canvas using your mouse.
- **Automatic Training & Model Persistence:** Automatically downloads the MNIST dataset, trains the CNN for 3 epochs on first run, and saves weights to `mnist_cnn.pth` for instant loading on future runs.
- **Smart Preprocessing:** Automatically crops the drawn digit, pads it to a square aspect ratio with a border, resizes to `28×28`, and normalizes using MNIST statistics.
- **GPU Acceleration:** Automatically uses CUDA if available, otherwise falls back to CPU.
- **Confidence Display:** Shows both the predicted digit and the model's confidence percentage.

## Model Architecture

The `DigitCNN` model consists of:

1. **Convolutional Block 1:** `Conv2d(1 → 32, 3×3, padding=1)` → `ReLU` → `MaxPool2d(2×2)`
2. **Convolutional Block 2:** `Conv2d(32 → 64, 3×3, padding=1)` → `ReLU` → `MaxPool2d(2×2)`
3. **Classifier Head:** `Flatten` → `Linear(64 × 7 × 7 → 128)` → `ReLU` → `Dropout(0.25)` → `Linear(128 → 10)`

- **Optimizer:** Adam (`lr=0.001`)
- **Loss Function:** Cross-Entropy Loss
- **Epochs:** 3 (batch size `64`)

## Requirements

- Python 3.8+
- `torch`
- `torchvision`
- `pillow`
- `tkinter` (usually included with Python)

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/mnist-digit-recognizer.git
   cd mnist-digit-recognizer
   ```

2. **Install dependencies:**
   ```bash
   pip install torch torchvision pillow
   ```

> **Note (Linux users):** If `tkinter` is not installed, run:
> ```bash
> sudo apt-get install python3-tk
> ```

## Usage

Run the script:

```bash
python app.py
```

*(Replace `app.py` with the actual filename of your Python script.)*

- **First run:** Downloads the MNIST dataset to `./data`, trains the model, and saves it as `mnist_cnn.pth`.
- **Subsequent runs:** Loads `mnist_cnn.pth` directly and opens the GUI.
- **Draw** a digit (`0–9`) on the black canvas, click **Predict** to see the result, or **Clear** to reset.

## Project Structure

```text
.
├── app.py             # Main application (CNN model, training loop, Tkinter GUI)
├── mnist_cnn.pth      # Saved model weights (generated after first run)
├── data/              # MNIST dataset directory (downloaded on first run)
└── README.md
```

## License

This project is open source and available under the [MIT License](LICENSE).
