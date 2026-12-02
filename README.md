Optical Quality Assessment of Smartphone Camera Lenses

This repository contains the Python and OpenCV source code for evaluating optical lens distortion, calculating the Field of View (FOV), and analyzing image resolution for 10 different smartphone models.

## Features
* **Automated Circle Detection:** Utilizes Gaussian blur, adaptive thresholding, and morphological operations to accurately detect calibration grid circles.
* **4 Reference Points Extraction:** Automatically locates the array center and 4 corner points using Euclidean distance and angle tolerance.
* **Distortion Calculation (D):** Calculates the percentage of radial and tangential distortion based on the deviation from ideal positions to determine lens distortion type (Barrel, Pincushion, or Tangential).
* **FOV Calculation:** Computes Horizontal, Vertical, and Diagonal Field of View based on image dimensions and lens-to-plane distance.

## Requirements
The code is written in Python (3.7+). You can install the required libraries using:
```bash
pip install opencv-python numpy matplotlib
