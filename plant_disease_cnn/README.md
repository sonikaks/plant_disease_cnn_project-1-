# Plant Disease Detection Using CNN 🌿

A beginner-friendly deep learning project that classifies plant leaf images into disease categories using a Convolutional Neural Network (CNN). Includes a Streamlit web app.

## Features
- Image preprocessing and dataset splitting
- CNN built with TensorFlow/Keras
- Training, validation and test evaluation
- Accuracy/loss graphs
- Image prediction from the command line
- Streamlit upload-and-predict interface

## Dataset
Use the PlantVillage dataset (plant leaf images with healthy and diseased classes). Download it from a trusted dataset source such as Kaggle or the PlantVillage project page.

After downloading, arrange it like this:

```text
data/
└── raw/
    └── PlantVillage/
        ├── Tomato___Early_blight/
        │   ├── image1.jpg
        │   └── ...
        ├── Tomato___healthy/
        └── ...
```

Each class must be a folder, and each folder must contain images. Do not upload the dataset to this GitHub repository unless you have checked the dataset license and repository size limits.

## Requirements
- Python 3.10 or 3.11 recommended
- VS Code
- Git
- Internet connection for downloading the dataset and installing packages

## Setup in VS Code

### 1. Create and open the project
Download/clone this repository, open its folder in VS Code, then open Terminal.

### 2. Create virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If activation is blocked, run this once in the current PowerShell terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### 3. Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Put the dataset in the required folder
Place the downloaded class folders inside `data/raw/PlantVillage/`.

### 5. Split dataset
```bash
python split_dataset.py
```
This creates 70% training, 15% validation and 15% test images.

### 6. Train CNN
```bash
python train.py
```
The best model is saved to `models/plant_disease_cnn.keras`. Class names and training graphs are also saved.

### 7. Predict one image
```bash
python predict.py path/to/leaf_image.jpg
```

### 8. Run the web app
```bash
streamlit run app.py
```
Open the local URL shown in the terminal.

## CNN architecture
1. Input image: 128 × 128 × 3
2. Rescaling and data augmentation
3. Convolution + ReLU + MaxPooling (four feature extraction blocks)
4. Flatten
5. Dense layer (128 neurons)
6. Dropout (0.40)
7. Softmax output for the classes

## Evaluation
The model reports test accuracy and test loss. It also saves:
- `reports/accuracy.png`
- `reports/loss.png`
- `reports/test_metrics.txt`

Accuracy depends on the dataset, split, image quality and training settings. Do not claim a fixed accuracy before running your own evaluation.

## Push to GitHub

1. Create a new empty repository on GitHub (for example, `plant-disease-detection-cnn`).
2. In the project terminal:

```bash
git init
git add .
git commit -m "Initial commit: plant disease detection CNN"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/plant-disease-detection-cnn.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## Important
The dataset, trained model and generated report files are ignored by `.gitignore` to keep the repository lightweight. To let others run the app, include clear dataset instructions and either train the model themselves or share the model through a GitHub Release or Git LFS, after checking file size and licensing.

## Disclaimer
This project is for learning and demonstration. Predictions may be incorrect and should not be used as the sole basis for plant treatment decisions.
