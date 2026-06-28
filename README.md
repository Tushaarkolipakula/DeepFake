# Deepfake Image Classification System

## Description
The Deepfake Image Classification System is a Python-based deep learning project for detecting deepfake images. It uses a Vision Transformer (ViT) model, PyTorch, and Huggingface Transformers for robust image classification. The system provides end-to-end workflows for model training, batch inference, and single-image testing, alongside detailed result analysis and easy configuration.

## Features Implemented

- **Model Training**
  - Train a ViT-based image classifier on user-specified datasets
  - Early stopping, progressive backbone unfreezing, advanced data augmentation
  - Automatic checkpointing and logging

- **Batch & Single Image Inference**
  - Test a directory of images with `test.py`
  - Predict for a single image with `test_single_image.py`
  - Outputs predictions in JSON format

- **Result Analysis**
  - Detailed per-class accuracy, classification report, and calibration metrics
  - Visualization of calibration curves and reliability scores

### Prerequisite Software
- Python 3.8 or higher

### Required Libraries
- torch
- torchvision
- transformers
- scikit-learn
- tqdm
- pillow
- psutil
- numpy
- matplotlib



### Project Folder Structure

train/
real/
image1.jpg
...
fake/
image2.jpg
...
test/
image3.jpg
...


### Configuration Files
- `config.json`: Model architecture and label mappings
- `preprocessor_config.json`: Preprocessing parameters (resize, normalize, etc.)

## Usage

### Model Training
Run the training script to train your classifier:

### Configuration Files
- `config.json`: Model architecture and label mappings
- `preprocessor_config.json`: Preprocessing parameters (resize, normalize, etc.)

## Usage

### Model Training
Run the training script to train your classifier:

- Edit configuration files or script arguments to adjust epochs, batch size, learning rate, etc.

### Batch Inference
Test several images at once:

- Outputs predictions for all images in the `test/` directory.
- Supports quantization and TorchScript for efficient deployment.

### Single Image Inference
Test a single image and get results immediately:

- Outputs the class label (real/fake) and confidence score.

## Supported Operating Systems
- Windows
- Mac
- Linux

## Classes and Modules

### Training Pipeline (`train.py`)
**Purpose:**  
Handles data loading and augmentation, model training, validation, checkpointing, and reliability analysis.

**Key Functionalities:**  
- Loads images and labels from folders
- Trains and validates Vision Transformer model
- Saves best checkpoint and logs metrics
- Analyzes calibration and accuracy

### Batch Inference (`test.py`)
**Purpose:**  
Runs the trained model on an entire directory, quantizes models for CPU, exports via TorchScript, and produces predictions.

**Key Functionalities:**  
- Loads model and processor
- Applies quantization if on CPU
- Outputs predictions per image to JSON

### Single Image Inference (`test_single_image.py`)
**Purpose:**  
Loads a saved model and runs prediction on a single image, mapping outputs to human-readable labels.

### Configuration (`config.json`, `preprocessor_config.json`)
**Purpose:**  
Provides architecture, label mappings, and image preprocessing details for all pipelines.

## Pipeline Overview

This project follows a clear sequential pipeline to train, validate, and deploy a deepfake image classifier:

1. **Training (train.py)**
   - Load labeled images from a structured directory (e.g., `train/real`, `train/fake`).
   - Perform strong data augmentation during training for robust generalization.
   - Use a Vision Transformer (ViT) model pre-trained on ImageNet and fine-tune it on the dataset.
   - Employ progressive unfreezing: initially freeze the model backbone, then gradually unfreeze it.
   - Use early stopping based on validation accuracy with patience and minimal delta thresholds.
   - Save the best-performing model and processor configuration to a directory (e.g., `.deepfake_final_model`).
   - Output performance metrics including accuracy, confusion matrix, classification report, and calibration metrics.

2. **Batch Inference (test.py)**
   - Load the fine-tuned model and processor saved during training.
   - Apply optional INT8 quantization for CPU efficiency and TorchScript compilation for deployment.
   - Predict the classes (real/fake) of all images found in a `test/` directory.
   - Save prediction results to a JSON file (e.g., `predictions.json`).

3. **Single Image Inference (test_single_image.py)**
   - Load the fine-tuned model and processor.
   - Run prediction on a single specified image file.
   - Print detailed output including raw logits, probabilities, and final label (real or fake).

## Running the Pipeline

### Step 1:Installation

Install them with:
```bash
pip install torch torchvision transformers scikit-learn tqdm pillow psutil numpy matplotlib
```
Execute the program with:
```bash
python3 test.py
```
### Step 2: Batch test images

- Ensure test images are placed in the `test/` directory.
- Outputs predictions for each test image in `predictions.json`.
- Quantization and TorchScript compilation are applied automatically if running on CPU.


## License
This project can be freely used and modified for research and educational purposes.


