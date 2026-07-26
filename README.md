# Human Activity Recognition using LSTM

A deep learning project for Human Activity Recognition (HAR) using the UCI HAR Dataset and PyTorch.

## Overview

This project classifies human activities from smartphone sensor signals using a multi-layer Long Short-Term Memory (LSTM) network.

The model predicts one of six activities:

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

---

## Dataset

Dataset used:

**UCI Human Activity Recognition Using Smartphones**

- 9 inertial sensor signals
- 128 time steps per sample
- 6 activity classes
- 7352 training samples
- 2947 testing samples

Directory structure:

```
UCI-HAR Dataset/
│
├── train/
├── test/
├── activity_labels.txt
├── features.txt
└── README.txt
```

---

## Model Architecture

```
Input
↓

LSTM
- Input Size = 9
- Hidden Size = 64
- Number of Layers = 3
- Dropout = 0.3

↓

Fully Connected Layer

↓

6 Activity Classes
```

---

## Project Structure

```
project/
│
├── dataset.py        # Load dataset
├── model.py          # LSTM model
├── trainer.py        # Training loop
├── evaluate.py       # Evaluation
├── main.py           # Main script
├── best_model.pth    # Saved best model
└── README.md
```

---

## Training

Optimizer:

- Adam

Loss Function:

- CrossEntropyLoss

Learning Rate:

- 0.001

Batch Size:

- 64

Epochs:

- 25

---

## Evaluation

The project reports:

- Test Accuracy
- Classification Report
- Confusion Matrix
- Training Loss Curve
- Accuracy Curve

---

## Results

Best Test Accuracy:

```
89%
```

Example Classification Report:

```
Precision
Recall
F1-score
Accuracy
```

---

## Requirements

```bash
pip install torch torchvision
pip install pandas
pip install numpy
pip install matplotlib
pip install scikit-learn
```

---

## Run

```bash
python main.py
```

---

## Future Improvements

- Add Validation Set
- Early Stopping
- Learning Rate Scheduler
- Gradient Clipping
- Bidirectional LSTM
- Attention Mechanism
- GRU Comparison
- Hyperparameter Tuning

---

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

---

## Author

Youssef Hassan
