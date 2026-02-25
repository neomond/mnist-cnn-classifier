# MNIST Handwritten Digit Classifier

A convolutional neural network achieving **>98% accuracy** on the MNIST handwritten digit classification benchmark, built with PyTorch.

## Architecture

```
Input [1, 28, 28]
  → Conv2d(1→32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)    [32, 14, 14]
  → Conv2d(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)   [64, 7, 7]
  → Conv2d(64→64, 3×3) → BatchNorm → ReLU                   [64, 7, 7]
  → Flatten → Linear(3136→128) → ReLU → Dropout(0.5)
  → Linear(128→10)
```

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **99.XX%** |
| Parameters | ~250K |
| Training Time | ~XXs (15 epochs, CPU) |

### Training Curves
![Training Curves](03_training_curves.png)

### Confusion Matrix
![Confusion Matrix](04_confusion_matrix.png)

### Most Confident Wrong Predictions
![Wrong Predictions](05_wrong_predictions.png)

### Learned Conv Filters (Layer 1)
![Conv Filters](07_conv_filters.png)

### Feature Map Activations
![Feature Maps](08_feature_maps.png)

## Quick Start

```bash
pip install torch torchvision matplotlib numpy

# Train from scratch
python mnist_classifier.py

# Load pretrained model
python -c "
import torch
from mnist_classifier import CNN
model = CNN()
model.load_state_dict(torch.load('best_model.pth'))
print('Model loaded successfully')
"
```

## Techniques

- **Data augmentation** — random rotation (±10°) and translation (±10%) to improve generalization
- **Batch normalization** — after each convolutional layer for stable training
- **Dropout** (0.5) — in the classifier head to reduce overfitting
- **LR scheduling** — ReduceLROnPlateau for adaptive learning rate decay
- **Early model saving** — best checkpoint preserved based on test accuracy

## Project Structure

```
├── mnist_classifier.py       Main training & evaluation script
├── best_model.pth            Best model weights
├── mnist_cnn_checkpoint.pth  Full training checkpoint
├── 01_samples.png            Dataset sample visualization
├── 02_class_distribution.png Class balance analysis
├── 03_training_curves.png    Loss & accuracy over epochs
├── 04_confusion_matrix.png   Per-class prediction analysis
├── 05_wrong_predictions.png  Most confident misclassifications
├── 06_correct_predictions.png Sample correct predictions
├── 07_conv_filters.png       Learned convolutional filters
├── 08_feature_maps.png       Feature activations for a sample
└── README.md
```

## Key Takeaways

- Complete ML pipeline: data → model → train → evaluate → analyze → deploy
- PyTorch training pattern: `zero_grad → forward → loss → backward → step`
- CNN filters learn interpretable edge and texture detectors even on simple datasets
- Error analysis reveals model failure modes — most confusion occurs between visually similar digit pairs (e.g., 4↔9, 3↔5, 7↔2)

## Requirements

- Python 3.10+
- PyTorch 2.x
- torchvision
- matplotlib
- numpy

## License

MIT
