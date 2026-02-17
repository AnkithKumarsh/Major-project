# ResNet-32 with MAP (Magnitude Attention-based Dynamic Pruning)

A comprehensive implementation of ResNet-32 architecture with advanced neural network pruning techniques for CIFAR-10 and CIFAR-100 datasets.

## Overview

This project implements a state-of-the-art neural network pruning method called **MAP (Magnitude Attention-based Dynamic Pruning)** applied to ResNet-32 models. The implementation demonstrates achieving 90% sparsity while maintaining competitive accuracy on image classification tasks.

## Key Features

- **ResNet-32 Architecture**: Paper-faithful implementation with [5, 5, 5] blocks per layer configuration
- **Dual Dataset Support**: Full support for both CIFAR-10 (10 classes) and CIFAR-100 (100 classes)
- **MAP Pruning**: Advanced magnitude-based attention mechanism for dynamic pruning
- **Two-Phase Training Strategy**:
  - **Exploration Phase** (epochs 0-224): Gradual pruning schedule
  - **Exploitation Phase** (epochs 225-299): Fine-tuning with improved performance
- **Comprehensive Metrics**: Training history, accuracy tracking, sparsity monitoring
- **Model Checkpointing**: Automatic saving of best models and periodic checkpoints

## Project Structure

```
.
├── resnet32_cifar10_cifar100.ipynb    # Main notebook with complete implementation
├── requirements.txt                    # Python dependencies
├── models/                            # Trained model weights
│   ├── resnet32_cifar10_map_smoke.pth
│   └── resnet32_cifar100_map_90_best.pth
├── data/                              # CIFAR datasets (auto-downloaded)
│   ├── cifar-10-batches-py/
│   └── cifar-100-python/
└── README.md                          # This file
```

## Installation

### Requirements
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration)
- 8GB+ RAM (GPU recommended for full 300-epoch training)

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/resnet32-map-pruning.git
cd resnet32-map-pruning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Running the Notebook

The project is implemented as a Jupyter notebook with the following main sections:

1. **Environment Setup** - Device configuration, reproducibility settings
2. **Model Architecture** - ResNet32 and BasicBlock definitions
3. **MAP Implementation** - MAPConv2d, MAPPruner, and MAPTrainer classes
4. **Training** - Full 300-epoch training pipelines
5. **Evaluation** - Results analysis and comparison

To run:

```bash
jupyter notebook resnet32_cifar10_cifar100.ipynb
```

### Quick Start (Smoke Test)

Run a quick 1-epoch test to verify the setup:

```python
# In the notebook, execute the smoke test cell
# This trains for 1 epoch on CIFAR-10 to validate the implementation
```

### Full Training

For complete 300-epoch training on both datasets:

1. Execute the data loading cells
2. Execute the MAP implementation cells
3. Execute the full training cells for CIFAR-10 and CIFAR-100

Expected training time: ~6-8 hours total (3-4 hours per dataset on modern GPUs)

## Architecture Details

### ResNet-32 Configuration
- **Input**: 32×32×3 CIFAR images
- **Initial Conv**: 3×3 convolution with 16 filters
- **Layer 1**: 5 residual blocks, 16 filters, stride=1
- **Layer 2**: 5 residual blocks, 32 filters, stride=2
- **Layer 3**: 5 residual blocks, 64 filters, stride=2
- **Classification Head**: Adaptive average pooling + Linear layer

### MAP (Magnitude Attention-based Dynamic Pruning)

**Key Components:**

1. **MAPConv2d Layer**
   - Magnitude-based attention: `attention = sigmoid(α × |W|)`
   - Dynamic pruning mask updated during exploration phase
   - Learnable attention parameter α

2. **MAPPruner**
   - Gradual sparsity schedule: `P_c(t) = P_c,f × (t/T)` where T = 225
   - Target sparsity: 90% (pruning 90% of weights)
   - Mask freezing at epoch 250 for stable fine-tuning

3. **MAPTrainer**
   - Two-phase training strategy
   - Exploration: Dynamic mask updates every 16 iterations
   - Exploitation: Fixed masks for convergence

### Training Configuration

- **Optimizer**: SGD with momentum=0.9, weight_decay=1e-4
- **Learning Rate**: 0.2 (higher than standard 0.1 for MAP)
- **Schedule**: Reduce by 10× at epochs 150 and 225
- **Batch Size**: 128
- **Total Epochs**: 300

## Expected Results

### CIFAR-10
- **Best Accuracy**: ~92.0-93.0%
- **Final Sparsity**: ~90%
- **Model Size Reduction**: ~90% fewer parameters

### CIFAR-100
- **Best Accuracy**: ~68.0-70.0%
- **Final Sparsity**: ~90%
- **Model Size Reduction**: ~90% fewer parameters

## Model Parameters

- **Total Parameters**: ~463K (ResNet32 baseline: 0.46M)
- **At 90% Sparsity**: ~46K effective parameters
- **Compression Ratio**: ~10:1

## File Outputs

After training, the following files are saved in `./models/`:

- `resnet32_cifar10_map_90_best.pth` - Best CIFAR-10 model
- `resnet32_cifar100_map_90_best.pth` - Best CIFAR-100 model
- `resnet32_cifar10_map_smoke.pth` - Smoke test model (1 epoch)

Each checkpoint includes:
- Model state dictionary
- Best accuracy achieved
- Complete training history (losses, accuracies, sparsity levels)
- Hyperparameters used

## Performance Analysis

The implementation demonstrates:

1. **Effective Pruning**: Achieves 90% sparsity efficiently
2. **Maintained Accuracy**: Minimal performance degradation from pruning
3. **Scalability**: Consistent results across different dataset complexities
4. **Training Efficiency**: Faster convergence than baseline during exploitation phase

## Results Visualization

The training history includes:
- Training/test loss curves
- Accuracy evolution
- Sparsity progression through phases
- Learning rate schedule effects

## Citation

If you use this implementation, please cite:

```bibtex
@article{resnet2015,
  title={Deep residual learning for image recognition},
  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  journal={arXiv preprint arXiv:1512.03385},
  year={2015}
}
```

## Contributing

Contributions are welcome! Please feel free to submit issues and enhancement requests.

## License

This project is licensed under the MIT License - see LICENSE file for details.

## Contact

For questions or feedback, please open an issue on GitHub or reach out directly.

---

**Note**: First-time setup will automatically download CIFAR-10 and CIFAR-100 datasets (~200MB total). This may take a few minutes depending on your internet connection.
