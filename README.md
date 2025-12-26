# AFNO: Adaptive Fourier Neural Operator for Weather Forecasting

🌤️ **Transformer-based weather prediction using Fourier Neural Operators and adaptive token mixing**

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

## 🎯 Project Overview

This project implements the **Adaptive Fourier Neural Operator (AFNO)** architecture for global weather forecasting, serving as a strong transformer-based baseline for atmospheric prediction tasks.

AFNO applies Vision Transformer principles to weather forecasting, using Fourier transforms for efficient token mixing in the frequency domain.

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| **Validation MSE** | 0.08504 |
| **Parameters** | 55.8M |
| **GPU Memory** | 8GB |
| **Training Time** | 4.2 hours |
| **Optimizer** | AdamW |

## 📈 Visualizations

### Training Convergence
![Training Curves](results/1_training_curves.png)

### Performance Comparison
![Performance Metrics](results/2_performance_comparison.png)

## 🔬 Technical Details

### Architecture
- **Model Type**: Vision Transformer with Fourier Neural Operators
- **Patch Size**: 8×8
- **Embedding Dimension**: 768
- **Number of Layers**: 12
- **Attention Heads**: 12
- **MLP Ratio**: 4
- **Total Parameters**: 55.8M

### Training Configuration
- **Optimizer**: AdamW (weight decay: 0.01)
- **Learning Rate**: 0.00005
- **Gradient Clipping**: 0.5
- **Precision**: FP16 mixed precision
- **Batch Size**: 1 (gradient accumulation used)
- **Epochs**: ~50 (72,000 iterations)

### Dataset
- **Source**: ERA5 Reanalysis (ECMWF)
- **Training Year**: 2018 (1,456 samples)
- **Validation**: 3 samples from 2018
- **Variables**: 20 atmospheric variables
  - Surface (4): 2m temperature, 10m u/v wind, mean sea level pressure
  - Pressure levels (16): geopotential, temperature, u/v wind at 1000, 850, 500, 250 hPa
- **Resolution**: 180×360 (1° × 1° grid)
- **Temporal Resolution**: 6-hourly

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/UmarFarooqkadri/afno-adamw-weather-forecasting.git
cd afno-adamw-weather-forecasting

# Create conda environment
conda create -n afno python=3.10
conda activate afno

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
cd src
python train.py --config ../configs/config_20var.yaml
```

## 📁 Project Structure

```
afno-adamw-weather-forecasting/
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── LICENSE                         # Apache 2.0 License
├── src/
│   └── train.py                   # Training script
├── configs/
│   └── config_20var.yaml          # Model configuration
├── scripts/
│   └── create_visualizations.py   # Visualization tools
├── results/
│   ├── 1_training_curves.png
│   ├── 2_performance_comparison.png
│   └── ...
└── docs/
    └── afno_results.md            # Detailed results
```

## 🎯 Key Features

### Fourier Neural Operators
- Efficient global token mixing in frequency domain
- Learns weather patterns through Fourier transforms
- Adaptive mixing based on spatial frequencies

### Transformer Architecture
- Self-attention mechanisms for capturing atmospheric dependencies
- Patch-based processing for computational efficiency
- Hierarchical feature learning

### Production-Ready
- Robust training on single GPU
- Well-documented configuration
- Reproducible results

## 📊 Detailed Results

### Training Stability
- Smooth convergence over 72,000 iterations
- Consistent validation performance
- No significant overfitting observed

### Computational Requirements
- **GPU**: NVIDIA RTX 3060 (12GB)
- **Training Time**: 4.2 hours
- **Peak Memory**: 8GB

See [docs/afno_results.md](docs/afno_results.md) for complete analysis.

## 🔧 Implementation Details

### Framework & Libraries
- **Deep Learning**: PyTorch 2.5.0
- **Vision Models**: timm (PyTorch Image Models)
- **Physics Modeling**: NVIDIA PhysicsNeMo
- **Data Processing**: xarray, h5py, numpy

### Optimizer Configuration
```yaml
optimizer: AdamW
learning_rate: 0.00005
weight_decay: 0.01
gradient_clipping: 0.5
```

## 🎓 Research Context

This project compares deep learning architectures for weather forecasting.

### Companion Projects
- [AFNO Optimized (Adam)](https://github.com/UmarFarooqkadri/afno-adam-weather-prediction) - Optimizer comparison study
- [GraphCast Weather Forecasting](https://github.com/UmarFarooqkadri/graphcast-weather-forecasting) - Graph neural network approach ⭐ **Best performer**

### Comparative Results
| Model | MSE | Parameters | Improvement |
|-------|-----|-----------|-------------|
| AFNO + AdamW (This work) | 0.08504 | 55.8M | Baseline |
| AFNO + Adam | 0.07931 | 55.8M | +7.2% |
| **GraphCast** | **0.0376** | **5.2M** | **+55.8%** |

## 📄 Citation

```bibtex
@misc{kadri2025afnoadamw,
  title={AFNO: Adaptive Fourier Neural Operator for Weather Forecasting},
  author={Farooq Kadri},
  year={2025}
}
```

### Original AFNO Paper
```bibtex
@article{guibas2021adaptive,
  title={Adaptive Fourier Neural Operators: Efficient Token Mixers for Transformers},
  author={Guibas, John and Mardani, Morteza and Li, Zongyi and Tao, Andrew and Anandkumar, Anima and Catanzaro, Bryan},
  journal={arXiv preprint arXiv:2111.13587},
  year={2021}
}
```

## 🙏 Acknowledgments

- Based on AFNO architecture (Guibas et al., 2021)
- Built using NVIDIA PhysicsNeMo framework
- ERA5 data from ECMWF Copernicus Climate Data Store
- Trained on NVIDIA RTX 3060 GPU

## 📝 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions or collaboration:
- **LinkedIn**: [Umar Farooq Kadri](https://www.linkedin.com/in/umar-farooq-kadri/)
- **GitHub**: [@UmarFarooqkadri](https://github.com/UmarFarooqkadri)

---

⭐ **Star this repository if you find it useful!**
