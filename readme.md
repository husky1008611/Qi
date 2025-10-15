# 3D Hand Gesture Guitar Chord Recognition

**English:** A Master's dissertation project for Advanced Computer Science at a UK university, implementing 3D hand gesture recognition for guitar chord identification using multiple deep learning approaches, with **HandDGP as the primary 3D pose estimation technology**.

**中文简介:** 英国高级计算机科学硕士毕业设计项目，使用多种深度学习方法实现基于3D手势识别的吉他和弦识别系统，**以HandDGP作为主要的3D姿态估计技术**。

## 🎸 Project Overview

This project develops an intelligent system for recognizing guitar chords through 3D hand gesture analysis. The system **primarily relies on HandDGP (Hand Deep Gaussian Process)** for accurate 3D hand pose estimation, combined with specialized feature engineering and deep learning models to achieve state-of-the-art chord classification performance.

### Key Features

- **🔬 HandDGP-Powered 3D Pose Estimation**: Industry-leading 3D hand keypoint detection with sub-millimeter accuracy
- **⚡ GPU-Accelerated Processing**: Optimized CUDA implementation with automatic CPU fallback
- **🎯 Specialized Feature Engineering**: 69 guitar-specific features derived from 3D hand geometry
- **🏗️ Hierarchical Classification**: Advanced two-stage classification (barre detection → specific chord)
- **📊 Comprehensive Evaluation**: Extensive comparison across multiple methodologies
- **🎮 Real-time Processing**: Optimized for live guitar playing recognition

### Why HandDGP?

HandDGP represents the state-of-the-art in 3D hand pose estimation, providing:
- **Superior 3D accuracy** compared to MediaPipe or other lightweight solutions
- **Robust performance** across diverse hand poses and lighting conditions  
- **High-precision joint localization** essential for guitar chord differentiation
- **Academic research foundation** suitable for dissertation-level work

### 🚀 Quick Environment Setup

**Recommended**: Use the provided HandDGP environment configuration:
```bash
# One-command setup with conda
conda env create -f environment.yml
conda activate handdgp  # 或根据yml文件中定义的环境名称
```

This automatically installs all HandDGP dependencies with verified compatibility.

## 🏗️ System Architecture

```
Environment Setup → Input Images → Hand Detection & Cropping → 3D Keypoint Extraction → Feature Engineering → Chord Classification
       ↓                ↓              ↓                          ↓                        ↓                   ↓
  environment.yml → CreateDataNew → handcenter.py → camera_handler.py/mediapipe → chord_feature_extractor → improved_chord_classifier
```

## 📁 Project Structure

```
├── weights/                      # CRITICAL: HandDGP model weights
│   └── handdgp_freihand.ckpt    # Pre-trained HandDGP model (REQUIRED)
│
├── environment.yml               # HandDGP environment configuration (REQUIRED)
│
├── data_collection/
│   ├── CreateDataNew.py          # Dataset collection tool with MediaPipe integration
│   └── handcenter.py             # Hand region detection and preprocessing
│
├── keypoint_extraction/
│   ├── camera_handler.py         # HandDGP-based 3D keypoint extraction (PRIMARY)
│   └── mediapipe_hand_extractor.py # MediaPipe-based alternative approach
│
├── feature_engineering/
│   ├── chord_feature_extractor.py # Guitar-specific feature extraction (69 features)
│   └── angle_cal.py              # Angle calculation utilities
│
├── classification/
│   ├── improved_chord_classifier.py # Main hierarchical chord classifier
│   ├── mlpmodel.py               # Neural network training utilities
│   └── mlpmodel_old.py           # Legacy model implementation
│
├── testing/
│   ├── mlptest.py                # Main testing framework (HandDGP version)
│   └── mlptest_mediapipe_version.py # MediaPipe version testing
│
├── comparison_models/
│   ├── VITmodel.py               # Vision Transformer implementation
│   ├── resnet50.py               # ResNet50 image classification
│   ├── convxt.py                 # ConvNeXt model implementation
│   └── vit_model_test.py         # ViT testing utilities
│
├── analysis/
│   ├── dataset_features_heatmap.py # Feature analysis and visualization
│   └── video_chord_processor.py    # Video processing pipeline
│
└── results/                      # Output directories for models and analysis
```

## 🚀 Quick Start

### Environment Setup

```bash
# 激活HandDGP环境（根据environment.yml中定义的名称）
conda activate handdgp  # 或其他环境名称

# 或者激活Python虚拟环境（如果使用venv）
source handdgp_env/bin/activate  # Linux/Mac
# handdgp_env\Scripts\activate  # Windows
```

### Prerequisites

#### Essential Dependencies

#### Option 1: HandDGP Environment (Recommended)

**使用HandDGP官方环境配置文件安装**

```bash
# 使用项目提供的环境配置文件
conda env create -f environment.yml
conda activate handdgp  # 或根据yml文件中定义的环境名称

# 验证HandDGP环境
python -c "import torch; print('HandDGP Environment Ready!')"
```

#### Option 2: Manual Installation

如果需要手动安装，可参考以下依赖：

```bash
# Core Deep Learning Framework
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # For CUDA 11.8
# OR for CPU-only version:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Computer Vision
pip install opencv-python
pip install mediapipe

# Data Processing & ML
pip install numpy pandas
pip install scikit-learn

# Visualization
pip install matplotlib seaborn
pip install plotly

# System utilities
pip install pathlib
pip install tqdm
```

#### HandDGP Specific Requirements

```bash
# HandDGP环境依赖（通常已包含在environment.yml中）
pip install timm  # For transformer models
pip install einops  # For tensor operations
pip install pytorch-lightning  # For model training framework

# GPU acceleration (recommended)
# Ensure CUDA toolkit is installed (version 11.8 or compatible)
# Check with: nvcc --version

# Memory management for large models
pip install psutil
pip install GPUtil  # For GPU monitoring
```

#### HandDGP Model Weights

**ESSENTIAL**: Download the pre-trained HandDGP model:

```bash
# Create weights directory
mkdir -p weights/

# Download HandDGP FreiHAND checkpoint (replace with actual download link)
# wget -O weights/handdgp_freihand.ckpt [MODEL_DOWNLOAD_URL]
# Note: Contact original HandDGP authors for model weights

# Or obtain from academic source/research collaboration
```

#### System Requirements

- **GPU**: NVIDIA GPU with ≥4GB VRAM (recommended)
  - RTX 3060/4060 or better for optimal performance
  - GTX 1080 minimum for basic functionality
- **RAM**: ≥8GB system memory
- **Storage**: ≥2GB for models and dependencies
- **CUDA**: Version 11.8 or compatible with PyTorch

#### Installation Verification

```bash
# 激活环境（根据environment.yml中定义的环境名称）
conda activate handdgp  # 或其他环境名称

# 验证PyTorch CUDA安装
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA devices: {torch.cuda.device_count()}')"

# 验证HandDGP模型文件
ls -la weights/handdgp_freihand.ckpt

# 验证所有核心依赖
python -c "
import torch, cv2, mediapipe, numpy as np, timm, einops
try:
    import pytorch_lightning as pl
    print('All dependencies imported successfully!')
    print(f'PyTorch: {torch.__version__}')
    print(f'CUDA available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB')
    print('HandDGP environment ready!')
except ImportError as e:
    print(f'Missing dependency: {e}')
"

# 测试HandDGP环境完整性
python -c "
try:
    from camera_handler import GPUAcceleratedHandDGPExtractor
    print('✅ HandDGP integration successful')
except ImportError as e:
    print(f'❌ HandDGP integration failed: {e}')
"
```

#### 环境配置文件说明

项目使用 `environment.yml` 文件来管理HandDGP相关的所有依赖：

**environment.yml** (项目根目录)
```yaml
name: handdgp  # 或其他环境名称
channels:
  - pytorch
  - conda-forge
  - defaults
dependencies:
  - python=3.9
  - pytorch=2.0.0
  - torchvision=0.15.0
  - torchaudio=2.0.0
  - cudatoolkit=11.8
  - opencv
  - numpy
  - pandas
  - scikit-learn
  - matplotlib
  - seaborn
  - pip
  - pip:
    - mediapipe
    - timm
    - einops
    - pytorch-lightning
    - plotly
    - psutil
    - GPUtil
    - pathlib
    - tqdm
```

### 1. Data Collection

Collect guitar chord gesture data using the integrated data collection tool:

```bash
python CreateDataNew.py
```

**Features:**
- Interactive data collection interface
- Real-time hand detection feedback
- Support for both cropped hand regions and full frame images
- Automatic file naming and organization
- Collection progress tracking

**Usage Instructions:**
1. Select collection mode (cropped/full frame)
2. Enter chord name (A, B, C, D, E, F, G)
3. Press 's' to start collection mode
4. Use 'c' for manual capture or SPACE for auto-capture
5. Press 'q' to quit

### 2. 3D Keypoint Extraction

#### Option A: HandDGP (Primary Method)

**⚠️ IMPORTANT**: Ensure HandDGP model weights are properly installed before running.

```bash
# Configure HandDGP settings
python camera_handler.py
```

**Features:**
- **GPU-accelerated 3D hand pose estimation** (fallback to CPU if GPU unavailable)
- **21-point 3D keypoint extraction** with sub-millimeter accuracy
- **Automatic coordinate normalization** using palm root plane fitting
- **Batch processing capabilities** (adjustable batch size based on GPU memory)
- **Mixed precision support** (disabled by default to avoid numerical instability)
- **Advanced 3D visualization** with interactive plots

**Configuration Parameters:**
```python
# Key settings in camera_handler.py
MODEL_PATH = "weights/handdgp_freihand.ckpt"  # Must exist
BATCH_SIZE = 16  # Adjust based on GPU memory (4-32 recommended)
USE_MIXED_PRECISION = False  # Keep disabled for stability
CONFIDENCE_THRESHOLD = 0.2  # Hand detection confidence
DEVICE = None  # Auto-select GPU/CPU

# Camera intrinsic parameters (pre-configured)
CAMERA_PARAMS = {
    "fx": 453.37, "fy": 453.55, 
    "cx": 326.71, "cy": 289.44
}
```

#### Option B: MediaPipe (Comparison Method)

```bash
python mediapipe_hand_extractor.py
```

**Features:**
- Lightweight real-time processing
- 21-point 3D keypoint detection
- High compatibility across devices
- Efficient CPU processing
- Normalized coordinate output

### 3. Feature Engineering

Extract guitar-specific features from 3D keypoints:

```bash
python chord_feature_extractor.py
```

**Key Features Extracted:**
- **69 Finger-pair Distance Features**: Comprehensive distance analysis between all finger combinations
- **Angle Features**: Joint angles and finger gap angles
- **3D Geometric Features**: Triangle areas, perimeters, and ratios
- **Relative Position Features**: Finger positions relative to wrist and palm
- **Hierarchical Features**: Organized for multi-level classification

### 4. Model Training

Train the hierarchical chord classification model:

```bash
python improved_chord_classifier.py
```

**Model Architecture:**
- **Hierarchical Classification**: Two-stage classification (barre detection → specific chord)
- **Hard Rule Enhancement**: Domain-specific rules for improved accuracy
- **Data Augmentation**: Advanced augmentation for 3D gesture data
- **Multi-level Features**: Integration of geometric and distance features

### 5. Testing and Evaluation

#### Test with New Images (HandDGP):

```bash
python mlptest.py \
    --testimg /path/to/test/images \
    --handdgp weights/handdgp_freihand.ckpt \
    --chord_model /path/to/model.pth \
    --outdir ./results \
    --batch_size 8
```

**Parameters:**
- `--testimg`: Directory containing test images
- `--handdgp`: **REQUIRED** Path to HandDGP model weights
- `--chord_model`: Path to trained chord classification model
- `--outdir`: Output directory for results
- `--batch_size`: GPU batch size (4-16 recommended, 1 for CPU)

**Hardware Recommendations:**
- **GPU**: batch_size=16 (RTX 3080+), batch_size=8 (RTX 3060), batch_size=4 (GTX 1080)
- **CPU**: batch_size=1 (automatic fallback if GPU unavailable)

#### Test with MediaPipe:

```bash
python mlptest_mediapipe_version.py --testimg /path/to/test/images --chord_model /path/to/model.pth --outdir ./results
```

**Testing Features:**
- Comprehensive evaluation metrics
- Per-chord accuracy analysis
- Confidence score analysis
- Detailed error reporting
- Performance benchmarking

## 🔬 Comparison Models

### Vision Transformer (ViT)

```bash
python VITmodel.py  # Training
python vit_model_test.py  # Testing
```

**Features:**
- Custom ViT architecture for guitar chord recognition
- Patch-based image analysis
- Attention mechanism visualization
- Transformer-based classification

### ResNet50

```bash
python resnet50.py
```

**Features:**
- Transfer learning from ImageNet
- Fine-tuned for guitar chord images
- Residual connection architecture
- State-of-the-art image classification

### ConvNeXt

```bash
python convxt.py
```

**Features:**
- Modern CNN architecture
- Improved training stability
- Enhanced feature representation
- Competitive performance

## 📊 Feature Analysis

Analyze extracted features and dataset characteristics:

```bash
python dataset_features_heatmap.py
```

**Analysis Capabilities:**
- Feature correlation heatmaps
- Chord-specific feature distribution
- Clustering analysis
- Principal Component Analysis (PCA)
- t-SNE visualization

## 🎯 Supported Guitar Chords

The system recognizes 7 basic guitar chords:

- **A Major** - Index, middle, ring fingers
- **B Major** - Barre chord with all fingers
- **C Major** - Index, middle, ring fingers
- **D Major** - Index, middle, ring fingers  
- **E Major** - Index, middle fingers
- **F Major** - Barre chord with all fingers
- **G Major** - Index, middle, ring, pinky fingers

## 🔧 Advanced Configuration

### Model Parameters

```python
# Hierarchical Classifier Configuration
config = {
    'hierarchical_stages': ['barre_detection', 'specific_chord'],
    'feature_types': ['distance', 'angle', 'geometric', 'relative'],
    'augmentation_factor': 3,
    'hard_rules': True,
    'confidence_threshold': 0.7
}
```

### Feature Extractor Settings

```python
# Feature extraction configuration
extractor_config = {
    'finger_pairs': 69,  # All possible finger combinations
    'coordinate_systems': ['original', 'normalized'],
    'geometric_features': True,
    'angle_features': True,
    'distance_features': True
}
```

## 🛠️ Troubleshooting

### HandDGP Environment Issues:

#### 0. **Environment Setup Problems**:
```bash
ERROR: Environment handdgp does not exist
```
**Solution:**
```bash
# 检查是否有环境配置文件
ls -la environment.yml

# 使用conda重新创建环境
conda env create -f environment.yml
conda activate handdgp  # 或根据yml文件中定义的环境名称

# 验证环境创建成功
conda env list  # 查看所有conda环境
python -c "import torch; print('Environment activated successfully')"
```

#### 1. **HandDGP Model Loading Error**:
```bash
ERROR: HandDGP weights not found: weights/handdgp_freihand.ckpt
```
**Solution:**
```bash
# Ensure model weights exist
ls -la weights/handdgp_freihand.ckpt

# Download from official source or academic collaboration
# Create weights directory if missing
mkdir -p weights/

# Verify file is not corrupted
python -c "import torch; torch.load('weights/handdgp_freihand.ckpt', map_location='cpu')"
```

#### 2. **CUDA Out of Memory Error**:
```bash
RuntimeError: CUDA out of memory. Tried to allocate X.XX GiB
```
**Solution:**
```python
# In camera_handler.py, reduce batch size
BATCH_SIZE = 4  # Reduce from default 16
# OR force CPU mode
DEVICE = "cpu"
# OR enable automatic GPU->CPU fallback (already implemented)
```

#### 3. **Mixed Precision Conflicts**:
```bash
RuntimeError: Expected all tensors to be on the same device
```
**Solution:**
```python
# Keep mixed precision disabled (already default)
USE_MIXED_PRECISION = False
# This avoids linear algebra operation conflicts
```

#### 4. **HandDGP Import Errors**:
```bash
ModuleNotFoundError: No module named 'timm' / 'einops' / 'pytorch_lightning'
```
**Solution:**
```bash
# Install missing HandDGP dependencies
pip install timm einops pytorch-lightning
pip install psutil GPUtil  # For memory management
```

#### 5. **GPU Detection Issues**:
```bash
WARN: GPU initialization failed, falling back to CPU mode
```
**Solution:**
```bash
# Check CUDA installation
nvcc --version
nvidia-smi

# Reinstall PyTorch with CUDA support
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify CUDA PyTorch
python -c "import torch; print(torch.cuda.is_available())"
```

### Common Issues:

#### 6. **General CUDA Memory Error**:
   ```bash
   export CUDA_VISIBLE_DEVICES=0
   # Reduce batch size in configuration
   # Enable automatic CPU fallback in code
   ```

#### 7. **MediaPipe Detection Issues**:
   ```bash
   # Improve lighting conditions
   # Ensure hand is clearly visible
   # Check confidence threshold settings
   CONFIDENCE_THRESHOLD = 0.3  # Lower for better detection
   ```

#### 8. **Performance Optimization**:
   ```python
   # For GPU systems
   BATCH_SIZE = 16  # Higher for RTX 3080/4080
   BATCH_SIZE = 8   # Good balance for RTX 3060
   BATCH_SIZE = 4   # Conservative for older GPUs
   
   # For CPU systems
   BATCH_SIZE = 1
   NUM_WORKERS = 4  # Adjust based on CPU cores
   ```

### Environment Debugging:

```bash
# Complete system check
python -c "
import torch, cv2, mediapipe, numpy as np
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB')
print(f'OpenCV: {cv2.__version__}')
print(f'MediaPipe: {mediapipe.__version__}')
print('All core dependencies working!')
"
```

## 📝 File Formats

### Input Data:
- **Images**: JPG, PNG (recommended 224x224)
- **Keypoints**: JSON format with 21 3D points
- **Features**: CSV format with normalized values

### Output Data:
- **Models**: PyTorch .pth format
- **Results**: JSON format with detailed metrics
- **Visualizations**: PNG/PDF formats

## 🎓 Academic Context

This project represents a comprehensive exploration of 3D hand gesture recognition applied to musical instrument interaction. The research compares traditional computer vision approaches with modern deep learning techniques, providing insights into:

- **3D Hand Pose Estimation**: Comparative analysis of HandDGP vs MediaPipe
- **Feature Engineering**: Domain-specific feature design for guitar chords
- **Multi-modal Learning**: Integration of 3D geometry and image data
- **Real-time Applications**: Performance optimization for musical interfaces
- **Reproducible Research**: Environment management with yml configurations for consistent results

### 🔬 Reproducibility

The project emphasizes reproducible research through:
- **Version-controlled environments** (`environment.yml`)
- **Deterministic model weights** (fixed HandDGP checkpoints)
- **Standardized preprocessing pipelines**
- **Comprehensive documentation** for replication studies

## 📚 References

The project builds upon state-of-the-art research in:
- 3D Hand Pose Estimation
- Computer Vision for Music
- Deep Learning for Gesture Recognition
- Human-Computer Interaction in Music

## 🤝 Contributing

For academic collaboration or questions about the implementation:

1. Ensure proper academic citation if using this work
2. Follow ethical guidelines for data collection
3. Respect privacy considerations for hand gesture data
4. Maintain reproducibility standards

## 📄 License

This project is developed for academic research purposes. Please cite appropriately if using any components in your research.

## 🔮 Future Enhancements

### HandDGP Optimizations:
- **Model Quantization**: Reduce HandDGP model size for mobile deployment
- **Mixed Precision Training**: Enable stable mixed precision for 2x speed improvement
- **Custom Hand Prior**: Fine-tune HandDGP specifically for guitar hand poses
- **Temporal Consistency**: Add video-based temporal smoothing for HandDGP outputs

### System Improvements:
- **Real-time Audio Integration**: Synchronize with guitar audio analysis
- **Extended Chord Library**: Support for complex chord variations and fingering styles
- **Multi-hand Recognition**: Detect both hands simultaneously for advanced techniques
- **Edge Device Deployment**: Optimize HandDGP inference for mobile/embedded systems

### Research Extensions:
- **HandDGP Ensemble**: Combine multiple HandDGP variants for improved robustness
- **Synthetic Data Generation**: Use HandDGP for generating training data
- **Cross-Modal Learning**: Integrate 3D pose with audio features
- **Virtual Reality Integration**: AR/VR guitar learning applications with HandDGP tracking

---

**Contact**: For questions about this UK Master's dissertation project, please refer to the accompanying academic documentation.

**Keywords**: 3D Hand Gesture Recognition, Guitar Chord Classification, Computer Vision, Deep Learning, Music Technology, MediaPipe, HandDGP, Vision Transformer
