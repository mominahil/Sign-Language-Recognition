# Sign Language Recognition using Deep Learning Models

A comprehensive research project comparing different machine learning and deep learning models for American Sign Language (ASL) recognition.

## Models Implemented

1. **Support Vector Machine (SVM)** - [`signlangSVM.ipynb`](signlangSVM.ipynb)
2. **Artificial Neural Network (ANN)** - [`signlangANN.ipynb`](signlangANN.ipynb)  
3. **Convolutional Neural Network (CNN)** - [`signlangCNN.ipynb`](signlangCNN.ipynb)
4. **Recurrent Neural Network (RNN)** - [`signlangRNN.ipynb`](signlangRNN.ipynb)

## Results

| Model | Accuracy | Performance Notes |
|-------|----------|-------------------|
| **RNN** | **99.79%** | Highest accuracy - excellent sequential pattern recognition |
| **SVM** | **99.69%** | Near-perfect classification with RBF kernel |
| **CNN** | **97.22%** | Strong spatial feature extraction capabilities |
| **ANN** | **89.71%** | Basic feedforward architecture with moderate performance |

## Model Architectures

### SVM Model
- **Kernel**: Radial Basis Function (RBF)
- **Features**: Flattened 28x28 grayscale images (784 features)
- **Preprocessing**: Image resizing and grayscale conversion
- **Performance**: 99.69% accuracy

### RNN Model  
- **Architecture**: TimeDistributed CNN + SimpleRNN
- **Layers**: 
  - TimeDistributed Conv2D (32 filters, 3x3 kernel)
  - TimeDistributed MaxPooling2D
  - TimeDistributed Flatten
  - SimpleRNN (128 units)
  - Dense output (25 classes, softmax)
- **Performance**: 99.79% accuracy

### CNN Model
- **Architecture**: Standard CNN for image classification
- **Layers**:
  - Conv2D (32 filters, 3x3 kernel, ReLU)
  - MaxPooling2D (2x2)
  - Flatten
  - Dense (128 units, ReLU)
  - Dense output (25 classes, softmax)
- **Performance**: 97.22% accuracy

### ANN Model
- **Architecture**: Basic feedforward network
- **Framework**: TensorFlow 1.x with placeholders
- **Layers**: Fully connected layers with ReLU activation
- **Performance**: 89.71% accuracy

## Key Findings

- **RNN and SVM models** demonstrated superior performance with accuracies exceeding 99%
- **CNN model** showed strong spatial feature extraction capabilities at 97.22%
- **ANN model** achieved moderate performance, highlighting the importance of architectural complexity
- All models successfully learned to distinguish between different sign language gestures
- Sequential models (RNN) performed exceptionally well, suggesting temporal patterns in static images

## Data Preprocessing Pipeline

1. **Image Loading**: Extract images from ZIP archives
2. **Resizing**: Standardize all images to 28x28 pixels
3. **Grayscale Conversion**: Convert RGB images to grayscale
4. **Normalization**: Scale pixel values to [0, 1] range
5. **Label Encoding**: Map ASCII character codes to categorical indices
6. **Train-Test Split**: 80-20 split with stratification

## Evaluation Metrics

- **Accuracy**: Primary metric for model comparison
- **Visual Comparison**: Side-by-side ground truth vs. prediction plots
- **Training History**: Loss and accuracy curves over epochs
- **Confusion Analysis**: Color-coded prediction correctness
