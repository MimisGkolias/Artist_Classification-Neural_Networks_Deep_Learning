# Artist Classification - Neural Networks & Deep Learning

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-yellow.svg)](https://scikit-learn.org/)

## 📋 Overview

This repository contains three comprehensive machine learning projects developed for the **Neural Networks and Deep Learning** course that I took as an elective from the **Informatics Department, Aristotle University of Thessaloniki**. The projects focus on artist classification using painting images, implementing various machine learning algorithms from traditional methods to advanced deep learning architectures.

## 🎨 Dataset

The projects use a curated dataset of **famous artist paintings** containing:
- **50 different artists** spanning various art movements and periods
- **12,000+ high-resolution painting images** (128x128 pixels)
- Artists from diverse genres: Impressionism, Expressionism, Renaissance, Baroque, Cubism, Surrealism, and more
- Featured artists include Van Gogh, Picasso, Monet, Da Vinci, Michelangelo, Rembrandt, and others

### Top Artists (200+ paintings each):
- Vincent van Gogh (877 paintings)
- Edgar Degas (702 paintings) 
- Pablo Picasso (439 paintings)
- Pierre-Auguste Renoir (336 paintings)
- Paul Gauguin (311 paintings)
- Albrecht Dürer (328 paintings)
- Alfred Sisley (259 paintings)
- Marc Chagall (239 paintings)
- Francisco Goya (291 paintings)
- Rembrandt (262 paintings)
- Titian (255 paintings)

## 🚀 Projects Overview

### Project 1: Convolutional Neural Networks (CNNs) with Advanced Optimization
**Objective:** Develop and optimize CNN architectures for artist classification with comprehensive performance enhancement techniques

**Key Components:**
- **Advanced CNN Architecture:** Custom 3-layer convolutional neural network with modern techniques
  - Conv2D layers (32→64→128 filters) with ReLU activation
  - MaxPooling2D for spatial dimension reduction
  - BatchNormalization for training stability
  - Dense layers (256 neurons) with Dropout(0.5) for regularization
- **Performance Enhancement Techniques:**
  - **Data Augmentation:** Rotation (5°), width/height shifts (0.05), zoom (0.05), horizontal/vertical flips
  - **Intelligent Class Balancing:** Custom oversampling with augmentation (min 150 samples) and undersampling (max 300 samples)
  - **Learning Rate Scheduling:** ReduceLROnPlateau (factor=0.1, patience=5)
  - **Early Stopping:** Patience=20 epochs with best weights restoration
  - **Class Weighting:** Computed balanced class weights for loss function
- **Multiple Model Variants:**
  - Base model with minimum 150 samples per class
  - Balanced model with 150-300 samples per class using intelligent augmentation
  - Specialized model for top 11 artists with 200+ paintings
  - Comparison across different learning rates (0.0001, 0.0005, 0.01)

**Advanced Features Implemented:**
- Custom data balancing function with ImageDataGenerator
- Multiple callback integration (EarlyStopping + ReduceLROnPlateau)
- Comprehensive model saving and history tracking
- Systematic comparison of different dataset configurations

**Key Results:**
- Achieved 80%+ accuracy with balanced dataset and advanced optimization
- Demonstrated significant improvement over baseline through optimization techniques
- Successfully implemented and compared multiple CNN variants
- Comprehensive analysis of the impact of different regularization techniques

### Project 2: Support Vector Machines (SVMs) with Feature Engineering
**Objective:** Implement and optimize SVM classifiers with various kernels and advanced feature engineering techniques for artist classification

**Key Components:**
- **Comprehensive SVM Analysis:** Multiple kernel implementations and optimization strategies
  - **Linear SVM:** Baseline comparison with C=1.0
  - **RBF SVM:** Non-linear classification with gamma='scale'
  - **SVM with PCA:** Dimensionality reduction preserving 90% and 97% variance
  - **Hybrid CNN+SVM:** Feature extraction from pre-trained CNN models
- **Advanced Feature Engineering:**
  - **Principal Component Analysis (PCA):** Systematic dimensionality reduction analysis
  - **CNN Feature Extraction:** Using pre-trained model's penultimate layer features
  - **Raw Pixel Analysis:** Direct classification from flattened 128×128×3 images
  - **Decision Boundary Visualization:** t-SNE and PCA plots for understanding SVM decisions
- **Multi-Dataset Evaluation:**
  - Full 50-artist dataset analysis
  - Focused 11-artist subset (200+ paintings each) for detailed comparison
  - Systematic performance evaluation across different data preprocessing techniques
- **Advanced Visualization:**
  - 3D PCA scatter plots with artist-specific color coding
  - t-SNE visualization of SVM decision functions
  - Decision boundary analysis in transformed feature space
  - Confusion matrices and detailed classification reports

**Methodological Innovations:**
- **Hybrid Architecture:** CNN feature extraction + SVM classification pipeline
- **Feature Space Analysis:** Comprehensive comparison of raw pixels vs. engineered features vs. deep features
- **Systematic Hyperparameter Study:** Grid search across different C values and kernel parameters
- **Performance Benchmarking:** Direct comparison with CNN-only approaches

**Key Results:**
- **RBF SVM (Raw Features):** ~75% accuracy on full dataset
- **CNN Features + SVM:** ~88% accuracy - best overall performance
- **PCA + SVM:** Maintained performance with significant computational efficiency gains
- **Hybrid Approach Validation:** Demonstrated superiority of combining deep learning feature extraction with traditional classifiers
- **Feature Analysis:** Proved that CNN-extracted features are significantly more effective than raw pixel values

### Project 3: Radial Basis Function Neural Networks (RBFNNs) - Custom Implementation
**Objective:** Design and implement a complete RBFNN system from scratch, comparing various configurations and integration approaches

**Key Components:**
- **Custom RBFNN Implementation:** Built entirely from ground up using scikit-learn interfaces
  - **RBFTransformer Class:** Custom transformer implementing BaseEstimator and TransformerMixin
  - **K-means Center Selection:** Automatic determination of RBF centers using clustering
  - **Gaussian RBF Functions:** exp(-||x-c||²/2σ²) with adaptive sigma calculation
  - **Two-Stage Training:** Unsupervised center selection + supervised output layer training
- **Comprehensive Hyperparameter Optimization:**
  - **RBF Centers:** Systematic evaluation of 100, 200, 300, 400, 500, 600, 700 centers
  - **Regularization Parameter C:** Testing values 0.1, 1, 10, 100, 1000
  - **Sigma Parameter:** Automatic calculation vs. manual tuning
  - **Class Weighting:** Balanced class weights for handling data imbalance
- **Advanced Integration Approaches:**
  - **RBFNN with Raw Features:** Direct pixel-level classification
  - **RBFNN with CNN Features:** Integration with pre-trained CNN feature extraction
  - **Multi-Dataset Analysis:** Evaluation on full dataset vs. balanced 11-artist subset
- **Scientific Methodology:**
  - **Systematic Experimentation:** Grid search across all hyperparameter combinations
  - **Performance Benchmarking:** Direct comparison with CNN and SVM approaches
  - **Statistical Analysis:** Comprehensive evaluation of different configurations

**Technical Implementation Details:**
- **Pipeline Architecture:** Seamless integration with scikit-learn Pipeline
- **Memory Optimization:** Efficient handling of high-dimensional image data
- **Reproducible Results:** Fixed random seeds for consistent experimentation
- **Model Persistence:** Save/load functionality for trained RBFNN models

**Research Contributions:**
- **Custom Neural Network Design:** Demonstrated ability to implement neural networks from mathematical foundations
- **Hybrid Architecture Analysis:** Systematic comparison of RBFNN integration with modern deep learning
- **Computational Efficiency Study:** Analysis of RBFNN performance vs. computational complexity trade-offs

**Key Results:**
- **Best Configuration:** 700 RBF centers with C=100 regularization
- **Performance Achievement:** ~85% accuracy competitive with established methods
- **Efficiency Demonstration:** Lower computational complexity compared to full CNN training
- **Hybrid Success:** RBFNN + CNN features showed promising results
- **Scientific Validation:** Comprehensive hyperparameter study validated optimal configurations

## 🛠️ Technical Implementation

### Technologies Used
- **Programming Language:** Python 3.8+
- **Deep Learning:** TensorFlow/Keras 2.x
- **Machine Learning:** Scikit-learn, NumPy, SciPy
- **Data Processing:** Pandas, PIL (Python Imaging Library)
- **Visualization:** Matplotlib, Seaborn
- **Model Persistence:** Joblib, HDF5

### Key Features
- **Modular Code Architecture:** Reusable components across projects
- **Comprehensive Evaluation:** Accuracy, precision, recall, F1-score
- **Visualization Tools:** 
  - PCA scatter plots for data exploration
  - t-SNE visualizations for high-dimensional data
  - Confusion matrices and classification reports
  - Training curves and loss visualization
- **Model Persistence:** Save/load trained models for future use
- **Reproducible Results:** Fixed random seeds for consistency

## 📊 Results Summary

| Project | Best Model | Test Accuracy | Key Innovation |
|---------|------------|---------------|----------------|
| Project 1 | CNN + Advanced Optimization | ~80% | Data augmentation + class balancing |
| Project 2 | CNN Features + SVM | ~88% | Hybrid feature extraction approach |
| Project 3 | RBFNN (700 centers) | ~85% | Custom RBF implementation from scratch |

### Performance Analysis Summary
- **Project 1 (CNN):** Demonstrated mastery of modern deep learning techniques through comprehensive optimization strategies including advanced data augmentation, intelligent class balancing, and sophisticated regularization methods
- **Project 2 (SVM):** Proved that hybrid approaches combining deep learning feature extraction with traditional classifiers can achieve superior results, with CNN+SVM reaching 88% accuracy - the highest across all projects
- **Project 3 (RBFNN):** Successfully implemented a complete neural network from mathematical foundations, achieving competitive 85% accuracy while demonstrating deep understanding of neural network theory and practice
- **Cross-Project Innovation:** Each project built upon previous learnings, showing progression from applying existing techniques (CNN) to engineering hybrid solutions (SVM) to creating original implementations (RBFNN)

### Technical Skills Developed
- **Deep Learning:** Advanced CNN architecture design, optimization, and regularization techniques
- **Traditional ML:** Comprehensive SVM implementation with multiple kernels and feature engineering approaches
- **Custom Neural Networks:** Complete RBFNN implementation from mathematical foundations using scientific computing principles
- **Feature Engineering:** Advanced PCA analysis, CNN feature extraction, and hybrid model development
- **Model Evaluation:** Cross-validation, comprehensive performance metrics, and statistical analysis
- **Advanced Optimization:** Learning rate scheduling, early stopping, intelligent class balancing, and hyperparameter tuning
- **Data Preprocessing:** Custom augmentation strategies, class balancing algorithms, and dataset optimization
- **Scientific Computing:** Implementation of mathematical algorithms using NumPy and scikit-learn frameworks

### Research & Analysis
- **Comparative Studies:** Systematic three-way comparison of CNN, SVM, and RBFNN approaches with rigorous methodology
- **Hyperparameter Optimization:** Comprehensive grid search and optimization across multiple model types and configurations
- **Data Visualization:** Advanced plotting techniques including 3D PCA, t-SNE, decision boundaries, and training curve analysis
- **Performance Optimization:** Multi-faceted approach to improving model accuracy through data augmentation, feature engineering, and architectural improvements
- **Scientific Methodology:** Rigorous experimental design with controlled variables, statistical analysis, and reproducible results
- **Algorithm Implementation:** Demonstration of ability to implement complex algorithms from theoretical foundations
- **Hybrid Architecture Design:** Innovation in combining different ML approaches for optimal performance

## 🔧 Prerequisites & Setup

### Required Libraries
- **Python 3.8+**
- **TensorFlow/Keras 2.x** for deep learning (Project 1)
- **Scikit-learn** for traditional ML algorithms (Projects 2 & 3)
- **NumPy, Pandas** for data manipulation
- **Matplotlib, Seaborn** for visualization
- **PIL (Pillow)** for image processing

### Installation
```bash
pip install tensorflow>=2.8.0 scikit-learn>=1.0.0 numpy pandas matplotlib seaborn pillow
```

Each project is self-contained in its respective Jupyter notebook with detailed explanations, code implementation, and analysis.

## 📁 Repository Structure

```
├── Project_1_CNN_Optimization/
│   ├── First_Project.ipynb          # Complete CNN implementation with optimization
│   └── Project_1_Report.pdf         # Detailed analysis and results
├── Project_2_SVM_Analysis/
│   ├── Second_Project.ipynb         # SVM implementation and feature engineering
│   └── Project_2_Report.pdf         # Comprehensive SVM analysis report
├── Project_3_RBFNN_Implementation/
│   ├── Third_Project.ipynb          # Custom RBFNN implementation from scratch
│   └── Project_3_Report.pdf         # RBFNN theory and experimental results
└── README.md                        # This comprehensive documentation
```

### Project Files Description
- **Jupyter Notebooks:** Complete, self-contained implementations with detailed explanations, visualizations, and analysis
- **PDF Reports:** Comprehensive academic reports documenting methodology, experiments, results, and conclusions for each project
- **Self-Contained:** Each project folder contains everything needed to understand and reproduce the work

## 🎯 Key Learning Outcomes

### Technical Skills Developed
- **Deep Learning:** CNN architecture design, training, and optimization
- **Traditional ML:** SVM, KNN, ensemble methods implementation
- **Feature Engineering:** PCA, feature extraction, data augmentation
- **Model Evaluation:** Cross-validation, performance metrics, statistical analysis
- **Neural Networks:** Custom RBFNN implementation from scratch

### Research & Analysis
- **Comparative Studies:** Systematic comparison of different algorithms
- **Hyperparameter Tuning:** Grid search and optimization techniques
- **Data Visualization:** Effective presentation of high-dimensional data
- **Scientific Reporting:** Comprehensive documentation and analysis

## 📈 Performance Analysis

### Key Findings
1. **Progressive Learning Approach:** Each project demonstrated increasing sophistication - from optimizing existing architectures (CNN) to engineering novel hybrid solutions (CNN+SVM) to implementing custom algorithms from scratch (RBFNN)
2. **Hybrid Architecture Superiority:** The CNN+SVM approach achieved the highest accuracy (88%), validating the effectiveness of combining deep learning feature extraction with traditional classification methods
3. **Custom Implementation Success:** The from-scratch RBFNN implementation achieved competitive 85% accuracy, demonstrating deep understanding of neural network mathematical foundations
4. **Advanced Optimization Impact:** Systematic application of modern techniques (data augmentation, class balancing, learning rate scheduling) significantly improved CNN performance beyond baseline implementations
5. **Feature Engineering Importance:** Comprehensive analysis across all three projects confirmed that proper feature representation is crucial, with CNN-extracted features consistently outperforming raw pixel values
6. **Scientific Methodology Validation:** Rigorous experimental design with controlled variables and systematic hyperparameter optimization led to reliable and reproducible results across all approaches

### Challenges Addressed
- **Complex Class Imbalance:** Developed and implemented intelligent oversampling with augmentation combined with strategic undersampling for optimal dataset balance
- **Overfitting Prevention:** Successfully applied multiple complementary regularization techniques including dropout, batch normalization, early stopping, and learning rate scheduling
- **High-Dimensional Feature Representation:** Systematic comparison and optimization of raw pixels vs. PCA-reduced features vs. CNN-extracted features across multiple algorithms
- **Computational Efficiency Optimization:** Balanced model complexity with training time through strategic architecture choices and preprocessing optimization
- **Custom Algorithm Implementation:** Successfully translated mathematical theory into working code for RBFNN, demonstrating deep understanding of neural network fundamentals
- **Multi-Algorithm Integration:** Developed seamless hybrid architectures combining strengths of different machine learning approaches
- **Scientific Rigor:** Maintained reproducible experimental conditions while systematically exploring large hyperparameter spaces across three different algorithmic approaches
