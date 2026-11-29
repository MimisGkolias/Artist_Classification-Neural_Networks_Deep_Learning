# Artist Classification – Neural Networks & Deep Learning

Three course projects that classify paintings by artist, moving from classical baselines to CNNs, SVMs on CNN features, and an RBF neural network written from scratch.

**Course:** Neural Networks and Deep Learning (elective, School of Informatics, Aristotle University of Thessaloniki), 2024
**Author:** Dimitrios Gkolias
**Stack:** Python, TensorFlow/Keras, scikit-learn, NumPy, Pandas, Matplotlib

## Dataset

- **Source:** Kaggle, [Best Artworks of All Time](https://www.kaggle.com/datasets/ikarus777/best-artworks-of-all-time)
- **8,446 paintings by 50 artists**, resized to 128×128 RGB and scaled to [0, 1]
- **Strongly imbalanced:** from 877 paintings (Van Gogh) down to a few dozen for some artists
- **11-artist subset:** the artists with 200+ paintings each (Van Gogh, Degas, Picasso, Renoir, Dürer, Gauguin, Goya, Rembrandt, Sisley, Titian, Chagall), used to compare methods on a more balanced problem
- **Split:** 60% train / 40% test, then 20% of the training set held out for validation (48% / 12% / 40%)

## Project 1 – Baselines and CNN optimisation

**Baselines (50 artists):** k-NN and Nearest Centroid, implemented both from scratch and with scikit-learn: **13–20% test accuracy**.

**CNN:** three Conv2D blocks (32 → 64 → 128 filters) with BatchNormalization and MaxPooling, Dense(256) with Dropout(0.5), trained with class weights, ReduceLROnPlateau and early stopping.

| Experiment | Test accuracy |
|---|---|
| Base CNN, 50 artists (learning rate 1e-4) | 32.5% |
| + augmented oversampling of rare classes (min 150 images per artist), class weights, scheduler, early stopping | 44.9% |
| Balanced to 150–300 images per artist | 40.9% |
| Balanced to 150–300 images per artist + data augmentation | 50.9% |
| **11 artists with 200+ paintings** | **64.5%** |

Augmentation is applied only to the training data; validation and test sets are left untouched.

## Project 2 – Support Vector Machines

| Model | Data | Test accuracy |
|---|---|---|
| Linear SVM, raw pixels | 50 artists | 24.4% |
| RBF SVM, raw pixels | 50 artists | 27.9% |
| RBF SVM, raw pixels (C = 10, gamma = scale, chosen by grid search with cross-validation) | 11 artists | 54.1% |
| RBF SVM, one-vs-one | 11 artists | 56.0% |
| SVM after PCA (90% and 97% of variance kept) | 11 artists | 52–53% |
| **RBF SVM on CNN features** (penultimate layer of the Project 1 CNN) | 11 artists | **68.2%** |

On the same CNN features, an MLP reached 67.0%, k-NN 60.5% and Nearest Centroid 59.1%. The main finding: the representation matters more than the classifier. Features learned by the CNN raised the SVM from 54% to 68%.

## Project 3 – RBF neural network from scratch

An RBF network implemented as a scikit-learn transformer (`BaseEstimator`, `TransformerMixin`), so it plugs into a `Pipeline`:

1. **Centers:** k-means clustering, or a random subset of training samples
2. **Hidden layer:** Gaussian activations exp(−‖x − c‖² / 2σ²), with σ set to the mean distance between centers
3. **Output layer:** multinomial logistic regression (softmax)

| Configuration (600 centers, C = 100) | Test accuracy | Training time |
|---|---|---|
| Raw pixels, 50 artists | 21% | 232 s |
| Raw pixels, 11 artists | 42% | 149 s |
| CNN features, 11 artists, k-means centers | 64% | 6.5 s |
| **CNN features, 11 artists, random centers** | **67%** | 12.9 s |

## Summary (11 artists with 200+ paintings each)

| Approach | Best test accuracy |
|---|---|
| CNN (Project 1) | 64.5% |
| **SVM on CNN features (Project 2)** | **68.2%** |
| RBF network on CNN features (Project 3) | 67% |

## Repository structure

```
Project_1_CNN_Optimization/      First_Project.ipynb, Project_1_Report.pdf
Project_2_SVM_Analysis/          Second_Project.ipynb, Project_2_Report.pdf
Project_3_RBFNN_Implementation/  Third_Project.ipynb, Project_3_Report.pdf
```

The reports (in Greek) describe each experiment and include the training curves.

## How to run

1. Download the dataset from Kaggle and update the dataset path in the first cells of each notebook.
2. Install the dependencies:
   ```
   pip install tensorflow scikit-learn numpy pandas matplotlib seaborn pillow
   ```
3. Run the notebooks in order. Projects 2 and 3 reuse the CNN trained in Project 1 as a feature extractor.

## Limitations

- Each result comes from a single train/validation/test split and a single run, so differences of a few points (e.g. 64% vs 67% in Project 3) may be within noise.
- The 11-artist results are not directly comparable with the 50-artist ones: fewer classes and more images per class make the task easier.
