# Architectural Scene Classification Using a Linear Classifier

*Pixels to Worlds · 02* (Classical Classification)

## How can a classifier learn to infer semantic categories from pixel representations?

In [Project 01: kNN](https://github.com/SharelSJ/image-classification-knn), raw images became numerical representations and classification was based on pairwise pixel distances. Pixel-level similarity, however, does not necessarily imply semantic similarity.

Project 02 retains the flattened pixel representation but introduces **parameter learning**. Rather than comparing stored observations, a linear classifier learns weights and biases that map an image to class scores.

- **Representation:** How observations are encoded numerically.
- **Computation:** How the model processes those representations.
- **Learning:** How the model adjusts its parameters from observations and labels.

## Task

Classify 60 of my own architectural renderings into three categories: interior, exterior and aerial. Implement a linear softmax classifier from scratch in NumPy, including the forward pass, loss, analytical gradients and gradient descent. Explore multiclass hinge loss as an alternative training objective.

![Dataset](https://raw.githubusercontent.com/SharelSJ/image-classification-knn/main/results/figures/01_dataset.webp)

## Dataset

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Interior | 3 | 8 | 3 | 14 |
| Exterior | 11 | 12 | 9 | 32 |
| Aerial | 5 | 1 | 8 | 14 |
| **Total** | **19** | **21** | **20** | **60** |

The data loading and preprocessing pipeline is reused from Project 01. Images are split by architectural project (seed 88), rather than randomly by image, to reduce leakage between related renderings and evaluate cross-project generalization. The five project groups and uneven class distributions limit the strength of the evaluation.

## Method

### 1. Input representation

Images are resized, normalized and flattened into vectors. Two RGB resolutions were evaluated:

| Resolution | Input features | Learnable parameters |
|---|---:|---:|
| 16 × 16 | 768 | 2,307 |
| 64 × 64 | 12,288 | 36,867 |

### 2. Linear scoring

$$S = XW + b$$

| Tensor | Meaning | General shape | 64 × 64 training example |
|---|---|---|---|
| `X` | Input features | `(N, D)` | `(19, 12288)` |
| `W` | Learnable weights | `(D, C)` | `(12288, 3)` |
| `b` | Learnable biases | `(C,)` | `(3,)` |
| `S` | Class scores | `(N, C)` | `(19, 3)` |
| `y` | Ground-truth labels | `(N,)` | `(19,)` |

Each column of `W` corresponds to one class. Weights are initialized with small random values and updated using labeled examples. The predicted class is the index of the largest score.

### 3. Training objectives

| | Multiclass SVM | Softmax |
|---|---|---|
| Loss | Hinge loss | Cross-entropy |
| Objective | Separate class scores by a margin | Increase correct-class probability |
| Implementation | Forward loss | Forward loss, gradients and training |

Multiclass hinge loss penalizes incorrect classes that violate the required margin:

$$L_i=\sum_{j\ne y_i}\max(0,s_{ij}-s_{iy_i}+\Delta)$$

Softmax converts class scores into probabilities:

$$p_{ij}=\frac{e^{s_{ij}}}{\sum_k e^{s_{ik}}}$$

Cross-entropy penalizes low probability assigned to the correct class. With L2 regularization, the training objective is:

$$L=-\frac{1}{N}\sum_i\log p_{iy_i}+\lambda\lVert W\rVert_F^2$$

The complete training and evaluation pipeline uses softmax cross-entropy. SVM optimization was not part of the final experimental comparison.

### 4. Parameter optimization

The softmax score gradient is:

$$\frac{\partial L}{\partial S}=\frac{P-Y}{N}$$

where $Y$ is the one-hot label matrix. The linear layer gradients are:

$$\frac{\partial L}{\partial W}=X^T\frac{\partial L}{\partial S}+2\lambda W$$

$$\frac{\partial L}{\partial b}=\sum_i\frac{\partial L}{\partial S_i}$$

Parameters are updated by gradient descent. The implementation includes a numerical gradient spot check, full-batch gradient descent, mini-batch gradient descent and stochastic gradient descent.

```mermaid
flowchart LR
    A[Image] --> B[Flattened pixels]
    B --> C[Linear scores]
    C --> D[Softmax probabilities]
    D --> E[Cross-entropy loss]
    Y[Ground-truth label] --> E
    E --> F[Backpropagation]
    F --> G[Update weights and biases]
    G --> C
    D --> H[Predicted class]
```

## What the Classifier Learns

Unlike kNN, which compares input features with stored observations, the linear classifier learns class-specific scoring templates. Each column of the trained weight matrix can be reshaped into an RGB image.

![Learned class weight templates](notebooks/figures/linear_64_weights.webp)

*The three templates share a symmetric display scale centered on zero. They visualize learned coefficients, not reconstructed images.*

### From rendering to prediction

For each class, the model multiplies every input feature by its corresponding learned weight. At each spatial pixel, the three RGB channel products are summed:

$$q_c(u,v)=\sum_{k\in\{R,G,B\}}x_{uvk}w_{uvkc}$$

Summing the pixel contributions and adding the class bias produces the class score:

$$s_c=\sum_{u,v}q_c(u,v)+b_c$$

![Architectural renderings, learned weights, pixel contributions and predictions](notebooks/figures/linear_prediction_pipeline.webp)

*Original rendering → model input → predicted-class weights → pixel contributions → softmax probabilities. Red contributes positively to the displayed class score, blue negatively, and white approximately zero. Green and red probability bars indicate correct and incorrect predictions respectively.*

The weight templates are fixed after training. Contribution maps depend on the input image and class. They explain numerical contributions to a class score, not semantic understanding or the relative advantage over another class. Each image is scored against all three templates.

## Training Configurations & Experiments

| Variable | Search space |
|---|---|
| Input resolution | 16 × 16, 64 × 64 RGB |
| L2 regularization (initial search) | 0, 0.001, 0.01, 0.1, 1 |
| Learning rate | 0.001, 0.01, 0.1 |
| Batch size | 1, 5, full batch |
| Epochs | 200 |
| Selection metric | Validation accuracy |

The learning rate and batch size grid search used zero regularization, with identical initialization within each resolution. Selected configurations were retrained from initialization using the combined training and validation sets (40 images), then evaluated on the 20 held-out test images.

## Results

| Metric | Linear · 16 × 16 | Linear · 64 × 64 |
|---|---:|---:|
| Selected learning rate | 0.001 | 0.1 |
| Selected batch size | Full batch | 5 |
| Training accuracy (before refit) | 57.89% | 100.00% |
| Validation accuracy | 57.14% | 47.62% |
| Balanced validation accuracy | 33.33% | 59.72% |
| Test accuracy | 45.00% | 55.00% |
| Balanced test accuracy | 33.33% | 48.61% |
| Correct test predictions | 9 / 20 | 11 / 20 |

Balanced accuracy is the mean of per-class recall.

| Class | 16 × 16 test recall | 64 × 64 test recall |
|---|---:|---:|
| Interior | 0% | 33.33% |
| Exterior | 100% | 100% |
| Aerial | 0% | 12.50% |

![64 × 64 test confusion matrix](notebooks/figures/linear_64_confusion.webp)

### Findings

- **Accuracy and class imbalance:** The selected 16 × 16 model predicted every validation and test image as exterior. Its accuracy matched the majority-class baseline (57.14% validation; 45.00% test).
- **Input representation:** The 64 × 64 configuration correctly classified at least one image from each class and improved both test accuracy and balanced accuracy, but still predicted exterior for 18 of 20 test images.
- **Overfitting and generalization:** The higher-resolution configuration achieved 100% training accuracy but much lower validation accuracy. Raw pixel features, the small dataset and cross-project differences are potential contributing factors.
- **Calibration:** Several incorrect predictions received near-100% softmax probabilities. High model confidence does not imply correctness.

![Evolution of learned class weights](notebooks/figures/linear_weight_evolution.webp)
At initialization, the weights are small random values. During training, gradient descent adjusts the weights to favor or penalize specific RGB intensities at each pixel location for each class.

All images use the same signed RGB scale to make changes in weight magnitude and pattern visible.

One thing to look for: the initial weights may appear almost entirely gray because they are so small relative to the trained weights. That is intentional.

### Comparison with Project 01

The previously reported kNN test accuracy was 65%, compared with 55% for the higher-resolution linear classifier. This is a provisional comparison: the exact kNN preprocessing and evaluation settings should be verified before attributing the difference to the learning mechanism.

The resolution experiment is exploratory because the test set had already been evaluated. Resolution and selected hyperparameters also changed together, so the results do not isolate the effect of resolution alone. With only one aerial validation image, balanced validation accuracy is particularly sensitive to a single prediction.

## Conclusion

This project establishes a working parametric image classification pipeline from scratch. Learning class-specific pixel weights improved on the majority-class baseline at higher resolution, but did not establish robust semantic classification across unseen architectural projects.

The next question is whether a model can learn useful intermediate representations rather than score the original pixels directly.

| Project | Learning mechanism | Computational visualization |
|---|---|---|
| 01 · kNN | Distance comparison | Pixel differences |
| 02 · Linear classifier | Parameter learning | Learned weights and pixel contributions |
| 03 · MLP (next) | Nonlinear feature learning | Hidden-layer activations |
| 04 · CNN (planned) | Spatial feature learning | Learned filters and feature maps |

## Usage

```bash
pip install -r requirements.txt
```

Run the experiment notebooks in `notebooks/` from top to bottom using the shared dataset pipeline. The original architectural dataset and metadata remain private. Figures can be regenerated locally with the dataset and trained model.

## Pixels to Worlds

An independent study of how machines learn representations of the physical world.
