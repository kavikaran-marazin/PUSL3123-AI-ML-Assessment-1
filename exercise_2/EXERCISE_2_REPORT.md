# Experimental Report: Exercise 2 – Convolutional Neural Network Classifier

**Module:** PUSL3123 – AI and Machine Learning  
**Assessment:** Assessment 1 (Set Exercises – 50% Weighting)  
**Exercise:** Exercise 2 – Convolutional Neural Network Classifier (10 Marks)  
**Dataset:** CIFAR-10 (`torchvision.datasets.CIFAR10`)  
**Document Type:** Formal Experimental Report and Traceability Record  

---

## 1. Executive Summary

The objective of Exercise 2 is to replace the Multi-Layer Perceptron (MLP) with a Convolutional Neural Network (CNN) containing exactly three trainable layers, and critically investigate the influence of convolutional operations on image classification performance.

Using the CIFAR-10 dataset with the same seeded 45,000/5,000 train-validation partition and held-out 10,000-image test set, both models were trained with Adam ($\eta = 0.001$), batch size 64 and 15 epochs in this Exercise 2 run. The comparison is controlled within this notebook, but it is not an architecture-only comparison with Exercise 1 because the MLP architecture and training conditions differ.

### Key Experimental Findings

1. **Superior Classification Accuracy:** The 3-layer CNN achieved a test accuracy of **69.24%**, outperforming the 3-layer comparison MLP (**50.78%**) by **18.46 percentage points**.
2. **Drastic Parameter Reduction:** The CNN utilized only **25,578 trainable parameters**, compared to **820,874** in the comparison MLP, representing a **96.88% reduction** in trainable parameters.
3. **Improved Generalisation:** The CNN achieved a final training accuracy of **78.17%** and validation accuracy of **69.02%**, with training loss of **0.6246** and validation loss of **0.9395**. In comparison, the MLP achieved 74.06% training accuracy but only 50.78% validation accuracy, with validation loss increasing to 1.7805. These results indicate substantially better generalisation by the CNN on CIFAR-10.

The CNN reached its best validation accuracy (**69.76%**) at epoch 11, but the saved test loss (**0.9596**) and test accuracy (**69.24%**) were calculated using the model state at the final epoch (15). The test result therefore describes the final-epoch model, not the best-validation checkpoint.

---

## 2. Assessment Requirements and Traceability

| ID | Official Brief Requirement | Implementation Evidence | Verification Status |
|---|---|---|---|
| **REQ-1** | Develop a CNN with three trainable layers. Pooling and activation operations may be included as required. | Implemented in `model.py` (`ThreeLayerCNN`): two 2D convolutional layers and one fully connected layer. | Verified (3 weight layers) |
| **REQ-2** | Train and evaluate the CNN using the same dataset partitions as Exercise 1. | Exactly 45,000 train / 5,000 validation images partitioned via seeded `random_split`; 10,000 test images preserved. | Verified (Identical split) |
| **REQ-3** | Use comparable training settings wherever practical. | Adam ($\beta_1=0.9, \beta_2=0.999$, lr=0.001), CrossEntropyLoss, batch size 64, 15 epochs for both models in this Exercise 2 run. | Verified within Exercise 2; not identical to Exercise 1 conditions |
| **REQ-4** | Compare MLP and CNN using classification accuracy, training and validation loss, and model parameter counts. | Full epoch-by-epoch accuracy/loss histories, parameter counting, and side-by-side tables. | Verified (Recorded metrics only) |
| **REQ-5** | Discuss differences in performance and explain how convolutional operations influence image feature learning. | In-depth theoretical and empirical analysis of spatial hierarchy, weight sharing, and receptive fields. | Verified (Report Section 6) |

---

## 3. Architectural Design and Parameter Mathematical Derivation

A **trainable layer** is formally defined as a parameterized layer whose tensor weights and biases receive gradient updates during optimization. Activation functions (`ReLU`) and spatial pooling operators (`MaxPool2d`) perform fixed mathematical operations with zero learnable parameters.

### 3.1 Three-Layer CNN Architecture (`ThreeLayerCNN`)

$$\text{Input: } \mathbf{X} \in \mathbb{R}^{3 \times 32 \times 32}$$

1. **Trainable Layer 1 — 2D Convolution (`conv1`):**
   - *Specification:* `in_channels=3`, `out_channels=16`, `kernel_size=3`, `stride=1`, `padding=1`
   - *Weight Tensor:* $[16, 3, 3, 3] \implies 16 \times 3 \times 3 \times 3 = 432 \text{ weights}$
   - *Bias Tensor:* $[16] \implies 16 \text{ biases}$
   - *Layer Parameters:* $432 + 16 = \mathbf{448}$
   - *Followed by:* Non-linear activation $\text{ReLU}(\cdot)$ and spatial downsampling $\text{MaxPool2d}(2, 2)$, halving spatial dimensions:
     $$\mathbf{H}_1 \in \mathbb{R}^{16 \times 16 \times 16}$$

2. **Trainable Layer 2 — 2D Convolution (`conv2`):**
   - *Specification:* `in_channels=16`, `out_channels=32`, `kernel_size=3`, `stride=1`, `padding=1`
   - *Weight Tensor:* $[32, 16, 3, 3] \implies 32 \times 16 \times 3 \times 3 = 4,608 \text{ weights}$
   - *Bias Tensor:* $[32] \implies 32 \text{ biases}$
   - *Layer Parameters:* $4,608 + 32 = \mathbf{4,640}$
   - *Followed by:* Non-linear activation $\text{ReLU}(\cdot)$ and spatial downsampling $\text{MaxPool2d}(2, 2)$:
     $$\mathbf{H}_2 \in \mathbb{R}^{32 \times 8 \times 8}$$

3. **Feature Flattening:**
   - Unrolls spatial feature map into a 1D representation: $32 \times 8 \times 8 = 2,048 \text{ features}$.

4. **Trainable Layer 3 — Fully Connected Output Layer (`fc`):**
   - *Specification:* `in_features=2048`, `out_features=10`
   - *Weight Tensor:* $[10, 2048] \implies 10 \times 2048 = 20,480 \text{ weights}$
   - *Bias Tensor:* $[10] \implies 10 \text{ biases}$
   - *Layer Parameters:* $20,480 + 10 = \mathbf{20,490}$

$$\mathbf{\text{Total Trainable CNN Parameters}} = 448 + 4,640 + 20,490 = \mathbf{25,578}$$

---

### 3.2 Baseline Three-Layer MLP Architecture (`ThreeLayerMLP`)

$$\text{Input: Flattened } \mathbf{x} \in \mathbb{R}^{3072} \quad (32 \times 32 \times 3 = 3072)$$

1. **Trainable Layer 1 (`fc1`):**
   - $\text{Linear}(3072, 256) \implies (3072 \times 256) + 256 = \mathbf{786,688 \text{ parameters}}$
   - Followed by $\text{ReLU}(\cdot)$
2. **Trainable Layer 2 (`fc2`):**
   - $\text{Linear}(256, 128) \implies (256 \times 128) + 128 = \mathbf{32,896 \text{ parameters}}$
   - Followed by $\text{ReLU}(\cdot)$
3. **Trainable Layer 3 (`fc3`):**
   - $\text{Linear}(128, 10) \implies (128 \times 10) + 10 = \mathbf{1,290 \text{ parameters}}$

$$\mathbf{\text{Total Trainable MLP Parameters}} = 786,688 + 32,896 + 1,290 = \mathbf{820,874}$$

---

## 4. Experimental Setup & Dataset Integrity

- **Dataset Source:** CIFAR-10 via `torchvision.datasets.CIFAR10`.
- **Normalization:** Per-channel mean $\mu = (0.4914, 0.4822, 0.4465)$ and standard deviation $\sigma = (0.2470, 0.2435, 0.2616)$.
- **Partitioning Strategy:**
  - Standard training set of 50,000 images deterministically divided into:
    - **Training Subset:** 45,000 images (90%)
    - **Validation Subset:** 5,000 images (10%)
  - **Test Set:** 10,000 images preserved strictly untouched throughout training and hyperparameter selection.
- **Reproducibility Guarantee:** Random seeds fixed (`seed = 42`) across Python `random`, `numpy`, PyTorch CPU (`torch.manual_seed`), and PyTorch CUDA generators.

---


### 4.1 Architecture Comparison Caveat

The two MLPs referred to in this project are different sizes. They are not an architecture-matched control:

| Model | Architecture | Trainable parameters | Evidence |
|---|---|---:|---|
| Exercise 1 MLP | 3072 → 512 → 256 → 10 | 1,707,274 | `exercise_1/results/mlp_results.json` |
| Exercise 2 comparison MLP | 3072 → 256 → 128 → 10 | 820,874 | `exercise_2/model.py` (`ThreeLayerMLP`), `exercise_2/results/exercise_2_results.json` |

The Exercise 2 comparison MLP was trained once as recorded and has not been changed or retrained. Because the CNN and the comparison MLP also differ in parameter count, the Exercise 2 comparison is not a controlled architecture-matched experiment. The Exercise 2 MLP also uses different training settings from Exercise 1 (10 epochs and batch size 128 in Exercise 1; 15 epochs and batch size 64 in Exercise 2). Performance differences in Sections 5 and 6 should therefore be read as differences between these two specific models under the Exercise 2 settings, not as evidence that convolution alone causes the difference.


## 5. Empirical Results: All 15 Epochs Recorded

The following table presents the epoch-by-epoch training and validation metrics recorded during the verified experiment execution.

The notebook records loss and accuracy only. It does not calculate a confusion matrix, precision or recall, so those metrics are intentionally not reported here.

| Epoch | CNN Train Loss | CNN Train Acc (%) | CNN Val Loss | CNN Val Acc (%) | MLP Train Loss | MLP Train Acc (%) | MLP Val Loss | MLP Val Acc (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.4018 | 50.50 | 1.2262 | 56.50 | 1.6663 | 41.24 | 1.5646 | 44.52 |
| 2 | 1.0941 | 61.72 | 1.0922 | 62.58 | 1.4743 | 48.11 | 1.4800 | 48.70 |
| 3 | 0.9793 | 65.97 | 0.9952 | 65.16 | 1.3681 | 51.49 | 1.4544 | 48.44 |
| 4 | 0.9066 | 68.63 | 0.9581 | 67.32 | 1.2904 | 54.23 | 1.4237 | 49.66 |
| 5 | 0.8527 | 70.51 | 0.9539 | 67.52 | 1.2182 | 56.62 | 1.4279 | 50.60 |
| 6 | 0.8149 | 71.70 | 0.9468 | 67.38 | 1.1554 | 59.13 | 1.4241 | 50.92 |
| 7 | 0.7764 | 73.04 | 0.9424 | 67.42 | 1.0962 | 61.18 | 1.4189 | 52.06 |
| 8 | 0.7491 | 74.14 | 0.9165 | 68.50 | 1.0413 | 62.98 | 1.4625 | 52.18 |
| 9 | 0.7233 | 74.91 | 0.9427 | 68.36 | 0.9903 | 64.84 | 1.4855 | 50.82 |
| 10 | 0.7047 | 75.66 | 0.9357 | 68.28 | 0.9403 | 66.38 | 1.5266 | 50.98 |
| 11 | 0.6826 | 76.25 | 0.9138 | 69.76 | 0.8919 | 68.20 | 1.5496 | 51.48 |
| 12 | 0.6615 | 77.20 | 0.9339 | 69.40 | 0.8460 | 69.58 | 1.6195 | 50.18 |
| 13 | 0.6530 | 77.21 | 0.9527 | 69.04 | 0.8077 | 71.29 | 1.6558 | 50.04 |
| 14 | 0.6364 | 77.88 | 0.9673 | 68.88 | 0.7595 | 72.85 | 1.7371 | 51.66 |
| 15 | 0.6246 | 78.17 | 0.9395 | 69.02 | 0.7322 | 74.06 | 1.7805 | 50.78 |

### 5.1 Final Evaluation Summary (Requirement 4)

| Metric | 3-Layer MLP Baseline | 3-Layer CNN (Exercise 2) | Difference |
|---|---:|---:|---:|
| Trainable Parameters | 820,874 | **25,578** | **-96.88%** |
| Final Training Loss | 0.7322 | **0.6246** | -0.1076 |
| Final Validation Loss | 1.7805 | **0.9395** | -0.8410 |
| Final Training Accuracy | 74.06% | **78.17%** | +4.11 percentage points |
| Final Validation Accuracy | 50.78% | **69.02%** | +18.24 percentage points |
| Final Test Accuracy | 50.78% | **69.24%** | +18.46 percentage points |
| Final Test Loss | 1.7687 | **0.9596** | -0.8091 |

---

## 6. Critical Discussion: Convolutional Operations & Feature Learning (Requirement 5)

### 6.1 Spatial Locality and Inductive Bias
Natural photographic images possess a foundational statistical property known as **spatial locality**: adjacent pixels exhibit intense statistical mutual information (forming visual edges, gradients, and textures), whereas widely separated pixels have near-zero direct correlation.
- **The MLP's Structural Defect:** Flattening a $32 \times 32 \times 3$ image into a 3,072-dimensional vector irrevocably severs the 2D spatial coordinates $(x, y)$. The linear matrix multiplication $W \mathbf{x}$ assumes that pixel $(0, 0)$ is as structurally related to pixel $(31, 31)$ as it is to its immediate neighbor $(0, 1)$. To learn spatial concepts, the MLP must independently discover pixel neighbor relationships through brute-force optimization, leading to inefficient learning and poor data efficiency.
- **The CNN's Inductive Bias:** A convolutional layer slides small $3 \times 3$ kernel tensors over the spatial lattice. Computations are restricted exclusively to local receptive fields. The model inherently embeds the prior knowledge (inductive bias) that local pixel patterns matter, enabling rapid, targeted visual feature extraction.

### 6.2 Weight Sharing and Translation Equivariance
In an image classification task, an object feature (e.g., an animal's eye or a vehicle's tire) possesses identical semantic meaning regardless of whether it appears in the top-left or bottom-right corner of the image frame.
- **Weight Sharing:** Unlike the dense layer where every single input-output connection possesses an independent weight scalar, a CNN applies the **exact same kernel filter** across every spatial window of the image. 
- **Parameter Efficiency:** Because the weights are tied, 16 filters in the first layer require only 448 parameters, yet they process $32 \times 32 \times 3 = 3,072$ inputs. As proven in our experiment, this reduces the parameter count from 820,874 down to 25,578.
- **Translation Equivariance:** If an input pattern shifts by $(\Delta x, \Delta y)$, its response on the feature map shifts by the exact same offset: $f(g(x)) = g(f(x))$. When paired with `MaxPool2d`, the network acquires **local translation invariance**, ensuring that minor shifts or object movements do not perturb the classification decision.

### 6.3 Analysis of Overfitting and Generalisation Gap

The experimental results demonstrate different generalisation behaviours between the MLP and CNN architectures.

- **MLP Generalisation:** The MLP training loss continuously decreased from 1.6663 to 0.7322, while its training accuracy increased from 41.24% to 74.06%. However, its validation accuracy remained around 50–52%, reaching a maximum of 52.18% at Epoch 8. Validation loss increased from 1.5646 to 1.7805 by Epoch 15. This divergence between training and validation performance indicates overfitting, suggesting that the MLP learned training-specific patterns that did not generalise effectively to unseen data.

- **CNN Generalisation:** The CNN achieved a final training accuracy of 78.17% and validation accuracy of 69.02%. Its best validation accuracy was 69.76% at Epoch 11. Training loss decreased consistently, while validation loss fluctuated between epochs but remained substantially lower than the MLP's final validation loss. The saved test accuracy of 69.24% was obtained by evaluating the final epoch-15 model, rather than restoring the epoch-11 best-validation state; it is therefore not a best-checkpoint test result.

- **Comparative Interpretation:** The CNN demonstrated stronger generalisation than the MLP. Its convolutional structure uses local receptive fields and shared weights, which reduce the number of trainable parameters and introduce useful spatial inductive biases for image classification. The experimental results support the effectiveness of these architectural properties for CIFAR-10 classification.

The comparison is not a fully controlled architecture-only experiment. The comparison MLP is `3072 → 256 → 128 → 10` with 820,874 parameters, whereas Exercise 1 uses `3072 → 512 → 256 → 10` with 1,707,274 parameters. This notebook also uses batch size 64 and 15 epochs, while Exercise 1 used batch size 128 and 10 epochs. These differences affect optimisation, capacity and the amount of training, so the results compare the recorded CNN with this smaller MLP under the recorded settings; they do not isolate convolution as the only causal difference. Exercise 1's separately recorded MLP test accuracy was 52.94%, but it must not be combined with the 50.78% Exercise 2 comparison-MLP result as though the experiments were controlled replicates.

The CNN test accuracies reported across the project also come from separate experiments: Exercise 2 reports 69.24%, Exercise 3's baseline reports 69.39%, and Exercise 4's medium configuration reports 68.95%. They use separate experiment executions and should not be treated as one identical CNN run or substituted for one another.


### 6.4 Hierarchical Feature Representation
The two-stage convolutional hierarchy implemented in `ThreeLayerCNN` reflects biological visual processing:
1. **Low-Level Primitives (`conv1`):** The 16 kernels learn localized spatial derivatives—detecting horizontal/vertical edges, color opponency, and high-contrast boundaries directly from the raw RGB channels.
2. **Intermediate Representations (`conv2`):** By taking the pooled $16 \times 16$ feature maps from Layer 1, the 32 kernels in Layer 2 combine basic edge primitives into composite visual tokens—such as curvatures, parallel lines, textures, and corner intersections.
3. **Global Spatial Summarization (`MaxPool2d`):** The two pooling operations compress the spatial footprint from $32 \times 32$ to $8 \times 8$, expanding the effective receptive field so that individual units in Layer 2 perceive broader multi-pixel contextual regions of the original image.
4. **Classification Readout (`fc`):** The final dense layer acts as a soft linear decision maker, weighting the presence of detected composite features to produce logits for the 10 target classes.

---

## 7. Submission Artifacts

All corresponding source files for Exercise 2 are organized in the project workspace:

- **Jupyter Notebook:** [`../notebooks/Exercise_2_CNN.ipynb`](../notebooks/Exercise_2_CNN.ipynb).
- **Model Definitions:** [`model.py`](model.py) (`ThreeLayerCNN`, `ThreeLayerMLP`, `count_trainable_parameters`).
- **Training Pipeline:** [`train.py`](train.py).
- **Visualization Artifact:** [`exercise_2_cnn_vs_mlp_curves.png`](exercise_2_cnn_vs_mlp_curves.png) (Training and validation loss and accuracy comparative curves).
- **Traceability Documentation:** This report and [`../docs/assessment-requirements.md`](../docs/assessment-requirements.md).
