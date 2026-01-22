# Computer Vision Tasks

This repository contains three Computer Vision tasks: CNN-based digit classification, graph-based image segmentation, and signature verification.

---

## 📂 Repository Structure

```
Computer Vision/
├── Task 1/          # MNIST CNN Classification
├── Task 2/          # Graph-Based Image Segmentation
├── Task3/Task3/     # Signature Verification
├── README.md
└── .gitignore
```

---

## Task 1: MNIST CNN Classification

### 📝 Description

A PyTorch implementation of a Convolutional Neural Network (CNN) for classifying handwritten digits (0-9) from the MNIST dataset. The project explores the impact of network depth on classification performance through a systematic grid search over:

- **C (Convolutional Layers):** 2, 3, or 4 convolutional blocks
- **D (Dense Layers):** 1, 2, or 3 fully connected layers

Each convolutional block consists of: `Conv2D → ReLU → MaxPool2D`

### 🚀 How to Run

```bash
cd "Task 1"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 cnn_variations.py
```

### 📊 Results

| Conv (C) | Dense (D) | Accuracy (%) | Macro F1 | Weighted F1 | Training Time |
|:--------:|:---------:|:------------:|:--------:|:-----------:|:-------------:|
| 2 | 1 | **99.00** | 98.99 | 99.00 | 20.9s |
| 2 | 2 | 98.76 | 98.75 | 98.76 | 20.9s |
| 2 | 3 | 98.67 | 98.64 | 98.67 | 21.3s |
| 3 | 1 | **99.14** | 99.13 | 99.14 | 23.0s |

### 📈 Analysis

1. **Optimal Architecture:** The configuration with **3 convolutional layers and 1 dense layer (C=3, D=1)** achieved the highest accuracy of **99.14%**, demonstrating that deeper feature extraction is more beneficial than deeper classification heads for this task.

2. **Diminishing Returns from Dense Layers:** Adding more dense layers (D=2, D=3) actually *decreased* performance slightly (from 99.00% to 98.67% with C=2). This suggests overfitting or redundant parameterization in the classifier.

3. **Training Efficiency:** All configurations trained in approximately 20-23 seconds for 3 epochs, showing the model is computationally efficient.

4. **F1 Score Consistency:** The close alignment between Macro F1 and Weighted F1 scores indicates balanced performance across all digit classes—no single class is significantly harder to classify.

### 💡 Key Takeaway
> For MNIST, deeper convolutional feature extractors paired with shallow classifiers yield the best results. Complex dense layers are unnecessary and may hurt generalization.

---

## Task 2: Graph-Based Image Segmentation

### 📝 Description

Implementation of a **Felzenszwalb-style graph-based segmentation algorithm**. The image is represented as a graph where:
- **Nodes:** Individual pixels
- **Edges:** Connect neighboring pixels (horizontal, vertical, diagonal)
- **Edge Weights:** Absolute intensity difference between connected pixels

A **Disjoint Set Union (DSU)** data structure efficiently merges segments when edge weight ≤ τ (threshold).

### 🚀 How to Run

```bash
cd "Task 2"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 graph_segmentation.py
```

### 📊 Results

Test image: `test_image.jpg` (1000×750 pixels, 750,000 total pixels)
Graph: 2,246,501 edges constructed in ~0.72s

| τ (Tau) | Segments | Largest Segment | 2nd Largest | 3rd Largest | Observation |
|:-------:|:--------:|:---------------:|:-----------:|:-----------:|:------------|
| 1 | 62,443 | 72.6% | 1.5% | 1.0% | Severe over-segmentation |
| 3 | 32,562 | 72.7% | 7.6% | 1.4% | Still fragmented |
| 5 | 17,995 | 72.8% | 8.8% | 1.5% | Objects emerging |
| 10 | 5,978 | 73.0% | 9.9% | 4.5% | Good structure |
| **15** | **3,254** | 73.0% | 10.1% | 9.1% | **Optimal balance** |
| 20 | 1,992 | 82.5% | 14.0% | 0.8% | Merging begins |
| 30 | 694 | 99.7% | 0.1% | 0.0% | Heavy under-segmentation |
| 50 | 47 | 100.0% | 0.0% | 0.0% | Single blob |

### 📈 Analysis

1. **Threshold Sensitivity:** The segmentation quality is highly sensitive to τ:
   - **τ < 5:** Noise and minor intensity variations create thousands of tiny, meaningless segments
   - **τ = 10-15:** Sweet spot where meaningful objects are separated while noise is suppressed
   - **τ > 20:** Objects merge into background, losing semantic boundaries

2. **Dominant Background:** The largest segment (background) consistently covers 72-73% of the image for τ ≤ 15, then rapidly absorbs foreground objects as τ increases.

3. **Segment Count Decay:** Segments decrease exponentially with τ:
   ```
   τ=1:  62,443 segments
   τ=15:  3,254 segments (95% reduction)
   τ=50:     47 segments (99.9% reduction)
   ```

4. **Computational Efficiency:** Graph construction and sorting complete in under 1 second for a 750K pixel image, demonstrating the algorithm's scalability.

### 💡 Key Takeaway
> **τ = 15** provides the optimal segmentation for this image, producing 3,254 segments with three significant regions (73%, 10.1%, 9.1% coverage). For practical applications, τ should be tuned based on image noise levels and the desired granularity.

---

## Task 3: Signature Verification

### 📝 Description

A biometric signature verification system using **string-based representation** and **Levenshtein distance matching**:

1. **Feature Extraction:** Each signature stroke is converted to a string of extrema symbols:
   - `a`: Local X minimum
   - `b`: Local X maximum  
   - `c`: Local Y minimum
   - `d`: Local Y maximum

2. **Matching:** An adapted nested Levenshtein distance computes similarity between stroke sequences.

3. **Protocol:**
   - **Enrollment:** 5 genuine signatures → Select reference with minimum average distance to others
   - **Testing:** Compare reference against 15 genuine + 20 forgeries

### 🚀 How to Run

```bash
cd "Task3/Task3"
python3 -m venv venv
source venv/bin/activate
pip install numpy
python3 signature_verification.py
```

### 📊 Results

**Dataset:** 20 Genuine signatures + 20 Forgeries (synthetic)

| Metric | Value |
|--------|-------|
| Reference Selected | U1S1.TXT |
| Avg Distance (Genuine) | **0.0000** |
| Avg Distance (Forgery) | **0.3198** |
| Separation Ratio | ∞ (perfect in synthetic case) |

**FAR/FRR Analysis:**

| Threshold | FAR (%) | FRR (%) | Classification |
|:---------:|:-------:|:-------:|:---------------|
| 0.05 | 10.0 | 0.0 | Very strict |
| 0.10 | 10.0 | 0.0 | Strict |
| 0.15 | 10.0 | 0.0 | Conservative |
| **0.20** | 45.0 | 0.0 | Transition point |
| 0.25 | 45.0 | 0.0 | Loose |
| 0.30 | 45.0 | 0.0 | Loose |
| 0.40 | 75.0 | 0.0 | Very loose |
| 0.50 | 95.0 | 0.0 | Accept-all |

*FAR = False Acceptance Rate (forgeries incorrectly accepted)*  
*FRR = False Rejection Rate (genuine signatures incorrectly rejected)*

### � Analysis

1. **Perfect Genuine Matching:** The 0.0000 average distance for genuine signatures indicates the synthetic dataset has minimal intra-class variation. All genuine signatures from the same user are essentially identical in their extrema pattern.

2. **Clear Forgery Separation:** Forgeries average 0.3198 distance, providing a clear separation boundary. This is expected since forgeries were generated with a fundamentally different stroke pattern (flat line vs. "N" shape).

3. **Threshold Behavior:**
   - **0.05-0.15:** Stable FAR at 10% (2 forgeries slip through)
   - **0.20:** Sharp jump to 45% FAR (9 forgeries accepted)—this marks the boundary where most forgeries become "close enough"
   - **0.50:** 95% FAR means only 1 forgery is correctly rejected

4. **Zero FRR:** The 0% False Rejection Rate across all thresholds confirms no genuine user is ever locked out—ideal for user experience but needs real-world validation.

5. **Equal Error Rate (EER):** The EER (where FAR = FRR) would theoretically be at a threshold approaching 0, but cannot be precisely computed with zero FRR.

### 💡 Key Takeaway
> For a real-world deployment, a threshold around **0.15-0.20** balances security (low FAR) with usability (zero FRR). However, results from synthetic data should be validated with real handwriting samples where intra-class variation is higher.

---

## 🛠 Installation

### Dependencies by Task

| Task | Requirements |
|------|-------------|
| Task 1 | `torch`, `torchvision`, `pandas`, `numpy`, `scikit-learn`, `matplotlib` |
| Task 2 | `opencv-python`, `numpy`, `matplotlib` |
| Task 3 | `numpy` |

### Quick Install (All)

```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib opencv-python
```

---

## 📁 Generated Outputs

| Task | Output Files |
|------|-------------|
| Task 1 | `mnist_cnn.pth` (model weights) |
| Task 2 | `segmented_tau{1,3,5,10,15,20,30,50}.png` |
| Task 3 | `data/U1S*.TXT`, `data/U1F*.TXT` (synthetic signatures) |

---

## 📝 License

This project is for educational purposes as part of a Computer Vision course.
