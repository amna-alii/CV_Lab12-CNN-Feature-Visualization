# CV_Lab12-CNN-Feature-Visualization
## CNN Feature Visualization, Parameter Audit & Critical Analysis

**Course:** Deep Learning & Computer Vision, Practical Laboratory Assignment
**Author:** Amna Ali (FA23-BAI-060)
**Notebook:** `CNN_Feature_Visualization_Lab_1.ipynb`

A hands-on lab that opens up the building blocks of a CNN. It implements convolution, ReLU and pooling from scratch in NumPy and visualizes what each stage does to an image. It then audits the parameter counts of two small Keras models, and finishes with evidence-backed answers to five conceptual questions.

---

## What the notebook covers

| Part | Content |
|---|---|
| **0. Setup** | Imports, image loading (grayscale, resized to 256×256, normalized to [0, 1]). |
| **I. Filter pipeline** | Five custom 3×3 kernels run through four stages (A: Conv, B: ReLU, C: 2×2 MaxPool, D: 2×2 AvgPool), shown as a **5 × 4 feature-map grid**. |
| **II. Parameter audit** | Model A (3×3 kernels, max pooling) vs Model B (5×5 kernels, average pooling). Parameters are counted by hand, then checked against `model.summary()`. |
| **III. Critical analysis** | Five questions, each with an evidence cell (code) and a written answer. |

### Part I: kernels and operations

**Kernels:** Horizontal Edge (Sobel), Vertical Edge (Sobel), Sharpen, Gaussian Blur, Emboss.

**Operations (NumPy, no DL framework):**
- `conv2d`: 3×3 cross-correlation, stride 1, "same" output via reflect padding, no bias. It is validated against `cv2.filter2D` with an assertion.
- `relu`, `leaky_relu`, `sigmoid`.
- `pool2x2`: non-overlapping 2×2 max or average pooling, stride 2.

**Naming note:** kernels are named by the edges they respond to. "Horizontal" is Sobel-Y and "Vertical" is Sobel-X.

**Plot conventions:** Stage A uses a diverging colormap (`RdBu_r`) symmetric around 0. Stages B, C and D share one grey scale per row, so brightness is directly comparable.

### Part II: parameter audit

Architecture: `Input 32×32×3 → Conv(5) → ReLU → Pool → Conv(10) → ReLU → Pool → GlobalAvgPool → Dense(10)`

| Model | Kernel | Pooling | Manual count | Keras count |
|---|---|---|---|---|
| A (Standard) | 3×3 | Max | 710 | 710 |
| B (Large Kernel) | 5×5 | Average | 1,750 | 1,750 |

Formulas: Conv = `(Kh × Kw × Cin + 1) × Cout`, Dense = `(Nin + 1) × Nout`. Pooling, ReLU and GAP have 0 parameters.

### Part III: questions and key findings

| # | Topic | Key result |
|---|---|---|
| 1 | ReLU blackout and alternatives | About 48–51% of Sobel responses are negative and get zeroed by ReLU. Leaky ReLU keeps them at 10% strength. Sigmoid maps 0 to 0.5 and saturates. |
| 2 | Max vs average pooling | Max pooling keeps sparse, bright edge peaks. Average pooling dilutes them (the Horizontal Edge peak drops to ~87%). On dark ink over white, max pooling loses ~58% of the ink, while average pooling preserves it. |
| 3 | Parameter explosion and receptive field | Going from A to B adds **146.48%** parameters. Two stacked 3×3 layers give a 5×5 receptive field, with about 28% fewer weights when channels are equal. In this lab's small, unequal channel counts the saving is partial. |
| 4 | Operation order | Conv→ReLU→MaxPool equals Conv→MaxPool→ReLU (verified with `np.array_equal`), and ReLU runs on 4× fewer elements. This does **not** hold for average pooling. |
| 5 | Filter redundancy debugging | Identical or constant initialization gives cosine similarity 1.0 and identical gradients. A large negative bias gives dead ReLUs. Fixes: He init, lower or scheduled learning rate, BatchNorm, Leaky ReLU. |

---

## Requirements

- Python 3.9+
- `numpy`, `pandas`, `matplotlib`
- `opencv-python`
- `tensorflow` (Keras, used only in Part II)
- Jupyter Notebook or JupyterLab

```bash
pip install numpy pandas matplotlib opencv-python tensorflow jupyter
```

## How to run

1. Place the notebook in a folder. Optionally add your own image next to it.
2. Open it with `jupyter notebook CNN_Feature_Visualization_Lab_1.ipynb`.
3. Run **Kernel → Restart & Run All**.

**Using your own image:** set `IMAGE_PATH` (default `"building.jpg"`) in the Part 0 cell. If the file isn't found, the notebook falls back to a **synthetic building facade** (a grid of windows, sills and mullions with a lighting gradient and noise), so it runs out of the box. The results quoted above come from the synthetic image, so they will differ with a different input.

## Outputs

- `cnn_feature_grid_5x4.png`: the 5 × 4 feature-map grid, saved at 150 dpi.
- Inline plots, audit tables and the summary table at the end of the notebook.

## Reproducibility

Seeds are fixed (`np.random.seed(42)`, `tf.random.set_seed(42)`). Every number quoted in the written answers is computed by code in the notebook.
