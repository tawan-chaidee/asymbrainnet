# AsymBrainNet

**Symmetry-Aware Multi-Plane Transformer for 3D Brain Herniation Classification**

AsymBrainNet is a 3D CT classifier designed for small, imbalanced clinical datasets (~500 scans, ~21% positive). By combining a weight-shared 2D slice encoder, CrossViT axial–sagittal fusion, and explicit **symmetry inductive biases**, it outperforms the CVPR 2022 M3T baseline across every metric—using **2.7× fewer parameters** and **28× less compute**.

### Headline Results *(5-Fold Stratified CV)*

| Metric | M3T Baseline *(CVPR 2022)* | **AsymBrainNet** | Improvement |
| --- | ---: | ---: | ---: |
| **PR-AUC** *(primary)* | 0.32 | **0.62** | **+0.30** |
| **ROC-AUC** | 0.70 | **0.90** | **+0.20** |
| **F1 Score** | 0.73 | **0.87** | **+0.14** |
| **Accuracy** | 0.91 | **0.95** | **+0.04** |
| **Parameters** | ~29.2M | **~10.9M** | **2.7× smaller** |
| **Compute** *(`fvcore`)* | ~938 GFLOPs | **~34 GFLOPs** | **28× lower** |

---

## Why This Problem Is Hard

Brain herniation is a time-critical emergency driven by elevated intracranial pressure. Automating triage on head CT is difficult because four constraints compound at once:

- **Small, imbalanced data:** ~100 positive scans out of ~500 CT series (~21%), with non-herniation controls that visually overlap with herniated anatomy.
- **Low soft-tissue contrast:** Head CT has weaker soft-tissue separation than MRI and variable slice thickness (1.0–1.25 mm).
- **Heavy 3D baselines:** Volumetric models like M3T require ~29M parameters and ~938 GFLOPs per scan—impractical to iterate on with limited compute.
- **Unused anatomical prior:** Herniation produces **hemispheric asymmetry and midline shift**, yet standard 3D networks must rediscover symmetry from scratch on a few hundred examples.

**Core idea:** Replace dense 3D convolutions with multi-plane slice tokenization, and bake hemispheric symmetry directly into both **attention** and **contrastive training**.

---

## Architecture

Each volume is standardized to `(128, 128, 128)` using anti-aliased bicubic resizing, top/bottom zero padding, and soft-tissue windowing (**level 40 HU, width 80 HU**). Training applies in-plane random affine augmentations (±30° rotation, ±10% shift, 0.9–1.1× scale).

```mermaid
flowchart LR
    V["3D CT Volume<br/>128 × 128 × 128"] --> S["128 Sagittal Slices"]
    V --> A["128 Axial Slices"]

    S --> E1["Shared EfficientNet-B0<br/>+ 2-Layer MLP Projection"]
    A --> E2["Shared EfficientNet-B0<br/>+ 2-Layer MLP Projection"]

    E1 --> P1["[CLS_sag, T_sag] + Sinusoidal PE"]
    E2 --> P2["[CLS_ax, T_ax] + Sinusoidal PE"]

    P1 --> SYM["Symmetry Attention<br/>(Q: seq, K/V: reversed seq)<br/>+ Self-Attention"]
    P2 --> SA["Self-Attention Layers"]

    SYM --> X["CrossViT Cross-Plane Fusion<br/>(× k stacked blocks)"]
    SA --> X

    X --> OUT["Merged CLS Embedding<br/>→ BCE + Contrastive Heads"]
```

### 1. Weight-Shared Multi-Plane Tokenization
*Preserve 3D context without 3D convolution cost.*
A single pretrained **EfficientNet-B0** extracts features from every axial and sagittal slice (weights shared across both planes). A 2-layer MLP (`Linear → ReLU → Linear`) projects each slice into a $d$-dimensional token, prepended with learnable `CLS` tokens and sinusoidal positional encodings.

### 2. Symmetry Attention Layer
*Expose left–right asymmetry directly inside attention—at zero extra parameter or FLOP cost.*
In the first sagittal block (which traverses left-to-right across brain hemispheres), standard self-attention is replaced with cross-attention between the forward sequence $X$ and its reversed copy $\text{reverse}(X)$:

$$\vec{X} = \text{LN}(\text{PE}(X)), \qquad \vec{X}_{\text{rev}} = \text{LN}(\text{PE}(\text{reverse}(X)))$$

$$\tilde{X} = \text{MHA}(\vec{X},\, \vec{X}_{\text{rev}},\, \vec{X}_{\text{rev}})$$

### 3. CrossViT Cross-Plane Fusion
*Fuse complementary views across planes.*
Across $k$ stacked encoder blocks, each plane's `CLS` token cross-attends to the slice tokens of the opposite plane, combining axial and sagittal context into one volumetric representation.

### 4. Two-Step Optimization & Mirrored Contrastive Learning
*Enforce mirror invariance on normal scans and mirror separation on herniated scans.*
Each batch runs two updates with separate `AdamW` optimizers (weight decay `0.05`, `CosineAnnealingWarmRestarts` with $T_0 = 10$):

1. **Classification:** `BCEWithLogitsLoss` (positive weight `1.1`) + `WeightedRandomSampler` to counter class imbalance.
2. **Contrastive asymmetry:** Each scan $x$ (label $t \in \{0, 1\}$) is paired with its horizontally flipped copy $x'$. With shared encoder embeddings $e = f_\theta(x)$, $e' = f_\theta(x')$, and Euclidean distance $D = \|e - e'\|_2$:

$$\mathcal{L}_{\text{contra}} = (1 - t) D^2 + t \max(0, m - D)^2$$

- **Non-herniation ($t = 0$):** pulls $e$ and $e'$ together.
- **Herniation ($t = 1$):** pushes $e$ and $e'$ apart by margin $m > 0$.

---

## Ablation & Model Progression

All models were evaluated with **5-fold stratified cross-validation**, selecting checkpoints by **PR-AUC** (the most informative metric under class imbalance).

| Configuration | Params ↓ | GFLOPs ↓ | PR-AUC ↑ | ROC-AUC ↑ | Accuracy ↑ | F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M3T Baseline *(ResNet + Multi-plane + Transformer)* | ~29.2M | ~938 | 0.32 | 0.70 | 0.91 | 0.73 |
| SwinUNETR + SACA | ~17.5M | ~20 | 0.35 | 0.79 | 0.89 | 0.75 |
| M3T + Contrastive | ~29.2M | ~938 | 0.48 | 0.71 | 0.72 | 0.70 |
| EffNet-B0 + Transformer + Contrastive | ~5.4M | ~17 | 0.43 | 0.79 | 0.92 | 0.79 |
| EffNet-B0 + Transformer + Multi-plane + Contrastive | ~6.6M | ~34 | 0.52 | 0.85 | 0.94 | 0.83 |
| EffNet-B0 + CrossViT Multi-plane + Contrastive | ~10.9M | ~34 | 0.58 | 0.89 | 0.94 | 0.86 |
| **AsymBrainNet *(+ Symmetry Attention)*** | **~10.9M** | **~34** | **0.62** | **0.90** | **0.95** | **0.87** |

### What Drove the Gains
1. **28× compute reduction:** Replacing M3T's 3D/ResNet backbone with a weight-shared EfficientNet-B0 slice encoder slashed FLOPs from ~938 to ~17–34 while improving ROC-AUC and F1.
2. **Biggest accuracy jump (+0.15 PR-AUC):** Adding axial–sagittal inputs and CrossViT cross-plane fusion pushed PR-AUC from `0.43 → 0.58` and ROC-AUC from `0.79 → 0.89`.
3. **Zero-cost symmetry gain (+0.04 PR-AUC):** Adding the Symmetry Attention layer lifted PR-AUC from `0.58 → 0.62` and F1 from `0.86 → 0.87` with identical parameters and GFLOPs.

---

## Interpretability: Attention Rollout

To verify the model attends to real anatomy rather than dataset artifacts, self-attention across all Transformer layers (257 tokens: `CLS` + 128 axial + 128 sagittal) is aggregated via recursive **attention rollout**:

$$\bar{A}(l_i) = \begin{cases} A(l_i) & i = 1 \\ A(l_i)\,\bar{A}(l_{i-1}) & i > 1 \end{cases}$$

Axial and sagittal weights are projected across views via column-wise averaging, and coronal maps are synthesized via their outer product. Across herniation cases, rollout maps consistently concentrate on the **central midline** (midline shift / subfalcine regions) and the **foramen magnum / tonsillar region**, with clear left–right hemispheric asymmetry in sagittal slices.

---

## Limitations & Next Steps

- **Internal validation only:** Results come from 5-fold CV on ~500 CT series from a single clinical center; multi-center external validation is needed to establish generalization.
- **Modality gap in baselines:** M3T and SwinUNETR + SACA were originally designed for MRI, so part of their drop on CT may reflect domain mismatch alongside architecture.
- **Not clinical proof:** Attention maps provide qualitative sanity checks, not clinical validation; probability calibration and prospective radiologist-in-the-loop evaluation remain required before deployment.

---

## References

- Jang & Hwang, [*M3T: Three-Dimensional Medical Image Classifier Using Multi-Plane and Multi-Slice Transformer*](https://openaccess.thecvf.com/content/CVPR2022/papers/Jang_M3T_Three-Dimensional_Medical_Image_Classifier_Using_Multi-Plane_and_Multi-Slice_Transformer_CVPR_2022_paper.pdf), CVPR 2022.
- Chen et al., [*CrossViT: Cross-Attention Multi-Scale Vision Transformer for Image Classification*](https://arxiv.org/abs/2103.14899), ICCV 2021.
- Abnar & Zuidema, [*Quantifying Attention Flow in Transformers*](https://arxiv.org/abs/2005.00928), ACL 2020.

---

### Scope & Disclosure

This write-up summarizes a 2024 B.Sc. senior project for portfolio presentation; it is not an official publication or a clinical diagnostic tool. To protect patient privacy and institutional data agreements, all hospital identifiers, patient demographics, and patient-derived CT images are omitted, and reported metrics are rounded aggregate cross-validation figures.
