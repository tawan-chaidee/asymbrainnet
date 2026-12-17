# AsymBrainNet: Symmetry-Aware Multi-Plane Transformer for 3D Brain Herniation Classification

**AsymBrainNet** is a 3D CT classification architecture for detecting brain herniation under small-data (~500 scans, ~21% positive) and limited-compute constraints. By combining a weight-shared 2D CNN slice encoder, CrossViT-style axial–sagittal fusion, a dedicated **Symmetry Attention** layer, and **mirrored contrastive learning**, AsymBrainNet outperforms the CVPR 2022 M3T baseline across every metric while cutting model size by **2.7×** and compute by **28×**.

### Key Results (5-Fold Stratified Cross-Validation)

| Metric | M3T Baseline (CVPR 2022) | **AsymBrainNet (Ours)** | Delta |
| --- | ---: | ---: | ---: |
| **PR-AUC** *(primary)* | 0.32 | **0.62** | **+0.30** |
| **ROC-AUC** | 0.70 | **0.90** | **+0.20** |
| **F1 Score** | 0.73 | **0.87** | **+0.14** |
| **Accuracy** | 0.91 | **0.95** | **+0.04** |
| **Parameters** | ~29.2M | **~10.9M** | **2.7× smaller** |
| **Compute (`fvcore`)** | ~938 GFLOPs | **~34 GFLOPs** | **28× lower** |

---

## Problem & Motivation

Brain herniation is a life-threatening emergency caused by elevated intracranial pressure, where rapid triage on head CT is critical. Training 3D deep learning models on clinical CT faces four coupled challenges:

1. **Severe class imbalance & small sample size:** ~100 herniation-positive cases out of ~500 CT series (~21% positive), with non-herniation controls spanning multiple structural conditions that visually overlap with herniation.
2. **Lower soft-tissue contrast than MRI:** CT scans exhibit weaker soft-tissue separation and heterogeneous slice thickness (e.g., 1.0–1.25 mm).
3. **Prohibitive 3D CNN compute:** Volumetric baselines such as M3T require ~29M parameters and ~938 GFLOPs per volume.
4. **Underused clinical prior:** Brain herniation is characterized by **hemispheric asymmetry and midline shift**, which generic 3D classifiers must rediscover from scratch on limited data.

AsymBrainNet addresses these directly through two design hypotheses:
- **Multi-plane slice tokenization** (axial + sagittal) with CrossViT fusion preserves volumetric context at a fraction of 3D CNN cost.
- **Explicit symmetry inductive biases**—both inside attention and in the training objective—amplify subtle asymmetry cues without increasing parameter count or FLOPs.

---

## Architecture

Each CT volume is standardized to `(128, 128, 128)` via bicubic anti-aliased resizing, top/bottom zero padding, and soft-tissue Hounsfield Unit windowing (level **40 HU**, width **80 HU**). During training, in-plane random affine augmentations (±30° rotation, ±10% translation, 0.9–1.1× scale) simulate acquisition and anatomical variance.

```mermaid
flowchart LR
    V["3D CT Volume<br/>(128 × 128 × 128)"] --> S["Sagittal Slices (128)"]
    V --> A["Axial Slices (128)"]

    S --> E1["Shared EfficientNet-B0<br/>+ 2-Layer MLP Projection"]
    A --> E2["Shared EfficientNet-B0<br/>+ 2-Layer MLP Projection"]

    E1 --> P1["[CLS_sag, T_sag] + Sinusoidal PE"]
    E2 --> P2["[CLS_ax, T_ax] + Sinusoidal PE"]

    P1 --> SYM["Symmetry Attention Layer<br/>(Q: seq, K/V: reversed seq)<br/>+ Self-Attention"]
    P2 --> SA["Self-Attention Layers"]

    SYM --> X["CrossViT Cross-Plane Fusion<br/>(× k stacked blocks)"]
    SA --> X

    X --> OUT["Merged CLS Representation<br/>→ Classification + Contrastive Head"]
```

### 1. Weight-Shared Multi-Plane Feature Extraction
Rather than running a heavy 3D CNN over the volume, AsymBrainNet slices the volume along the **sagittal** and **axial** planes and passes every slice through a single pretrained **EfficientNet-B0** 2D backbone (reusing weights across planes). A non-linear projection (`Linear → ReLU → Linear`) maps each slice feature into a $d$-dimensional token, prepended with learnable `CLS_sag` / `CLS_ax` tokens and sinusoidal positional encodings.

### 2. Symmetry Attention Encoder Layer
In the initial sagittal Transformer block, AsymBrainNet replaces standard self-attention with a **Symmetry Attention** layer. Given a token sequence $X$, positional encoding and LayerNorm are applied to both $X$ and its reversed sequence $\text{reverse}(X)$; multi-head attention then queries the forward sequence against the reversed keys and values:

$$\vec{X} = \text{LN}(\text{PE}(X)), \qquad \vec{X}_{\text{rev}} = \text{LN}(\text{PE}(\text{reverse}(X)))$$

$$\tilde{X} = \text{MHA}\!\left(\vec{X},\, \vec{X}_{\text{rev}},\, \vec{X}_{\text{rev}}\right)$$

Because the sagittal plane traverses left-to-right across hemispheres, attending between forward and reversed slice order directly exposes hemispheric asymmetry at **zero extra parameter or FLOP cost**.

### 3. CrossViT Cross-Plane Fusion
After intra-plane encoding, **CrossViT cross-attention** exchanges each branch's `CLS` token with the slice tokens of the opposite plane, fusing axial and sagittal context across $k$ stacked blocks into a unified volumetric representation.

### 4. Two-Step Optimization & Mirrored Contrastive Learning
Each training batch runs a two-step update with separate `AdamW` optimizers (weight decay `0.05`, `CosineAnnealingWarmRestarts` with $T_0 = 10$):

1. **Classification step:** `BCEWithLogitsLoss` (positive class weight `1.1`) paired with `WeightedRandomSampler` to counter class imbalance.
2. **Asymmetry contrastive step:** Each scan $x$ (label $t \in \{0, 1\}$) is paired with its horizontally flipped copy $x'$. Both pass through the shared encoder $f_\theta$ to produce embeddings $e = f_\theta(x)$ and $e' = f_\theta(x')$ with Euclidean distance $D = \|e - e'\|_2$:

$$\mathcal{L}_{\text{contra}} = (1 - t)\, D^2 + t\,\bigl[\max(0,\, m - D)\bigr]^2$$

- **Non-herniation ($t = 0$):** pulls $e$ and $e'$ together, enforcing mirror invariance on symmetric anatomy.
- **Herniation ($t = 1$):** pushes $e$ and $e'$ apart up to margin $m > 0$, amplifying structural asymmetry.

---

## Experimental Results & Ablation Progression

Models were evaluated via **5-fold stratified cross-validation**, selecting checkpoints by **PR-AUC** (primary metric under class imbalance). GFLOPs were profiled with `fvcore`.

| Model Configuration | Params ↓ | GFLOPs ↓ | PR-AUC ↑ | ROC-AUC ↑ | Accuracy ↑ | F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M3T Baseline *(ResNet + Multi-plane + Transformer)* | ~29.2M | ~938 | 0.32 | 0.70 | 0.91 | 0.73 |
| SwinUNETR + SACA | ~17.5M | ~20 | 0.35 | 0.79 | 0.89 | 0.75 |
| M3T + Contrastive | ~29.2M | ~938 | 0.48 | 0.71 | 0.72 | 0.70 |
| EffNet-B0 + Transformer + Contrastive | ~5.4M | ~17 | 0.43 | 0.79 | 0.92 | 0.79 |
| EffNet-B0 + Transformer + Multi-plane + Contrastive | ~6.6M | ~34 | 0.52 | 0.85 | 0.94 | 0.83 |
| EffNet-B0 + CrossViT Multi-plane + Contrastive | ~10.9M | ~34 | 0.58 | 0.89 | 0.94 | 0.86 |
| **AsymBrainNet *(+ Symmetry Attention)*** | **~10.9M** | **~34** | **0.62** | **0.90** | **0.95** | **0.87** |

### Key Takeaways
- **Backbone efficiency:** Replacing M3T's 3D/ResNet pipeline with a weight-shared EfficientNet-B0 slice encoder cut compute by **~28×** while improving ROC-AUC and F1.
- **Multi-plane + CrossViT fusion:** Adding axial–sagittal inputs and CrossViT cross-plane attention drove the largest jump in class separation (PR-AUC `0.43 → 0.58`, ROC-AUC `0.79 → 0.89`).
- **Symmetry Attention gain at zero extra cost:** Adding the Symmetry Attention layer on top of CrossViT fusion improved PR-AUC from **0.58 → 0.62**, ROC-AUC from **0.89 → 0.90**, and F1 from **0.86 → 0.87** with identical parameter count and GFLOPs.

---

## Interpretability via Attention Rollout

To verify that the network focuses on anatomically plausible regions, self-attention weights across all Transformer layers (257 tokens: `CLS` + 128 axial + 128 sagittal) are aggregated using recursive **attention rollout**:

$$\bar{A}(l_i) = \begin{cases} A(l_i) & i = 1 \\ A(l_i)\,\bar{A}(l_{i-1}) & i > 1 \end{cases}$$

Axial and sagittal attention distributions are projected across planes via column-wise averaging, and coronal attention maps are synthesized via outer products of axial and sagittal weights. Across herniation cases, rollout maps consistently concentrate on the **central midline** (midline shift / subfalcine regions) and the **foramen magnum / tonsillar region**, with pronounced left–right hemispheric asymmetry in sagittal slices.

---

## Limitations & Future Work

- **Single-center internal validation:** Results reflect 5-fold cross-validation on ~500 CT series from a single clinical distribution; multi-center external validation is required to confirm generalization.
- **Cross-modality baseline gap:** Comparison baselines (M3T, SwinUNETR + SACA) were originally designed for MRI, so part of their gap on CT may reflect modality mismatch in addition to architecture.
- **Clinical translation:** Attention rollout provides qualitative localization but is not proof of clinical reasoning; prospective radiologist-in-the-loop evaluation and probability calibration remain necessary prior to clinical deployment.

---

## References

- Jang & Hwang, [*M3T: Three-Dimensional Medical Image Classifier Using Multi-Plane and Multi-Slice Transformer*](https://openaccess.thecvf.com/content/CVPR2022/papers/Jang_M3T_Three-Dimensional_Medical_Image_Classifier_Using_Multi-Plane_and_Multi-Slice_Transformer_CVPR_2022_paper.pdf), CVPR 2022.
- Chen et al., [*CrossViT: Cross-Attention Multi-Scale Vision Transformer for Image Classification*](https://arxiv.org/abs/2103.14899), ICCV 2021.
- Abnar & Zuidema, [*Quantifying Attention Flow in Transformers*](https://arxiv.org/abs/2005.00928), ACL 2020.

---

### Scope & Disclosure

This repository is a public research write-up summarizing a 2024 B.Sc. senior project; it is not an official publication or a clinical diagnostic tool. To protect patient privacy and respect institutional data agreements, all institutional identifiers, patient demographics, and patient-derived CT images are omitted, and reported metrics are rounded aggregate cross-validation figures.
