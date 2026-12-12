# Training a Transformer on 500 CT Scans: Building AsymBrainNet

For my senior project, our team built a classification model that takes a 3D CT scan as input and predicts whether it contains signs associated with brain herniation.

We called the resulting model **AsymBrainNet**.

The study was shaped by five constraints:

- **Small positive class:** only about 100 of approximately 500 CT series were herniation-positive.
- **Inconsistent images:** slice thickness and visual detail varied, and some non-herniation cases resembled positive examples.
- **CT image detail:** CT provides less soft-tissue detail than MRI, making some visual differences harder to distinguish.
- **3D classification:** the model had to preserve spatial relationships across an entire volume rather than classify independent 2D images.
- **Limited computation:** the main baseline required about 29 million parameters and 940 GFLOPs.

Those constraints led us to test a Transformer-based model operating on ordered axial and sagittal image sequences rather than a full 3D convolutional network.

We also tested a task-specific idea: since brain herniation is associated with structural asymmetry and midline shift, can encoding asymmetry as part of the model improve its decisions?

## The problem

Our task treated this as binary classification: herniation-positive or non-herniation.

The positive cases represented about **20% of the dataset**. The other roughly 400 cases belonged to two non-herniation groups.

That imbalance affected how the model had to be evaluated. A classifier can reach high accuracy by becoming good at the majority class while missing many of the cases we actually care about. Accuracy alone was therefore not a sufficient result.

Slice thickness varied, including values around **1.0 to 1.25 mm**. This made the boundary between classes less obvious than the labels suggest.

## The research questions

In a nutshell, the project asked two questions:

1. **Can Transformer-based attention improve how a model uses information across a 3D CT scan?**
2. **Can the brain-specific knowledge that herniation creates asymmetry and midline shift improve classification?**

The Transformer question was primarily about representation. A 3D CNN sees the volume directly but pays for that through computation. We wanted to know whether ordered slices plus attention could retain enough spatial context at a lower cost.

The asymmetry question was about domain knowledge. Instead of expecting the network to discover every useful structural relationship from a small dataset, we gave it an explicit mechanism for comparing one part of an image sequence with a transformed version of it.

## Method

Before training, we tried to reduce differences that were unrelated to the target condition.

- Each CT volume was resized to `128 × 128 × 128` using bicubic interpolation with anti-aliasing and batched as `(N, 128, 128, 128)`.
- Zero padding was applied above and below each slice to create a more consistent spatial frame.
- CT intensity was normalised with a narrow Hounsfield Unit window centred around soft tissue and fluid, similar to the soft-tissue window radiologists use to distinguish those structures from bone and air.
- Random affine augmentation applied rotations up to ±30 degrees, translations up to ±10 percent, and scaling between 0.9 and 1.1. This data augmentation was intended to improve robustness to geometric variation and reduce overfitting on the small dataset.

These transforms varied orientation, position, and apparent size without changing the class label. The goal was to make the model less dependent on one exact presentation of a scan.

### From CT volume to axial and sagittal sequences

Instead of passing the full 3D volume through a 3D CNN, the pipeline extracted two slice sequences: axial slices and sagittal slices.

Every slice, whether axial or sagittal, passed through the same EfficientNet-B0-based 2D CNN. “Shared” means the network weights were reused rather than training a separate CNN for each plane. This extracted local image features at a lower computational cost than a large 3D convolutional network.

The CNN output was projected into a fixed-size vector. Each slice therefore became a token carrying information about one part of the scan.

```mermaid
flowchart LR
    V[3D CT volume] --> A[Axial slices]
    V --> S[Sagittal slices]
    A --> E1[2D CNN - same weights for every slice]
    S --> E2[2D CNN - same weights for every slice]
    E1 --> P1[Slice features + positional encoding]
    E2 --> P2[Slice features + positional encoding]
    P1 --> T1[Transformer encoder]
    P2 --> T2[Transformer encoder]
    T1 --> M[Merge axial and sagittal summaries]
    T2 --> M
    M --> C[Classification output]
```

Attention does not inherently know where a token appeared in a sequence. We therefore added positional encoding so the model could distinguish slice order.

A learnable `CLS` token gave each branch a place to collect a summary of its slice sequence. The Transformer encoder then used self-attention and feed-forward layers to let each slice representation draw context from the other slices.

Each plane produced one summary vector. We merged the axial and sagittal summaries into a single representation before prediction.

The main idea was that attention across the axial and sagittal slice sequences would let the model learn how different parts of the scan relate to one another. That could preserve more spatial context than treating each slice separately, while avoiding the cost of a full 3D CNN.

### Encoding asymmetry

Because herniation can create asymmetry, we gave the model two related signals.

1. **Sequence reversal:** the attention layer compared the original slice sequence with its reversed version, making order-dependent differences easier to examine.
2. **Mirrored input:** during contrastive training, the model processed the original scan `x` and a horizontally flipped copy `x'`.

For non-herniation examples, we encouraged the original and mirrored embeddings to remain close. For herniation examples, we allowed them to separate up to a margin because mirroring an asymmetric structure can change its representation.

Training then happened in two stages:

1. First, train with binary cross-entropy with logits for classification.
2. Then, apply contrastive learning to increase sensitivity to asymmetry.

This design was intended to test the domain-knowledge hypothesis. The model was not left to discover asymmetry entirely by itself; the idea was encoded in both attention and training.

### Training setup

| Component | Approach |
| --- | --- |
| Framework | PyTorch, with SciPy and `torchvision` for preprocessing and augmentation |
| Classification loss | Binary cross-entropy with logits |
| Imbalance handling | Class-weighted loss and weighted random sampling |
| Optimisation | AdamW with a cosine warm-restart schedule |
| Training stages | Classification objective first, then contrastive learning |
| Evaluation | Stratified five-fold cross-validation |

## Results

Models were selected using **PR-AUC**, the main metric reported in the study. PR-AUC summarises positive-class precision and recall, making it more informative here than overall accuracy alone.

The strongest reported configuration used about **11 million parameters** and **34 GFLOPs**, compared with about **29 million parameters** and **940 GFLOPs** for the M3T baseline. PR-AUC increased from roughly **0.32 to 0.62**. The value reported for both AUC and Recall increased from roughly **0.70 to 0.90**.

| Configuration | Params | GFLOPs | PR-AUC | AUC / Recall* | Accuracy | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M3T baseline | ~29M | ~940 | 0.32 | 0.70 | 0.91 | 0.73 |
| SwinUNETR + SACA | ~18M | ~20 | 0.35 | 0.79 | 0.89 | 0.75 |
| M3T + contrastive | ~29M | ~940 | 0.48 | 0.71 | 0.72 | 0.70 |
| 2D CNN + Transformer + contrastive | ~5M | ~17 | 0.43 | 0.79 | 0.92 | 0.79 |
| 2D CNN + Transformer + axial-sagittal input + contrastive | ~7M | ~34 | 0.52 | 0.85 | 0.94 | 0.83 |
| 2D CNN + Transformer + axial-sagittal fusion + contrastive | ~11M | ~34 | 0.58 | 0.89 | 0.94 | 0.86 |
| **Final axial-sagittal symmetry-aware model** | **~11M** | **~34** | **0.62** | **0.90** | **0.95** | **0.87** |

*Configuration labels are simplified in this public version. The project report contains the exact model names.*

**AUC / Recall***: the source report reports identical AUC and Recall values for every configuration. That is likely a duplicated or mislabelled column, so it is shown once here and not treated as two independent results.

The table shows the development progression rather than a ranked leaderboard. Lower parameter counts and GFLOPs are better; higher values are better for the four reported metric groups.

Compared with the M3T baseline, the final model used approximately:

- **Parameters:** about 2.7 times fewer than the baseline.
- **Estimated computation:** about 28 times lower than the baseline.
- **PR-AUC:** increased from roughly 0.32 to 0.62.
- **AUC / Recall:** the duplicated reported value increased from roughly 0.70 to 0.90.
- **F1:** increased from roughly 0.73 to 0.87.

The configurations expose different cost-performance tradeoffs. SwinUNETR + SACA reduced computation substantially relative to M3T, but its classification metrics were weaker. The 2D CNN + Transformer + contrastive configuration was cheaper still, although its PR-AUC remained lower. Using both axial and sagittal planes increased computation but produced a large performance gain, and the final symmetry-aware configuration reported the strongest metrics.

The final two rows provide a useful partial comparison. They report the same parameter count and computational estimate, with symmetry-aware attention as the added step. That step raised PR-AUC from roughly **0.58 to 0.62**, the duplicated AUC/Recall value from roughly **0.89 to 0.90**, and F1 from roughly **0.86 to 0.87**. This suggests that the asymmetry mechanism added useful signal within this setup, though it is not independent or external validation.

## What the result suggests

The results support continuing to investigate axial-sagittal slice-sequence Transformers for this type of 3D classification problem. They also suggest that using both planes was valuable: the axial and sagittal sequences gave the model complementary information without the full cost of one dense 3D convolution.

The asymmetry component is promising but only partially isolated. The final incremental step performed better, with unchanged model size and estimated computation, but that comparison still comes from the same internal dataset.

## What the result does not prove

1. **Limited data:** approximately 500 series from one distribution is enough to explore the architecture, but not enough to establish broad generalisation.
2. **Uneven comparison:** some comparison configurations were designed for MRI, so their results may reflect a domain mismatch as well as architectural differences.
3. **Internal validation only:** the results come from five-fold cross-validation, with no external dataset or independent test set.
4. **Not clinical evidence:** attention maps do not prove that the model uses medically meaningful reasoning, and cross-validation does not establish safety, fairness, or clinical usefulness.

## Conclusion

Across the tested configurations, replacing the heavier baseline with a 2D CNN slice encoder produced the largest reduction in model cost. Combining the axial and sagittal sequences then improved class separation, and the final symmetry-aware step raised PR-AUC from roughly 0.58 to 0.62 without increasing parameters or estimated computation.

The main finding is that the complete AsymBrainNet design produced a stronger cost-performance tradeoff than M3T on this evaluation. It also suggests that encoding asymmetry directly in the model was useful, although that gain was smaller than the earlier architectural changes.

These results came from internal five-fold cross-validation. External testing, calibration, and a more rigorous ablation remain necessary before the model could be considered for clinical use.

## Note on recency

This article reflects the methods and comparisons evaluated in the 2024 undergraduate project. Transformer architectures, medical-imaging benchmarks, and published datasets change quickly, so parts of this technical context may already be outdated. The M3T comparison is the project's historical baseline, not necessarily the current state of the art.

## References

- Jang and Hwang, [*M3T: Three-Dimensional Medical Image Classifier Using Multi-Plane and Multi-Slice Transformer*](https://openaccess.thecvf.com/content/CVPR2022/papers/Jang_M3T_Three-Dimensional_Medical_Image_Classifier_Using_Multi-Plane_and_Multi-Slice_Transformer_CVPR_2022_paper.pdf), CVPR 2022. Main comparison baseline.

---

### Scope and disclosure

This is a student research portfolio summary, not the official thesis publication or a clinical tool. The model has not been externally validated and is not intended for diagnosis, treatment, or automated clinical decisions.

To keep this page suitable for public sharing, I have omitted patient and institutional identifiers, patient records, demographic tables, and patient-derived images. The numbers shown are rounded aggregate results rather than exact internal figures.

The paper linked below is an external reference; its text, figures, and data are not reproduced here. Any reuse should still respect the original project and dataset agreements.
