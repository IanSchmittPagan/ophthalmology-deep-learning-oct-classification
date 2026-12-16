# CLAIM_VERIFICATION: results ledger and claim-by-claim record

## How to read this document

**Source of truth.** The repository at `9fb57dc` (re-checked 2026-12-16, no newer commits), the original manuscript `Ian_SPIE_2027.pdf`, and the audits in `audit/`.

**Numbers I re-derived.** Wherever possible I checked a number against the saved notebook output myself, not just against the audit. "Derived" means arithmetic on verified saved outputs. No model, embedding, or probe was run for this submission.

**Ledger categories**

| Code | Meaning |
|---|---|
| **V** | Verified. Saved output with identifiable provenance: a consistent kernel session or a file on disk, and cross-checks agree. |
| **U** | Saved output exists, but the execution history is uncertain. Typically the output comes from an earlier kernel session than the cell that creates its input. |
| **X** | Reported in the original manuscript but cannot be verified. There is no producing output. |
| **W** | The original interpretation or description is wrong. |
| **D** | Derived arithmetically from V or U values. The derivation is stated. |

## Part A: results ledger

| # | Result | Value | Cat. | Source | Used in the revised paper? |
|---|---|---|---|---|---|
| A1 | Kermany fine-tuning: epochs, train acc, accuracy on the official test set | 1 epoch; 0.728; 0.7655 | V | `ViT_ OCT2017.ipynb` cell 12, one clean session (counts 1–10) | Yes, as a training description only. Not an estimate of generalization (A20). |
| A2 | OCTDL embedding shape | 2064 × 192 | V | `VIT_OCTDL` cell 6; `Binary` cell 6 | Yes |
| A3 | PCA explained-variance ratio | 0.679, 0.177 | V | `VIT_OCTDL` cells 7, 24, 29 (identical in all three) | Yes |
| A4 | Upper bound on the participation ratio | ≤ 2.03 | D | 1/(0.679² + 0.177²) | Yes (§3.1) |
| A5 | Multiclass linear probe, seed 42, 70/30: accuracy | 0.681 | V | `VIT_OCTDL` cell 15; identical in `Binary` cell 45 (count 58, final session) | Yes |
| A6 | Same probe: per-class precision / recall / F1 | Table 3 | V | `VIT_OCTDL` cell 15 report | Yes |
| A7 | Same probe: confusion-matrix counts | Fig. 2 | V | `VIT_OCTDL` cell 16 (count image), transcribed. All 7 row sums equal the printed supports, and the recomputed precision/recall/F1 equal the printed report to 2 decimals. | Yes (redrawn) |
| A8 | Same probe: balanced accuracy | 0.316 | D | Mean of the 7 printed recalls | Yes |
| A9 | Same probe: macro-F1 | 0.34 (0.335 recomputed) | V | Printed report | Yes |
| A10 | Multiclass majority-class (AMD) baseline | 0.596 | D | 1231/2064 | Yes |
| A11 | Binary (NO vs. pathological) majority baseline | 0.839 | D | 1732/2064 | Yes |
| A12 | Binary, frozen ViT, 10 splits | .884±.007 / .750±.017 / .769±.016 / .910±.012 | U | `Binary` cell 7 (count 8). The extraction cell is count 34. | Yes, with a provenance note |
| A13 | Binary, UMAP (2-D, 10 seeds) | .863±.012 / .665±.022 / .694±.025 / .870±.014 | U | `Binary` cell 9 (count 12); generator count 35 | Yes |
| A14 | Binary, t-SNE (2-D, 10 seeds) | .868±.008 / .678±.017 / .708±.018 / .872±.013 | U | `Binary` cell 11 (count 16); generator count 36 | Yes |
| A15 | Binary, NMF | .851±.011 / .557±.044 / .557±.071 / .872±.015 | **X** | No output. Cell 15 shows `NameError`. Cell 21 is labelled "NMF" but probes a different object and gives different values. | **No** |
| A16 | Binary, GNMF and ISOMAP-NMF | Table 1 of the original | U, and the methods did not converge | `Binary` cells 18, 26 | **No** (see the NMF decision in REVISION_SUMMARY) |
| A17 | Geometry rows: frozen ViT, UMAP, t-SNE | Table 4 | V | `geometry_diagnostics.csv`, written to disk by `Binary` cell 44 (count 56). Inputs were created in the same session (counts 34–36). The baseline silhouette (0.033) and NP₁₀ (0.567) agree with the independent computation in `02_` (0.0329, 0.5669). | Yes |
| A18 | Geometry row: unsupervised metric learning | Sil .040, DB 7.22, CH 89.5, NP₅ .565, Fisher .261 | V (the number) / **W** (the original description) | CSV. `Z_metric` was created at counts 46–49 in the same session. | Yes, correctly described |
| A19 | Geometry rows: NMF, GNMF, ISOMAP-NMF | CSV | V (the numbers), but the methods did not converge (GNMF, ISOMAP-NMF) or used ReLU-clipped input (NMF) | CSV | **No** |
| A20 | Geometry row: VICReg | Sil .031 … | U | `Latent_Z` is defined only in cells from an earlier session (counts 13–18); the final-session definition is in deleted cells | **No.** Mentioned in the text as an unsuccessful exploration. |
| A21 | Multiclass accuracy, unsupervised metric learning | 0.668 | U | `Binary` cell 40 (count 22): one split (seed 6826), from a training run in a different session than A18. The negatives are unseeded. | In the text only, with caveats |
| A22 | Multiclass accuracy, VICReg | 0.658 | U | `Binary` cell 40 | No |
| A23 | Multiclass accuracies in the original Table 2: frozen .676; UMAP .673±.013; t-SNE .676±.013; NMF .672±.013; GNMF .651±.012; ISOMAP-NMF .644±.031 | — | **X** | No producing output in any notebook | **No.** The frozen ViT value is replaced by the traced A5 (0.681, seed 42) and labelled as such. |
| A24 | K-means analysis | — | **X** | No code | **No** |
| A25 | Focal-loss head training | Val acc .247, bal acc .303 | V (numbers) / **W** (the original description) | `Focal_loss.ipynb` cell 17 | **No** (REVISION_SUMMARY §3) |
| A26 | Kermany split audit: 546/609 test patients in train; 574/968 test images byte-identical to training images; 225 label-conflicting duplicate groups | — | V | `audit/scripts/leakage_check.py` → `audit/outputs/leakage_results.json` | Yes (§2.1) |
| A27 | OCTDL original splits: ~78% of test images have a same-patient image in train | 0.774 (seed 42); 0.784 (mean over the binary seeds) | V | Same script. Split indices are reconstructed exactly from (labels, seed). | Yes |
| A28 | Chance-level neighbourhood purity under the class prior | 0.396 | D | Σ_c (n_c/N)² | Yes |
| A29 | ImageNet-only probe (audit, 2026-12-16) | 0.80 ± 0.01 acc; 0.62 ± 0.04 bal. acc | Audit computation, not part of the original study | `audit/outputs/embedding_check_results.json` | **No.** This is a decision for you (REVISION_SUMMARY §5). |

## Part B: claims in the revised manuscript

| § | Claim | Evidence | Status |
|---|---|---|---|
| Abstract, §3.2 | Frozen embeddings support normal-vs-pathological discrimination well above the majority baseline | A11, A12: bal. acc .750 and AUROC .910, against a majority baseline of .839 accuracy | Supported (U provenance, image-level splits) |
| Abstract, §3.2 | Fine-grained 7-class discrimination is poor | A5, A8, A9, A10: acc .681 vs .596 baseline; bal. acc .316; macro-F1 .34 | Supported (single split) |
| §3.2 | Errors concentrate in the majority class; ERM and VID are frequently predicted as Normal | A7 | Supported |
| §3.2 | Normal recall is 0.62 and AMD recall is 0.92 | A6, A7 | Supported. **Corrects the original manuscript.** |
| §3.1 | Variance is concentrated in ≈ 2 effective directions | A3, A4 | Supported as a bound. *Not* a claim of "collapse". |
| §3.3 | Class structure is weak but above chance (silhouette .033; NP₅ .568 vs .396 chance) | A17, A28 | Supported (descriptive; same-patient neighbours not excluded) |
| §3.3 | 2-D UMAP/t-SNE projections did not improve binary probe performance relative to the 192-D embedding | A12–A14 | Supported (U), with the transductive caveat |
| §3.3 | The UMAP increases in CH and Fisher do not reflect added information | Theory (data-processing inequality) combined with A13 | Interpretation, stated as such |
| §3.4 | Unsupervised linear metric learning produced no evidence of improved separation | A18, A21 | Supported, weakly (single run, no variance). Described as unsupervised. |
| §2.5, §4 | VICReg on frozen embeddings was degenerate | The L2-normalization loss floor ≈ 45.55, analytic, against the recorded plateau of 45.55–45.57 (`VIT_OCTDL` cell 42, `Binary` cell 36) | Supported |
| §2.1, §4.3 | The official Kermany split is not patient-independent and contains exact duplicates | A26 | Supported (on the Kaggle copy used) |
| §4.3 | OCTDL probe results are image-level and optimistic for new-patient generalization | A27 | Supported as a limitation. Its size is not measured for this encoder. |
| §4.3 | The Kermany → OCTDL evaluation shares no patients | Different datasets from different institutions | Supported by dataset provenance. There is no cross-dataset patient key, so it cannot be checked mechanically. |
| §4.2 | Without an ImageNet-only control, these properties cannot be attributed to Kermany fine-tuning | The study design | Supported (design limitation) |

## Part C: claims removed or corrected relative to the original manuscript

| Original claim | Problem | Action |
|---|---|---|
| "the normal class achieved 92% recall" | 0.92 is AMD; Normal is 0.62 | Corrected |
| "Supervised contrastive metric learning … encouraging samples from the same disease category to form compact neighborhoods" | The run that produced the row used no labels. The only supervised contrastive code crashed. | Described as unsupervised neighbourhood-preserving linear metric learning |
| "supervised contrastive metric learning achieved the highest Silhouette score … promising direction" | Unsupervised method; +0.007 from a single run; no variance estimate | Removed as a finding. Reported as "no evidence of improvement". |
| "Focal loss was incorporated during supervised fine-tuning" | Only a linear head was trained, and no result was reported | Removed (REVISION_SUMMARY §3) |
| VICReg listed alongside the other methods as a representation | Its objective sits at its analytic floor | Reported as an unsuccessful exploration only |
| K-means | No code | Removed |
| Table 2 accuracy column (6 values) and Table 1 NMF column | Untraceable | Removed |
| "transferred features effectively capture broad pathological differences" | Attributes the ability to *transfer*, but there is no ImageNet control | Reworded to describe the features, not the transfer |
| OCTDL cited via the Kaggle re-uploader | Wrong primary source | Cited Kulyabin et al. (2024) [verify the details] |
