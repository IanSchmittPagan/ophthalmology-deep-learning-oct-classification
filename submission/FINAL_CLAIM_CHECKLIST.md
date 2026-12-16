# FINAL_CLAIM_CHECKLIST: FINAL_MANUSCRIPT.md

**What was checked, and how (2026-12-16).**
- Every number in the manuscript is checked against saved notebook outputs, files on disk, or arithmetic on them.
- Ledger codes follow CLAIM_VERIFICATION.md:
  - **V**: verified saved output with clear provenance.
  - **U**: saved output whose kernel-session history is uncertain.
  - **D**: derived arithmetically from V or U values.
  - **A**: audit fact computed from the dataset files.
- No model, probe, or embedding was run for this checklist.
- `scripts/qc_manuscript.py` mechanically confirms that every numeric token in the body is on the allowlist below, and that the citations and bibliography match.

## 1. Numerical claims

| Claim in the manuscript | Value | Code | Source |
|---|---|---|---|
| OCTDL size | 2,064 images, 820 patients, 7 classes | A | `audit/splits/octdl_manifest_v0.csv` (from `OCTDL_labels.csv`) |
| OCTDL per class: images / patients (Table 1) | AMD 1,231/421; DME 147/107; ERM 155/71; NO 332/110; RAO 22/11; RVO 101/50; VID 76/51 | A | Same manifest. Class patient counts sum to 821 because one patient carries two labels. |
| OCTDL median image size | 882 × 321 pixels | A | Same manifest, width and height columns |
| Kermany per class, train / test (Table 1) | CNV 37,205/242; DME 11,348/242; Drusen 8,616/242; Normal 26,315/242 | A | `audit/splits/kermany_manifest_v0.csv` (folder listing) |
| Kermany patients, train / test | 4,590 / 609 | A | Same manifest |
| Test patients also in train | 546 | A | Same manifest; `audit/outputs/leakage_results.json` |
| Test images byte-identical to a train image | 574 (59%); CNV 228/242; drusen 233/242 | A | `leakage_results.json` (MD5) |
| Identical-image groups with conflicting labels | 225 | A | `leakage_results.json` |
| OCTDL test images with a same-patient image in train | "about 78%" (0.774 for seed 42; mean 0.784 over binary seeds) | A | `leakage_results.json`. Split indices reconstructed exactly from (labels, seed). |
| ViT-Tiny architecture | 12 blocks, width 192 | V | timm `vit_tiny_patch16_224` |
| Fine-tuning | 1 epoch (loop `range(1)`), Adam, lr 5e-4, batch 8, flip + RandomRotation(10) | V | `ViT_ OCT2017.ipynb` cells 2, 4, 7, 8 |
| Kermany test accuracy | 0.766 | V | `ViT_ OCT2017` cell 12 (0.7655), rounded |
| Extraction | 224 × 224 resize; ImageNet normalization; X is 2064 × 192 | V | `VIT_OCTDL` cell 6; `Binary` cell 6 |
| UMAP / t-SNE parameters | 15 neighbors, min_dist 0.1; perplexity 30 on 50 PCs | V | `Binary` cells 7, 9; `VIT_OCTDL` cell 11 |
| Metric transformation | 192×192 linear map, L2-normalized, Hadsell loss, 10 cosine neighbors as positives, random negatives, no labels | V | `Binary_classification` cells executed at counts 46–49 (code) |
| Probe setup | LogisticRegression, C=1, L2; 70/30 stratified; 10 seeds; seven-class seed 42; test n = 620 | V | `Binary` cell 5; `VIT_OCTDL` cell 13. 620 = sum of the printed supports. |
| Binary class sizes | NO 332; pathological 1,732 | A | Manifest |
| Majority baselines | 0.596 (1231/2064); 0.839 (1732/2064) | D | Arithmetic |
| Chance neighborhood purity | 0.396 = Σ(n_c/N)² | D | Arithmetic on the class counts |
| PCA explained-variance ratio | 67.9%, 17.7% | V | `VIT_OCTDL` cells 7, 24, 29 |
| Participation-ratio bound | ≤ 2.03 | D | 1/(0.679² + 0.177²) |
| Table 2, all 12 cells | e.g. .884 ± .007 … .872 ± .013 | **U** | `Binary` cells 7, 9, 11 (counts 8, 12, 16). These come from an earlier kernel session than the final extraction cell (count 34). The values equal those in the original manuscript's Table 1. |
| Seven-class accuracy, macro-F1 | 0.681, 0.34 | V | `VIT_OCTDL` cell 15 report; identical in `Binary` cell 45 (count 58) |
| Seven-class balanced accuracy | 0.316 | D | Mean of the 7 printed recalls |
| Per-class recall | AMD 0.92, NO 0.62, others ≤ 0.20 | V | Cell 15 report |
| Error flows | DME→AMD 57%, ERM→AMD 52%, RAO→AMD 71%, RVO→AMD 47%, ERM→NO 26%, VID→NO 35% | D | Counts from `VIT_OCTDL` cell 16: 25/44, 24/46, 5/7, 14/30, 12/46, 8/23 |
| Per-class precision (Fig. 2 caption) | .78 .32 .19 .58 .50 .30 .17 | V | Cell 15 report |
| Table 3, all rows | Frozen, UMAP, t-SNE, unsupervised metric | V | `geometry_diagnostics.csv` (`Binary` cell 44, count 56; inputs from counts 34–36 and 46–49) |
| In-text rounded values | CH 151 → 209; Fisher 0.44 → 0.61; silhouette 0.033 → 0.040; ROC-AUC 0.91; bal. acc 0.32 | D | Rounded from Table 2/3 and the values above |
| VICReg loss floor and plateau | ≈ 45.55; recorded 45.55–45.57 | D / V | Analytic bound (`audit/REPRODUCIBILITY_AUDIT.md` §4.2); recorded losses in `VIT_OCTDL` cell 42, `Binary` cell 36 |
| ImageNet-only disclosure | ≈ 0.80 acc, 0.62 bal. acc, 10 splits | Audit (not part of the original study) | `audit/outputs/embedding_check_results.json`. Inserted **verbatim** as the user instructed, in Limitations only. It is in no table and supports no conclusion. |

**Values deliberately absent**, each confirmed by `grep`:
- the original Table 2 accuracy column (.676, .673, .672, .651, .644);
- the NMF column (.851 …);
- metric-learning accuracy (0.668) and VICReg accuracy (0.658), single-split saved outputs that are not needed;
- all focal-loss numbers;
- K-means;
- the "92% normal recall" claim.

## 2. Figures

| Figure | Source | Caption accurate? |
|---|---|---|
| Fig. 1 `figures/fig1_embedding_projections.png` | Saved PNG outputs of `VIT_OCTDL` cells 8 (PCA) and 14 (t-SNE), byte-extracted into `figures/source_extracted/`. Only the colour bar was replaced by a class legend (tab10 mapping from the notebook). | Yes. The panels show all 2,064 points. The t-SNE parameters match cell 11. |
| Fig. 2 `figures/fig2_confusion_matrix.png` | Counts transcribed from `VIT_OCTDL` cell 16. Row sums equal the printed supports, and the recomputed P/R/F1 equal the printed report. | Yes. It shows row-normalized recall with counts, and the precision in the caption equals the report. |
| Not used | `~/OCTDL_SURP/*.png` (provenance mismatch); an original UMAP panel (no saved image outside the PDF); the optional example-image panel (not required) | — |

## 3. References

The original manuscript's list (17 entries) was extracted from `Ian_SPIE_2027.pdf`.

| New # | Entry | Status |
|---|---|---|
| 1 | Kermany et al., *Cell* 2018 | Original [1], unchanged. Also cited in the Mendeley page description. |
| 2 | Dosovitskiy et al., ICLR 2021 | Original [2], unchanged |
| 3 | Arbab et al., JMSS 2025 | Original [3], unchanged (not independently re-checked) |
| 4 | Raghu et al., NeurIPS 2019 | Original [5], renumbered by order of first citation |
| 5 | Voets, Muller, et al., *Sci. Rep.* 2020 | **Original [4], retained as instructed, but UNVERIFIED.** A Crossref search by title and author found no such record; the only Voets match is a 2019 *PLoS ONE* fundus-photography reproduction study. A web search failed (bot challenge). This does not prove the reference is wrong, but it should be checked before submission. |
| 6 | Cover & Thomas, 2nd ed., 2006 | **Added** (supports the data-processing inequality). A standard text; details not fetched. |
| 7 | Kermany, Zhang, Goldbaum, Mendeley Data V3, doi:10.17632/rscbjbr9sj.3 | **Added.** Title, contributors, version, and DOI were verified on the Mendeley page (V3, 1 June 2018, CC BY 4.0). It documents the file-name patient ID. |
| 8 | Kulyabin et al., *Sci. Data* 11, 365 (2024), doi:10.1038/s41597-024-03182-7 | **Added** as the primary OCTDL source. The 11 authors, title, journal reference, and DOI were verified on arXiv 2312.08255. The Nature page itself was not reachable (login redirect). |
| 9 | Orvile, Kaggle OCTDL mirror | Original [6], kept as the access source the original authors used |
| 10 | Suraj K., GitHub ViT OCT classifier | Original [7], kept (code attribution) |
| 11–12 | UMAP; t-SNE | Original [8], [9] |
| 13 | Hadsell et al., CVPR 2006 | Original [13] |
| 14–16 | Rousseeuw; Davies & Bouldin; Calinski & Harabasz | Original [15]–[17] |
| 17 | Bardes, Ponce, LeCun, VICReg, ICLR 2022 | **Added.** The original paper named VICReg without a citation. Details from general knowledge; not fetched. |
| 18 | Khosla et al., NeurIPS 2020 | Original [14], now cited only to say that supervised contrastive learning was *not* successfully run |
| 19 | Lee & Seung, *Nature* 1999 | Original [10], now cited in the sentence explaining why the NMF results are not reported |
| — | Original [11] (GNMF, Zhang et al.) and [12] (focal loss, Lin et al.) | **Removed.** The corresponding content is no longer in the paper. |

**Mechanical check** (`qc_manuscript.py`):
- 19 entries, all cited.
- No citation is left without an entry.
- First citations appear in numerical order.

## 4. Final quality-control results

- [x] All numeric tokens are on the allowlist. The only exceptions flagged are section numbers.
- [x] Captions match the figures (see §2).
- [x] Every table and figure is referenced in the running text (Table 1 ×1, Table 2 ×2, Table 3 ×1, Fig. 1 ×1, Fig. 2 ×1).
- [x] AMD recall is 0.92 and normal recall is 0.62.
- [x] The metric transformation is described as unsupervised, with no successful supervised contrastive claim.
- [x] VICReg is reported only as unsuccessful.
- [x] There is no K-means, no NMF number, no untraceable accuracy, and no focal loss.
- [x] Kermany patient overlap and duplicates are stated (§2.1 and Limitations).
- [x] Within-dataset limitations are kept separate from cross-dataset transfer (Limitations).
- [x] The ImageNet-only text is verbatim, sits in Limitations only, and appears in no table, abstract, or conclusion.
- [x] Nothing suggests new experiments were run. The split audit is described as an audit of the data files.
- [x] No causal claim about OCT fine-tuning; it is explicitly disclaimed.
- [x] The original repository and notebooks are unmodified (`git status` clean).
- [ ] **Page count** has not been measured in the template. See FINAL_REVISION_REPORT §3.
