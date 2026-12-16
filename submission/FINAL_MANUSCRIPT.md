# Investigating the Latent Geometry of Transfer-Learned Vision Transformer Representations for Optical Coherence Tomography

Ian Schmitt Pagán^a, Shiyi Wang^b, Ruochen Sun^b, and Fangxu Xing^b

^a Department of Applied Mathematics, Johns Hopkins University, Baltimore, MD, USA
^b Department of Radiology, Harvard Medical School/Massachusetts General Hospital, Boston, MA, USA

<!-- AUTHOR NOTES (delete before submission). Every number is traced in FINAL_CLAIM_CHECKLIST.md. The original "Prior and concurrent submissions" statement is intentionally omitted until the authors confirm the submission status (FINAL_REVISION_REPORT §4). -->

## ABSTRACT

Vision Transformers (ViTs) fine-tuned on large retinal optical coherence tomography (OCT) datasets are often reused as frozen feature extractors, but downstream accuracy does not reveal which clinical distinctions such representations preserve. We fine-tuned a ViT-Tiny on the four-class Kermany OCT2017 dataset, extracted frozen embeddings for the independent seven-class OCTDL dataset, and characterized them with linear probes, dimensionality reduction, and cluster-geometry diagnostics.

The embedding varies along roughly two effective directions. A linear probe separates normal from pathological scans (balanced accuracy 0.750 ± 0.017, ROC-AUC 0.910 ± 0.012), but seven-class discrimination is weak (accuracy 0.681 versus a 0.596 majority baseline; balanced accuracy 0.316), with minority diseases absorbed by the AMD and normal classes. UMAP, t-SNE, and an unsupervised linear metric transformation did not improve separability. We also document that the official Kermany test split shares 546 of its 609 patients with training and contains 574 images identical to training images.

**Keywords:** optical coherence tomography, vision transformers, transfer learning, representation geometry, linear probing, data leakage

## 1. INTRODUCTION

Deep networks trained on large labeled OCT collections classify common retinal pathologies accurately [1], and Vision Transformers (ViTs) [2] are increasingly applied to OCT [3]. A common reuse pattern is *transfer by frozen features*: an encoder trained on one dataset embeds images from an independent cohort, and a simple classifier is fitted on the embeddings. Whether this succeeds depends on what the source training preserved [4]. A network trained to separate four classes is under no pressure to retain features that distinguish diseases it never saw. Because many retinal diseases share morphology, fine-grained separation is harder than normal-versus-pathological discrimination [1,5].

Accuracy summarizes a single decision rule. The *geometry* of an embedding (how classes are arranged, how much they overlap, and in how many directions the data vary) constrains which downstream tasks are feasible at all. For any deterministic transformation g of an embedding X with diagnosis Y, the data-processing inequality gives I(Y; g(X)) ≤ I(Y; X) [6]. A transformation can make information *more accessible* to a simple classifier, but cannot restore information the encoder discarded. Distinguishing *absent* from *present-but-entangled* information motivates three research questions. **RQ1:** What diagnostic information do frozen ViT embeddings of OCT images retain? **RQ2:** Do they distinguish individual diseases, or primarily separate normal from pathological images? **RQ3:** Can transformations of a fixed embedding improve its latent geometry?

We answer these by characterizing the embedding's spectrum, cluster and neighborhood structure, and probe performance, and we audit the standard Kermany split for patient overlap and duplication.

## 2. DATA AND METHODS

We distinguish source training (supervised fine-tuning of an ImageNet-pretrained ViT on Kermany), feature extraction (the frozen encoder applied to OCTDL), classification with linear probes, dimensionality reduction, and unsupervised metric transformation. The last two re-parameterize an existing representation; neither learns a new one.

### 2.1 Datasets

**Kermany OCT2017** [1,7] labels B-scans as choroidal neovascularization (CNV), diabetic macular edema (DME), drusen, or normal. **OCTDL** [8], obtained from a public mirror [9], contains 2,064 B-scans from 820 patients in seven classes: age-related macular degeneration (AMD; early, intermediate, late), DME, epiretinal membrane (ERM), normal (NO, including myopic eyes), retinal artery occlusion (RAO), retinal vein occlusion (RVO), and vitreomacular interface disease (VID). The label spaces overlap only partly: drusen and CNV correspond broadly to AMD stages, whereas ERM, RAO, RVO, and VID have no Kermany counterpart, so all OCTDL analyses use OCTDL labels. Kermany images are grayscale; OCTDL images are RGB-encoded and wider (median 882 × 321 pixels). Table 1 gives both datasets' composition.

**Table 1.** Dataset composition.

| Kermany | Train / test images | OCTDL | Images / patients |
|---|---|---|---|
| CNV | 37,205 / 242 | AMD | 1,231 / 421 |
| DME | 11,348 / 242 | DME | 147 / 107 |
| Drusen | 8,616 / 242 | ERM | 155 / 71 |
| Normal | 26,315 / 242 | NO | 332 / 110 |
| Patients | 4,590 / 609 | RAO; RVO; VID | 22 / 11; 101 / 50; 76 / 51 |

**Kermany split audit.** Using the patient identifiers encoded in file names [7] and MD5 image hashes, we found that 546 of 609 test patients also appear in training, and 574 test images (59%; 228 of 242 CNV, 233 of 242 drusen) are byte-identical to training images. A further 225 groups of identical images carry conflicting labels.

### 2.2 Source model and feature extraction

We used timm's `vit_tiny_patch16_224` (12 blocks, width 192), initialized from ImageNet weights [2] and adapted from a public ViT OCT classifier [10]. The full network was fine-tuned on the Kermany training images for one epoch (Adam, learning rate 5 × 10⁻⁴, batch size 8, flip and ±10° rotation augmentation), and the final weights were used. Its accuracy on the official test split was 0.766. Given the overlap above, this is **not** an estimate of performance on new patients. For extraction, OCTDL images were resized to 224 × 224, which does not preserve aspect ratio, and normalized with ImageNet statistics. The frozen encoder's final CLS token gives X ∈ ℝ^{2064×192}, which was not standardized.

### 2.3 Dimensionality reduction and metric transformation

PCA describes the variance spectrum. UMAP [11] (15 neighbors, min_dist 0.1) and t-SNE [12] (perplexity 30, on 50 principal components) produced 2-D embeddings, fitted on all samples, that were both visualized and probed.

The unsupervised metric transformation learns z = Ax/‖Ax‖, with A ∈ ℝ^{192×192}, under the margin contrastive loss of Hadsell et al. [13]. Positive pairs are each sample's 10 nearest cosine neighbors in X; negatives are random. **No labels are used**, so the objective reinforces the neighborhood structure already in X.

### 2.4 Evaluation

Linear probes were logistic regression (L2, C = 1) on stratified, **image-level** 70/30 splits. The binary task (NO, n = 332, versus pathological, n = 1,732) used 10 random splits (mean ± SD), each with its own UMAP/t-SNE seed; the seven-class task used one split (seed 42; test n = 620). Accuracy is dominated by the largest class (majority baselines: 0.596 seven-class, 0.839 binary), so we also report balanced accuracy (mean per-class recall), macro-F1 (mean per-class F1), and ROC-AUC (the probability that a random pathological scan scores above a random normal one).

Geometric diagnostics use Euclidean distance and diagnostic labels:
the silhouette [14] (in [−1, 1]; higher is better), the Davies–Bouldin index (DB) [15] (within-class spread relative to centroid separation; lower is better), the Calinski–Harabasz index (CH) [16] (between- to within-class dispersion; higher is better), the Fisher ratio tr(S_B)/tr(S_W), and neighborhood purity NP₅, the fraction of each sample's five nearest neighbors sharing its label (chance level Σ_c(n_c/N)² = 0.396). The participation ratio PR = (Σλ_i)²/Σλ_i² gives the spectrum's effective number of dimensions.

## 3. RESULTS

### 3.1 Embedding structure (RQ1)

The first two principal components explain 67.9% and 17.7% of the variance. This bounds PR ≤ 1/(0.679² + 0.177²) ≈ 2.03, so the 192-dimensional embedding varies along about two effective directions. In both projections (Fig. 1), AMD and normal scans occupy largely different regions, while the other five classes are interspersed without distinct clusters.

![Figure 1](figures/fig1_embedding_projections.png)

**Figure 1.** Frozen ViT embeddings of the 2,064 OCTDL images, colored by diagnosis. (a) First two principal components. (b) t-SNE. AMD, age-related macular degeneration; DME, diabetic macular edema; ERM, epiretinal membrane; NO, normal; RAO/RVO, retinal artery/vein occlusion; VID, vitreomacular interface disease.

### 3.2 Normal versus pathological, and individual diseases (RQ2)

On the binary task, the probe reached balanced accuracy 0.750 and ROC-AUC 0.910 (Table 2). Its accuracy of 0.884 should be read against the 0.839 obtained by always predicting "pathological".

**Table 2.** Normal-versus-pathological linear probe (mean ± SD over 10 image-level splits).

| Representation | Accuracy | Balanced acc. | Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| Frozen ViT (192-D) | .884 ± .007 | .750 ± .017 | .769 ± .016 | .910 ± .012 |
| UMAP (2-D) | .863 ± .012 | .665 ± .022 | .694 ± .025 | .870 ± .014 |
| t-SNE (2-D) | .868 ± .008 | .678 ± .017 | .708 ± .018 | .872 ± .013 |

On the seven-class task (Fig. 2), accuracy was 0.681, balanced accuracy 0.316, and macro-F1 0.34. Only the two largest classes had high recall (AMD 0.92, normal 0.62). The other five diseases had recall ≤ 0.20, and most of their errors were predictions of AMD (DME 57%, ERM 52%, RAO 71%, RVO 47%). ERM and VID were often predicted as normal (26% and 35%); both involve the vitreoretinal interface, but we did not test whether the embedding under-represents such changes.

![Figure 2](figures/fig2_confusion_matrix.png)

**Figure 2.** Seven-class linear-probe confusion matrix (OCTDL test split, seed 42, n = 620). Rows show the true class with its test support. Entries are row-normalized recall, with counts in parentheses. Per-class precision: AMD .78, DME .32, ERM .19, NO .58, RAO .50, RVO .30, VID .17.

### 3.3 Transformations of the fixed embedding (RQ3)

Class structure in the frozen embedding is weak but non-random (Table 3): the silhouette is barely positive (0.033), while neighborhood purity (0.568) exceeds chance (0.396).

UMAP raised CH (151 → 209) and the Fisher ratio (0.44 → 0.61), as expected of a neighborhood-contracting method. It nonetheless lowered neighborhood purity and every binary-probe metric (Table 2); t-SNE changed the indices little but also lowered probe performance. The unsupervised metric transformation slightly raised the silhouette (0.033 → 0.040), but lowered CH and the Fisher ratio and left purity unchanged. From a single run with no variance estimate, this is no evidence of improved separation. A VICReg projector [17] trained on the frozen embeddings did not learn. Its L2-normalized 128-dimensional outputs bound the variance term below by ≈ 45.55, and the recorded loss stayed at 45.55–45.57, so it is not reported as a representation.

**Table 3.** Geometric diagnostics on OCTDL. ↑ means higher is better; ↓ means lower is better. UMAP values are mean ± SD over 10 seeds. The original t-SNE run reported zero SD across its 10 seeds, so a single value is shown.

| Representation | Silhouette ↑ | DB ↓ | CH ↑ | NP₅ ↑ | Fisher ↑ |
|---|---|---|---|---|---|
| Frozen ViT (192-D) | .033 | 7.43 | 151.3 | .568 | .441 |
| UMAP (2-D) | .035 ± .001 | 8.94 ± .19 | 208.5 ± 2.0 | .560 ± .002 | .608 ± .006 |
| t-SNE (2-D) | .020 | 7.47 | 176.0 | .564 | .513 |
| Unsupervised linear metric | .040 | 7.22 | 89.5 | .565 | .261 |

## 4. DISCUSSION

**RQ1 and RQ2.** The frozen embedding retains a robust abnormality signal (ROC-AUC 0.91), but little that separates individual diseases (balanced accuracy 0.32), and recall tracks class size. This matches the spectrum: two effective directions leave room for an abnormality axis and an AMD-dominated axis, but not for seven distinct disease signatures. Purity above chance together with a near-zero silhouette suggests that local similarity carries some diagnostic signal while classes overlap globally. None of this shows that disease-specific information is *absent*. Low-variance directions can still be discriminative, and a fixed L2 penalty on unstandardized features disadvantages them.

**RQ3.** No transformation of the fixed embedding improved probe performance. By the data-processing inequality, this is the expected outcome if the information is absent, whereas a suitable transformation could help if the information were merely entangled. The result therefore suggests, without proving, that the limitation lies in the encoder rather than in its coordinates. Testing this requires *learning a new representation* (encoder fine-tuning on target labels, or native training on OCTDL), which was not done here. All of the transformations we tested were unsupervised. A supervised contrastive variant [18] was not successfully run. Nonnegative matrix factorization variants [19] were explored but are not reported: the graph-regularized versions did not converge, and one result could not be traced to a saved output.

**Limitations: within-dataset evaluation.** All OCTDL probes used image-level splits, and about 78% of test images had a same-patient image in training. The results may therefore be optimistic for new patients, with neighborhood purity the most exposed metric; we did not measure this effect. Within Kermany, patient overlap and duplication (§2.1) mean that the source model's test accuracy says nothing about patient-level generalization.

**Limitations: cross-dataset transfer.** The Kermany→OCTDL evaluation uses datasets from different institutions and should share no patients. This cannot be checked directly, because there is no cross-dataset patient key.

**Limitations: attribution.** The study includes no controlled comparison with an encoder that was not fine-tuned on OCT. The reported properties therefore describe *this* fine-tuned encoder, establish no causal effect of OCT-specific fine-tuning, and may partly reflect the one-epoch schedule. A subsequent exploratory analysis of ImageNet-only representations yielded promising linear-probe performance on OCTDL (approximately 0.80 accuracy and 0.62 balanced accuracy across 10 random splits). However, this post-hoc analysis was conducted separately from the original experimental pipeline, and differences in computational environments and the absence of a verified original checkpoint prevent a controlled comparison with the reported results. Accordingly, this observation is not used to support the conclusions of the present study.

**Limitations: scope and reproducibility.** The seven-class results come from one split; ± values describe split-to-split (and, for UMAP, seed-to-seed) variability, not confidence intervals. The results cover one architecture and one dataset pair in one computing environment, and because the fine-tuned weights were not archived, they have not been independently reproduced.

## 5. CONCLUSION

For a Kermany-fine-tuned ViT-Tiny applied to OCTDL, frozen embeddings retain a clear normal-versus-pathological signal (RQ1). They separate individual diseases poorly, with minority classes absorbed by AMD and normal (RQ2). Unsupervised re-parameterizations of the fixed embedding did not improve separability (RQ3). Distinguishing among OCT fine-tuning, brief training, and dataset shift as causes will require a controlled baseline without OCT fine-tuning, patient-level evaluation, and encoder fine-tuning. Separately, the widely used Kermany split shares most of its test patients with training and contains duplicated images.

## REFERENCES

[1] Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C. S., Liang, H., Baxter, S. L., McKeown, A., Yang, G., Wu, X., Yan, F., Dong, J., Prasadha, S., Pei, J., Ting, D. S. W., Li, J., and Liu, Y., "Identifying medical diagnoses and treatable diseases by image-based deep learning," Cell 172(5), 1122–1131.e9 (2018).

[2] Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., and Houlsby, N., "An image is worth 16 × 16 words: Transformers for image recognition at scale," in [International Conference on Learning Representations (ICLR)], (2021).

[3] Arbab, A., Habibi, A., Rabbani, H., and Tajmirriahi, M., "From image to sequence: Exploring vision transformers for optical coherence tomography classification," Journal of Medical Signals & Sensors 15, 18 (2025).

[4] Raghu, M., Zhang, C., Kleinberg, J., and Bengio, S., "Transfusion: Understanding transfer learning for medical imaging," in [NeurIPS], (2019).

[5] Voets, M., Muller, T., et al., "A comparison of deep learning models for retinal OCT classification," Scientific Reports (2020). <!-- UNVERIFIED: retained from the original manuscript (where it was [4]) as instructed. A Crossref search found no matching record; see FINAL_REVISION_REPORT §4. -->

[6] Cover, T. M. and Thomas, J. A., [Elements of Information Theory], 2nd ed., Wiley (2006).

[7] Kermany, D., Zhang, K., and Goldbaum, M., "Large dataset of labeled optical coherence tomography (OCT) and chest X-ray images," Mendeley Data, V3 (2018). doi:10.17632/rscbjbr9sj.3.

[8] Kulyabin, M., Zhdanov, A., Nikiforova, A., Stepichev, A., Kuznetsova, A., Ronkin, M., Borisov, V., Bogachev, A., Korotkich, S., Constable, P. A., and Maier, A., "OCTDL: Optical coherence tomography dataset for image-based deep learning methods," Scientific Data 11, 365 (2024). doi:10.1038/s41597-024-03182-7.

[9] Orvile, "OCTDL: Optical coherence tomography dataset," (2024). Available at: https://www.kaggle.com/datasets/orvile/octdl-optical-coherence-tomography-dataset, accessed July 2026.

[10] K., S., "Retinal OCT disease classifier using vision transformers," (2024). GitHub repository. Available at: https://github.com/SurajK-14/retinal-OCT-disease-classifier-ViT.

[11] McInnes, L., Healy, J., and Melville, J., "UMAP: Uniform manifold approximation and projection for dimension reduction," arXiv preprint arXiv:1802.03426 (2018).

[12] van der Maaten, L. and Hinton, G., "Visualizing data using t-SNE," Journal of Machine Learning Research 9, 2579–2605 (2008).

[13] Hadsell, R., Chopra, S., and LeCun, Y., "Dimensionality reduction by learning an invariant mapping," in [Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)], 1735–1742, IEEE (2006).

[14] Rousseeuw, P. J., "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," Journal of Computational and Applied Mathematics 20, 53–65 (1987).

[15] Davies, D. L. and Bouldin, D. W., "A cluster separation measure," IEEE Transactions on Pattern Analysis and Machine Intelligence 1(2), 224–227 (1979).

[16] Calinski, T. and Harabasz, J., "A dendrite method for cluster analysis," Communications in Statistics 3(1), 1–27 (1974).

[17] Bardes, A., Ponce, J., and LeCun, Y., "VICReg: Variance-invariance-covariance regularization for self-supervised learning," in [International Conference on Learning Representations (ICLR)], (2022).

[18] Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., and Krishnan, D., "Supervised contrastive learning," in [Advances in Neural Information Processing Systems], 33, 18661–18673 (2020).

[19] Lee, D. D. and Seung, H. S., "Learning the parts of objects by non-negative matrix factorization," Nature 401, 788–791 (1999).
