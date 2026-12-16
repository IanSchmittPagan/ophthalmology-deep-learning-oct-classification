# Investigating the Latent Geometry of Transfer-Learned Vision Transformer Representations for Optical Coherence Tomography

Ian Schmitt Pagán^a, Shiyi Wang^b, Ruochen Sun^b, Fangxu Xing^b
^a Department of Applied Mathematics, Johns Hopkins University, Baltimore, MD, USA
^b Department of Radiology, Harvard Medical School / Massachusetts General Hospital, Boston, MA, USA

<!-- Draft 2026-12-16. Every number is traced in CLAIM_VERIFICATION.md. Comments like this one are notes for the authors; delete before submission. -->

## ABSTRACT

Vision Transformers (ViTs) fine-tuned on large retinal optical coherence tomography (OCT) datasets are often reused as frozen feature extractors for other OCT cohorts. Good downstream accuracy, however, does not show which clinical distinctions the representation actually preserves. We fine-tuned a ViT-Tiny on the Kermany OCT2017 dataset (4 classes), extracted frozen CLS-token embeddings for the independent seven-class OCTDL dataset, and characterized their geometry with linear probes, dimensionality reduction, and cluster-quality diagnostics.

The embedding concentrates its variance in about two effective directions, with the first principal component explaining 68% of the variance. A linear probe separates normal from pathological scans well (balanced accuracy 0.750 ± 0.017, ROC-AUC 0.910 ± 0.012 over 10 splits). Seven-class discrimination is weak: accuracy 0.681 against a 0.596 majority baseline, and balanced accuracy 0.316. Errors are dominated by assignment to the two largest classes, AMD and normal. Cluster diagnostics agree: the silhouette score is 0.033, and neighbourhood purity is 0.568 against 0.396 expected by chance. Two-dimensional UMAP and t-SNE projections, and an unsupervised neighbourhood-preserving linear metric, did not improve separability.

We also report that the official Kermany train/test split shares 546 of its 609 test patients with the training set and contains 574 byte-identical test–train image pairs. Our evaluation splits on OCTDL were image-level. We discuss what these properties imply for interpreting frozen-feature transfer in medical imaging.

**Keywords:** optical coherence tomography, vision transformers, transfer learning, representation geometry, linear probing, data leakage

## 1. INTRODUCTION

**OCT and why fine-grained separation is hard.** Retinal OCT produces cross-sectional B-scans of the retinal layers, and it is central to diagnosing age-related macular degeneration (AMD), diabetic macular edema (DME), and other macular diseases. Deep networks trained on large labelled OCT collections classify common pathologies accurately [1,4]. Vision Transformers [2] model long-range relationships between image patches and are increasingly used for OCT [3]. A common reuse pattern is *transfer by frozen features*: a network trained on one large dataset encodes images from a different cohort, and a simple classifier is fitted on the encodings. Whether this works depends on what information the source training preserved [5]. A network trained on four classes is under no pressure to keep features that distinguish diseases it never saw. Many retinal diseases also share morphology, such as intraretinal fluid in both DME and retinal vein occlusion.

**Why study geometry, not only accuracy.** A classifier's accuracy summarizes one decision rule. The *geometry* of the embedding asks different questions: how classes are arranged, whether they overlap, and in how many directions the data vary. Those properties determine which downstream tasks are feasible at all.

**A mathematical fact that frames the analysis.** For any deterministic transformation g, the data-processing inequality gives I(Y; g(X)) ≤ I(Y; X) [6]. Here X is the embedding and Y the diagnosis. A post-hoc transformation can therefore make information *more accessible*, for example to a linear classifier, but it cannot recover information the encoder has discarded. Distinguishing "absent" from "present but entangled" is the motivation for combining probes, projections, and geometric diagnostics.

**Research questions.**
- **(RQ1)** What diagnostic information do frozen CLS embeddings from a Kermany-fine-tuned ViT retain for the independent OCTDL dataset?
- **(RQ2)** Is that information sufficient to separate individual diseases, or only normal from pathological?
- **(RQ3)** Do dimensionality-reduction projections or a learned metric over the fixed embedding improve separability?

**Contributions.**
1. A quantitative characterization of the frozen embedding's geometry (spectrum, cluster indices, neighbourhood structure) alongside its classification behaviour.
2. Evidence that coarse pathology is linearly accessible while fine-grained disease structure largely is not, with errors concentrated in the dominant classes.
3. Evidence that the tested post-hoc transformations of a fixed representation did not improve separability, consistent with the information-theoretic bound.
4. An audit of the evaluation data, documenting patient overlap and exact duplicates in the standard Kermany split and their implications.

## 2. DATA AND METHODS

**Pipeline.** ImageNet-pretrained ViT-Tiny → supervised fine-tuning on Kermany (4 classes) → frozen encoder applied to OCTDL → 192-D CLS embeddings → (i) linear probes, (ii) projections and transformations, (iii) geometric diagnostics.

### 2.1 Datasets

**Kermany OCT2017** [1,7]. Spectral-domain OCT B-scans in four classes:
- choroidal neovascularization (CNV);
- DME;
- drusen (DRUSEN), the hallmark of early AMD;
- normal (NORMAL).

We used the publicly distributed version: 83,484 training, 968 test, and 32 validation images.

**OCTDL** [8]. 2,064 B-scans from 820 patients in seven classes:
- AMD, comprising early/drusen 266, intermediate 248, and late/neovascular 717;
- DME;
- epiretinal membrane (ERM);
- normal (NO, including 53 myopic eyes);
- retinal artery occlusion (RAO);
- retinal vein occlusion (RVO);
- vitreomacular interface disease (VID: macular hole, lamellar hole, vitreomacular traction).

**How the label spaces relate.** The two label spaces overlap only partially. Kermany DRUSEN and CNV correspond broadly to early and late stages of OCTDL's AMD class, under different grading protocols. ERM, RAO, RVO, and VID have no Kermany counterpart. No class mapping is used in this study: every OCTDL analysis uses OCTDL's own labels. The datasets also differ in acquisition (Kermany images are grayscale and about 512×496; OCTDL images are RGB-encoded and wider, median 882×321) and in balance (AMD is 59.6% of OCTDL; RAO is 1.1%).

**Table 1. Datasets** (images / patients).

| Kermany (train / test) | | OCTDL | |
|---|---|---|---|
| CNV | 37,205 / 242 | AMD | 1,231 / 421 |
| DME | 11,348 / 242 | DME | 147 / 107 |
| DRUSEN | 8,616 / 242 | ERM | 155 / 71 |
| NORMAL | 26,315 / 242 | NO | 332 / 110 |
| Patients | 4,590 / 609 | RAO | 22 / 11 |
| Test patients also in train | 546 | RVO | 101 / 50 |
| Test images byte-identical to a training image | 574 | VID | 76 / 51 |

**Split audit.** Patient identifiers were parsed from the Kermany file names, which the dataset documents as "(disease)-(randomized patient ID)-(image number)" [7]. Their consistency across splits was confirmed: all 6,779 groups of byte-identical files share a single identifier.
- The official test set is not patient-independent of training: 546 of its 609 patients also appear in training.
- 574 test images (59%) are exact copies of training images, including 228 of 242 CNV and 233 of 242 DRUSEN.
- 225 identical images appear under two different labels.

### 2.2 Model and source training

**Architecture.** We used `vit_tiny_patch16_224` (timm): 12 transformer blocks, width 192, 16×16 patches, initialized from ImageNet-21k→1k weights [2].

**Fine-tuning.** The model was fine-tuned end-to-end on the Kermany training set for **one epoch**:
- Adam, learning rate 5×10⁻⁴, batch size 8, cross-entropy loss;
- horizontal-flip and ±10° rotation augmentation.

The final weights were used without checkpoint selection. Accuracy on the official test set was 0.766. **Given the duplication above, this is not an estimate of performance on new patients.** It indicates only that the source model was modestly trained.

### 2.3 Feature extraction

**Preprocessing.** OCTDL images were resized to 224×224, which does not preserve aspect ratio, and normalized with ImageNet channel statistics.

**Embedding.** With the network frozen and in evaluation mode, the representation of each image is the CLS token after the final layer normalization, x ∈ ℝ¹⁹². This gives X ∈ ℝ^{2064×192}. No feature standardization was applied.

### 2.4 Projections and transformations of the fixed embedding

These methods act on X. They do not change the encoder. In Reviewer 1's terms, they *re-parameterize an existing representation*; they do not learn a new one.

- **PCA** describes the variance spectrum.
- **UMAP** [9] (15 neighbours, min_dist 0.1) and **t-SNE** [10] (perplexity 30, on 50 principal components) are nonlinear, neighbourhood-preserving maps to 2-D. They were used for visualization and also probed as 2-D representations. Both were fitted on all 2,064 samples (transductively) and are not out-of-sample mappings.
- **Unsupervised linear metric learning** learns a linear map z = Ax/‖Ax‖, with A ∈ ℝ^{192×192}, using the margin contrastive loss of Hadsell et al. [11]. Positive pairs are each point's 10 nearest cosine neighbours in X; negatives are random non-neighbours. **No labels are used.** The objective therefore reinforces the neighbourhood structure already present in X.

### 2.5 Classification and geometric evaluation

**Classifier.** Multinomial logistic regression (L2, C = 1) on stratified, **image-level** 70/30 train/test splits. The binary task separates NO (n = 332) from all pathological classes (n = 1,732). It is evaluated over 10 random splits (mean ± population SD); for UMAP/t-SNE, each split uses a different projection seed. The seven-class task is reported for one split (seed 42).

**Classification metrics.** With per-class recall R_c = TP_c/(TP_c+FN_c), precision P_c = TP_c/(TP_c+FP_c), and F1_c = 2P_cR_c/(P_c+R_c):

| Metric | Definition | What it measures |
|---|---|---|
| Accuracy | Fraction correct | Overall correctness. Dominated by the largest class; majority baselines are 0.596 (7-class) and 0.839 (binary). |
| Balanced accuracy | (1/K) Σ_c R_c | Per-class recall, averaged so every class counts equally |
| Macro-F1 | (1/K) Σ_c F1_c | Precision and recall, averaged equally over classes |
| ROC-AUC | Probability that a random pathological scan scores above a random normal one | Threshold-free ranking quality |

**Geometric diagnostics.** All computed with Euclidean distances on all samples, using diagnostic labels:

| Diagnostic | Definition | Direction |
|---|---|---|
| Silhouette | Mean of (b−a)/max(a,b), where a is the mean intra-class distance and b the mean distance to the nearest other class; in [−1, 1] | Higher is better |
| Davies–Bouldin (DB) | Mean worst-case ratio of within-class spread to centroid separation | Lower is better |
| Calinski–Harabasz (CH) | Between/within dispersion ratio, scaled by degrees of freedom | Higher is better |
| Neighbourhood purity (NP₅) | Fraction of each sample's 5 nearest neighbours sharing its label | Compare with the chance level Σ_c(n_c/N)² = 0.396 |
| Fisher ratio | tr(S_B)/tr(S_W): between-class over within-class scatter | Higher is better. Dominated by high-variance directions. |

**Spectrum.** We summarize it by the participation ratio PR = (Σλᵢ)²/Σλᵢ², an effective number of dimensions.

## 3. RESULTS

### 3.1 Embedding structure

**The spectrum is extremely concentrated.** PC1 and PC2 explain 67.9% and 17.7% of the variance. This implies PR ≤ 1/(0.679² + 0.177²) ≈ 2.03, so the 192-D embedding of OCTDL varies along about two effective directions.

**What the projections show (Fig. 1).** In both PCA and t-SNE, AMD occupies one broad region and Normal another. DME, ERM, RAO, RVO, and VID are interspersed between and within them, without distinct clusters. These projections are descriptive. The quantitative evidence follows.

![Fig 1](figures/fig1_embedding_projections.png)
**Figure 1.** Frozen ViT CLS embeddings of the 2,064 OCTDL images. (a) First two principal components. (b) t-SNE. Colours: AMD = age-related macular degeneration; DME = diabetic macular edema; ERM = epiretinal membrane; Normal (NO); RAO = retinal artery occlusion; RVO = retinal vein occlusion; VID = vitreomacular interface disease.

### 3.2 Classification

**Normal vs. pathological (Table 2).** The frozen embedding gives balanced accuracy 0.750 and ROC-AUC 0.910. Its accuracy of 0.884 should be read against the 0.839 obtained by always predicting "pathological". Two-dimensional UMAP and t-SNE projections lowered every metric: balanced accuracy fell to 0.665 and 0.678.

**Table 2. Normal vs. pathological linear probe** (mean ± SD over 10 image-level 70/30 splits).

| Metric | Frozen ViT (192-D) | UMAP (2-D) | t-SNE (2-D) |
|---|---|---|---|
| Accuracy (majority: .839) | .884 ± .007 | .863 ± .012 | .868 ± .008 |
| Balanced accuracy | .750 ± .017 | .665 ± .022 | .678 ± .017 |
| Macro-F1 | .769 ± .016 | .694 ± .025 | .708 ± .018 |
| ROC-AUC | .910 ± .012 | .870 ± .014 | .872 ± .013 |

**Seven classes (Fig. 2, Table 3).** Accuracy is 0.681 against a majority baseline of 0.596; balanced accuracy is 0.316 and macro-F1 0.34.
- **Recall is high only for the two largest classes:** AMD 0.92 and Normal 0.62.
- **The remaining five diseases have recall ≤ 0.20.** Most of their errors are predictions of AMD (DME 57%, ERM 52%, RAO 71%, RVO 47%).
- **ERM and VID are often predicted as Normal** (26% and 35%). Both involve the vitreoretinal interface. One possible explanation, which we did not test, is that the embedding mainly encodes features shared with the Kermany classes (fluid, drusen, neovascular lesions) rather than inner-retinal surface changes.

![Fig 2](figures/fig2_confusion_matrix.png)
**Figure 2.** Seven-class linear-probe confusion matrix on the OCTDL test split (seed 42, n = 620). Entries are row-normalized recall, with counts in parentheses. Class abbreviations as in Fig. 1.

**Table 3. Per-class results of the seven-class probe** (same split).

| | AMD | DME | ERM | NO | RAO | RVO | VID |
|---|---|---|---|---|---|---|---|
| Precision | .78 | .32 | .19 | .58 | .50 | .30 | .17 |
| Recall | .92 | .18 | .11 | .62 | .14 | .20 | .04 |
| F1 | .84 | .23 | .14 | .60 | .22 | .24 | .07 |

### 3.3 Geometric diagnostics

**The frozen embedding shows weak but non-random class structure (Table 4).**
- The silhouette is barely positive (0.033), which indicates heavily overlapping classes.
- Neighbourhood purity (0.568) exceeds the chance level of 0.396, so local neighbourhoods carry label information.

**The projections change the indices without improving linear separability.**
- UMAP raised CH (151 → 209) and the Fisher ratio (0.44 → 0.61). This is expected of a method that contracts neighbourhoods. Yet UMAP lowered neighbourhood purity and, as Table 2 shows, lowered probe performance.
- t-SNE left the indices largely unchanged.

**Table 4. Geometric diagnostics on OCTDL.** UMAP: mean ± SD over 10 seeds. t-SNE: the 10 seeded runs gave identical values.

| Representation | Silhouette ↑ | DB ↓ | CH ↑ | NP₅ ↑ | Fisher ↑ |
|---|---|---|---|---|---|
| Frozen ViT (192-D) | .033 | 7.43 | 151.3 | .568 | .441 |
| UMAP (2-D) | .035 ± .001 | 8.94 ± .19 | 208.5 ± 2.0 | .560 ± .002 | .608 ± .006 |
| t-SNE (2-D) | .020 | 7.47 | 176.0 | .564 | .513 |
| Unsupervised linear metric | .040 | 7.22 | 89.5 | .565 | .261 |

### 3.4 Learned transformations of the fixed embedding

**Unsupervised linear metric.** The metric slightly raised the silhouette (0.033 → 0.040) and lowered DB. It also lowered CH and the Fisher ratio, and left neighbourhood purity unchanged. The seven-class probe on the transformed space reached 0.668 accuracy, on a single split (seed 6826) that differs from Table 3's. These are single training runs with no variance estimate. We therefore find **no evidence** that the learned metric improved class separation, which is consistent with an objective that only reinforces existing neighbourhoods.

**VICReg.** A VICReg-style projector [12], trained on the frozen embeddings with noise-and-dropout "views", did not learn meaningfully. Its outputs were L2-normalized in 128 dimensions. That constrains Σ_j Var(z_j) ≤ 1, so the variance term cannot fall below ≈ 45.55. The recorded loss stayed at 45.55–45.57 from about epoch 5 onward. We therefore do not report it as a representation.

## 4. DISCUSSION

### 4.1 What the geometry says

**Coarse pathology is accessible; disease identity mostly is not.** Abnormality is linearly accessible in the embedding (ROC-AUC 0.91), but disease identity largely is not (balanced accuracy 0.32 across seven classes). The two observations are consistent with the spectrum: a representation that varies in about two effective directions can encode an "abnormal vs. normal" axis and an AMD-dominated axis, but has little room for seven distinct disease signatures. Neighbourhood purity well above chance, together with a near-zero silhouette, suggests that local similarity carries some diagnostic signal while classes overlap globally.

**These numbers do not establish the cause.** Low effective dimensionality alone does not prove that information is *absent*: an unregularized linear classifier is invariant to invertible linear maps, and low-variance directions can still be discriminative. Our probe used unscaled features and a fixed L2 penalty, which disadvantages low-variance directions. Whether better-tuned probes would recover more fine-grained structure is an open question.

### 4.2 Transforming versus re-learning a representation

**The empirical result matches the theory.** None of the transformations of the fixed embedding improved probe performance. This is what the data-processing inequality predicts for information that is absent; for information that is present but entangled, a suitable transformation could help. Our negative result therefore suggests, but does not prove, that the limitation lies in the encoder rather than in the coordinate system.

**What would actually test this.** Learning a new representation (fine-tuning the encoder on the target labels) or training an encoder natively on OCTDL. Neither was performed in this study.

**Two caveats about the transformations.** The transformations we tested were unsupervised: UMAP, t-SNE, the neighbourhood-preserving metric, and VICReg. Supervised metric learning, which injects label information, was not successfully run and remains untested. Nonnegative matrix factorization variants were also explored but are not reported: plain NMF required discarding negative embedding coordinates, and the graph-regularized variants did not converge under the multiplicative updates used.

### 4.3 Evaluation limitations

1. **Image-level splits.** All OCTDL probes used image-level splits. About 78% of test images had another image from the same patient in the training split. Because neighbouring B-scans from one eye are highly similar, the reported OCTDL numbers may be optimistic as estimates of performance on new patients, and neighbourhood purity is the most exposed metric. We did not measure the size of this effect for this encoder.
2. **The Kermany test split is compromised** by patient overlap and exact duplication (§2.1), so the source model's test accuracy has no interpretation as patient-level generalization.
3. **The cross-dataset evaluation itself does not share patients.** Kermany and OCTDL come from different institutions.
4. **No ImageNet-only control.** The study lacks a frozen ImageNet-only encoder as a control, so the properties reported here describe *this fine-tuned encoder*. They cannot be attributed to Kermany fine-tuning as such, and they may partly reflect the brief one-epoch training.
5. **Statistical scope.** The seven-class results come from a single split. The ± values reflect split-to-split (and, for UMAP, seed-to-seed) variability, not confidence intervals. Results were obtained in a single computing environment; the source-model weights have not been archived.

### 4.4 Generalizability and significance

Our results concern one architecture (ViT-Tiny), one source dataset, and one target dataset, and they should not be generalized beyond that without further evidence. The broader methodological point does transfer: frozen-feature evaluations in medical imaging should report balanced metrics against majority baselines, characterize representation geometry rather than rely on 2-D visualizations, include an un-fine-tuned control, and use patient-level splits. Public benchmark splits should be checked for duplication before being used to report generalization.

## 5. CONCLUSION

**What the study establishes.** For a Kermany-fine-tuned ViT-Tiny applied to OCTDL, frozen CLS embeddings support normal-versus-pathological discrimination but separate individual retinal diseases poorly. The embedding concentrates its variance in about two directions, and the minority diseases are absorbed by the majority classes. Unsupervised re-parameterizations of the fixed embedding (UMAP, t-SNE, a neighbourhood-preserving linear metric) did not improve separability, consistent with the principle that transformations cannot add information.

**What remains unresolved.** Whether the limitation stems from Kermany fine-tuning itself, from the brief training schedule, or from dataset shift. This requires an ImageNet-only control, patient-level evaluation, and encoder fine-tuning. We also found that the widely used Kermany split shares most of its test patients with training and contains duplicated images, which bears on the interpretation of results reported on it.

## REFERENCES

[1] Kermany, D. S., et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell* 172(5), 1122–1131.e9 (2018).
[2] Dosovitskiy, A., et al., "An image is worth 16×16 words: Transformers for image recognition at scale," *ICLR* (2021).
[3] Arbab, A., Habibi, A., Rabbani, H., Tajmirriahi, M., "From image to sequence: Exploring vision transformers for optical coherence tomography classification," *J. Med. Signals Sens.* 15, 18 (2025).
[4] Voets, M., Müller, T., et al., "A comparison of deep learning models for retinal OCT classification," *Scientific Reports* (2020). <!-- [VERIFY] Carried over unchanged from the original manuscript. I could not confirm this reference; check the authors, title and venue before submission. -->
[5] Raghu, M., Zhang, C., Kleinberg, J., Bengio, S., "Transfusion: Understanding transfer learning for medical imaging," *NeurIPS* (2019).
[6] Cover, T. M., Thomas, J. A., *Elements of Information Theory*, 2nd ed., Wiley (2006).
[7] Kermany, D., Zhang, K., Goldbaum, M., "Labeled optical coherence tomography (OCT) and chest X-ray images for classification," Mendeley Data, v3 (2018).
[8] Kulyabin, M., et al., "OCTDL: Optical coherence tomography dataset for image-based deep learning methods," *Sci. Data* 11, 365 (2024). <!-- [VERIFY] the author list and volume/article number -->
[9] McInnes, L., Healy, J., Melville, J., "UMAP: Uniform manifold approximation and projection for dimension reduction," arXiv:1802.03426 (2018).
[10] van der Maaten, L., Hinton, G., "Visualizing data using t-SNE," *JMLR* 9, 2579–2605 (2008).
[11] Hadsell, R., Chopra, S., LeCun, Y., "Dimensionality reduction by learning an invariant mapping," *CVPR*, 1735–1742 (2006).
[12] Bardes, A., Ponce, J., LeCun, Y., "VICReg: Variance-invariance-covariance regularization for self-supervised learning," *ICLR* (2022).
