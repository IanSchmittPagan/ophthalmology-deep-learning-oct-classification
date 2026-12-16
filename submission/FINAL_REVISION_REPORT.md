# FINAL_REVISION_REPORT

**Scope.**
- No new experiments, training, or embeddings were run.
- The original manuscript and notebooks are unchanged.
- The final text is `FINAL_MANUSCRIPT.md`. Earlier drafts (`REVISED_MANUSCRIPT.md` etc.) are kept for the record.

## 1. Substantive changes from the original manuscript

1. **Structure.**
   - The paper is organized around RQ1–RQ3, which are motivated in the Introduction through the "absent vs. entangled information" distinction and the data-processing inequality.
   - Results and Discussion are labelled by RQ.
   - Methods name five stages and keep them separate: source training, feature extraction, probe classification, dimensionality reduction, and unsupervised metric transformation. "Learning a new representation" is explicitly identified as *not done*.
2. **Corrections carried over from the audit.**
   - AMD recall is 0.92 and normal recall is 0.62.
   - The metric learning is unsupervised.
   - Supervised contrastive learning is stated as not successfully run.
   - VICReg is reported as unsuccessful, with the loss-floor reason.
   - Focal loss, K-means, NMF-family numbers, and the untraceable Table 2 accuracies are removed.
   - "Transferred features capture…" is reworded so that nothing is attributed to OCT fine-tuning.
3. **Leakage.**
   - The Kermany patient overlap and exact duplicates are reported as data facts (§2.1).
   - The source-model test accuracy is explicitly labelled as not a generalization estimate.
   - Within-dataset limitations (OCTDL image-level splits, Kermany split) are kept separate from the cross-dataset transfer, which shares no patients but cannot be checked mechanically.
   - The original image-level results are kept and labelled as such. None are replaced with patient-split results.
4. **ImageNet-only observation.** Inserted verbatim in Limitations ("Attribution"). It is not in the abstract, results, tables, or conclusion.
5. **Reporting improvements.**
   - The metrics are defined, with majority baselines and the chance level for neighborhood purity.
   - A dataset table is added.
   - Fig. 1 has a class-name legend.
   - Fig. 2 is redrawn with names, supports, and counts.
   - The per-class precision is moved into the Fig. 2 caption, following the cut order in FIGURE_TABLE_PLAN.
6. **References.**
   - OCTDL is now cited to its authors (Kulyabin et al., *Sci. Data* 2024). The Kaggle mirror is kept as the access source.
   - Added: Cover & Thomas (the data-processing inequality), the Mendeley dataset record, and VICReg.
   - Removed: GNMF and focal loss, whose content is gone.
   - Entries are renumbered by order of first citation.

## 2. Omissions, and why

| Omitted | Why |
|---|---|
| NMF, GNMF, ISOMAP-NMF results | One column had no producing output. The graph-regularized variants did not converge. The paper keeps one sentence saying they were explored and why they are not reported. |
| Metric-learning (0.668) and VICReg (0.658) seven-class accuracies | These are saved outputs, but from a single split in an earlier session, and the claims do not need them. The metric-learning conclusion rests on the verified geometry row. |
| Original UMAP scatter panel | No saved image exists outside the PDF. UMAP is reported numerically only (verified CSV). |
| Optional dataset example images | Not required. They were cut first under the page budget. The figure remains available in `figures/`. |
| Original "Prior and concurrent submissions" statement | Its accuracy depends on the submission status, which I cannot verify (see §4). |

## 3. Length estimate

There is no conference template or LaTeX toolchain in this environment, so the page count was estimated by calibrating against the original 5-page SPIE PDF.

| | Original (5 pp.) | Final draft |
|---|---|---|
| Text incl. title, abstract, captions | ≈ 1,750 words | ≈ 2,100 words |
| Tables | 2 (≈ 170 words) | 3 (≈ 250 words) |
| Figures | 2 | 2 |
| References | 17 (≈ 470 words) | 19 (≈ 500 words) |

**Estimate: about 5.5 pages.** This is uncertain by roughly ±0.3 pages, because the extracted word count of the PDF is approximate and the figure sizes are not fixed.

**Cuts that would reach 5 pages without removing any limitation, roughly 0.5 page in total:**
- (a) shorten the four long author lists ([1], [2], [8], [18]) to "et al.", if the venue allows it;
- (b) fold Table 1 into two sentences of text (R3 asked for a dataset description, so I kept the table);
- (c) shrink Fig. 1 to a half-width two-panel layout.

## 4. Remaining issues that need your decision

1. **Reference [5] (original [4], Voets/Muller, *Sci. Rep.* 2020).**
   - *Status:* kept as instructed. A Crossref search found no matching paper, and the only Voets match is a 2019 *PLoS ONE* fundus reproduction study.
   - *Recommendation:* check your source before submission. If it cannot be found, replace or remove it. It supports only a general sentence that [1] already supports.
2. **Which length cuts to apply** (§3 a–c), once the venue's page rule is known: are references included in the five pages?
3. **Submission status and prior-submission statement.** The original stated that the work is unpublished and not under concurrent review. Whether that still holds, and what form this submission takes, is for you to confirm. I have not invented a status.
4. **Co-author approval of the corrections.** The corrections reverse statements in the version the co-authors saw, notably the 0.92 recall attribution and the supervised metric-learning claim.
5. **Table 2 provenance (U).** These are saved outputs identical to the original paper, but from an earlier kernel session than the final extraction cell. They are used, because they are the paper's core binary result and the extraction is deterministic given the checkpoint. If you would rather not rely on them, the alternative is to report only the verified seven-class probe.
6. **Template.** Provide the conference's LaTeX template if there is one. The Markdown maps directly onto SPIE's `spie.cls` sections, and I can produce the `.tex` once a template is available.
