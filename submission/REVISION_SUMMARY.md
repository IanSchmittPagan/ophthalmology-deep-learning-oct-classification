# REVISION_SUMMARY: how the revised manuscript responds to the reviewers, and why it changed

**Ground rules followed**
- No new experiments, training, or datasets were used.
- Every number traces to a saved output or to arithmetic on one (CLAIM_VERIFICATION).
- The original manuscript and notebooks are untouched. All new material is in `submission/`.

## 1. Reviewer-by-reviewer response

| Reviewer concern | Response in the revised manuscript | Where | Needed new evidence? |
|---|---|---|---|
| **R1a.** Can transforming a deficient representation help, as opposed to learning a new one? | The paper now separates *re-parameterizing a fixed embedding* (PCA, UMAP, t-SNE, unsupervised metric) from *learning a new representation* (encoder fine-tuning or native training). It uses the data-processing inequality to state what transformations can and cannot do. The negative result is framed as suggesting, not proving, that the limitation lies in the encoder. | §1, §2.4, §4.2 | No (theory + existing results) |
| **R1b.** Run OCTDL → Kermany | **Not done, and not claimed.** Named as an open question in §5. | §5 | It would require new experiments (out of scope) |
| **R2a.** Results read like Experiments; figures discussed elsewhere | Methods (§2) hold all procedures. Results (§3) state numbers and refer to each figure and table where it appears. Discussion (§4) interprets. | Whole paper | No |
| **R2b.** Classes in Fig. 2 unclear | Fig. 2 is redrawn with class names, supports, and counts. Fig. 1 gets a named legend. Abbreviations are defined in the captions and in Table 1. | Figs. 1–2, Table 1 | No (re-rendered from saved outputs) |
| **R2c.** Explain the evaluation metrics | Every metric is defined (§2.5), together with what it measures. Majority-class baselines are stated (0.596 for 7 classes, 0.839 for binary), and balanced accuracy and macro-F1 are emphasized because of the imbalance. The geometric indices are defined with their direction and limitations. | §2.5 | No |
| **R2d.** Motivate the methodological choices | Each method is tied to a research question: probes → RQ1/2; projections and the metric → RQ3; geometry → "absent vs. entangled". Methods without a defensible result (NMF family, focal loss, K-means) are cut rather than motivated. | §1, §2.4–2.5 | No |
| **R2e.** Generalizability | An explicit, narrow scope statement (one architecture, one dataset pair). Only the *methodological* recommendations are generalized. | §4.4 | No |
| **R3a.** No OCT images | An **optional** Fig. X of real B-scans, one per class per dataset, chosen at random with a fixed seed, is prepared. Including it is your decision (page budget, licence check). | FIGURE_TABLE_PLAN | No (existing data) |
| **R3b.** Insufficient dataset description | Table 1 and §2.1 give the source, classes and subcategories, images and patients, acquisition differences, imbalance, and the relationship between the label spaces. OCTDL is cited to its authors rather than to the Kaggle re-uploader. | §2.1 | No |
| **R3c.** What problem does this solve? | The problem is stated explicitly: whether frozen transferred embeddings preserve *disease-specific* information, and how one can tell. Three research questions and four contributions are listed. | §1 | No |
| **R3d.** No baselines (native, published) | **Not added.** Nothing in the original study is a protocol-matched baseline, and the instructions exclude new experiments. Majority-class baselines are reported, and the missing ImageNet-only control is stated as a limitation. Published Kermany results are deliberately *not* compared, because they use the compromised split. | §3.2, §4.3 | Real baselines would need new experiments |

## 2. Corrections made, and why

**1. "Normal class achieved 92% recall" → AMD 0.92, Normal 0.62.**
- *Original:* the discussion read row 0 of an integer-labelled confusion matrix as "normal".
- *Why it matters:* it inverted the main qualitative finding. The well-recognized classes are the two *largest* ones, so performance tracks prevalence.
- *Evidence:* the class order `['AMD','DME','ERM','NO','RAO','RVO','VID']` printed by `ImageFolder`, and the counts in `VIT_OCTDL` cell 16.

**2. "Supervised contrastive metric learning" → "unsupervised neighbourhood-preserving linear metric learning".**
- *Original:* a 192×192 linear map, L2-normalized, trained with the Hadsell margin loss on k-NN-graph pairs. The code comment says it avoids labels.
- *Why it was used:* to test whether re-weighting directions of X, while keeping local neighbourhoods, would sharpen class structure.
- *What it shows:* silhouette +0.007 from a single run, with CH and Fisher both lower. That is no evidence of improvement.
- *What it does not show:* anything about *supervised* metric learning. The only supervised contrastive code crashed (`01_…` cell 50).
- *Decision:* **retained, correctly described**. It speaks directly to R1 (a transformation of a fixed representation), and the honest result is informative. *You may prefer to cut it for space;* the paper's conclusions do not depend on it.

**3. VICReg: from listed alongside the other methods → a documented unsuccessful exploration, two sentences in §3.4, not in any table.**
- *Why:* its L2-normalized 128-D outputs make the variance criterion unattainable. The loss floor is ≈ 45.55 (derivation in `audit/REPRODUCIBILITY_AUDIT.md` §4.2), and the run sat on it.
- *What a table row would imply:* that VICReg was tested. It was not, in any meaningful sense.
- *Why keep the two sentences:* they avoid silently dropping a method named in the original paper.

**4. Focal loss: removed.**
- *Original:* a 7-class linear head trained with class-weighted focal loss on top of the frozen encoder (10 epochs, image-level 80/20 split): validation accuracy 0.247, balanced accuracy 0.303.
- *Why remove it:* it was not "supervised fine-tuning" of the encoder, its result was never reported, it used a different split from every other experiment, and adding it would cost space without answering a research question. It is mentionable on request.

**5. NMF, GNMF, ISOMAP-NMF: removed from the tables; one sentence in §4.2.**
- *Why:* the plain-NMF binary result has no producing output (X). GNMF and ISOMAP-NMF applied multiplicative updates to signed data and never converged (the objectives oscillate over several orders of magnitude). Their negative numbers describe the optimizer, not the methods.
- **This is the biggest scope change from the original paper. Please confirm.**
- *Alternative:* keep the verified NMF-family geometry rows in a supplement, with the convergence caveat.

**6. K-means and Table 2's accuracy column: removed** (no producing code or output). The frozen ViT seven-class accuracy is now the traced 0.681 (seed 42), with per-class detail, instead of the untraceable 0.676.

**7. Leakage.**
- *Added:* the facts in §2.1, and three explicit limitations in §4.3.
- *Not done:* the original numbers were **not** replaced with patient-split numbers, and no patient-split evaluation of the Kermany encoder exists.
- *Stated, not claimed:* the size of the OCTDL leakage effect for this encoder is unmeasured.

**8. "Collapse" was never claimed.** The paper states a bound (PR ≤ 2.03) and explicitly says it does not prove that information is absent (§4.1).

## 3. Decisions that are yours

1. **ImageNet-only control numbers (important).**
   - *What exists:* during the audit (2026-12-16), a frozen ImageNet-only ViT-Tiny probed on OCTDL gave about 0.80 accuracy and 0.62 balanced accuracy, compared with 0.68 and 0.32 for the fine-tuned encoder under the same code.
   - *What the draft does:* per your instruction, it does **not** report these numbers, because they were not part of the original study and were computed on a different machine. Instead, §4.3 states that no such control exists, and the paper never attributes its findings to Kermany fine-tuning.
   - *The risk:* the result is now known to the authors, and it bears directly on the interpretation. Omitting it while it exists could be viewed as selective reporting.
   - *Options:*
     - (a) Keep it as is, and discuss it with your co-authors.
     - (b) Disclose it in one sentence as a post-hoc observation from a different environment, clearly labelled as such.
     - (c) Hold the paper until the control can be run properly alongside the Windows checkpoint.
   - **My recommendation is (b) or (c).** This is your and your co-authors' call.
2. **The NMF family:** cut, or move to a supplement (§2.5 above).
3. **Unsupervised metric learning:** keep (as drafted), or cut for space.
4. **Fig. X (OCT examples):** include it or not. If included, verify the CC BY licence terms for both datasets.
5. **Accepted versus new submission.** The original paper was accepted. Whether this is a camera-ready revision of that paper (the corrections to items 1–2 then need the venue's and co-authors' agreement) or a new submission affects the prior-submission statement. I removed that statement pending your answer.
6. **Data and code availability.** The fine-tuned weights are not archived. Decide what to state.

## 4. Formatting information still needed

| Item | What is needed or flagged |
|---|---|
| Venue | The name, and whether "five pages" includes references and figures. The original used the SPIE proceedings template; please confirm and provide the `.tex` template if you have it. |
| Length | The current draft is about 2,700 words of prose plus 4 tables and 2 figures. That is likely **5.5–6 SPIE pages**. The cut order is in FIGURE_TABLE_PLAN §4: Fig. X, then Table 3 into the caption, then compress §2.5. |
| References to verify | [4] (carried over from the original; I could not confirm it), [7] (Mendeley citation format), [8] (the OCTDL author list and article number). |
| Author approval | All four authors should approve the corrections in §2, particularly items 1 and 2, which change statements in an accepted paper. |
