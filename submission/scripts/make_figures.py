"""Builds submission figures ONLY from saved artifacts; no model, embedding, or probe is run.
fig1: the saved PCA and t-SNE panels (VIT_OCTDL cells 8 and 14), colour bar cropped, class-name legend added.
fig2: confusion matrix re-drawn from counts transcribed from the saved VIT_OCTDL cell 16 figure
      (checked against the printed classification report in cell 15: all supports and listed precisions match).
fig_data (optional): randomly chosen (fixed seed) example B-scans from the local datasets.
Usage: python -I make_figures.py <submission_dir>"""
import sys, os, random, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
D = sys.argv[1]; S = f'{D}/figures/source_extracted'; O = f'{D}/figures'
CLS = ['AMD', 'DME', 'ERM', 'NO', 'RAO', 'RVO', 'VID']
FULL = ['AMD', 'DME', 'ERM', 'Normal (NO)', 'RAO', 'RVO', 'VID']
tab = plt.get_cmap('tab10'); COL = [tab(int(np.floor(v / 6 * 10)) if v < 6 else 9) for v in range(7)]  # = Normalize(0,6) on tab10, as in the notebooks
# ---- Fig. 1 -------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
for a, (fn, t) in zip(ax, [('pca_vitoctdl_cell08_0.png', '(a) PCA (PC1 67.9%, PC2 17.7% of variance)'), ('tsne_vitoctdl_cell14_0.png', '(b) t-SNE (perplexity 30, on 50 PCs)')]):
    im = np.asarray(Image.open(f'{S}/{fn}').convert('RGB')); a.imshow(im[:, :int(im.shape[1] * 0.86)]); a.axis('off'); a.set_title(t, fontsize=8)
fig.legend(handles=[Patch(color=COL[i], label=FULL[i]) for i in range(7)], loc='lower center', ncol=7, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f'{O}/fig1_embedding_projections.png', dpi=300); plt.close(fig)
# ---- Fig. 2 -------------------------------------------------------------
C = np.array([[339, 4, 6, 17, 0, 2, 2], [25, 8, 3, 3, 0, 4, 1], [24, 3, 5, 12, 0, 2, 0], [18, 6, 7, 62, 1, 5, 1],
              [5, 0, 1, 0, 1, 0, 0], [14, 3, 2, 4, 0, 6, 1], [9, 1, 3, 8, 0, 1, 1]])
assert C.sum(1).tolist() == [370, 44, 46, 100, 7, 30, 23]            # supports printed in VIT_OCTDL cell 15
R = C / C.sum(1, keepdims=True)
fig, a = plt.subplots(figsize=(3.6, 3.2)); a.imshow(R, cmap='Blues', vmin=0, vmax=1)
for i in range(7):
    for j in range(7): a.text(j, i, f'{R[i,j]:.2f}\n({C[i,j]})', ha='center', va='center', fontsize=5.5, color='white' if R[i, j] > .5 else 'black')
lab = [f'{c} (n={n})' for c, n in zip(CLS, C.sum(1))]
a.set_xticks(range(7)); a.set_xticklabels(CLS, fontsize=6.5, rotation=45); a.set_yticks(range(7)); a.set_yticklabels(lab, fontsize=6.5)
a.set_xlabel('Predicted class', fontsize=7); a.set_ylabel('True class (test support)', fontsize=7)
fig.tight_layout(); fig.savefig(f'{O}/fig2_confusion_matrix.png', dpi=300); plt.close(fig)
P = np.diag(C) / C.sum(0); Rc = np.diag(C) / C.sum(1); F = 2 * P * Rc / (P + Rc)
print('acc', np.trace(C) / C.sum(), 'bal_acc', Rc.mean(), 'macroF1', np.nanmean(np.nan_to_num(F)), 'prec', P.round(3), 'rec', Rc.round(3), 'f1', np.nan_to_num(F).round(3))
# ---- optional dataset panel ---------------------------------------------
rng = random.Random(20261216); oct_root = os.path.expanduser('~/OCTDL_VIT/OCTDL/OCTDL'); k_root = os.path.expanduser('~/OCTDL_VIT/oct2017/FOCT2017/test')
items = [(f'OCTDL: {c}', f'{oct_root}/{c}/' + rng.choice(sorted(f for f in os.listdir(f'{oct_root}/{c}') if not f.startswith('.')))) for c in CLS]
items += [(f'Kermany: {c}', f'{k_root}/{c}/' + rng.choice(sorted(f for f in os.listdir(f'{k_root}/{c}') if not f.startswith('.')))) for c in ['CNV', 'DME', 'DRUSEN', 'NORMAL']]
fig, ax = plt.subplots(2, 6, figsize=(7.0, 2.4))
for a, (t, p) in zip(ax.flat, items): a.imshow(Image.open(p).convert('L'), cmap='gray', aspect='auto'); a.set_title(t, fontsize=6); a.axis('off')
ax.flat[-1].axis('off'); fig.tight_layout(); fig.savefig(f'{O}/figX_dataset_examples_OPTIONAL.png', dpi=300); plt.close(fig)
open(f'{O}/figX_dataset_examples_sources.txt', 'w').write('\n'.join(p for _, p in items))
