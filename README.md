# One Concept at a Time: Subspace-Constrained Causal Inference for High-Dimensional Treatments

Working paper and Monte Carlo replication code for **"One Concept at a Time: Subspace-Constrained Causal Inference for High-Dimensional Treatments"** by Gaurav Sood.

## Overview

When treatments are high-dimensional objects such as texts, images, or audio, empirical researchers rarely care about the causal effect of the raw surface object $T$. They want the causal effect of a human-interpretable concept $C$ (such as politeness, threat, or formality), holding all other background attributes $W$ fixed.

The paper separates concept measurement from estimation in two stages. The code implements the observational design and evaluates it in simulations and on human ratings.

1. **Stage 1 (Subspace Extraction and Pre-Outcome Falsification Gate):**
   - Decomposes the contrastive difference matrix $D = [\Delta h_1, \dots, \Delta h_m] \in \mathbb{R}^{d \times m}$ from minimal pairs $(T_j^-, T_j^+)$ into the normalized mean shift $\hat{u}_{\mathrm{mean}} = \bar{\Delta h} / \|\bar{\Delta h}\|_2$ (which averages out high-variance zero-mean nuisance edit noise for $k=1$) and centered covariance principal components (for $k > 1$ context heterogeneity).
   - Evaluates signal concentration ($R_k^2$ and mean-vs-PCA alignment), split-half principal-angle stability, out-of-domain transfer across context families, and off-target leakage.
2. **Stage 2 (Causal Estimation via Steering or Double/Debiased Machine Learning):**
   - **Design A (Experimental Steering)** would perturb representations along $U_k$ with round-trip decoding diagnostics (on-target dose realization and off-subspace leakage ratio $\mathcal{L}_i(\Gamma_i)$).
   - **Design B (Observational DML)** projects representations onto the concept subspace and its $(d-k)$-dimensional orthogonal complement basis $U_\perp$, using **pseudoinverse coordinates** $Z_i = (U_k^\top U_k)^{-1}U_k^\top h_i$ and $R_i = (I_d - U_k (U_k^\top U_k)^{-1}U_k^\top)h_i$ when multiple concepts are non-orthogonal, and reports the Stage-2 overlap diagnostic $R^2(Z \mid R)$.

## What can we learn from the pairs?

Suppose we replace “Send me the quarterly budget spreadsheet by Friday” with “Could you please send me the quarterly budget spreadsheet by Friday?” The edit changes a command into a question. If such changes consistently accompany politeness, averaging more edits can still measure both.

[Table 2](tabs/table2_stage2.tex) evaluates every single-concept method twice. The fixed target is the effect of the intended concept, 1.50. The learned target is the effect along the direction each replication actually estimates. We use the same point estimate and interval for both comparisons. In replication 103 the mean-shift interval covers the learned slope and misses 1.50. [Inspect the draws](tabs/simulation.csv) or [read the paper](ms/steer.pdf).

The two-concept experiment supplies both directions. For two correlated unit directions, using the naive residual makes both coordinates exactly predictable. The analysis rejects that specification. In the two request corpora, the outcome is the human rating of politeness. The estimates describe associations conditional on the chosen pairs. They cannot establish whether a recipient would comply with a request.

## Repository Structure

- `ms/steer.tex`, `ms/references.bib`, `ms/Makefile`, `ms/steer.pdf`: LaTeX manuscript (working-paper template, pdfLaTeX) and compiled PDF.
- `scripts/steer_simulation.py`: Monte Carlo simulation replicating Table 1 (Stage 1 diagnostics and rejection gate) and Table 2 (Stage 2 DML estimation and multi-concept pseudoinverse coordinates).
- `scripts/empirical_politeness.py`: Empirical application and placebo suite on the Stanford Politeness Corpora (Wikipedia $N=4{,}353$ and Stack Exchange $N=6{,}603$) using frozen `all-MiniLM-L6-v2` ($d=384$), generating Table 3 and Table 4.
- `tabs/table1_stage1.tex`, `tabs/table2_stage2.tex`, `tabs/table3_empirical_stage1.tex`, `tabs/table4_empirical_stage2.tex`: Generated LaTeX tables included in `ms/steer.tex`.

## Reproducing the simulation, empirical application and manuscript

From the repository root, use Python 3.13 with the packages in [requirements.txt](requirements.txt). The complete analysis also needs latexmk and pdfLaTeX with the packages loaded by the manuscript.

~~~sh
uv venv --python 3.13
uv pip install -r requirements.txt
.venv/bin/python scripts/steer_simulation.py
.venv/bin/python scripts/empirical_politeness.py
.venv/bin/python -m pytest -q
make -C ms
~~~

The simulation needs no corpus or model downloads. Run the empirical script to retrieve the Cornell archives and a pinned MiniLM revision. The script caches requests and embeddings under the ignored data directory. Set STEER_DATA to reuse a different data directory. Each embedding cache key includes the ordered texts and the encoder revision. Figure export uses Altair and vl-convert.

To rebuild the simulation exhibits from the saved draws, run the following commands.

~~~sh
.venv/bin/python scripts/exhibits.py
make -C ms
~~~

| File | What it records |
|---|---|
| [diagnostics.csv](tabs/diagnostics.csv) | Three edit regimes per seed. The dispersed edits have zero population mean, so the paper omits their comparison with an arbitrary reference direction. |
| [simulation.csv](tabs/simulation.csv) | Seeds 100–499. Each interval uses the estimate plus or minus 1.96 times its standard error. Fixed and learned errors subtract the corresponding target. |
| [sensitivity.csv](tabs/sensitivity.csv) | Seeds 10000–10399. The four pair counts within a seed use nested sets of pairs and the same outcome sample. |
| [validation.csv](tabs/validation.csv) | Seeds 20000–20399. A separate check with 80 pairs, after developing the interval calculations. |

The mean-direction rows also record a standard error for uncertainty in the pairs, the combined standard error and the two simulated endpoints. [Table B1](tabs/intervals.tex) reports how often the intervals contain 1.50 alongside their mean widths. The Gaussian calculation is exploratory and depends on the linear outcome and Gaussian edit model. Neither adjustment can remove a systematic change in another attribute.
