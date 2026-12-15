# Contrastive Sentence Embeddings (SimCSE)

This project trains BERT-base sentence encoders with SimCSE, in two settings:

- **Unsupervised:** each sentence goes through BERT twice in training mode. Dropout gives the two passes different embeddings, and InfoNCE treats them as a positive pair against the other sentences in the batch.
- **Supervised:** each SNLI premise is paired with its *entailment* hypothesis (positive) and its *contradiction* hypothesis (hard negative).

The two settings are trained separately, each starting from pretrained BERT.

## Extended experiment (supervised vs unsupervised, frozen vs top-4 layers)

Script: [`src/simcse_extended.py`](src/simcse_extended.py). Each cell of the grid below is one training setup:

| | BERT frozen (only the head trains) | Top 4 BERT layers tuned |
| --- | --- | --- |
| Unsupervised | ✓ | ✓ |
| Supervised (SNLI hard negatives) | ✓ | ✓ |

- Data: 50,000 unique SNLI premises (unsupervised) or 50,000 (premise, entailment, contradiction) triplets (supervised); 1 epoch, batch size 64.
- Learning rates: projection head `1e-3`; tuned BERT layers `2e-5` (50× smaller).
- **Selection on dev, reporting on test:** every cell searches temperature {0.05, 0.1} × pooling {mean, CLS} × head {linear, nonlinear} on the STS-B **validation** split (seed 42). The best setting per cell is retrained with seeds 42–45 and scored on the STS-B **test** split.
- Metric: Spearman correlation between cosine similarity and human similarity scores.

### Results: STS-B test Spearman, mean ± SD over 4 seeds

| Training | BERT tuning | Temp | Pooling | Head | STS-B test | Test, head removed |
| --- | --- | --- | --- | --- | --- | --- |
| None (raw BERT, mean pooling) | frozen | – | mean | – | 0.4729 | – |
| Unsupervised | frozen | 0.1 | mean | linear | 0.5375 ± 0.0068 | n/a |
| Unsupervised | top 4 | 0.1 | mean | linear | 0.6537 ± 0.0077 | 0.7021 ± 0.0017 |
| Supervised | frozen | 0.05 | mean | linear | 0.7060 ± 0.0031 | n/a |
| Supervised | top 4 | 0.05 | mean | linear | **0.7811 ± 0.0028** | 0.7814 ± 0.0022 |

What it shows:

- **Supervision gives the largest gain.** With the same top-4 tuning, SNLI hard negatives raise test Spearman from 0.654 to 0.781.
- **Tuning the top 4 layers helps both settings** (+0.116 unsupervised, +0.075 supervised over a frozen encoder).
- **Mean pooling with a linear head was the best setting in all four cells.** Mean pooling beat CLS and the linear head beat the two-layer head on dev every time.
- **Removing the projection head at test time** helps the unsupervised model (0.654 → 0.702) and makes no difference for the supervised one.

<details>
<summary>Full dev-set search (seed 42)</summary>

| Training | BERT tuning | Temp | Pooling | Head | STS-B dev |
| --- | --- | --- | --- | --- | --- |
| sup | frozen | 0.05 | mean | linear | 0.7702 |
| sup | frozen | 0.1 | mean | linear | 0.7698 |
| sup | frozen | 0.05 | mean | nonlinear | 0.7396 |
| sup | frozen | 0.1 | mean | nonlinear | 0.7332 |
| sup | frozen | 0.1 | cls | linear | 0.6750 |
| sup | frozen | 0.05 | cls | linear | 0.6496 |
| sup | frozen | 0.1 | cls | nonlinear | 0.6161 |
| sup | frozen | 0.05 | cls | nonlinear | 0.6145 |
| sup | top4 | 0.05 | mean | linear | 0.8101 |
| sup | top4 | 0.1 | mean | linear | 0.8073 |
| sup | top4 | 0.1 | cls | linear | 0.7988 |
| sup | top4 | 0.05 | cls | linear | 0.7943 |
| sup | top4 | 0.1 | mean | nonlinear | 0.7842 |
| sup | top4 | 0.05 | mean | nonlinear | 0.7801 |
| sup | top4 | 0.1 | cls | nonlinear | 0.7734 |
| sup | top4 | 0.05 | cls | nonlinear | 0.7632 |
| unsup | frozen | 0.1 | mean | linear | 0.6327 |
| unsup | frozen | 0.05 | mean | linear | 0.6238 |
| unsup | frozen | 0.1 | mean | nonlinear | 0.5778 |
| unsup | frozen | 0.05 | mean | nonlinear | 0.5534 |
| unsup | frozen | 0.1 | cls | linear | 0.4588 |
| unsup | frozen | 0.05 | cls | linear | 0.4527 |
| unsup | frozen | 0.1 | cls | nonlinear | 0.4208 |
| unsup | frozen | 0.05 | cls | nonlinear | 0.4100 |
| unsup | top4 | 0.1 | mean | linear | 0.7315 |
| unsup | top4 | 0.05 | mean | linear | 0.7104 |
| unsup | top4 | 0.1 | cls | linear | 0.7060 |
| unsup | top4 | 0.05 | cls | linear | 0.6820 |
| unsup | top4 | 0.1 | mean | nonlinear | 0.6811 |
| unsup | top4 | 0.05 | cls | nonlinear | 0.6466 |
| unsup | top4 | 0.05 | mean | nonlinear | 0.6430 |
| unsup | top4 | 0.1 | cls | nonlinear | 0.6429 |

</details>

### Run it

The full grid (32 search runs + 16 final runs) took 65 minutes on a Kaggle T4 GPU.

```bash
python -m pip install -r requirements.txt
python src/simcse_extended.py
```

It writes every run to `simcse_runs.csv` and the tables above to `simcse_results.md`.

## Original experiment (unsupervised only, all layers trainable)

The original runner, `src/run_ablation.py`, fine-tunes all BERT layers with unsupervised SimCSE on 50,000 premises (batch size 64, three epochs, learning rate `3e-5`), pooling BERT's outputs and projecting them to 128 dimensions.

### Ablation

| Temperature | Pooling | Projection |
| --- | --- | --- |
| 0.07 | Mean | Nonlinear |
| 0.05 | Mean | Nonlinear |
| 0.10 | Mean | Nonlinear |
| 0.07 | CLS | Nonlinear |
| 0.07 | Mean | Linear |

The runner compares these settings at seed 42 on the STS-B validation split. It then evaluates the winning settings with four additional training seeds and reports the mean and sample standard deviation across seeds 42–46. The validation score serves both as the selection metric and the reported metric. The E5-small-v2 reference uses the same validation pairs.

The original experiment reported **0.733 ± 0.004** for mean pooling with the linear head at temperature 0.07. The E5-small-v2 reference scored **0.878** on the 1,500 validation pairs.

### Run the original experiment

Use Python 3.10 or newer. Run these commands from the repository root, including on a hosted notebook with the repository checked out and internet access enabled. A CUDA GPU is recommended for the full grid.

```bash
python -m pip install -r requirements.txt
python -m src.run_ablation
```

Smoke mode runs the full grid with 8 SNLI examples and 32 validation pairs.

```bash
python -m src.run_ablation --smoke --device cpu
```

The runner saves each completed run to `ablation_results.csv`. Reuse the same output directory to resume, or pass `--output-dir` to start a separate run. Smoke results go in a separate `smoke/` subdirectory. The top-scoring checkpoint for the selected settings is saved as a PyTorch state dict in `models/best_model.pt`, with its configuration and validation score in `models/best_model.json`.
