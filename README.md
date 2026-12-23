# Understanding Grokking on Modular Addition

NYU Tandon School of Engineering · Deep Learning Project 3 · Fall 2026

How long does a transformer take to generalize after it fits the training set? In our baseline, training accuracy reached **100% by step 1,000**, when validation accuracy was still **18.8%**. Validation accuracy first crossed 90% at step 1,700, fell to 2.3% at step 2,000, and recovered to 100% by step 3,000.

The [executed notebook](./grokking_modular_addition%20%282%29.ipynb) contains the model, training loop, experiment logs, and plots. Open it to inspect the results without retraining.

## Run the experiments

### Google Colab

1. Upload `grokking_modular_addition.ipynb` to [Google Colab](https://colab.research.google.com/) and select a GPU runtime. The recorded experiments used a single NVIDIA A100.

2. Set `QUICK` in Section 2 using the table below. Run all cells in order. The notebook generates the dataset locally.

3. After Section 10 finishes, download the `figures/` and `results/` directories before the runtime disconnects.

### Local Jupyter

From the directory containing the notebook, run the following commands on macOS or Linux with Python 3 installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy matplotlib jupyterlab
python -m jupyterlab "grokking_modular_addition (2).ipynb"
```

The notebook uses CUDA when PyTorch detects it and otherwise runs on CPU. Check the device printed in Section 1. A CUDA GPU is recommended for the full experiment. The original run did not record exact package versions.

| Setting in Section 2 | Last logged step | Evaluation interval | Purpose |
| - | -: | -: | - |
| `QUICK = True` | 3,000 | 50 | Check the pipeline and plots |
| `QUICK = False` | 30,000 | 100 | Reproduce the reported experiments |

For a short baseline check, run Sections 1–6 in quick mode. For all 12 runs, restart the kernel, select full mode, and run all cells. Both modes write to the same filenames, so copy any outputs you want to keep before rerunning.

## Experimental setup

The dataset contains all 9,409 ordered pairs of integers from 0 through 96. Given `[a, b, =]`, the model predicts `(a + b) mod 97` at the final position. For example, `[95, 5, =]` has target `3`. No external dataset or pretrained weights are required.

| Component | Baseline |
| - | - |
| Split | 4,704 training pairs and 4,705 validation pairs, seed 0 |
| Architecture | One decoder-only transformer block, 4 causal attention heads, 224,000 trainable parameters |
| Representations | Learned token and position embeddings, width 128, GELU feed-forward layer of width 512 |
| Training | Full-batch AdamW, learning rate 0.001, betas (0.9, 0.98), weight decay 1.0, no dropout |
| Objective | Cross-entropy over 98 vocabulary tokens at the final position |

The **grok step** is the first logged evaluation with validation accuracy **≥ 90%**. The loop logs step 0 after the first optimizer update, so the full run performs 30,001 updates. A missing crossing appears as `None` in Python and `null` in JSON.

## Results

### Weight decay

With 50% of pairs used for training and seed 0, increasing weight decay from 0.1 to 1.0 reduced the grok step by **88.3%**.

| Weight decay | Grok step | Final validation accuracy |
| -: | -: | -: |
| 0 | Not reached | 19.1% |
| 0.01 | Not reached | 26.2% |
| 0.1 | 13,700 | 100% |
| 1.0 | 1,600 | 100% |

Both low-decay runs achieved 100% training accuracy and showed partial generalization. The experiment leaves open whether either would reach 90% with more training.

### Training fraction

At weight decay 1.0 and seed 0, all four fractions reached the threshold. The experiment did not identify a minimum fraction needed for grokking.

| Training fraction | 30% | 40% | 50% | 60% |
| - | -: | -: | -: | -: |
| Grok step | 4,900 | 2,400 | 1,600 | 900 |

Each larger training set takes a longer prefix of the same shuffled list of pairs. The remaining pairs form the validation set. Larger full batches cost more per update, so the **81.6% reduction in steps** from 30% to 60% does not imply an equal reduction in elapsed time.

### Baseline repetitions

Seeds 0, 1, and 2 reached the threshold at **1,600**, **1,400**, and **1,300** steps, respectively. The mean was 1,433 steps and the population standard deviation was 125 steps. The standalone baseline reached the threshold one evaluation later than the seed-0 repetition. The cause of this difference is unknown.

Changing the seed changes both initialization and the split. Only the baseline was repeated across seeds. Both sweeps used seed 0, and all reported accuracies use the training or validation split. There was no separate test set.

## Generated files

Paths are relative to the notebook's working directory.

| File | Contents |
| - | - |
| `figures/baseline.png` | Training and validation accuracy and loss |
| `figures/weight_decay_sweep.png` | Validation curves for four decay settings |
| `figures/data_fraction_sweep.png` | Validation curves and first crossings by training fraction |
| `figures/seed_variance.png` | Baseline validation curves across three seeds |
| `results/all_results.json` | Evaluation histories, grok steps, elapsed times, parameter counts, and quick-mode flag |

To inspect the temporary accuracy drop after a full run, use this cell in the same working directory.

```python
import json

with open("results/all_results.json") as f:
    baseline = json.load(f)["baseline"]

for step, acc in zip(baseline["step"], baseline["val_acc"]):
    if 1500 <= step <= 3000:
        print(f"{step:5d}  {acc:.2%}")
```

The first crossing measures onset. Inspecting later evaluations shows whether accuracy stays high.

## References

- Power et al. (2022). [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177).

- Nanda et al. (2023). [Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217).

- Liu et al. (2022). [Towards Understanding Grokking: An Effective Theory of Representation Learning](https://arxiv.org/abs/2205.10343).

## Acknowledgments

The team used a coding assistant to help prepare the notebook scaffold. ChatGPT assisted with documentation and review of the saved experiment outputs.
