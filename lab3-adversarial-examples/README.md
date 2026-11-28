# Lab 3: Implementing and Visualizing Adversarial Examples

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/C4booseKiller/ai-security-pytorch-labs/blob/main/lab3-adversarial-examples/CYSE635_Lab3_Adversarial_Colab.ipynb)

CYSE 635 Module 3 lab. Three MNIST classifiers are attacked with adversarial examples, small changes to test images that change the prediction:
* **Model A**: a baseline CNN (two conv layers, two fully connected layers)
* **Model B**: a residual CNN
* **Model A-AT**: Model A's architecture with FGSM adversarial training

All attacks work in pixel space with an L∞ budget ε (pixel intensities run from 0 to 1).

![FGSM adversarial examples at three budgets, with the perturbations](fig1_side_by_side.png)

## What the code does
* **Attacks:** FGSM; PGD with random start, untargeted and targeted; a random-sign noise control with the same budget; a universal (input-agnostic) perturbation; a per-image minimal-ε search; transfer attacks between models.
* **Defenses:** input binarization, attacked both naively and with BPDA (an attacker who knows about the defense), and FGSM adversarial training with random initialization.
* **Analysis:** perceptibility (L2, L0, PSNR, SSIM), feature maps, layer-by-layer amplification, Grad-CAM, loss landscapes, confusion under attack.

## Key results
| | Model A | Model B | Model A-AT |
|---|---|---|---|
| Clean test accuracy | 99.33% | 99.61% | 98.74% |
| Accuracy under PGD-40, ε = 0.1 | 66.8% | 10.8% | 94.5% |
| Median minimal ε that flips a prediction | 0.117 | 0.076 | 0.271 |

* Random ±0.1 noise leaves Model A at 99.2% accuracy, against 66.8% under PGD with the same budget. The attack's direction matters, not its size.
* Binarization looks robust against a naive attacker (98.8% accuracy under PGD at ε = 0.3). An adaptive BPDA attacker brings it down to 84.1% at ε = 0.3 and 0.3% at ε = 0.5.
* A single universal perturbation fools Model A on 0.43%, 6.36% and 56.19% of test images at ε = 0.1, 0.2 and 0.3.
* Targeted PGD succeeds 7.4% of the time on average at ε = 0.1, and 94.1% at ε = 0.2.

## Files
| File | What it is |
|---|---|
| `adversarial_mnist.py` | The full lab code: trains (or loads) the models, runs every experiment, and saves all 13 figures |
| `CYSE635_Lab3_Adversarial_Colab.ipynb` | The same code as a Colab notebook, one cell per experiment |
| `report_results.json` | Every number in the report. Named so that running the script does not try to reuse it; the script writes its own `results.json`. |
| `fig1_side_by_side.png` … `fig13_at_training.png` | The report figures |
| `requirements.txt` | Python packages |

## How to run
**Colab (easiest):** click the badge above, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. Cell 1 downloads the five trained models from the [v1.0 release](https://github.com/C4booseKiller/ai-security-pytorch-labs/releases/tag/v1.0), and the attacks are recomputed.

**Locally:**
```bash
pip install -r requirements.txt
python adversarial_mnist.py
```
This trains all five models, runs every experiment and saves the figures. On a CPU the attack sweeps alone took about 36 minutes, and training took about 28. To skip training, download `CYSE635_Lab3_Trained_Models.zip` from the release, unzip it, copy `adversarial_mnist.py` into the unzipped `CYSE635_Lab3` folder, and run it there.
