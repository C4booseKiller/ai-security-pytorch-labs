# Lab 4: Training Backdoored Models and Applying Defense Strategies

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/C4booseKiller/ai-security-pytorch-labs/blob/main/lab4-backdoor-attacks/CYSE635_Lab4_Backdoor_Colab.ipynb)

CYSE 635 Module 4 lab. An attacker who can change a small part of the training data plants a backdoor in the MNIST classifier. The model behaves normally on clean images, but any image carrying a small trigger is classified as the attacker's chosen label (1). The victim is always Model A, trained with the same recipe as the earlier labs; only the training data changes. In total, 36 models were trained.

![Clean and triggered digits with each backdoored model's prediction](fig_triggers.png)

## What the code does
* **Attacks:** a white-patch trigger (all-to-one and all-to-all), low-opacity patches, a blended noise trigger, and clean-label backdoors (with PGD-perturbed poisons).
* **Experiments:** sweeps of poison rate, trigger size, position and opacity; how fast the backdoor is learned; feature maps, Grad-CAM and layer-by-layer amplification.
* **Defenses:** activation clustering, spectral signatures, Neural Cleanse (with unlearning), fine-pruning, STRIP, input binarization and shifting, and adversarial training.

## Key results
* **Invisible in accuracy.** With 540 of 54,000 training images poisoned (1%), the backdoored model scores 99.20% on clean test images, against 99.33% for the clean model. Meanwhile 100.00% of triggered test images that are not 1s are classified as 1.
* **Cheap.** 27 poisoned images (0.05%) gave a 79.41–97.87% attack success rate across three seeds.
* **Faint triggers work.** A single white pixel reached 100.00%, and a patch at 5% opacity reached 99.80%.
* **No defense covered every attack:**
  * STRIP accepted at most 0.3% of triggered inputs for each all-to-one backdoor (boundary set at a 5% false rejection rate).
  * Neural Cleanse flagged the backdoored label for all three all-to-one backdoors and missed the all-to-all one.
  * Fine-pruning (learning rate 0.001) removed the blended backdoor (1.71% attack success after repair) but not the patch (88.35%).
  * Adversarial training on the poisoned data left the attack at 100.00%.

## Files
| File | What it is |
|---|---|
| `backdoor_mnist.py` | The full lab code: poisons the data, trains the models, runs every analysis and defense, and saves all 14 figures |
| `backdoor_gui.py` | Interactive desktop demo (Tkinter) with five tabs: attack demo, inside the model, live training, defenses, results |
| `CYSE635_Lab4_Backdoor_Colab.ipynb` | The same code as a Colab notebook, plus the demo rebuilt with widgets (Tkinter windows cannot open in Colab) |
| `results.json` | Every number in the report |
| `fig_*.png` | The report figures |
| `requirements.txt` | Python packages |

## How to run
**Colab (easiest):** click the badge above, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**, and scroll to Part 3 for the interactive demo. Cell 1 downloads the trained models from the [v1.0 release](https://github.com/C4booseKiller/ai-security-pytorch-labs/releases/tag/v1.0).

**Locally (desktop demo):** download `CYSE635_Lab4_Backdoor_Code_and_GUI.zip` from the release and unzip it, then run:
```bash
cd CYSE635_Lab4_Backdoor
pip install -r requirements.txt
python backdoor_gui.py
```
The zip holds the 12 models the demo uses. `python backdoor_mnist.py` reproduces the whole report, and first trains the other 24 models, which takes several hours on a CPU.
