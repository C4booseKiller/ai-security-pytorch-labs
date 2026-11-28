# AI Security and Privacy: PyTorch Labs

Labs from **CYSE 635: AI Security and Privacy** at Old Dominion University (Fall 2026), by Javien Lewis.

Each lab attacks and defends the same MNIST classifier (Model A, a small CNN with two convolutional and two fully connected layers, from an earlier course project) in PyTorch. Every number and figure in the lab reports is produced by the code in this repository.

| Lab | Topic | Run it |
|---|---|---|
| [Lab 3: Adversarial examples](lab3-adversarial-examples/) | Evasion attacks at test time: FGSM, PGD (untargeted and targeted), universal perturbations, transfer attacks, minimal-ε search. Defenses: input binarization (and breaking it with BPDA) and FGSM adversarial training. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/C4booseKiller/ai-security-pytorch-labs/blob/main/lab3-adversarial-examples/CYSE635_Lab3_Adversarial_Colab.ipynb) |
| [Lab 4: Backdoor attacks](lab4-backdoor-attacks/) | Poisoning the training data: patch, low-opacity, blended, all-to-all and clean-label backdoors. Defenses: activation clustering, spectral signatures, Neural Cleanse, fine-pruning, STRIP, input preprocessing, adversarial training. Includes an interactive demo. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/C4booseKiller/ai-security-pytorch-labs/blob/main/lab4-backdoor-attacks/CYSE635_Lab4_Backdoor_Colab.ipynb) |

## Running the notebooks in Google Colab
1. Click an **Open in Colab** button above.
2. Choose **Runtime → Change runtime type → T4 GPU** (recommended; a CPU works but is much slower).
3. Choose **Runtime → Run all**. The first cell downloads the trained models from the [v1.0 release](https://github.com/C4booseKiller/ai-security-pytorch-labs/releases/tag/v1.0), so no files need to be uploaded.

## Trained models
The trained models are attached to the [v1.0 release](https://github.com/C4booseKiller/ai-security-pytorch-labs/releases/tag/v1.0) rather than committed, which keeps the repository small:

| File | Contents |
|---|---|
| `CYSE635_Lab3_Trained_Models.zip` | The five Lab 3 models: Model A (three seeds), Model B, and the adversarially trained Model A-AT |
| `CYSE635_Lab4_Backdoor_Code_and_GUI.zip` | Lab 4 code, the 12 models used by the demo, `results.json`, the report figures, and MNIST |

## Running locally
Python 3.10 or newer. Each lab folder has its own `requirements.txt` and a README with instructions.

```bash
git clone https://github.com/C4booseKiller/ai-security-pytorch-labs.git
cd ai-security-pytorch-labs/lab3-adversarial-examples
pip install -r requirements.txt
python adversarial_mnist.py
```

## Repository layout
```
ai-security-pytorch-labs/
├── lab3-adversarial-examples/
│   ├── adversarial_mnist.py                 full lab code (trains, attacks, defends, draws every figure)
│   ├── CYSE635_Lab3_Adversarial_Colab.ipynb the same code as a Colab notebook
│   ├── report_results.json                  every number reported in the Lab 3 report
│   └── fig1_…png – fig13_…png               report figures
└── lab4-backdoor-attacks/
    ├── backdoor_mnist.py                    full lab code
    ├── backdoor_gui.py                      interactive desktop demo (Tkinter)
    ├── CYSE635_Lab4_Backdoor_Colab.ipynb    the same code plus the demo as a Colab notebook
    ├── results.json                         every number reported in the Lab 4 report
    └── fig_*.png                            report figures
```

## Notes
* The reported results were computed on a CPU. Re-running on a GPU can change some attack numbers slightly, because random starts and floating-point rounding differ between devices.
* The code was written with help from Claude (Anthropic), an AI assistant. This use is disclosed in each lab report, as the course syllabus requires.
* Released under the [MIT License](LICENSE).
