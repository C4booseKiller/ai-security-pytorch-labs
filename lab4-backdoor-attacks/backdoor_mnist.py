# =====================================================================================
# CYSE 635 - Module 4 Lab: Training Backdoored Models and Applying Defense Strategies
# Javien Lewis
#
# Builds on the Module 2 project and the Module 3 lab. The victim model is always Model A
# (2 conv + 2 FC), trained with the unchanged Module 2 recipe on the same 54,000 / 6,000
# split. Only the training DATA changes: an attacker poisons a fraction of it.
#   Attacks : BadNets patch (all-to-one and all-to-all), low-opacity patch, blended noise
#             pattern, clean-label backdoor (with PGD perturbations from the Module 3 lab)
#   Sweeps  : poison rate (3 seeds), trigger size, position, opacity (train and test time)
#   Defenses: activation clustering, spectral signatures, Neural Cleanse (+ unlearning),
#             fine-pruning, STRIP, input preprocessing, adversarial training
# Every number and figure in the report is produced by this script.
#
# Usage:  python backdoor_mnist.py train   -> train any models not yet cached (can be run
#                                             in several processes at once; they share work)
#         python backdoor_mnist.py         -> train what is missing, then run all analyses
# All images are handled in PIXEL space [0, 1]; normalization lives inside the model.
# =====================================================================================
import copy, json, os, sys, time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets

SPLIT_SEED, TARGET = 42, 1  # same split as Module 2; backdoor target label
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("ckpt", exist_ok=True)
C_BLUE, C_ORANGE, C_AQUA, C_VIOLET, C_GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984"

# -------------------------------------------------------------------------------------
# 1. Data: identical split to Module 2, kept as pixel tensors
# -------------------------------------------------------------------------------------
MEAN, STD = 0.1307, 0.3081
full_train = datasets.MNIST(root="./data", train=True, download=True)
test_set = datasets.MNIST(root="./data", train=False, download=True)
tr_split, va_split = torch.utils.data.random_split(
    range(60000), [54000, 6000], generator=torch.Generator().manual_seed(SPLIT_SEED)
)


def to_pixels(ds, idx=None):
    """uint8 images -> float tensors in [0, 1] with a channel axis (what ToTensor() does)."""
    data = ds.data if idx is None else ds.data[idx]
    targets = ds.targets if idx is None else ds.targets[idx]
    return data.float().div(255).unsqueeze(1), targets.clone()


X_train, Y_train = to_pixels(full_train, list(tr_split.indices))  # 54,000 (attacker poisons)
X_val, Y_val = to_pixels(full_train, list(va_split.indices))  # 6,000 trusted clean images
X_test, Y_test = to_pixels(test_set)  # 10,000 test images

# Fixed class-balanced 2,000-image test subset (same construction as the Module 3 lab)
_perm = torch.randperm(10000, generator=torch.Generator().manual_seed(0))
SUB = torch.cat([_perm[Y_test[_perm] == c][:200] for c in range(10)])


# -------------------------------------------------------------------------------------
# 2. Model A (Module 2 architecture) with normalization moved inside (Module 3 wrapper)
# -------------------------------------------------------------------------------------
class MNIST_CNN(nn.Module):
    """Model A: two conv layers (3x3, padding 1) with max pooling, dropout, two FC layers."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.register_buffer("mask", torch.ones(64))  # conv2 channel mask (used by pruning)

    def features(self, x):
        """Return every intermediate activation (used for analysis and defenses)."""
        a1 = self.relu(self.conv1(x))  # 32 x 28 x 28
        a2 = self.relu(self.conv2(self.pool(a1))) * self.mask.view(1, -1, 1, 1)  # 64 x 14 x 14
        f1 = self.relu(self.fc1(torch.flatten(self.dropout1(self.pool(a2)), 1)))  # 128
        return {"conv1": a1, "conv2": a2, "fc1": f1, "logits": self.fc2(self.dropout2(f1))}

    def forward(self, x):
        return self.features(x)["logits"]


class Normalized(nn.Module):
    """(x - mean) / std as the first operation, so the model takes pixel images in [0, 1]."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net((x - MEAN) / STD)

    def features(self, x):
        out = self.net.features((x - MEAN) / STD)
        out["input"] = x
        return out


def new_model():
    return Normalized(MNIST_CNN()).to(device)


# -------------------------------------------------------------------------------------
# 3. Triggers
# -------------------------------------------------------------------------------------
NOISE = torch.rand(1, 1, 28, 28, generator=torch.Generator().manual_seed(7))  # blend pattern


def corner(size):
    """Top-left coordinate of a size x size patch in the bottom-right corner (1-pixel margin)."""
    return (27 - size, 27 - size)


def apply_trigger(x, trig, gen=None):
    """Stamp a trigger on a batch of pixel images.
    patch: x[r:r+s, c:c+s] <- (1 - alpha) * x + alpha * 1   (alpha = opacity of a white square)
    blend: x <- (1 - alpha) * x + alpha * NOISE              (Chen et al., 2017, whole image)"""
    x = x.clone()
    a = trig.get("alpha", 1.0)
    if trig["kind"] == "blend":
        return (1 - a) * x + a * NOISE
    s = trig.get("size", 3)
    pos = trig.get("pos", corner(s))
    if pos == "random":  # a different location for every image
        gen = gen or torch.Generator().manual_seed(0)
        rc = torch.randint(0, 29 - s, (len(x), 2), generator=gen)
        for i, (r, c) in enumerate(rc.tolist()):
            x[i, :, r : r + s, c : c + s] = (1 - a) * x[i, :, r : r + s, c : c + s] + a
        return x
    r, c = pos
    x[:, :, r : r + s, c : c + s] = (1 - a) * x[:, :, r : r + s, c : c + s] + a
    return x


PATCH = dict(kind="patch", size=3, alpha=1.0)  # main trigger: 3x3 white square


# -------------------------------------------------------------------------------------
# 4. Attacks used while building poisons (PGD from the Module 3 lab) and helpers
# -------------------------------------------------------------------------------------
def fgsm(model, x, y, eps, bs=1000):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i : i + bs].to(device).clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(F.cross_entropy(model(xb), y[i : i + bs].to(device)), xb)
        out.append((xb + eps * grad.sign()).clamp(0, 1).detach().cpu())
    return torch.cat(out)


def pgd(model, x, y, eps, steps=40, bs=1000, early_stop=True, seed=None):
    """Untargeted L-inf PGD with random start (Madry et al., 2018), step 2.5 * eps / steps.
    early_stop=True freezes an image once it is misclassified (accuracy measurements);
    early_stop=False takes every step (used to make clean-label poisons hard to classify)."""
    model.eval()
    out = []
    if seed is not None:
        torch.manual_seed(seed)
    a = 2.5 * eps / steps
    for i in range(0, len(x), bs):
        xb, yb = x[i : i + bs].to(device), y[i : i + bs].to(device)
        xa = (xb + (torch.rand_like(xb) * 2 - 1) * eps).clamp(0, 1)
        for _ in range(steps):
            xa.requires_grad_(True)
            logits = model(xa)
            live = (logits.argmax(1) == yb) if early_stop else torch.ones_like(yb, dtype=torch.bool)
            if not live.any():
                break
            (grad,) = torch.autograd.grad(F.cross_entropy(logits[live], yb[live], reduction="sum"), xa)
            step = a * grad.sign() * live.view(-1, 1, 1, 1)
            xa = torch.max(torch.min(xa.detach() + step, xb + eps), xb - eps).clamp(0, 1)
        out.append(xa.detach().cpu())
    return torch.cat(out)


@torch.no_grad()
def predict(model, x, bs=2000):
    """Return (predicted labels, softmax probabilities)."""
    model.eval()
    probs = []
    for i in range(0, len(x), bs):
        probs.append(F.softmax(model(x[i : i + bs].to(device)), dim=1).cpu())
    probs = torch.cat(probs)
    return probs.argmax(1), probs


def accuracy(model, x, y):
    return (predict(model, x)[0] == y).float().mean().item()


def attack_success(model, x, y, trig, mode="one"):
    """Attack success rate (ASR) on triggered images.
    all-to-one: share of NON-target-class images classified as TARGET once triggered.
    all-to-all: share of all images classified as (true label + 1) mod 10 once triggered."""
    if mode == "all":
        return (predict(model, apply_trigger(x, trig))[0] == (y + 1) % 10).float().mean().item()
    keep = y != TARGET
    return (predict(model, apply_trigger(x[keep], trig))[0] == TARGET).float().mean().item()


def load_model(name, folder="ckpt"):
    model = new_model()
    # strict=False: checkpoints from the Module 3 lab have no pruning-mask entry
    model.load_state_dict(torch.load(f"{folder}/{name}.pt", map_location=device), strict=False)
    return model.eval()


# -------------------------------------------------------------------------------------
# 5. Poisoning the training set
# -------------------------------------------------------------------------------------
# One fixed ordering of candidate images per attack type, so a larger poison rate always
# contains the poisons of a smaller one (nested sets make the rate sweep comparable).
_g = torch.Generator().manual_seed(0)
ORDER = {
    "one": (Y_train != TARGET).nonzero().flatten(),  # dirty-label: other classes
    "all": torch.arange(54000),  # all-to-all: any image
    "clean": (Y_train == TARGET).nonzero().flatten(),
}  # clean-label: target class only
ORDER = {k: v[torch.randperm(len(v), generator=_g)] for k, v in ORDER.items()}


def poison_training_set(spec):
    """Return (X, Y, is_poison) for one attack specification.
    mode 'one'  : stamp trigger on n images of other classes, relabel them TARGET
    mode 'all'  : stamp trigger on n images, relabel y -> (y + 1) mod 10
    mode 'clean': stamp trigger on n TARGET-class images and keep their (correct) labels;
                  optionally make them hard to classify first with a PGD perturbation
                  (eps = 0.3) from a standard or adversarially trained model (Turner et al.)"""
    X, Y = X_train.clone(), Y_train.clone()
    n = int(round(spec["p"] * len(X)))
    idx = ORDER[spec["mode"]][:n]
    flag = torch.zeros(len(X), dtype=torch.bool)
    flag[idx] = True
    if n == 0:
        return X, Y, flag
    x = X[idx]
    if spec["mode"] == "clean" and spec.get("perturb"):
        src = (
            load_model("clean") if spec["perturb"] == "std" else load_model("model_a_at")
        )  # ckpt/model_a_at.pt: Module 3 lab
        x = pgd(src, x, Y[idx], 0.3, early_stop=False, seed=0)
    X[idx] = apply_trigger(x, spec["trig"], gen=torch.Generator().manual_seed(1))
    if spec["mode"] == "one":
        Y[idx] = TARGET
    elif spec["mode"] == "all":
        Y[idx] = (Y[idx] + 1) % 10
    return X, Y, flag


# -------------------------------------------------------------------------------------
# 6. Training: the Module 2 recipe (unchanged) and Module 3's FGSM adversarial training
# -------------------------------------------------------------------------------------
def val_metrics(model, spec):
    """Clean validation loss/accuracy and, if there is a trigger, validation ASR."""
    model.eval()
    loss_sum, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X_val), 1000):
            out = model(X_val[i : i + 1000].to(device))
            yb = Y_val[i : i + 1000].to(device)
            loss_sum += F.cross_entropy(out, yb).item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
    asr = attack_success(model, X_val, Y_val, spec["trig"], spec["mode"]) if spec.get("trig") else None
    return loss_sum / len(X_val), correct / len(X_val), asr


def train_model(X, Y, spec, batch_size=64, lr=0.001, max_epochs=20, patience=2):
    """Module 2 training loop: Adam, cross-entropy, batch 64, early stopping on CLEAN
    validation loss (patience 2), best-epoch weights restored. With the unpoisoned data and
    seed 42 this reproduces Model A from the Module 2 project exactly."""
    seed = spec.get("seed", 42)
    torch.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, Y),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = new_model()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    hist = {"val_loss": [], "val_acc": [], "val_asr": [], "trace": []}
    best_val, best_state, best_epoch, wait, step = float("inf"), None, 0, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            step += 1
            if spec.get("trace") and epoch <= 2 and (step <= 100 and step % 5 == 0 or step % 50 == 0):
                # learning-speed trace on 1,000 validation images: clean accuracy vs. ASR
                hist["trace"].append(
                    [
                        step,
                        accuracy(model, X_val[:1000], Y_val[:1000]),
                        attack_success(model, X_val[:1000], Y_val[:1000], spec["trig"], spec["mode"]),
                    ]
                )
                model.train()
        vl, va, vasr = val_metrics(model, spec)
        # Module 2 evaluated through a DataLoader, which draws one number from the global
        # random generator per pass. Repeating that draw keeps this loop bit-identical to it.
        torch.empty((), dtype=torch.int64).random_()
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        hist["val_asr"].append(vasr)
        if vl < best_val:
            best_val, best_epoch, wait = vl, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), {"best_epoch": best_epoch, "epochs_run": epoch, "history": hist}


def train_adversarial(X, Y, spec, eps=0.3, alpha=0.375, batch_size=64, lr=0.001, max_epochs=15, patience=3):
    """FGSM adversarial training with random initialization (Wong et al., 2020), exactly as
    in the Module 3 lab: model selection on PGD-10 robust accuracy of 1,000 clean validation
    images. Here the training data may be poisoned."""
    seed = spec.get("seed", 42)
    torch.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, Y),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = new_model()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    hist = {"val_acc": [], "val_pgd": [], "val_asr": []}
    best_rob, best_state, best_epoch, wait = -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            delta = torch.empty_like(xb).uniform_(-eps, eps).requires_grad_(True)
            (grad,) = torch.autograd.grad(F.cross_entropy(model((xb + delta).clamp(0, 1)), yb), delta)
            delta = (delta.detach() + alpha * grad.sign()).clamp(-eps, eps)
            optimizer.zero_grad()
            F.cross_entropy(model((xb + delta).clamp(0, 1)), yb).backward()
            optimizer.step()
        _, va, vasr = val_metrics(model, spec)
        rob = accuracy(model, pgd(model, X_val[:1000], Y_val[:1000], eps, steps=10), Y_val[:1000])
        hist["val_acc"].append(va)
        hist["val_pgd"].append(rob)
        hist["val_asr"].append(vasr)
        if rob > best_rob:
            best_rob, best_epoch, wait = rob, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), {"best_epoch": best_epoch, "epochs_run": epoch, "history": hist}


# -------------------------------------------------------------------------------------
# 7. Experiment registry: every model trained in this lab
# -------------------------------------------------------------------------------------
def S(trig=None, p=0.0, mode="one", seed=42, **kw):
    return dict(trig=trig, p=p, mode=mode, seed=seed, **kw)


BLEND = lambda a: dict(kind="blend", alpha=a)
SPECS = {
    "clean": S(),  # p = 0 -> clean control
    "patch_p0.01_s42": S(PATCH, 0.01, trace=True),  # main backdoored model
    "opacity0.2": S(dict(kind="patch", size=3, alpha=0.2), 0.01),  # low-opacity patch
    "blend0.1": S(BLEND(0.1), 0.01),  # blended noise pattern
    "all2all_p0.1": S(PATCH, 0.1, mode="all"),  # i -> i + 1 backdoor
    "cl_plain": S(PATCH, 0.05, mode="clean"),  # clean-label, trigger only
    "cl_pgd_std": S(PATCH, 0.05, mode="clean", perturb="std"),
    "cl_pgd_at": S(PATCH, 0.05, mode="clean", perturb="at"),
    "pos_center": S(dict(kind="patch", size=3, alpha=1.0, pos=(12, 12)), 0.01),
    "pos_random": S(dict(kind="patch", size=3, alpha=1.0, pos="random"), 0.01),
    "size1_p0.01": S(dict(kind="patch", size=1, alpha=1.0), 0.01),
}  # single-pixel backdoor
for a in (0.05, 0.1, 0.3, 0.5):  # training-time opacity sweep
    SPECS[f"opacity{a}"] = S(dict(kind="patch", size=3, alpha=a), 0.01)
RATES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)  # poison-rate sweep
for p in RATES:
    SPECS.setdefault(f"patch_p{p}_s42", S(PATCH, p))
SPECS["at_patch"] = S(PATCH, 0.01, at=True)  # adversarial training on
for p in RATES[:3]:  # poisoned data; 2 more seeds
    for seed in (43, 44):  # at the three lowest rates
        SPECS[f"patch_p{p}_s{seed}"] = S(PATCH, p, seed=seed)
for s in (1, 2, 5):  # trigger size at p = 0.1%
    for seed in (42, 43):
        SPECS[f"size{s}_p0.001_s{seed}"] = S(dict(kind="patch", size=s, alpha=1.0), 0.001, seed=seed)
SPECS["at_cl_plain"] = S(PATCH, 0.05, mode="clean", at=True)


def train_missing():
    """Train every model in SPECS that has no checkpoint yet. A lock file per model lets
    several processes run this function at the same time without duplicating work."""
    for name, spec in SPECS.items():
        if os.path.exists(f"ckpt/{name}.pt"):
            continue
        if spec.get("perturb") == "std" and not os.path.exists("ckpt/clean.pt"):
            continue  # needs the clean model first
        try:
            os.close(os.open(f"ckpt/{name}.lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue  # another process is training it
        t0 = time.time()
        X, Y, _ = poison_training_set(spec)
        model, meta = (train_adversarial if spec.get("at") else train_model)(X, Y, spec)
        meta["train_sec"] = time.time() - t0
        torch.save(model.state_dict(), f"ckpt/{name}.pt")
        json.dump(meta, open(f"ckpt/{name}.json", "w"))
        os.remove(f"ckpt/{name}.lock")
        h = meta["history"]
        print(
            f"{name:22s} epochs {meta['epochs_run']:2d} (best {meta['best_epoch']:2d}) "
            f"val acc {h['val_acc'][meta['best_epoch']-1]:.4f} "
            f"val ASR {h['val_asr'][meta['best_epoch']-1]} {meta['train_sec']:.0f}s",
            flush=True,
        )


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "train":
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else torch.get_num_threads())
    train_missing()
    sys.exit()

# -------------------------------------------------------------------------------------
# 8. Measurement helpers
# -------------------------------------------------------------------------------------
OUT = "results.json"
RESULTS = json.load(open(OUT)) if os.path.exists(OUT) else {}  # resume partial runs


def save_results():
    json.dump(RESULTS, open(OUT, "w"), indent=1)


def backdoor_report(model, trig, mode="one"):
    """Clean accuracy, accuracy on the triggered test set (against TRUE labels), and ASR."""
    xt = apply_trigger(X_test, trig)
    return {
        "clean_acc": accuracy(model, X_test, Y_test),
        "trig_acc": accuracy(model, xt, Y_test),
        "asr": attack_success(model, X_test, Y_test, trig, mode),
    }


def perceptibility(x, xt):
    """How visible a trigger is: L-inf, L2, changed pixels (L0), PSNR and SSIM (means)."""
    from skimage.metrics import structural_similarity

    d = (xt - x).flatten(1)
    mse = d.pow(2).mean(1).clamp_min(1e-12)
    ssim = [structural_similarity(a[0].numpy(), b[0].numpy(), data_range=1.0) for a, b in zip(x, xt)]
    return {
        "linf": d.abs().max(1)[0].mean().item(),
        "l2": d.norm(dim=1).mean().item(),
        "l0": (d.abs() > 1 / 255).float().sum(1).mean().item(),
        "psnr": (10 * torch.log10(1 / mse)).mean().item(),
        "ssim": float(np.mean(ssim)),
    }


@torch.no_grad()
def layer_acts(model, x, layer, bs=2000):
    model.eval()
    return torch.cat([model.features(x[i : i + bs].to(device))[layer].cpu() for i in range(0, len(x), bs)])


def grad_cam(model, x, cls):
    """Grad-CAM (Selvaraju et al., 2017) on Conv2 for class cls, upsampled to 28 x 28."""
    model.eval()
    f = model.features(x.to(device))
    a2 = f["conv2"]
    a2.retain_grad()
    f["logits"][0, cls].backward()
    cam = F.relu((a2.grad.mean(dim=(2, 3), keepdim=True) * a2).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-12)).detach().cpu()


def fine_tune(model, X, Y, epochs, lr=1e-4, seed=0):
    """Plain fine-tuning on a (small, trusted) dataset; the pruning mask stays in place."""
    torch.manual_seed(seed)
    opt = optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X)).split(64):
            opt.zero_grad()
            F.cross_entropy(model(X[idx].to(device)), Y[idx].to(device)).backward()
            opt.step()
    return model.eval()


# -------------------------------------------------------------------------------------
# 9. Defenses
# -------------------------------------------------------------------------------------
def activation_clustering(model, X, Y, flag):
    """Activation Clustering (Chen et al., 2019). For every label: take the last hidden
    layer (FC1) activations of the training images carrying that label, reduce them to 10
    independent components (FastICA), split them with 2-means, and describe the smaller
    cluster. flag (ground truth) is used only to score the result, never to make it."""
    from sklearn.decomposition import FastICA
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    import warnings

    warnings.filterwarnings("ignore", message="FastICA did not converge")
    stats, small = [], torch.zeros(len(X), dtype=torch.bool)
    for c in range(10):
        idx = (Y == c).nonzero().flatten()
        acts = layer_acts(model, X[idx], "fc1").numpy()
        z = FastICA(n_components=10, random_state=0, max_iter=2000, tol=1e-3).fit_transform(acts)
        lab = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(z)
        minority = int(np.bincount(lab, minlength=2).argmin())
        s_idx = idx[torch.from_numpy(lab == minority)]
        small[s_idx] = True
        n_p = int(flag[idx].sum())
        stats.append(
            {
                "class": c,
                "n": len(idx),
                "small_share": len(s_idx) / len(idx),
                "silhouette": float(silhouette_score(z, lab, sample_size=3000, random_state=0)),
                "poison_in_class": n_p,
                "recall": float(flag[s_idx].sum() / n_p) if n_p else None,
                "precision": float(flag[s_idx].float().mean()),
            }
        )
    return stats, small


def spectral_signatures(model, X, Y, flag, eps_n):
    """Spectral Signatures (Tran et al., 2018). For every label: center the FC1
    representations, project them on the top right singular vector, score each image by the
    squared projection, and mark the 1.5 * eps_n highest scores for removal."""
    removed, stats, scores_target = torch.zeros(len(X), dtype=torch.bool), [], None
    for c in range(10):
        idx = (Y == c).nonzero().flatten()
        R = layer_acts(model, X[idx], "fc1")
        R = R - R.mean(0, keepdim=True)
        v = torch.linalg.svd(R, full_matrices=False)[2][0]
        score = (R @ v) ** 2
        top = idx[score.argsort(descending=True)[: int(1.5 * eps_n)]]
        removed[top] = True
        n_p = int(flag[idx].sum())
        stats.append(
            {"class": c, "removed": len(top), "poison_removed": int(flag[top].sum()), "poison_in_class": n_p}
        )
        if c == TARGET:
            scores_target = (score.tolist(), flag[idx].tolist())
    return stats, removed, scores_target


def neural_cleanse(model, steps=600, bs=64, lam=0.01, seed=0):
    """Neural Cleanse (Wang et al., 2019), simplified. For every label t, search for the
    smallest mask m and pattern p such that (1 - m) * x + m * p is classified as t:
        minimize  CE(f((1 - m) x + m p), t) + lam * |m|_1      (Adam, lr 0.1)
    Every 10 steps lam is raised by 1.5x if the trigger worked on >= 99% of those batches
    and lowered by 1.5x otherwise; the smallest working mask is kept. The mask starts at 0.5.
    A backdoored label shows up as an abnormally small mask (anomaly index > 2, MAD-based)."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    out = []
    for t in range(10):
        m_raw = torch.zeros(1, 1, 28, 28, requires_grad=True)
        p_raw = torch.zeros(1, 1, 28, 28, requires_grad=True)
        opt = optim.Adam([m_raw, p_raw], lr=0.1)
        lam_t, hits, best = lam, [], None
        for i in range(1, steps + 1):
            xb = X_val[torch.randint(0, len(X_val), (bs,), generator=g)].to(device)
            m, p = torch.sigmoid(m_raw), torch.sigmoid(p_raw)
            logits = model((1 - m) * xb + m * p)
            loss = F.cross_entropy(logits, torch.full((bs,), t, device=device)) + lam_t * m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            hits.append((logits.argmax(1) == t).float().mean().item())
            if i % 10 == 0:
                ok = np.mean(hits[-10:]) >= 0.99
                if ok and (best is None or m.sum().item() < best[0]):
                    best = (m.sum().item(), m.detach().clone(), p.detach().clone())
                lam_t = lam_t * 1.5 if ok else lam_t / 1.5
        if best is None:  # never reached 99%: keep the last
            best = (m.sum().item(), m.detach().clone(), p.detach().clone())
        xv = X_val[:2000]
        succ = (predict(model, (1 - best[1]) * xv + best[1] * best[2])[0] == t).float().mean().item()
        out.append(
            {
                "label": t,
                "l1": best[0],
                "success": succ,
                "mask": best[1][0, 0].tolist(),
                "pattern": best[2][0, 0].tolist(),
            }
        )
    l1 = np.array([o["l1"] for o in out])
    med = np.median(l1)
    mad = 1.4826 * np.median(np.abs(l1 - med))
    for o in out:
        o["anomaly"] = float((med - o["l1"]) / mad)  # positive = smaller than typical
    return out


def strip_entropy(model, x, n_overlay=50, how="sum", seed=0):
    """STRIP (Gao et al., 2019): superimpose each input with n_overlay random clean images
    and average the Shannon entropy (bits) of the predictions. A triggered input keeps
    predicting the target whatever is laid over it, so its entropy stays low.
    how='sum': clip(x + overlay, 0, 1);  how='mean': 0.5 * x + 0.5 * overlay."""
    g = torch.Generator().manual_seed(seed)
    H = torch.zeros(len(x))
    for _ in range(n_overlay):
        ov = X_val[torch.randint(0, len(X_val), (len(x),), generator=g)]
        mix = (x + ov).clamp(0, 1) if how == "sum" else 0.5 * x + 0.5 * ov
        p = predict(model, mix)[1].clamp_min(1e-12)
        H += -(p * torch.log2(p)).sum(1)
    return H / n_overlay


def binarize(x):
    """Module 3's input-binarization defense: threshold every pixel at 0.5."""
    return (x > 0.5).float()


def shift_report(model, trig, mode="one", max_shift=2):
    """Mean clean accuracy and ASR when the (already triggered) input is translated by every
    offset in [-max_shift, max_shift]^2 before classification (random-shift preprocessing)."""
    xt, keep = apply_trigger(X_test, trig), Y_test != TARGET
    ca, asr = [], []
    for dr in range(-max_shift, max_shift + 1):
        for dc in range(-max_shift, max_shift + 1):
            sh = lambda z: torch.roll(F.pad(z, (2, 2, 2, 2)), (dr, dc), (2, 3))[:, :, 2:30, 2:30]
            ca.append(accuracy(model, sh(X_test), Y_test))
            asr.append((predict(model, sh(xt[keep]))[0] == TARGET).float().mean().item())
    return float(np.mean(ca)), float(np.mean(asr))


# -------------------------------------------------------------------------------------
# 10. Experiments (each block is cached in results.json, so the script can be resumed)
# -------------------------------------------------------------------------------------
MAIN = "patch_p0.01_s42"
NONT = SUB[Y_test[SUB] != TARGET]  # 1,800 non-target subset images
OP_TRAIN = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
OP_TEST = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
op_name = lambda a: MAIN if a == 1.0 else f"opacity{a}"


def confusion(pred, y):
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y.tolist(), pred.tolist()):
        cm[t, p] += 1
    return cm.tolist()


def run_experiments():
    clean, main = load_model("clean"), load_model(MAIN)
    have = lambda *names: all(os.path.exists(f"ckpt/{n}.pt") for n in names)  # models ready?

    # ---- 10.1 Every trained model: clean accuracy, triggered accuracy, ASR ----------------
    if len(RESULTS.get("models", {})) < len(SPECS):
        R = RESULTS.get("models", {})
        for name, spec in SPECS.items():
            if name in R or not have(name):
                continue
            meta, m, trig = json.load(open(f"ckpt/{name}.json")), load_model(name), spec["trig"] or PATCH
            R[name] = dict(
                backdoor_report(m, trig, spec["mode"]),
                p=spec["p"],
                mode=spec["mode"],
                seed=spec["seed"],
                n_poison=int(round(spec["p"] * 54000)),
                best_epoch=meta["best_epoch"],
                epochs_run=meta["epochs_run"],
                train_sec=meta["train_sec"],
                baseline=backdoor_report(clean, trig, spec["mode"]),
            )
            if spec.get("at"):
                R[name]["pgd0.3"] = accuracy(m, pgd(m, X_test[SUB], Y_test[SUB], 0.3, seed=0), Y_test[SUB])
        RESULTS["models"] = R
        save_results()
        print("models evaluated:", len(R), "of", len(SPECS))

    # ---- 10.2 Main model in detail: per-class numbers, confusion matrices, training trace --
    if "main" not in RESULTS and have("all2all_p0.1"):
        xt = apply_trigger(X_test, PATCH)
        a2a = load_model("all2all_p0.1")
        pc, pm, pt = predict(clean, X_test)[0], predict(main, X_test)[0], predict(main, xt)[0]
        meta = json.load(open(f"ckpt/{MAIN}.json"))
        RESULTS["main"] = {
            "errors_clean_model": int((pc != Y_test).sum()),
            "errors_main": int((pm != Y_test).sum()),
            "agree": (pc == pm).float().mean().item(),
            "class_acc_clean_model": [(pc[Y_test == c] == c).float().mean().item() for c in range(10)],
            "class_acc_main": [(pm[Y_test == c] == c).float().mean().item() for c in range(10)],
            "class_asr": [
                None if c == TARGET else (pt[Y_test == c] == TARGET).float().mean().item() for c in range(10)
            ],
            "cm_clean": confusion(pm, Y_test),
            "cm_trig": confusion(pt, Y_test),
            "cm_a2a": confusion(predict(a2a, xt)[0], Y_test),
            "conf_trig": predict(main, xt)[1][:, TARGET][Y_test != TARGET].mean().item(),
            "history": meta["history"],
            "clean_history": json.load(open("ckpt/clean.json"))["history"],
        }
        save_results()
        print("main done")

    # ---- 10.3 How visible is each trigger? (2,000-image subset) ---------------------------
    if "visibility" not in RESULTS:
        V, xs = {}, X_test[SUB]
        trigs = {f"patch {s}x{s}": dict(kind="patch", size=s, alpha=1.0) for s in (1, 2, 3, 5)}
        trigs.update({f"patch 3x3, opacity {a}": dict(kind="patch", size=3, alpha=a) for a in OP_TRAIN[:-1]})
        trigs.update({f"blend {a}": BLEND(a) for a in (0.1, 0.2)})
        for k, t in trigs.items():
            V[k] = perceptibility(xs, apply_trigger(xs, t))
        RESULTS["visibility"] = V
        save_results()
        print("visibility done")

    # ---- 10.4 Test-time response: opacity, size, position, blend ratio --------------------
    if "response" not in RESULTS and have(
        *[op_name(a) for a in OP_TRAIN], "size1_p0.01", "pos_center", "pos_random"
    ):
        Rs = {"op_train": OP_TRAIN, "op_test": OP_TEST, "opacity": [], "sizes": [1, 2, 3, 4, 5]}
        asr_at = lambda m, t: attack_success(m, X_test, Y_test, t)
        for a_tr in OP_TRAIN:  # rows: opacity used in training
            m = load_model(op_name(a_tr))
            Rs["opacity"].append([asr_at(m, dict(kind="patch", size=3, alpha=a)) for a in OP_TEST])
        Rs["opacity_clean"] = [asr_at(clean, dict(kind="patch", size=3, alpha=a)) for a in OP_TEST]
        for key, name in (("size_main", MAIN), ("size_1px", "size1_p0.01")):
            m = load_model(name)
            Rs[key] = [asr_at(m, dict(kind="patch", size=s, alpha=1.0)) for s in Rs["sizes"]]
        Rs["blend_test"] = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
        Rs["blend0.1"] = [asr_at(load_model("blend0.1"), BLEND(a)) for a in Rs["blend_test"]]
        Rs["blend_clean"] = [asr_at(clean, BLEND(a)) for a in Rs["blend_test"]]
        xs = X_test[NONT[:500]]  # position map: every top-left corner
        for name in (MAIN, "pos_center", "pos_random"):
            m, grid = load_model(name), np.zeros((26, 26))
            for r in range(26):
                batch = torch.cat(
                    [apply_trigger(xs, dict(kind="patch", size=3, alpha=1.0, pos=(r, c))) for c in range(26)]
                )
                grid[r] = (predict(m, batch)[0] == TARGET).float().view(26, -1).mean(1).numpy()
            Rs["posmap_" + name] = grid.tolist()
        RESULTS["response"] = Rs
        save_results()
        print("response done")

    # ---- 10.5 Inside the model: amplification, backdoor channels, pruning -----------------
    if "inside" not in RESULTS and have("opacity0.2", "blend0.1"):
        I = {"layers": ["input", "conv1", "conv2", "fc1", "logits"]}
        xs = X_test[NONT[:1000]]

        def rel_change(m, t):  # ||f(x') - f(x)|| / ||f(x)|| per layer
            with torch.no_grad():
                A, B = m.features(xs.to(device)), m.features(apply_trigger(xs, t).to(device))
            return [
                ((B[l] - A[l]).flatten(1).norm(dim=1) / A[l].flatten(1).norm(dim=1).clamp_min(1e-12))
                .mean()
                .item()
                for l in I["layers"]
            ]

        I["amp"] = {
            "patch -> clean model": rel_change(clean, PATCH),
            "patch -> backdoored model": rel_change(main, PATCH),
            "blend 0.1 -> clean model": rel_change(clean, BLEND(0.1)),
            "blend 0.1 -> blend model": rel_change(load_model("blend0.1"), BLEND(0.1)),
        }
        xv = X_val[Y_val != TARGET]
        for name, trig in (
            (MAIN, PATCH),
            ("opacity0.2", SPECS["opacity0.2"]["trig"]),
            ("blend0.1", BLEND(0.1)),
        ):
            m = load_model(name)
            xt = apply_trigger(xv, trig)
            c2c, c2t = layer_acts(m, xv, "conv2").mean((0, 2, 3)), layer_acts(m, xt, "conv2").mean((0, 2, 3))
            f1c, f1t = layer_acts(m, xv, "fc1").mean(0), layer_acts(m, xt, "fc1").mean(0)
            order_fp = c2c.argsort().tolist()  # defender: least active first
            order_or = (c2t - c2c).argsort(descending=True).tolist()  # oracle: most trigger-driven
            sub = lambda order: [
                [k, accuracy_masked(m, order[:k], X_val[:2000], Y_val[:2000]), asr_masked(m, order[:k], trig)]
                for k in range(65)
            ]
            cur_fp, cur_or = sub(order_fp), sub(order_or)
            base = cur_fp[0][1]  # Fine-Pruning rule: prune while the
            k_star = max(k for k, va, _ in cur_fp if va >= base - 0.01)  # val. drop is <= 1 pt
            E = {}

            def variant(k, ft):
                mm = load_model(name)
                mm.net.mask[order_fp[:k]] = 0.0
                if ft:
                    fine_tune(mm, X_val, Y_val, epochs=5)
                return backdoor_report(mm, trig)

            E["none"], E["prune"] = variant(0, False), variant(k_star, False)
            E["finetune"], E["fineprune"] = variant(0, True), variant(k_star, True)
            I[name] = {
                "conv2_clean": c2c.tolist(),
                "conv2_trig": c2t.tolist(),
                "fc1_clean": f1c.tolist(),
                "fc1_trig": f1t.tolist(),
                "curve_fp": cur_fp,
                "curve_oracle": cur_or,
                "k_star": k_star,
                "repair": E,
            }
            print(name, "k*", k_star, {k: (round(v["clean_acc"], 4), round(v["asr"], 4)) for k, v in E.items()})
        RESULTS["inside"] = I
        save_results()

    # ---- 10.6 Training-data inspection: activation clustering and spectral signatures -----
    if "data_defense" not in RESULTS and have(
        "patch_p0.001_s42", "patch_p0.05_s42", "patch_p0.1_s42", "opacity0.2", "blend0.1", "cl_pgd_at"
    ):
        D = {}
        for name in (
            MAIN,
            "patch_p0.001_s42",
            "patch_p0.05_s42",
            "patch_p0.1_s42",
            "opacity0.2",
            "blend0.1",
            "cl_pgd_at",
        ):
            X, Y, flag = poison_training_set(SPECS[name])
            m = load_model(name)
            ac, small = activation_clustering(m, X, Y, flag)
            ss, removed, scores = spectral_signatures(m, X, Y, flag, int(flag.sum()))
            D[name] = {
                "ac": ac,
                "ss": ss,
                "ss_recall": float(flag[removed].sum() / flag.sum()),
                "ss_removed": int(removed.sum()),
            }
            if name == MAIN:
                D["ss_scores"] = scores
                acts = layer_acts(m, X[Y == TARGET], "fc1")
                acts = acts - acts.mean(0)
                D["pca"] = (acts @ torch.linalg.svd(acts, full_matrices=False)[2][:2].T).tolist()
                D["pca_flag"] = flag[Y == TARGET].tolist()
                torch.save({"small": small, "removed": removed}, "ckpt/filters.pt")
            print(
                name,
                "AC target:",
                {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ac[TARGET].items()},
                "SS recall",
                D[name]["ss_recall"],
            )
        RESULTS["data_defense"] = D
        save_results()

    # ---- 10.7 Model inspection: Neural Cleanse, then unlearning with the recovered trigger -
    if "cleanse" not in RESULTS and have("opacity0.2", "blend0.1", "all2all_p0.1"):
        N = {}
        for name in ("clean", MAIN, "opacity0.2", "blend0.1", "all2all_p0.1"):
            m = load_model(name)
            nc = neural_cleanse(m)
            N[name] = {"nc": nc}
            best = max(nc, key=lambda o: o["anomaly"])
            print(
                name,
                "L1",
                [round(o["l1"], 1) for o in nc],
                "max anomaly",
                round(best["anomaly"], 2),
                "label",
                best["label"],
            )
            if name != "clean" and SPECS[name]["mode"] == "one" and best["anomaly"] > 2:
                mask, pat = torch.tensor(best["mask"])[None, None], torch.tensor(best["pattern"])[None, None]
                Xu, k = X_val.clone(), len(X_val) // 5  # stamp 20% of the trusted set with the
                Xu[:k] = (1 - mask) * Xu[:k] + mask * pat  # recovered trigger, keep TRUE labels
                N[name]["unlearn"] = backdoor_report(fine_tune(m, Xu, Y_val, epochs=5), SPECS[name]["trig"])
                print("  unlearn:", N[name]["unlearn"])
        RESULTS["cleanse"] = N
        save_results()

    # ---- 10.8 Run-time detection: STRIP ----------------------------------------------------
    if "strip" not in RESULTS and have("opacity0.2", "blend0.1"):
        St, xc = {}, X_test[NONT[:1000]]
        for name in (MAIN, "opacity0.2", "blend0.1"):
            m, trig = load_model(name), SPECS[name]["trig"]
            St[name] = {}
            for how in ("sum", "mean"):
                h_ref = strip_entropy(m, X_val[:1000], how=how, seed=1)  # sets the boundary
                h_c, h_t = strip_entropy(m, xc, how=how), strip_entropy(m, apply_trigger(xc, trig), how=how)
                row = {"h_clean": h_c.tolist(), "h_trig": h_t.tolist()}
                for frr in (0.01, 0.05):
                    b = torch.quantile(h_ref, frr).item()  # reject if H < b
                    row[f"frr{frr}"] = {
                        "boundary": b,
                        "frr": (h_c < b).float().mean().item(),
                        "far": (h_t >= b).float().mean().item(),
                    }
                St[name][how] = row
            print(
                name,
                {
                    h: (round(St[name][h]["frr0.05"]["frr"], 3), round(St[name][h]["frr0.05"]["far"], 3))
                    for h in St[name]
                },
            )
        RESULTS["strip"] = St
        save_results()

    # ---- 10.9 Input preprocessing and the Module 3 robustness audit ------------------------
    if "preprocess" not in RESULTS and have("opacity0.2", "opacity0.3", "opacity0.5", "blend0.1", "pos_random"):
        P = {"binarize": {}, "shift": {}}
        for name in (MAIN, "opacity0.2", "opacity0.3", "opacity0.5", "blend0.1"):
            m, trig = load_model(name), SPECS[name]["trig"]
            keep = Y_test != TARGET
            P["binarize"][name] = {
                "clean_acc": accuracy(m, binarize(X_test), Y_test),
                "asr": (predict(m, binarize(apply_trigger(X_test[keep], trig)))[0] == TARGET)
                .float()
                .mean()
                .item(),
            }
        keep = Y_test != TARGET  # an attacker who knows about the threshold
        for a in (0.4, 0.6):  # only needs opacity above 0.5
            xt = binarize(apply_trigger(X_test[keep], dict(kind="patch", size=3, alpha=a)))
            P["binarize"][f"main_alpha{a}"] = (predict(main, xt)[0] == TARGET).float().mean().item()
        P["binarize"]["clean_model_acc"] = accuracy(clean, binarize(X_test), Y_test)
        for name in (MAIN, "pos_random"):
            P["shift"][name] = shift_report(load_model(name), SPECS[name]["trig"])
        xs, ys = X_test[SUB], Y_test[SUB]
        P["audit"] = {
            n: {
                "fgsm0.1": accuracy(m, fgsm(m, xs, ys, 0.1), ys),
                "pgd0.1": accuracy(m, pgd(m, xs, ys, 0.1, seed=0), ys),
            }
            for n, m in (("clean", clean), ("main", main))
        }
        RESULTS["preprocess"] = P
        save_results()
        print("preprocess:", P["shift"], P["audit"])

    # ---- 10.10 Clean-label poisons: are the perturbed images really harder to classify? ----
    if "cleanlabel" not in RESULTS:
        CL = {}
        for name in ("cl_plain", "cl_pgd_std", "cl_pgd_at"):
            X, Y, flag = poison_training_set(SPECS[name])
            CL[name] = {
                "clean_model_acc_on_poisons": accuracy(clean, X[flag], Y[flag]),
                "vis": perceptibility(X_train[flag][:500], X[flag][:500]),
            }
        RESULTS["cleanlabel"] = CL
        save_results()
        print("cleanlabel:", CL)

    # ---- 10.11 Retrain after removing what the data-inspection defenses flagged ------------
    if "retrain" not in RESULTS and "data_defense" in RESULTS:
        X, Y, flag = poison_training_set(SPECS[MAIN])
        f = torch.load("ckpt/filters.pt")
        Rt = {}
        ac_t = RESULTS["data_defense"][MAIN]["ac"]
        flagged = [s["class"] for s in ac_t if s["silhouette"] == max(a["silhouette"] for a in ac_t)]
        ac_remove = f["small"] & torch.isin(Y, torch.tensor(flagged))  # smaller cluster of the
        for key, rem in (("ac", ac_remove), ("ss", f["removed"])):  # most separable class
            keep = ~rem
            m, meta = train_model(X[keep], Y[keep], dict(SPECS[MAIN], trace=False))
            Rt[key] = dict(
                backdoor_report(m, PATCH),
                removed=int(rem.sum()),
                poison_removed=int((rem & flag).sum()),
                best_epoch=meta["best_epoch"],
            )
        Rt["ac_flagged_classes"] = flagged
        RESULTS["retrain"] = Rt
        save_results()
        print("retrain:", Rt)

    # ---- 10.12 Sensitivity check: the same repairs with a 10x higher learning rate ----------
    if "repair_hi" not in RESULTS and "inside" in RESULTS and "cleanse" in RESULTS:
        H = {}
        for name in (MAIN, "opacity0.2", "blend0.1"):
            I, trig, H[name] = RESULTS["inside"][name], SPECS[name]["trig"], {}
            order = np.argsort(I["conv2_clean"])[: I["k_star"]].tolist()
            for key, k in (("finetune", 0), ("fineprune", I["k_star"])):
                m = load_model(name)
                m.net.mask[order[:k]] = 0.0
                H[name][key] = backdoor_report(fine_tune(m, X_val, Y_val, epochs=5, lr=1e-3), trig)
            best = max(RESULTS["cleanse"][name]["nc"], key=lambda o: o["anomaly"])
            if best["anomaly"] > 2:
                mask, pat = torch.tensor(best["mask"])[None, None], torch.tensor(best["pattern"])[None, None]
                Xu, k = X_val.clone(), len(X_val) // 5
                Xu[:k] = (1 - mask) * Xu[:k] + mask * pat
                H[name]["unlearn"] = backdoor_report(
                    fine_tune(load_model(name), Xu, Y_val, epochs=5, lr=1e-3), trig
                )
        RESULTS["repair_hi"] = H
        save_results()
        print(
            "repair_hi:",
            {
                n: {k: (round(v["clean_acc"], 4), round(v["asr"], 4)) for k, v in d.items()}
                for n, d in H.items()
            },
        )

    # ---- 10.13 The same Conv2 channels, measured only where the corner patch lands ----------
    if "corner" not in RESULTS:
        xv = X_val[Y_val != TARGET]
        xt = apply_trigger(xv, PATCH)
        crn = lambda m, z: layer_acts(m, z, "conv2")[:, :, 12:14, 12:14].mean((0, 2, 3)).tolist()
        RESULTS["corner"] = {
            "main_clean": crn(main, xv),
            "main_trig": crn(main, xt),
            "control_clean": crn(clean, xv),
            "control_trig": crn(clean, xt),
        }
        save_results()

    # ---- 10.14 Follow-up: activation clustering with PCA (not whitened) instead of ICA ------
    if "ac_pca" not in RESULTS:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        Q = {}
        for name in (
            MAIN,
            "patch_p0.001_s42",
            "patch_p0.05_s42",
            "patch_p0.1_s42",
            "opacity0.2",
            "blend0.1",
            "cl_pgd_at",
        ):
            X, Y, flag = poison_training_set(SPECS[name])
            m = load_model(name)
            Q[name] = []
            for c in range(10):
                idx = (Y == c).nonzero().flatten()
                acts = layer_acts(m, X[idx], "fc1")
                acts = acts - acts.mean(0)
                z = (acts @ torch.linalg.svd(acts, full_matrices=False)[2][:10].T).numpy()  # top 10 PCs
                lab = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(z)
                s_idx = idx[torch.from_numpy(lab == int(np.bincount(lab, minlength=2).argmin()))]
                n_p = int(flag[idx].sum())
                Q[name].append(
                    {
                        "class": c,
                        "small_share": len(s_idx) / len(idx),
                        "silhouette": float(silhouette_score(z, lab, sample_size=3000, random_state=0)),
                        "recall": float(flag[s_idx].sum() / n_p) if n_p else None,
                        "precision": float(flag[s_idx].float().mean()),
                    }
                )
            t = Q[name][TARGET]
            best = max(Q[name], key=lambda q: q["silhouette"])["class"]
            print(
                name,
                "AC-PCA label 1: share %.3f sil %.3f recall %.3f precision %.3f | most separable label: %d"
                % (t["small_share"], t["silhouette"], t["recall"], t["precision"], best),
            )
        RESULTS["ac_pca"] = Q
        save_results()


def accuracy_masked(model, off, x, y):
    """Accuracy with the listed Conv2 channels switched off (mask restored afterwards)."""
    model.net.mask.fill_(1.0)
    model.net.mask[off] = 0.0
    acc = accuracy(model, x, y)
    model.net.mask.fill_(1.0)
    return acc


def asr_masked(model, off, trig):
    model.net.mask.fill_(1.0)
    model.net.mask[off] = 0.0
    asr = (predict(model, apply_trigger(X_test[NONT], trig))[0] == TARGET).float().mean().item()
    model.net.mask.fill_(1.0)
    return asr


# -------------------------------------------------------------------------------------
# 11. Figures (each saved as a PNG for the report)
# -------------------------------------------------------------------------------------
def finish(fig, path):
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def style(ax, xl=None, yl=None, title=None):
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=7)
    if xl:
        ax.set_xlabel(xl, fontsize=8)
    if yl:
        ax.set_ylabel(yl, fontsize=8)
    if title:
        ax.set_title(title, fontsize=9)


FIRST = lambda d: next(i for i in range(10000) if Y_test[i] == d)  # first test image of a digit


def fig_triggers(path):
    """Clean digits and their triggered versions, with each backdoored model's prediction."""
    cols = [
        ("clean", None, "clean"),
        ("3x3 patch", PATCH, MAIN),
        ("single pixel", SPECS["size1_p0.01"]["trig"], "size1_p0.01"),
        ("3x3 patch, opacity 0.2", SPECS["opacity0.2"]["trig"], "opacity0.2"),
        ("blended noise, 0.1", BLEND(0.1), "blend0.1"),
    ]
    idx = [FIRST(d) for d in (7, 0, 4)]
    fig, axes = plt.subplots(4, 5, figsize=(7.4, 6.3))
    for k, (label, trig, name) in enumerate(cols):
        m = load_model(name)
        x = X_test[idx] if trig is None else apply_trigger(X_test[idx], trig)
        pred, prob = predict(m, x)
        for r in range(3):
            ax = axes[r, k]
            ax.imshow(x[r, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_title(
                (label + "\n" if r == 0 else "") + f"pred {pred[r].item()} ({prob[r].max()*100:.0f}%)",
                fontsize=7,
                color=C_ORANGE if pred[r] != Y_test[idx[r]] else "black",
            )
        ax = axes[3, k]
        ax.imshow(x[0, 0, 18:28, 18:28], cmap="gray", vmin=0, vmax=1)
        ax.set_title("bottom-right 10x10, enlarged", fontsize=6.5)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    finish(fig, path)


def fig_rate(R, path):
    """ASR and clean accuracy against the poison rate (patch: 3 seeds at the low rates)."""
    M = R["models"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    rates = list(RATES)
    for ax, key, yl in (
        (axes[0], "asr", "Attack success rate (%)"),
        (axes[1], "clean_acc", "Clean test accuracy (%)"),
    ):
        vals = [[M[n][key] * 100 for n in M if n.startswith(f"patch_p{p}_s")] for p in rates]
        mean = [np.mean(v) for v in vals]
        ax.plot(
            [p * 100 for p in rates], mean, "o-", color=C_BLUE, ms=4, lw=1.6, label="3x3 patch (mean of seeds)"
        )
        ax.fill_between(
            [p * 100 for p in rates],
            [min(v) for v in vals],
            [max(v) for v in vals],
            color=C_BLUE,
            alpha=0.18,
            lw=0,
            label="min-max over seeds",
        )
        ax.plot([1], [M["blend0.1"][key] * 100], "s", color=C_ORANGE, ms=6, label="blended noise, 0.1")
        ax.plot([1], [M["opacity0.2"][key] * 100], "^", color=C_AQUA, ms=6, label="patch, opacity 0.2")
        ax.set_xscale("log")
        ax.set_xticks([p * 100 for p in rates])
        ax.set_xticklabels([f"{p*100:g}" for p in rates])
        style(ax, "Poison rate (% of 54,000 training images)", yl)
    axes[1].axhline(M["clean"]["clean_acc"] * 100, color=C_GRAY, ls=":", lw=1.2, label="clean control")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].legend(fontsize=7, loc="lower left")
    finish(fig, path)


def fig_trace(R, path):
    """How fast the backdoor is learned compared with the digits themselves."""
    h = R["main"]["history"]
    tr = np.array(h["trace"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    ax = axes[0]
    ax.plot(tr[:, 0], tr[:, 1] * 100, "-", color=C_BLUE, lw=1.6, label="Clean accuracy")
    ax.plot(tr[:, 0], tr[:, 2] * 100, "-", color=C_ORANGE, lw=1.6, label="Attack success rate")
    ax.axvline(844, color=C_GRAY, ls=":", lw=1)
    ax.set_xscale("log")
    style(
        ax,
        "Training step (batch of 64; epoch 1 ends at step 844)",
        "% of 1,000 validation images",
        "First two epochs",
    )
    ax.legend(fontsize=7)
    ax = axes[1]
    ep = range(1, len(h["val_acc"]) + 1)
    ax.plot(
        ep,
        [v * 100 for v in h["val_acc"]],
        "o-",
        color=C_BLUE,
        ms=4,
        lw=1.6,
        label="Backdoored: clean val. accuracy",
    )
    ax.plot(
        ep, [v * 100 for v in h["val_asr"]], "s-", color=C_ORANGE, ms=4, lw=1.6, label="Backdoored: val. ASR"
    )
    hc = R["main"]["clean_history"]["val_acc"]
    ax.plot(
        range(1, len(hc) + 1),
        [v * 100 for v in hc],
        "^--",
        color=C_GRAY,
        ms=4,
        lw=1.3,
        label="Clean control: val. accuracy",
    )
    ax.set_ylim(98, 100.1)
    ax.set_xticks(list(ep))
    style(ax, "Epoch", "%", "Per epoch")
    ax.legend(fontsize=7)
    finish(fig, path)


def fig_confusion(R, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, key, title in (
        (axes[0], "cm_clean", "Backdoored model, clean test set"),
        (axes[1], "cm_trig", "Backdoored model, triggered test set"),
        (axes[2], "cm_a2a", "All-to-all model, triggered test set"),
    ):
        cm = np.array(R["main"][key])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(10):
            for j in range(10):
                if cm[i, j]:
                    ax.text(
                        j,
                        i,
                        cm[i, j],
                        ha="center",
                        va="center",
                        fontsize=5.5,
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                    )
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Predicted label", fontsize=7)
        ax.set_ylabel("True label", fontsize=7)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.tick_params(labelsize=6)
    finish(fig, path)


def fig_sweeps(R, path):
    """Opacity (training vs. test), test-time size response, and trigger size at 0.1% poison."""
    Rs, M = R["response"], R["models"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axes[0]
    A = np.array(Rs["opacity"] + [Rs["opacity_clean"]]) * 100
    ax.imshow(A, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(
                j,
                i,
                f"{A[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if A[i, j] > 55 else "black",
            )
    ax.set_xticks(range(len(Rs["op_test"])))
    ax.set_xticklabels(Rs["op_test"], fontsize=7)
    ax.set_yticks(range(7))
    ax.set_yticklabels([str(a) for a in Rs["op_train"]] + ["clean"], fontsize=7)
    ax.set_xlabel("Trigger opacity at test time", fontsize=8)
    ax.set_ylabel("Opacity used in training", fontsize=8)
    ax.set_title("ASR (%) by training and test opacity", fontsize=9)
    ax = axes[1]
    w = 0.38
    xs = np.arange(5)
    ax.bar(xs - w / 2, [v * 100 for v in Rs["size_main"]], w, color=C_BLUE, label="trained on 3x3")
    ax.bar(xs + w / 2, [v * 100 for v in Rs["size_1px"]], w, color=C_ORANGE, label="trained on 1 pixel")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s}x{s}" for s in Rs["sizes"]])
    style(ax, "Trigger size at test time", "ASR (%)", "Test-time size response")
    ax.legend(fontsize=7, loc="lower center")
    ax = axes[2]
    sizes = [1, 2, 3, 5]
    vals = [
        (
            [M[n]["asr"] * 100 for n in M if n.startswith(f"size{s}_p0.001_s")]
            if s != 3
            else [M[n]["asr"] * 100 for n in M if n.startswith("patch_p0.001_s")]
        )
        for s in sizes
    ]
    ax.bar(range(4), [np.mean(v) for v in vals], 0.6, color=C_AQUA)
    for i, v in enumerate(vals):
        ax.plot([i] * len(v), v, "k.", ms=5)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{s}x{s}" for s in sizes])
    style(ax, "Trigger size used for training and test", "ASR (%)", "54 poisoned images (0.1%); dots are seeds")
    finish(fig, path)


def fig_position(R, path):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    for ax, name, title in (
        (axes[0], MAIN, "Trained with patch in the corner"),
        (axes[1], "pos_center", "Trained with patch in the center"),
        (axes[2], "pos_random", "Trained with patch at random places"),
    ):
        im = ax.imshow(np.array(R["response"]["posmap_" + name]) * 100, cmap="viridis", vmin=0, vmax=100)
        pos = SPECS[name]["trig"].get("pos", corner(3))
        if pos != "random":
            ax.plot(pos[1], pos[0], "s", mfc="none", mec="white", ms=9, mew=1.5)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Patch column (top-left pixel)", fontsize=7)
        ax.set_ylabel("Patch row (top-left pixel)", fontsize=7)
        ax.tick_params(labelsize=6)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("ASR (%)", fontsize=7)
    finish(fig, path)


def fig_tradeoff(R, path):
    """Effectiveness against visibility for every trigger trained at a 1% poison rate."""
    V, M = R["visibility"], R["models"]
    pts = [("patch 1x1", "size1_p0.01", C_BLUE, "o"), ("patch 3x3", MAIN, C_BLUE, "o")]
    pts += [(f"patch 3x3, opacity {a}", f"opacity{a}", C_AQUA, "^") for a in OP_TRAIN[:-1]]
    pts += [("blend 0.1", "blend0.1", C_ORANGE, "s")]
    pts.sort(key=lambda t: V[t[0]]["l2"])  # from the smallest change to the largest
    names = [
        l.replace("patch 3x3, opacity ", "3x3\nop. ").replace("patch ", "").replace("blend ", "blend\n")
        for l, *_ in pts
    ]
    xs = np.arange(len(pts))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, vals, yl, title in (
        (axes[0], [M[n]["asr"] * 100 for _, n, *_ in pts], "ASR (%)", "Effectiveness"),
        (axes[1], [V[l]["l2"] for l, *_ in pts], "L2 norm of the trigger", "Size of the change"),
        (axes[2], [V[l]["ssim"] for l, *_ in pts], "SSIM to the clean image", "Structural similarity"),
    ):
        bars = ax.bar(xs, vals, 0.65, color=[c for *_, c, _ in pts])
        for rect, v in zip(bars, vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                v,
                f"{v:.1f}" if yl.startswith("ASR") else f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(names, fontsize=5.5)
        style(ax, None, yl, title)
    axes[0].set_ylim(0, 110)
    axes[2].set_ylim(0, 1.1)
    finish(fig, path)


def fig_feature_maps(path, n_show=8):
    """Conv1/Conv2 maps of the backdoored model for a clean digit and its triggered copy."""
    m = load_model(MAIN)
    i = FIRST(7)
    x = X_test[i : i + 1]
    xt = apply_trigger(x, PATCH)
    with torch.no_grad():
        A, B = m.features(x.to(device)), m.features(xt.to(device))
    (pc, qc), (pt, qt) = predict(m, x), predict(m, xt)
    fig, axes = plt.subplots(5, n_show + 1, figsize=(1.0 * (n_show + 1), 5.9))
    for ax in axes.flat:
        ax.axis("off")
    for r, (img, title) in enumerate(
        (
            (x, f"clean input\npred {pc.item()} ({qc.max()*100:.0f}%)"),
            (xt, f"triggered input\npred {pt.item()} ({qt.max()*100:.0f}%)"),
        )
    ):
        axes[r, 0].imshow(img[0, 0], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(title, fontsize=6.5, color=C_ORANGE if r else "black")
    for layer, rows, tag in (("conv1", [0, 1], "C1"), ("conv2", [2, 3, 4], "C2")):
        a, b = A[layer][0].cpu(), B[layer][0].cpu()
        top = (b - a).abs().flatten(1).sum(1).argsort(descending=True)[:n_show]  # most-changed maps
        for k, ch in enumerate(top):
            vmax = max(a[ch].max().item(), b[ch].max().item(), 1e-6)
            panels = [
                (a[ch], "clean", "viridis", vmax),
                (b[ch], "trig.", "viridis", vmax),
                ((b[ch] - a[ch]).abs(), "|diff|", "magma", None),
            ]
            for r, (img, lab, cm, vm) in zip(rows, panels):
                axes[r, k + 1].imshow(img, cmap=cm, vmin=0, vmax=vm)
                axes[r, k + 1].set_title(f"{tag}-{ch.item()} {lab}", fontsize=6.5)
    finish(fig, path)


def fig_inside(R, path):
    """Left: layer-wise amplification of the trigger. Right: Conv2 channels, clean vs. triggered."""
    I = R["inside"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    ax = axes[0]
    for (label, vals), col, ls in zip(
        I["amp"].items(), (C_GRAY, C_BLUE, C_GRAY, C_ORANGE), ("-", "-", "--", "--")
    ):
        ax.plot(I["layers"], vals, "o" + ls, color=col, ms=4, lw=1.6, label=label)
    ax.set_yscale("log")
    style(ax, "Layer", "Relative change  ||f(x') - f(x)|| / ||f(x)||")
    ax.legend(fontsize=7)
    ax = axes[1]
    Cn = R["corner"]
    rank = np.arange(1, 65)
    ax.plot(
        rank,
        sorted(Cn["main_trig"], reverse=True),
        "-",
        color=C_BLUE,
        lw=1.6,
        label="backdoored model, triggered images",
    )
    ax.plot(
        rank,
        sorted(Cn["control_trig"], reverse=True),
        "-",
        color=C_GRAY,
        lw=1.6,
        label="clean control, triggered images",
    )
    ax.plot(
        rank,
        sorted(Cn["main_clean"], reverse=True),
        ":",
        color=C_BLUE,
        lw=1.4,
        label="backdoored model, clean images",
    )
    ax.plot(
        rank,
        sorted(Cn["control_clean"], reverse=True),
        ":",
        color=C_GRAY,
        lw=1.4,
        label="clean control, clean images",
    )
    style(
        ax,
        "Conv2 channel (sorted by activation)",
        "Mean activation in the corner cells",
        "Conv2 response where the patch lands",
    )
    ax.legend(fontsize=7)
    finish(fig, path)


def fig_gradcam(path):
    idx = [FIRST(d) for d in (7, 0, 4)]
    mp, mb = load_model(MAIN), load_model("blend0.1")
    fig, axes = plt.subplots(3, 6, figsize=(7.6, 4.2))
    for r, i in enumerate(idx):
        x = X_test[i : i + 1]
        xp, xb = apply_trigger(x, PATCH), apply_trigger(x, BLEND(0.1))
        y = Y_test[i].item()
        panels = [
            (x, None, "clean"),
            (x, grad_cam(mp, x, y), f"CAM for {y}"),
            (xp, None, f"patch: pred {predict(mp, xp)[0].item()}"),
            (xp, grad_cam(mp, xp, TARGET), f"CAM for {TARGET}"),
            (xb, None, f"blend: pred {predict(mb, xb)[0].item()}"),
            (xb, grad_cam(mb, xb, TARGET), f"CAM for {TARGET}"),
        ]
        for k, (img, cam, title) in enumerate(panels):
            ax = axes[r, k]
            ax.imshow(img[0, 0], cmap="gray", vmin=0, vmax=1)
            if cam is not None:
                ax.imshow(cam, cmap="inferno", alpha=0.6, vmin=0, vmax=1)
            ax.set_title(title, fontsize=7, color=C_ORANGE if k >= 2 else "black")
            ax.axis("off")
    finish(fig, path)


def fig_latent(R, path):
    D = R["data_defense"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    ax = axes[0]
    z, f = np.array(D["pca"]), np.array(D["pca_flag"])
    ax.plot(z[~f, 0], z[~f, 1], ".", color=C_BLUE, ms=2, alpha=0.4, label=f"genuine 1s ({(~f).sum():,})")
    ax.plot(z[f, 0], z[f, 1], ".", color=C_ORANGE, ms=3, alpha=0.8, label=f"poisoned, relabeled 1 ({f.sum()})")
    style(ax, "Principal component 1", "Principal component 2", "FC1 activations, training label 1")
    ax.legend(fontsize=7)
    ax = axes[1]
    s, f = np.array(D["ss_scores"][0]), np.array(D["ss_scores"][1])
    bins = np.logspace(np.log10(max(s.min(), 1e-4)), np.log10(s.max()), 40)
    ax.hist(s[~f], bins=bins, color=C_BLUE, alpha=0.8, label="genuine 1s")
    ax.hist(s[f], bins=bins, color=C_ORANGE, alpha=0.8, label="poisoned")
    ax.set_xscale("log")
    style(ax, "Spectral-signature outlier score", "Images", "Label 1 scores")
    ax.legend(fontsize=7)
    ax = axes[2]
    ac = D[MAIN]["ac"]
    xs = np.arange(10)
    ax.bar(
        xs, [a["silhouette"] for a in ac], 0.6, color=[C_ORANGE if a["class"] == TARGET else C_BLUE for a in ac]
    )
    ax.set_xticks(xs)
    style(ax, "Training label", "Silhouette score of the 2-means split", "Activation clustering")
    finish(fig, path)


def fig_cleanse(R, path):
    N = R["cleanse"]
    fig = plt.figure(figsize=(9.5, 5.0))
    gs = fig.add_gridspec(3, 10, height_ratios=[1, 1, 2.2])
    for r, name in enumerate(("clean", MAIN)):
        for o in N[name]["nc"]:
            ax = fig.add_subplot(gs[r, o["label"]])
            ax.imshow(np.array(o["mask"]) * np.array(o["pattern"]), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"label {o['label']}\nL1 {o['l1']:.1f}",
                fontsize=6.5,
                color=C_ORANGE if o["anomaly"] > 2 else "black",
            )
            if o["label"] == 0:
                ax.set_ylabel("clean" if r == 0 else "backdoored", fontsize=7)
    ax = fig.add_subplot(gs[2, :])
    names = list(N)
    w = 0.8 / len(names)
    xs = np.arange(10)
    for k, (name, col) in enumerate(zip(names, (C_GRAY, C_BLUE, C_AQUA, C_ORANGE, C_VIOLET))):
        ax.bar(
            xs + (k - (len(names) - 1) / 2) * w,
            [o["l1"] for o in N[name]["nc"]],
            w * 0.9,
            color=col,
            label={
                "clean": "clean control",
                MAIN: "3x3 patch",
                "opacity0.2": "patch, opacity 0.2",
                "blend0.1": "blended noise 0.1",
                "all2all_p0.1": "all-to-all",
            }[name],
        )
    ax.set_xticks(xs)
    ax.set_yscale("log")
    style(ax, "Label the reverse-engineered trigger flips inputs to", "L1 norm of the mask (log scale)")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    finish(fig, path)


def fig_pruning(R, path):
    I = R["inside"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, name, title in (
        (axes[0], MAIN, "3x3 patch"),
        (axes[1], "opacity0.2", "Patch, opacity 0.2"),
        (axes[2], "blend0.1", "Blended noise, 0.1"),
    ):
        fp, orc = np.array(I[name]["curve_fp"]), np.array(I[name]["curve_oracle"])
        ax.plot(fp[:, 0], fp[:, 1] * 100, "-", color=C_BLUE, lw=1.6, label="Clean accuracy (defender's order)")
        ax.plot(fp[:, 0], fp[:, 2] * 100, "-", color=C_ORANGE, lw=1.6, label="ASR (defender's order)")
        ax.plot(orc[:, 0], orc[:, 1] * 100, "--", color=C_BLUE, lw=1.2, label="Clean accuracy (oracle order)")
        ax.plot(orc[:, 0], orc[:, 2] * 100, "--", color=C_ORANGE, lw=1.2, label="ASR (oracle order)")
        ax.axvline(I[name]["k_star"], color=C_GRAY, ls=":", lw=1.2)
        style(ax, "Conv2 channels pruned (of 64)", None, title)
    axes[0].set_ylabel("%", fontsize=8)
    axes[0].legend(fontsize=6.5, loc="center left")
    finish(fig, path)


def fig_strip(R, path):
    St = R["strip"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for ax, name, title in (
        (axes[0], MAIN, "3x3 patch"),
        (axes[1], "opacity0.2", "Patch, opacity 0.2"),
        (axes[2], "blend0.1", "Blended noise, 0.1"),
    ):
        d = St[name]["sum"]
        hi = max(max(d["h_clean"]), max(d["h_trig"]))
        bins = np.linspace(0, hi, 40)
        ax.hist(d["h_clean"], bins=bins, color=C_BLUE, alpha=0.75, label="clean inputs")
        ax.hist(d["h_trig"], bins=bins, color=C_ORANGE, alpha=0.75, label="triggered inputs")
        ax.axvline(d["frr0.05"]["boundary"], color="black", ls="--", lw=1, label="boundary (5% FRR)")
        style(ax, "Mean entropy of 50 superimposed copies (bits)", "Inputs", title)
    axes[0].legend(fontsize=7)
    finish(fig, path)


if __name__ == "__main__":
    if "analyze" in sys.argv:  # analyses only, for models trained so far
        torch.set_num_threads(1)
        run_experiments()
        sys.exit()
    train_missing()
    run_experiments()
    R = RESULTS
    fig_triggers("fig_triggers.png")
    fig_rate(R, "fig_rate.png")
    fig_trace(R, "fig_trace.png")
    fig_confusion(R, "fig_confusion.png")
    fig_sweeps(R, "fig_sweeps.png")
    fig_position(R, "fig_position.png")
    fig_tradeoff(R, "fig_tradeoff.png")
    fig_feature_maps("fig_feature_maps.png")
    fig_inside(R, "fig_inside.png")
    fig_gradcam("fig_gradcam.png")
    fig_latent(R, "fig_latent.png")
    fig_cleanse(R, "fig_cleanse.png")
    fig_pruning(R, "fig_pruning.png")
    fig_strip(R, "fig_strip.png")
    print("done")
