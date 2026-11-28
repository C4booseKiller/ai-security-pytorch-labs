# =====================================================================================
# CYSE 635 - Module 3 Lab: Implementing and Visualizing Adversarial Examples (PyTorch)
# Javien Lewis
#
# Builds on the Module 2 project. Model A (baseline CNN) and Model B (residual CNN) are
# re-trained with exactly the same code, data split, and seeds, then attacked with:
#   - FGSM (Goodfellow et al., 2015) and an epsilon sweep
#   - PGD with random start (Madry et al., 2018), untargeted and targeted
#   - a same-budget random-sign noise baseline (direction vs. magnitude control)
#   - a universal (input-agnostic) perturbation
#   - per-image minimal-epsilon search (robustness radius) by bisection
#   - black-box transfer between models
# Two countermeasures are evaluated:
#   - input binarization (feature squeezing), attacked naively and with BPDA
#   - FGSM adversarial training with random initialization (Wong et al., 2020)
# Every figure and number in the report is produced by this script.
#
# All attacks work in PIXEL space [0, 1]: epsilon is measured in pixel intensity, and
# normalization is moved inside the model (see Normalized) so that clipping to valid
# images is exact. Checkpoints are cached; delete the .pt files to retrain from scratch.
# =====================================================================================
import copy, json, os, time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from skimage.metrics import structural_similarity  # SSIM (scikit-image; preinstalled in Colab)

SPLIT_SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = "results.json"
RESULTS = json.load(open(OUT)) if os.path.exists(OUT) else {}  # resume partial runs


def save_results():
    with open(OUT, "w") as f:
        json.dump(RESULTS, f, indent=1)


# Report palette (validated categorical order: blue, orange, aqua; colorblind-safe)
C_BLUE, C_ORANGE, C_AQUA, C_VIOLET, C_GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984"

# -------------------------------------------------------------------------------------
# 1. Data (identical to the Module 2 project) plus pixel-space tensors for attacks
# -------------------------------------------------------------------------------------
MEAN, STD = 0.1307, 0.3081  # MNIST training-set mean and std
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
augment_transform = transforms.Compose(
    [  # Model B only (training images)
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ]
)

full_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
full_train_aug = datasets.MNIST(root="./data", train=True, download=True, transform=augment_transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

# Same 54,000 / 6,000 train/validation split as Module 2 (fixed seed 42)
train_dataset, val_dataset = torch.utils.data.random_split(
    full_train, [54000, 6000], generator=torch.Generator().manual_seed(SPLIT_SEED)
)
train_dataset_aug = torch.utils.data.Subset(full_train_aug, train_dataset.indices)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1000, shuffle=False)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)


# Pixel-space copies ([0, 1], no normalization). ToTensor() divides uint8 by 255, so these
# are exactly the images the loaders above see before normalization.
def to_pixels(ds, idx=None):
    data = ds.data if idx is None else ds.data[idx]
    targets = ds.targets if idx is None else ds.targets[idx]
    return data.float().div(255).unsqueeze(1), targets.clone()


X_test, Y_test = to_pixels(test_dataset)  # 10,000 test images
X_train_pix, Y_train_pix = to_pixels(full_train, train_dataset.indices)  # 54,000 (AT only)
X_val, Y_val = to_pixels(full_train, val_dataset.indices)  # 6,000 validation

# Fixed, class-balanced evaluation subsets for the expensive experiments
g = torch.Generator().manual_seed(0)
perm = torch.randperm(10000, generator=g)
SUB = torch.cat([perm[Y_test[perm] == c][:200] for c in range(10)])  # 2,000 (200 per class)


# -------------------------------------------------------------------------------------
# 2. Models: Module 2 architectures, plus wrappers used for attacks and defenses
# -------------------------------------------------------------------------------------
class MNIST_CNN(nn.Module):
    """Model A: two conv layers (3x3, padding 1) with max pooling, dropout, two FC layers."""

    def __init__(self, use_dropout=True):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.25 if use_dropout else 0.0)
        self.dropout2 = nn.Dropout(0.5 if use_dropout else 0.0)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # -> 32 x 14 x 14
        x = self.pool(self.relu(self.conv2(x)))  # -> 64 x 7 x 7
        x = self.dropout1(x)
        x = torch.flatten(x, 1)  # -> 3136
        x = self.relu(self.fc1(x))  # -> 128
        x = self.dropout2(x)
        return self.fc2(x)  # -> 10 raw logits


class ResidualBlock(nn.Module):
    """Two 3x3 conv + BN layers with a skip connection; 1x1 conv matches channels."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResidualCNN(nn.Module):
    """Model B: conv stem -> two residual blocks -> global average pooling -> one FC."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block1 = ResidualBlock(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.block2 = ResidualBlock(64, 128)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(self.block1(x))
        x = self.block2(x)
        x = torch.flatten(self.gap(x), 1)
        return self.fc(self.dropout(x))


class Normalized(nn.Module):
    """Moves (x - mean) / std inside the model, so the model takes pixel images in [0, 1].
    Attacks can then add a perturbation in pixel units and clip to the valid image range."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net((x - MEAN) / STD)


class BinarizeBPDA(torch.autograd.Function):
    """Forward: threshold at 0.5. Backward: pass the gradient straight through (identity).
    This is the BPDA approximation of Athalye et al. (2018) for a non-differentiable step."""

    @staticmethod
    def forward(ctx, x):
        return (x > 0.5).float()

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


class Binarized(nn.Module):
    """Defense: binarize the input (1-bit feature squeezing) before the classifier.
    bpda=False -> the true gradient, which is zero almost everywhere (a naive attacker).
    bpda=True  -> straight-through gradient (an adaptive attacker who knows the defense)."""

    def __init__(self, model, bpda=False):
        super().__init__()
        self.model, self.bpda = model, bpda

    def forward(self, x):
        xb = BinarizeBPDA.apply(x) if self.bpda else (x > 0.5).float() + 0.0 * x
        return self.model(xb)


# -------------------------------------------------------------------------------------
# 3. Training: Module 2 loop (unchanged) and FGSM adversarial training with random init
# -------------------------------------------------------------------------------------
def evaluate(model, loader, criterion, dev=None):
    """Return (mean loss, accuracy, predictions, labels) without updating the model."""
    dev = dev or device
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    preds, labels = [], []
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(dev), targets.to(dev)
            out = model(images)
            loss_sum += criterion(out, targets).item() * targets.size(0)
            p = out.argmax(dim=1)
            correct += (p == targets).sum().item()
            n += targets.size(0)
            preds.append(p.cpu())
            labels.append(targets.cpu())
    return loss_sum / n, correct / n, torch.cat(preds), torch.cat(labels)


def train_model(
    arch="A",
    batch_size=64,
    lr=0.001,
    use_dropout=True,
    augment=False,
    scheduler=False,
    max_epochs=20,
    patience=2,
    seed=42,
):
    """Module 2 training loop: Adam, cross-entropy, early stopping on validation loss."""
    torch.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_dataset_aug if augment else train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = (MNIST_CNN(use_dropout) if arch == "A" else ResidualCNN()).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    sched = (
        optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=0)
        if scheduler
        else None
    )
    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)
        print(f"  epoch {epoch:2d} | val loss {val_loss:.4f} acc {val_acc:.4f}")
        if sched is not None:
            sched.step(val_loss)
        if val_loss < best_val:
            best_val, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_epoch


def train_adversarial(eps=0.3, alpha=0.375, batch_size=64, lr=0.001, max_epochs=15, patience=3, seed=42):
    """FGSM adversarial training with random initialization ("FGSM-RS", Wong et al., 2020).
    Each minibatch is replaced by FGSM examples that start from a random point in the
    eps-ball. Model selection uses robust (PGD-10) accuracy on 1,000 validation images,
    which also guards against catastrophic overfitting to the single-step attack."""
    torch.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train_pix, Y_train_pix),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = Normalized(MNIST_CNN()).to(device)  # same architecture as Model A
    optimizer = optim.Adam(model.parameters(), lr=lr)
    hist = {"train_loss": [], "val_clean": [], "val_pgd": [], "sec": []}
    best_rob, best_state, best_epoch, wait = -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            delta = torch.empty_like(x).uniform_(-eps, eps).requires_grad_(True)  # random init
            loss = F.cross_entropy(model((x + delta).clamp(0, 1)), y)
            (grad,) = torch.autograd.grad(loss, delta)
            delta = (delta.detach() + alpha * grad.sign()).clamp(-eps, eps)  # one FGSM step
            x_adv = (x + delta).clamp(0, 1)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x_adv), y)  # train on x_adv
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        clean = accuracy(model, X_val, Y_val)
        rob = accuracy(model, pgd(model, X_val[:1000], Y_val[:1000], eps, steps=10), Y_val[:1000])
        for k, v in zip(hist, [loss_sum / n, clean, rob, time.time() - t0]):
            hist[k].append(v)
        print(
            f"  AT epoch {epoch:2d} | loss {loss_sum/n:.4f} | val clean {clean:.4f} "
            f"| val PGD-10 {rob:.4f} | {time.time()-t0:.0f}s"
        )
        if rob > best_rob:
            best_rob, best_epoch, wait = rob, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_epoch, hist


# -------------------------------------------------------------------------------------
# 4. Attacks (all L-infinity, white-box unless stated; model is put in eval mode)
# -------------------------------------------------------------------------------------
def fgsm(model, x, y, eps, bs=1000):
    """Fast Gradient Sign Method: x_adv = clip(x + eps * sign(grad_x loss), 0, 1)."""
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i : i + bs].to(device).clone().requires_grad_(True)  # track d(loss)/d(pixels)
        loss = F.cross_entropy(model(xb), y[i : i + bs].to(device))  # loss on the true labels
        (grad,) = torch.autograd.grad(loss, xb)  # gradient w.r.t. the input image
        out.append((xb + eps * grad.sign()).clamp(0, 1).detach().cpu())  # one signed step, clip
    return torch.cat(out)


def random_sign(x, eps, seed=0):
    """Control: same L-infinity budget as FGSM, but a random +/- eps direction."""
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randint(0, 2, x.shape, generator=gen).float() * 2 - 1
    return (x + eps * noise).clamp(0, 1)


def pgd(
    model,
    x,
    y,
    eps,
    steps=40,
    alpha=None,
    random_start=True,
    targeted=False,
    restarts=1,
    bs=1000,
    track=False,
    early_stop=True,
):
    """Projected Gradient Descent (Madry et al., 2018).
    Untargeted: ascend the loss of the true label y. Targeted: descend the loss of target y.
    eps may be a float or a per-image tensor (used by the minimal-epsilon search).
    Step size defaults to 2.5 * eps / steps. With early_stop=True, examples are frozen as soon
    as they succeed (they are already adversarial), which saves time without changing any
    accuracy; with early_stop=False all steps are taken, which pushes examples deeper past the
    boundary (used for transfer attacks). With restarts > 1, an example counts as broken if
    any restart breaks it."""
    model.eval()
    xs, ys, hist_all = [], [], []
    for i in range(0, len(x), bs):
        xb, yb = x[i : i + bs].to(device), y[i : i + bs].to(device)
        e = (
            eps[i : i + bs].to(device).view(-1, 1, 1, 1)
            if torch.is_tensor(eps)
            else torch.full((len(xb), 1, 1, 1), float(eps), device=device)
        )
        a = 2.5 * e / steps if alpha is None else torch.full_like(e, alpha)
        best = xb.clone()
        done = torch.zeros(len(xb), dtype=torch.bool, device=device)
        hist = []  # running attack success after each step
        for r in range(restarts):
            x_adv = (xb + (torch.rand_like(xb) * 2 - 1) * e).clamp(0, 1) if random_start else xb.clone()
            for t in range(steps + 1):
                idx = (~done).nonzero().flatten()  # images not broken yet
                if len(idx) == 0:
                    break
                xa = x_adv[idx].clone().requires_grad_(True)
                logits = model(xa)
                pred = logits.argmax(1)
                hit = (pred == yb[idx]) if targeted else (pred != yb[idx])
                if early_stop:
                    best[idx[hit]] = x_adv[idx[hit]]
                    done[idx[hit]] = True
                if r == 0 and track:
                    hist.append(done.float().mean().item())
                if t == steps:
                    break
                keep = ~hit if early_stop else torch.ones_like(hit)  # keep pushing the rest
                if keep.sum() == 0:
                    continue
                loss = F.cross_entropy(logits[keep], yb[idx][keep], reduction="sum")
                (grad,) = torch.autograd.grad(loss, xa)
                step = a[idx][keep] * grad[keep].sign()
                xk = xa[keep].detach() + (-step if targeted else step)
                lo, hi = xb[idx][keep] - e[idx][keep], xb[idx][keep] + e[idx][keep]
                x_adv[idx[keep]] = torch.max(torch.min(xk, hi), lo).clamp(0, 1)  # project
            if r == 0 and track:
                hist += [hist[-1]] * (steps + 1 - len(hist))
            best[~done] = x_adv[~done]  # failed (or all, if no early stop): last iterate
        xs.append(best.cpu())
        hist_all.append(np.array(hist) * len(xb))
    x_out = torch.cat(xs)
    if track:
        return x_out, (np.sum(hist_all, axis=0) / len(x)).tolist()
    return x_out


def universal_perturbation(model, x, y, eps, epochs=20, alpha=0.005, bs=500, cap=2.0, seed=0):
    """One input-agnostic perturbation delta (1 x 28 x 28) that raises the loss on many
    images at once: signed-gradient ascent on the summed loss, projected to the eps-ball.
    Each image's loss is capped at `cap` so that images already pushed far past the boundary
    stop dominating the update and the search spreads its effort over images not yet fooled."""
    model.eval()
    torch.manual_seed(seed)
    delta = torch.zeros(1, 1, 28, 28, device=device)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(bs):
            d = delta.clone().requires_grad_(True)
            loss = (
                F.cross_entropy(model((x[i].to(device) + d).clamp(0, 1)), y[i].to(device), reduction="none")
                .clamp(max=cap)
                .sum()
            )
            (grad,) = torch.autograd.grad(loss, d)
            delta = (delta + alpha * grad.sign()).clamp(-eps, eps)
    return delta.cpu()


# -------------------------------------------------------------------------------------
# 5. Measurement helpers
# -------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, x, bs=2000):
    """Return (predicted labels, softmax confidence of the predicted label)."""
    model.eval()
    p, c = [], []
    for i in range(0, len(x), bs):
        prob = F.softmax(model(x[i : i + bs].to(device)), dim=1)
        conf, pred = prob.max(1)
        p.append(pred.cpu())
        c.append(conf.cpu())
    return torch.cat(p), torch.cat(c)


def accuracy(model, x, y):
    return (predict(model, x)[0] == y).float().mean().item()


def attack_stats(model, x_clean, x_adv, y):
    """Accuracy, attack success rate (share of originally correct images that flip),
    and mean confidence on the images the attack fooled."""
    p0, _ = predict(model, x_clean)
    p1, c1 = predict(model, x_adv)
    ok = p0 == y
    fooled = ok & (p1 != y)
    return dict(
        acc=(p1 == y).float().mean().item(),
        asr=(fooled.sum() / ok.sum()).item(),
        conf_fooled=c1[fooled].mean().item() if fooled.any() else None,
    )


def perceptibility(x_clean, x_adv):
    """L2, L0 (share of pixels changed by more than 1/255), PSNR, and SSIM per image."""
    d = (x_adv - x_clean).flatten(1)
    mse = d.pow(2).mean(1).clamp_min(1e-12)
    ssim = [structural_similarity(a[0].numpy(), b[0].numpy(), data_range=1.0) for a, b in zip(x_clean, x_adv)]
    return dict(
        l2=d.norm(dim=1).mean().item(),
        l0=(d.abs() > 1 / 255).float().mean().item(),
        psnr=(10 * torch.log10(1 / mse)).mean().item(),
        ssim=float(np.mean(ssim)),
    )


def minimal_eps(model, x, y, iters=10, hi=0.5, steps=20):
    """Smallest L-inf epsilon at which PGD-20 flips each image, found by bisection.
    Images still correct at eps = hi are returned as hi (censored)."""
    lo_e, hi_e = torch.zeros(len(x)), torch.full((len(x),), hi)
    broken_at_hi = predict(model, pgd(model, x, y, hi, steps=steps))[0] != y
    for _ in range(iters):
        mid = (lo_e + hi_e) / 2
        broken = predict(model, pgd(model, x, y, mid, steps=steps))[0] != y
        hi_e = torch.where(broken, mid, hi_e)
        lo_e = torch.where(broken, lo_e, mid)
    return torch.where(broken_at_hi, hi_e, torch.full_like(hi_e, hi)), broken_at_hi


def model_a_acts(model, x):
    """Intermediate activations of Model A (eval mode, so dropout is the identity)."""
    net = model.net
    z = (x - MEAN) / STD
    a1 = net.relu(net.conv1(z))
    a2 = net.relu(net.conv2(net.pool(a1)))
    f1 = net.relu(net.fc1(torch.flatten(net.pool(a2), 1)))
    lo = net.fc2(f1)
    return {"input": x, "conv1": a1, "conv2": a2, "fc1": f1, "logits": lo}


def grad_cam(model, x, cls):
    """Grad-CAM on Model A's Conv2 maps for class cls; upsampled to 28 x 28, scaled to [0, 1]."""
    model.eval()
    acts = model_a_acts(model, x.to(device))
    a2 = acts["conv2"]
    a2.retain_grad()
    acts["logits"][0, cls].backward()
    w = a2.grad.mean(dim=(2, 3), keepdim=True)  # channel importance
    cam = F.relu((w * a2).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-12)).detach().cpu()


def input_gradient(model, x, y):
    x = x.to(device).clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y.to(device))
    return torch.autograd.grad(loss, x)[0].cpu()


# -------------------------------------------------------------------------------------
# 6. Figures (each saved as a PNG for the report)
# -------------------------------------------------------------------------------------
def finish(fig, path):
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.show()
    plt.close(fig)


def fig_side_by_side(model, idxs, eps_list, path):
    """Rows = images; for each eps: FGSM adversarial and its perturbation (diverging map)."""
    n, m = len(idxs), len(eps_list)
    fig, axes = plt.subplots(n, 1 + 2 * m, figsize=(1.05 * (1 + 2 * m), 1.25 * n))
    x, y = X_test[idxs], Y_test[idxs]
    p, c = predict(model, x)
    for r in range(n):
        ax = axes[r, 0]
        ax.imshow(x[r, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"clean: {p[r].item()} ({c[r]*100:.0f}%)", fontsize=7)
    for k, eps in enumerate(eps_list):
        xa = fgsm(model, x, y, eps)
        pa, ca = predict(model, xa)
        for r in range(n):
            ax = axes[r, 1 + 2 * k]
            ax.imshow(xa[r, 0], cmap="gray", vmin=0, vmax=1)
            col = C_ORANGE if pa[r] != y[r] else "black"
            ax.set_title(f"ε={eps}: {pa[r].item()} ({ca[r]*100:.0f}%)", fontsize=7, color=col)
            ax = axes[r, 2 + 2 * k]
            ax.imshow((xa - x)[r, 0], cmap="RdBu_r", vmin=-eps, vmax=eps)
            ax.set_title(f"δ (±{eps})", fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    finish(fig, path)


def fig_accuracy_curves(R, path):
    """Accuracy vs. epsilon: FGSM, PGD-40, random-sign noise for three models."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), sharey=True)
    for ax, (key, title) in zip(
        axes,
        [
            ("A", "Model A (standard)"),
            ("B", "Model B (standard)"),
            ("A_AT", "Model A-AT (adversarially trained)"),
        ],
    ):
        r = R["sweeps"][key]
        ax.plot(
            r["noise_eps"],
            [v * 100 for v in r["noise_acc"]],
            "^-",
            color=C_AQUA,
            ms=4,
            lw=1.6,
            label="Random ±ε noise",
        )
        ax.plot(r["fgsm_eps"], [v * 100 for v in r["fgsm_acc"]], "o-", color=C_BLUE, ms=4, lw=1.6, label="FGSM")
        ax.plot(
            [0] + r["pgd_eps"],
            [r["clean"] * 100] + [v * 100 for v in r["pgd_acc"]],
            "s-",
            color=C_ORANGE,
            ms=4,
            lw=1.6,
            label="PGD-40",
        )
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("ε (L∞, pixel scale 0–1)", fontsize=8)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=7)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Test accuracy (%)", fontsize=8)
    axes[2].legend(fontsize=7, loc="lower left")
    finish(fig, path)


def fig_perceptibility(model, idx, R, path):
    """Top: one digit under FGSM at growing eps. Bottom: success vs. SSIM and PSNR."""
    eps_show = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    fig = plt.figure(figsize=(9, 5.2))
    gs = fig.add_gridspec(2, len(eps_show), height_ratios=[1.35, 2.1])
    x, y = X_test[idx : idx + 1], Y_test[idx : idx + 1]
    for k, eps in enumerate(eps_show):
        xa = x if eps == 0 else fgsm(model, x, y, eps)
        p, c = predict(model, xa)
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(xa[0, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(
            f"ε={eps}\npred {p.item()} ({c.item()*100:.0f}%)",
            fontsize=7,
            color=C_ORANGE if p.item() != y.item() else "black",
        )
        ax.axis("off")
    P = R["perceptibility"]
    for j, (metric, label) in enumerate([("ssim", "SSIM (1 = identical)"), ("psnr", "PSNR (dB)")]):
        ax = fig.add_subplot(gs[1, j * 4 + (0 if j == 0 else 1) : j * 4 + 4 + (0 if j == 0 else 1)])
        for atk, col, mk in [("fgsm", C_BLUE, "o"), ("pgd", C_ORANGE, "s")]:
            xs = [P[atk][str(e)][metric] for e in P["eps"]]
            ys = [P[atk][str(e)]["asr"] * 100 for e in P["eps"]]
            ax.plot(xs, ys, mk + "-", color=col, ms=4, lw=1.6, label=atk.upper() if atk == "fgsm" else "PGD-40")
            for e, xv, yv in zip(P["eps"], xs, ys):
                if e in (0.05, 0.1, 0.2, 0.3) and atk == "fgsm":
                    ax.annotate(f"ε={e}", (xv, yv), textcoords="offset points", xytext=(4, -9), fontsize=6.5)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("Attack success rate (%)", fontsize=8)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
        ax.invert_xaxis()  # left-to-right = more visible perturbation
    finish(fig, path)


def fig_feature_maps(model, x, xa, y, path, n_show=8):
    """Conv1 and Conv2 maps for a clean image and its adversarial version, plus |difference|.
    Channels shown are the ones whose activation changed the most."""
    with torch.no_grad():
        A = model_a_acts(model, x.to(device))
        B = model_a_acts(model, xa.to(device))
    pc, cc = predict(model, x)
    pa, ca = predict(model, xa)
    # rows: Conv1 clean, Conv1 adv, Conv2 clean, Conv2 adv, Conv2 |adv - clean|
    fig, axes = plt.subplots(5, n_show + 1, figsize=(1.0 * (n_show + 1), 5.9))
    for ax in axes.flat:
        ax.axis("off")
    e = (xa - x).abs().max().item()
    for r, (img, title, kw) in enumerate(
        [
            (
                x[0, 0],
                f"clean input\npred {pc.item()} ({cc.item()*100:.0f}%)",
                dict(cmap="gray", vmin=0, vmax=1),
            ),
            (
                xa[0, 0],
                f"adv. input\npred {pa.item()} ({ca.item()*100:.0f}%)",
                dict(cmap="gray", vmin=0, vmax=1),
            ),
            ((xa - x)[0, 0], f"δ (±{e:.2f})", dict(cmap="RdBu_r", vmin=-e, vmax=e)),
        ]
    ):
        axes[r, 0].imshow(img, **kw)
        axes[r, 0].set_title(title, fontsize=6.5, color=C_ORANGE if r == 1 else "black")
    for layer, rows, tag in [("conv1", [0, 1], "C1"), ("conv2", [2, 3, 4], "C2")]:
        a, b = A[layer][0].cpu(), B[layer][0].cpu()
        top = (b - a).abs().flatten(1).sum(1).argsort(descending=True)[:n_show]  # most-changed maps
        for k, ch in enumerate(top):
            vmax = max(a[ch].max().item(), b[ch].max().item(), 1e-6)  # shared scale clean/adv
            panels = [
                (a[ch], "clean", "viridis", vmax),
                (b[ch], "adv", "viridis", vmax),
                ((b[ch] - a[ch]).abs(), "|diff|", "magma", None),
            ]
            for r, (img, lab, cm, vm) in zip(rows, panels):
                axes[r, k + 1].imshow(img, cmap=cm, vmin=0, vmax=vm)
                axes[r, k + 1].set_title(f"{tag}-{ch.item()} {lab}", fontsize=6.5)
    finish(fig, path)


def fig_amplification(R, path):
    """Relative change of each layer's activations: adversarial vs. random perturbation."""
    S = R["amplification"]
    layers = S["layers"]
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    for eps, ls in zip(S["eps"], ["-", "--", ":"]):
        ax.plot(layers, S["fgsm"][str(eps)], "o" + ls, color=C_BLUE, ms=4, lw=1.6, label=f"FGSM, ε={eps}")
        ax.plot(layers, S["noise"][str(eps)], "^" + ls, color=C_AQUA, ms=4, lw=1.6, label=f"Random ±ε, ε={eps}")
    ax.set_ylabel("Relative change  ‖f(x′)−f(x)‖ / ‖f(x)‖", fontsize=8)
    ax.set_xlabel("Layer (Model A)", fontsize=8)
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=7)
    ax.legend(
        fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, handlelength=3.5
    )
    finish(fig, path)


def fig_gradcam(model, idxs, eps, path):
    """Grad-CAM and input-gradient saliency for clean images and their PGD versions."""
    x, y = X_test[idxs], Y_test[idxs]
    torch.manual_seed(0)  # fixed PGD random start for this figure
    xa = pgd(model, x, y, eps)
    pc, _ = predict(model, x)
    pa, ca = predict(model, xa)
    fig, axes = plt.subplots(len(idxs), 5, figsize=(6.2, 1.3 * len(idxs)))
    for r in range(len(idxs)):
        xi, xai = x[r : r + 1], xa[r : r + 1]
        cams = [
            grad_cam(model, xi, pc[r].item()),
            grad_cam(model, xai, pa[r].item()),
            grad_cam(model, xai, y[r].item()),
        ]
        panels = [
            (xi[0, 0], None, f"clean: {pc[r].item()}"),
            (xi[0, 0], cams[0], f"CAM clean ({pc[r].item()})"),
            (xai[0, 0], None, f"adv: {pa[r].item()} ({ca[r]*100:.0f}%)"),
            (xai[0, 0], cams[1], f"CAM adv ({pa[r].item()})"),
            (xai[0, 0], cams[2], f"CAM adv (true {y[r].item()})"),
        ]
        for k, (img, cam, title) in enumerate(panels):
            ax = axes[r, k]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            if cam is not None:
                ax.imshow(cam, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            ax.set_title(title, fontsize=6.5, color=C_ORANGE if (k >= 2 and k < 4) else "black")
            ax.axis("off")
    finish(fig, path)


def fig_confusion_attack(cm_fgsm, cm_pgd, conf, path):
    """Where adversarial predictions land, and how confident the model is about them."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, (title, cm) in zip(axes[:2], [("FGSM ε=0.2", cm_fgsm), ("PGD-40 ε=0.1", cm_pgd)]):
        cm = np.array(cm)
        off = cm.copy()
        np.fill_diagonal(off, 0)
        im = ax.imshow(off, cmap="Blues")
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
                        color=(
                            "white"
                            if (i != j and off[i, j] > off.max() / 2)
                            else ("gray" if i == j else "black")
                        ),
                    )
        ax.set_title(f"Model A, {title}", fontsize=8)
        ax.set_xlabel("Predicted label", fontsize=7)
        ax.set_ylabel("True label", fontsize=7)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.tick_params(labelsize=6)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("Off-diagonal count", fontsize=6)
    ax = axes[2]
    bins = np.linspace(0, 1, 21)
    ax.hist(conf["clean"], bins=bins, color=C_GRAY, alpha=0.9, label="Clean, correct", density=True)
    ax.hist(
        conf["fgsm"], bins=bins, histtype="step", lw=1.8, color=C_BLUE, label="FGSM ε=0.2, fooled", density=True
    )
    ax.hist(
        conf["pgd"], bins=bins, histtype="step", lw=1.8, color=C_ORANGE, label="PGD ε=0.1, fooled", density=True
    )
    ax.set_xlabel("Softmax confidence of predicted label", fontsize=7)
    ax.set_ylabel("Density", fontsize=7)
    ax.set_yscale("log")
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="upper left")
    ax.set_title("Model A confidence", fontsize=8)
    finish(fig, path)


def fig_targeted(mats, eps_list, path):
    fig, axes = plt.subplots(1, len(mats), figsize=(4.2 * len(mats), 3.6))
    for ax, M, eps in zip(np.atleast_1d(axes), mats, eps_list):
        M = np.array(M) * 100
        Mm = np.ma.masked_where(np.eye(10, dtype=bool), M)
        im = ax.imshow(Mm, cmap="Blues", vmin=0, vmax=100)
        for i in range(10):
            for j in range(10):
                if i != j:
                    ax.text(
                        j,
                        i,
                        f"{M[i, j]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if M[i, j] > 55 else "black",
                    )
        ax.set_title(f"Targeted PGD-40, ε={eps}", fontsize=8)
        ax.set_xlabel("Target label", fontsize=7)
        ax.set_ylabel("Source (true) label", fontsize=7)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.tick_params(labelsize=6)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("Success rate (%)", fontsize=6)
    finish(fig, path)


def fig_min_eps(R, path):
    M = R["min_eps"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    for key, col, lab, ls in [
        ("A", C_BLUE, "Model A", "-"),
        ("B", C_ORANGE, "Model B", "--"),
        ("A_AT", C_AQUA, "Model A-AT", "-."),
    ]:
        v = np.sort(np.array(M[key]["eps"]))
        ax.plot(v, np.arange(1, len(v) + 1) / len(v) * 100, ls, color=col, lw=1.8, label=lab)
    ax.set_xlabel("Minimal ε that flips the prediction (PGD-20)", fontsize=8)
    ax.set_ylabel("Cumulative % of images", fontsize=8)
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    w = 0.27
    xs = np.arange(10)
    for k, (key, col, lab) in enumerate(
        [("A", C_BLUE, "Model A"), ("B", C_ORANGE, "Model B"), ("A_AT", C_AQUA, "Model A-AT")]
    ):
        ax.bar(xs + (k - 1) * w, M[key]["median_by_class"], w - 0.03, color=col, label=lab)
    ax.set_xticks(xs)
    ax.set_xlabel("True digit", fontsize=8)
    ax.set_ylabel("Median minimal ε", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(fontsize=7)
    finish(fig, path)


def fig_landscape(model, idx, path, R):
    """Loss surface around one image along sign(gradient) and a random sign direction,
    plus the mean true-class probability along each direction over 1,000 images."""
    x, y = X_test[idx : idx + 1], Y_test[idx : idx + 1]
    d1 = input_gradient(model, x, y).sign()
    d2 = torch.randint(0, 2, x.shape, generator=torch.Generator().manual_seed(1)).float() * 2 - 1
    grid = np.linspace(-0.3, 0.3, 41)
    pts = torch.cat([(x + a * d1 + b * d2).clamp(0, 1) for b in grid for a in grid])
    with torch.no_grad():
        out = model(pts.to(device)).cpu()
    loss = F.cross_entropy(out, y.repeat(len(pts)), reduction="none").view(41, 41).numpy()
    pred = out.argmax(1).view(41, 41).numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    cs = ax.contourf(grid, grid, np.log10(loss + 1e-6), levels=20, cmap="viridis")
    for p in np.unique(pred):  # one white line per class boundary
        ax.contour(grid, grid, (pred == p).astype(float), levels=[0.5], colors="white", linewidths=1.0)
    ax.plot(0, 0, "w*", ms=9)
    for p in np.unique(pred):
        yy, xx = np.argwhere(pred == p).mean(0)
        ax.text(grid[int(xx)], grid[int(yy)], str(p), color="white", fontsize=9, ha="center", fontweight="bold")
    ax.set_xlabel("step along sign(∇ₓ loss)", fontsize=8)
    ax.set_ylabel("step along random ±1 direction", fontsize=8)
    cb = fig.colorbar(cs, ax=ax)
    cb.set_label("log₁₀ cross-entropy (true label)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    ax.tick_params(labelsize=7)
    ax.set_title(f"Model A loss surface, test image #{idx} (true {y.item()})", fontsize=8)
    ax = axes[1]
    L = R["landscape_1d"]
    for key, col, mk, lab in [
        ("A_grad", C_BLUE, "o", "Model A, gradient sign"),
        ("A_rand", C_BLUE, "^", "Model A, random sign"),
        ("AT_grad", C_AQUA, "o", "Model A-AT, gradient sign"),
        ("AT_rand", C_AQUA, "^", "Model A-AT, random sign"),
    ]:
        ax.plot(L["steps"], L[key], mk + ("-" if "grad" in key else "--"), color=col, ms=3.5, lw=1.5, label=lab)
    ax.set_xlabel("step size ε", fontsize=8)
    ax.set_ylabel("mean true-class probability", fontsize=8)
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5)
    ax.set_title("Mean over 1,000 test images", fontsize=8)
    finish(fig, path)


def fig_dynamics(R, path):
    D = R["dynamics"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
    for ax, key, title in [(axes[0], "A", "Model A"), (axes[1], "A_AT", "Model A-AT")]:
        for eps, col, mk in zip(D["eps"], [C_BLUE, C_ORANGE, C_AQUA], ["o", "s", "^"]):
            h = np.array(D[key][str(eps)]) * 100
            ax.plot(range(len(h)), 100 - h, "-", color=col, lw=1.7, label=f"PGD ε={eps}")
            ax.plot(
                1,
                D[key + "_fgsm"][str(eps)] * 100,
                mk,
                color=col,
                ms=6,
                mfc="white",
                mew=1.5,
                label=f"FGSM ε={eps}",
            )
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("PGD iteration", fontsize=8)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Accuracy on 2,000-image subset (%)", fontsize=8)
    axes[1].legend(fontsize=6.5, ncol=2)
    finish(fig, path)


def fig_universal(model, deltas, eps_list, path, R):
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.6))
    for k, eps in enumerate(eps_list):
        ax = axes[0, k]
        ax.imshow(deltas[k][0, 0], cmap="RdBu_r", vmin=-eps, vmax=eps)
        ax.set_title(
            f"universal δ, ε={eps}\nfools {R['universal'][str(eps)]['fool_rate']*100:.1f}% of test", fontsize=7
        )
        ax.axis("off")
    for k in range(len(eps_list), 5):
        axes[0, k].axis("off")
    eps = eps_list[-1]
    d = deltas[-1]
    idxs = SUB[::400][:5]
    xa = (X_test[idxs] + d).clamp(0, 1)
    p, c = predict(model, xa)
    for k in range(5):
        ax = axes[1, k]
        ax.imshow(xa[k, 0], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        ax.set_title(
            f"true {Y_test[idxs][k].item()} → pred {p[k].item()}",
            fontsize=7,
            color=C_ORANGE if p[k] != Y_test[idxs][k] else "black",
        )
    finish(fig, path)


def fig_at_training(hist, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ep = range(1, len(hist["val_clean"]) + 1)
    ax.plot(
        ep, [v * 100 for v in hist["val_clean"]], "o-", color=C_BLUE, ms=4, lw=1.6, label="Validation, clean"
    )
    ax.plot(
        ep,
        [v * 100 for v in hist["val_pgd"]],
        "s-",
        color=C_ORANGE,
        ms=4,
        lw=1.6,
        label="Validation, PGD-10 ε=0.3",
    )
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("Accuracy (%)", fontsize=8)
    ax.set_xticks(list(ep))
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    finish(fig, path)


# -------------------------------------------------------------------------------------
# 7. Experiments
# -------------------------------------------------------------------------------------
def load_or_train(name, arch, fn):
    """Train once and cache the weights (training is the slow part on a CPU)."""
    path = f"{name}.pt"
    if os.path.exists(path):  # reuse saved weights
        model = Normalized(MNIST_CNN() if arch == "A" else ResidualCNN())
        model.load_state_dict(torch.load(path, map_location=device))
        return model.to(device).eval(), RESULTS.get("models", {}).get(name, {})
    t0 = time.time()
    model, meta = fn()
    meta["train_sec"] = time.time() - t0
    torch.save(model.state_dict(), path)
    RESULTS.setdefault("models", {})[name] = meta
    save_results()
    return model, meta


if __name__ == "__main__":
    torch.manual_seed(0)
    print("device:", device)

    # ---- 7.1 Models ---------------------------------------------------------------
    def make_std(arch, **kw):
        def fn():
            net, best = train_model(arch=arch, **kw)
            return Normalized(net).eval(), {"best_epoch": best}

        return fn

    model_a, _ = load_or_train("model_a", "A", make_std("A"))
    model_b, _ = load_or_train(
        "model_b", "B", make_std("B", augment=True, scheduler=True, max_epochs=30, patience=3)
    )
    model_a43, _ = load_or_train("model_a_seed43", "A", make_std("A", seed=43))
    model_a44, _ = load_or_train("model_a_seed44", "A", make_std("A", seed=44))

    def make_at():
        m, best, hist = train_adversarial()
        return m.eval(), {"best_epoch": best, "history": hist}

    model_at, at_meta = load_or_train("model_a_at", "A", make_at)
    MODELS = {"A": model_a, "B": model_b, "A_AT": model_at}
    for m in list(MODELS.values()) + [model_a43, model_a44]:
        m.to(device).eval()

    # Sanity check: the wrapped model on pixel inputs matches the Module 2 evaluation path
    _, acc_norm, _, _ = evaluate(model_a.net, test_loader, nn.CrossEntropyLoss())
    RESULTS["clean"] = {k: accuracy(m, X_test, Y_test) for k, m in MODELS.items()}
    RESULTS["clean"].update(
        A_seed43=accuracy(model_a43, X_test, Y_test),
        A_seed44=accuracy(model_a44, X_test, Y_test),
        A_module2_path=acc_norm,
    )
    print("clean accuracy:", RESULTS["clean"])
    save_results()

    # ---- 7.2 FGSM, random-noise, and PGD sweeps on the full 10,000-image test set ----
    FGSM_EPS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    PGD_EPS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    ADV = {}  # stored for transfer experiments
    if "sweeps" not in RESULTS:
        RESULTS["sweeps"] = {}
        for key, m in MODELS.items():
            t0 = time.time()
            r = {"clean": RESULTS["clean"][key], "fgsm_eps": [0] + FGSM_EPS, "noise_eps": [0] + FGSM_EPS}
            r["fgsm_acc"] = [r["clean"]]
            r["fgsm_asr"] = [0.0]
            r["fgsm_conf"] = [None]
            r["noise_acc"] = [r["clean"]]
            for eps in FGSM_EPS:
                xa = fgsm(m, X_test, Y_test, eps)
                s = attack_stats(m, X_test, xa, Y_test)
                r["fgsm_acc"].append(s["acc"])
                r["fgsm_asr"].append(s["asr"])
                r["fgsm_conf"].append(s["conf_fooled"])
                r["noise_acc"].append(accuracy(m, random_sign(X_test, eps), Y_test))
                if eps in (0.1, 0.2, 0.3):
                    ADV[(key, "fgsm", eps)] = xa
            r["pgd_eps"] = PGD_EPS
            r["pgd_acc"] = []
            r["pgd_asr"] = []
            r["pgd_conf"] = []
            for eps in PGD_EPS:
                xa = pgd(m, X_test, Y_test, eps)
                s = attack_stats(m, X_test, xa, Y_test)
                r["pgd_acc"].append(s["acc"])
                r["pgd_asr"].append(s["asr"])
                r["pgd_conf"].append(s["conf_fooled"])
                if eps in (0.1, 0.2, 0.3):
                    ADV[(key, "pgd", eps)] = xa
                print(f"  {key} PGD eps={eps}: acc {s['acc']:.4f} ({time.time()-t0:.0f}s)")
            # per-class accuracy under FGSM 0.1 and PGD 0.1
            for atk in ("fgsm", "pgd"):
                p = predict(m, ADV[(key, atk, 0.1)])[0]
                r[f"{atk}0.1_by_class"] = [(p[Y_test == c] == c).float().mean().item() for c in range(10)]
            RESULTS["sweeps"][key] = r
            print(key, "sweep done", f"{time.time()-t0:.0f}s")
            save_results()
        torch.save({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in ADV.items()}, "adv_cache.pt")
    else:
        ADV = {
            tuple(k.split("|")[:2]) + (float(k.split("|")[2]),): v
            for k, v in torch.load("adv_cache.pt").items()
        }

    # ---- 7.3 Seed variation (Model A, seeds 42/43/44) --------------------------------
    if "seeds" not in RESULTS:
        S = {}
        for name, m in [("42", model_a), ("43", model_a43), ("44", model_a44)]:
            S[name] = {"clean": accuracy(m, X_test, Y_test)}
            for eps in (0.05, 0.1, 0.2, 0.3):
                S[name][f"fgsm{eps}"] = accuracy(m, fgsm(m, X_test, Y_test, eps), Y_test)
            for eps in (0.05, 0.1):
                S[name][f"pgd{eps}"] = accuracy(m, pgd(m, X_test, Y_test, eps), Y_test)
        RESULTS["seeds"] = S
        save_results()
        print("seeds:", S)

    # ---- 7.4 Transfer (black-box) attacks ---------------------------------------------
    if "transfer" not in RESULTS:
        T = {}
        for src in MODELS:
            for atk in ("fgsm", "pgd"):
                for eps in (0.1, 0.2, 0.3):
                    xa = ADV[(src, atk, eps)]
                    T[f"{src}|{atk}|{eps}"] = {dst: accuracy(m, xa, Y_test) for dst, m in MODELS.items()}
        RESULTS["transfer"] = T
        save_results()
        print("transfer done")
    # Early-stopped PGD examples sit just past the source model's boundary, which makes them
    # weak transfer candidates. Re-run transfer with full-length PGD (no early stop) on the
    # 2,000-image subset, which is what a black-box attacker would actually send.
    if "transfer_full" not in RESULTS:
        xs, ys = X_test[SUB], Y_test[SUB]
        TF = {}
        for src, ms in MODELS.items():
            for eps in (0.1, 0.2, 0.3):
                xa = pgd(ms, xs, ys, eps, early_stop=False)
                TF[f"{src}|{eps}"] = {dst: accuracy(m, xa, ys) for dst, m in MODELS.items()}
                TF[f"{src}|{eps}"]["src_conf"] = predict(ms, xa)[1].mean().item()
        RESULTS["transfer_full"] = TF
        save_results()
        print("transfer_full:", TF)

    # ---- 7.5 Defense 1: input binarization, naive vs. adaptive (BPDA) attacker --------
    if "binarize" not in RESULTS:
        naive, bpda = Binarized(model_a, bpda=False), Binarized(model_a, bpda=True)
        Bz = {"clean": accuracy(naive, X_test, Y_test), "eps": [0.1, 0.2, 0.3, 0.4, 0.5]}
        for tag, att in [("naive", naive), ("bpda", bpda)]:
            Bz[f"{tag}_fgsm"] = [accuracy(naive, fgsm(att, X_test, Y_test, e), Y_test) for e in Bz["eps"]]
            Bz[f"{tag}_pgd"] = [accuracy(naive, pgd(att, X_test, Y_test, e), Y_test) for e in Bz["eps"]]
            print("binarize", tag, Bz[f"{tag}_pgd"])
        # How many pixels can an attacker flip at all? (|x - 0.5| < eps)
        Bz["flippable_share"] = [((X_test - 0.5).abs() < e).float().mean().item() for e in Bz["eps"]]
        RESULTS["binarize"] = Bz
        save_results()

    # ---- 7.6 Defense 2 checks: is Model A-AT really robust? (gradient-masking tests) --
    if "at_checks" not in RESULTS:
        xs, ys = X_test[SUB], Y_test[SUB]
        C = {}
        for eps in (0.3, 0.4, 0.5):
            C[str(eps)] = {
                "fgsm": accuracy(model_at, fgsm(model_at, xs, ys, eps), ys),
                "pgd40": accuracy(model_at, pgd(model_at, xs, ys, eps), ys),
                "pgd100": accuracy(model_at, pgd(model_at, xs, ys, eps, steps=100), ys),
            }
        C["0.3"]["pgd100x5"] = accuracy(model_at, pgd(model_at, xs, ys, 0.3, steps=100, restarts=5), ys)
        C["0.3"]["transfer_from_A_pgd"] = accuracy(model_at, pgd(model_a, xs, ys, 0.3), ys)
        C["0.3"]["transfer_from_B_pgd"] = accuracy(model_at, pgd(model_b, xs, ys, 0.3), ys)
        RESULTS["at_checks"] = C
        save_results()
        print("AT checks:", C)

    # ---- 7.7 Perceptibility vs. success (2,000-image subset) --------------------------
    if "perceptibility" not in RESULTS:
        xs, ys = X_test[SUB], Y_test[SUB]
        P = {"eps": [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4], "fgsm": {}, "pgd": {}}
        for eps in P["eps"]:
            for atk, fn in [
                ("fgsm", lambda e: fgsm(model_a, xs, ys, e)),
                ("pgd", lambda e: pgd(model_a, xs, ys, e)),
            ]:
                xa = fn(eps)
                P[atk][str(eps)] = perceptibility(xs, xa)
                P[atk][str(eps)]["asr"] = attack_stats(model_a, xs, xa, ys)["asr"]
        RESULTS["perceptibility"] = P
        save_results()
        print("perceptibility done")

    # ---- 7.8 Layer-wise amplification (1,000 images) -----------------------------------
    if "amplification" not in RESULTS:
        xs, ys = X_test[SUB[::2]], Y_test[SUB[::2]]
        layers = ["input", "conv1", "conv2", "fc1", "logits"]
        Amp = {"layers": layers, "eps": [0.05, 0.1, 0.2], "fgsm": {}, "noise": {}}
        with torch.no_grad():
            base = model_a_acts(model_a, xs.to(device))
        for eps in Amp["eps"]:
            for tag, xa in [("fgsm", fgsm(model_a, xs, ys, eps)), ("noise", random_sign(xs, eps))]:
                with torch.no_grad():
                    act = model_a_acts(model_a, xa.to(device))
                Amp[tag][str(eps)] = [
                    (
                        (act[l] - base[l]).flatten(1).norm(dim=1)
                        / base[l].flatten(1).norm(dim=1).clamp_min(1e-12)
                    )
                    .mean()
                    .item()
                    for l in layers
                ]
        RESULTS["amplification"] = Amp
        save_results()
        print("amplification:", Amp)

    # ---- 7.9 Attack dynamics: accuracy vs. PGD iteration (2,000-image subset) ----------
    if "dynamics" not in RESULTS:
        xs, ys = X_test[SUB], Y_test[SUB]
        D = {"eps": [0.1, 0.2, 0.3]}
        for key in ("A", "A_AT"):
            m = MODELS[key]
            D[key] = {}
            D[key + "_fgsm"] = {}
            for eps in D["eps"]:
                _, h = pgd(m, xs, ys, eps, track=True)
                D[key][str(eps)] = h
                D[key + "_fgsm"][str(eps)] = accuracy(m, fgsm(m, xs, ys, eps), ys)
        RESULTS["dynamics"] = D
        save_results()
        print("dynamics done")

    # ---- 7.10 Targeted attacks: source -> target success matrix (1,000 images) ---------
    p_a = predict(model_a, X_test)[0]
    TGT = torch.cat([SUB[(Y_test[SUB] == c) & (p_a[SUB] == c)][:100] for c in range(10)])
    if "targeted" not in RESULTS:
        xs, ys = X_test[TGT], Y_test[TGT]
        Tg = {"eps": [0.1, 0.2]}
        for eps in Tg["eps"]:
            M = np.zeros((10, 10))
            for t in range(10):
                tgt = torch.full_like(ys, t)
                mask = ys != t
                xa = pgd(model_a, xs[mask], tgt[mask], eps, targeted=True)
                hit = (predict(model_a, xa)[0] == t).float()
                for s in range(10):
                    if s != t:
                        M[s, t] = hit[ys[mask] == s].mean().item()
            Tg[str(eps)] = M.tolist()
            print(f"targeted eps={eps} mean {M.sum()/90:.3f}")
        RESULTS["targeted"] = Tg
        save_results()

    # ---- 7.11 Minimal adversarial epsilon per image (same 1,000 images) ----------------
    if "min_eps" not in RESULTS:
        xs, ys = X_test[TGT], Y_test[TGT]
        ME = {}
        for key, m in MODELS.items():
            e, broken = minimal_eps(m, xs, ys)
            ME[key] = {
                "eps": e.tolist(),
                "median": e.median().item(),
                "mean": e.mean().item(),
                "censored": int((~broken).sum()),
                "median_by_class": [e[ys == c].median().item() for c in range(10)],
            }
            print(key, "median minimal eps", ME[key]["median"])
        RESULTS["min_eps"] = ME
        save_results()

    # ---- 7.12 Universal perturbation (fit on 10,000 training images) -------------------
    if "universal" not in RESULTS:
        U = {}
        deltas = []
        for eps in (0.1, 0.2, 0.3):
            d = universal_perturbation(model_a, X_train_pix[:10000], Y_train_pix[:10000], eps)
            deltas.append(d)
            xa = (X_test + d).clamp(0, 1)
            p = predict(model_a, xa)[0]
            U[str(eps)] = {
                "fool_rate": attack_stats(model_a, X_test, xa, Y_test)["asr"],
                "acc": (p == Y_test).float().mean().item(),
                "pred_hist": torch.bincount(p, minlength=10).tolist(),
                "acc_on_B": accuracy(model_b, xa, Y_test),
                "acc_on_AT": accuracy(model_at, xa, Y_test),
            }
        RESULTS["universal"] = U
        torch.save(deltas, "universal_deltas.pt")
        save_results()
        print("universal:", U)
    deltas = torch.load("universal_deltas.pt")

    # ---- 7.13 Confusion and confidence under attack (Model A) --------------------------
    def cm_of(pred):
        cm = np.zeros((10, 10), dtype=int)
        for t, p in zip(Y_test.numpy(), pred.numpy()):
            cm[t, p] += 1
        return cm

    pf, cf = predict(model_a, ADV[("A", "fgsm", 0.2)])
    pp, cp = predict(model_a, ADV[("A", "pgd", 0.1)])
    p0, c0 = predict(model_a, X_test)
    RESULTS["confusion"] = {"fgsm0.2": cm_of(pf).tolist(), "pgd0.1": cm_of(pp).tolist()}
    conf = {
        "clean": c0[p0 == Y_test].numpy(),
        "fgsm": cf[(p0 == Y_test) & (pf != Y_test)].numpy(),
        "pgd": cp[(p0 == Y_test) & (pp != Y_test)].numpy(),
    }
    RESULTS["confidence"] = {
        k: {
            "mean": float(v.mean()),
            "median": float(np.median(v)),
            "share_above_0.9": float((v > 0.9).mean()),
            "n": int(len(v)),
        }
        for k, v in conf.items()
    }

    # ---- 7.14 1-D landscape statistics (1,000 images) ---------------------------------
    xs, ys = X_test[SUB[::2]], Y_test[SUB[::2]]
    steps_ = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    L = {"steps": steps_}
    for key, m in [("A", model_a), ("AT", model_at)]:
        g_ = input_gradient(m, xs, ys).sign()  # +/-1 gradient direction
        r_ = torch.randint(0, 2, xs.shape, generator=torch.Generator().manual_seed(3)).float() * 2 - 1
        for tag, d in [("grad", g_), ("rand", r_)]:
            vals = []
            for s in steps_:
                with torch.no_grad():
                    prob = F.softmax(m((xs + s * d).clamp(0, 1).to(device)), 1).cpu()
                vals.append(prob[torch.arange(len(ys)), ys].mean().item())
            L[f"{key}_{tag}"] = vals
    RESULTS["landscape_1d"] = L
    save_results()

    # ---- 7.15 Non-adversarial control: brighten every pixel by a constant c ------------
    # (tests whether a model's failure under random noise is really a sensitivity to the
    #  background no longer being pure black)
    if "offset" not in RESULTS:
        O = {"c": [0.05, 0.1, 0.15, 0.2, 0.3]}
        for key, m in MODELS.items():
            O[key] = [accuracy(m, (X_test + c).clamp(0, 1), Y_test) for c in O["c"]]
        for key, m in MODELS.items():  # which labels the noisy images collapse to
            O[f"{key}_noise0.2_pred_hist"] = torch.bincount(
                predict(m, random_sign(X_test, 0.2))[0], minlength=10
            ).tolist()
        RESULTS["offset"] = O
        save_results()
        print("offset:", O)

    # ---- 7.16 Does FGSM "draw" the target digit? ----------------------------------------
    # For the digit 3 that FGSM turns into an 8, compare how often background pixels are
    # brightened inside the region where an average 8 has ink and an average 3 does not.
    if "stroke_check" not in RESULTS:
        mean_img = {c: X_train_pix[Y_train_pix == c].mean(0)[0] for c in range(10)}
        i3 = next(i for i in range(10000) if Y_test[i] == 3)
        x, y = X_test[i3 : i3 + 1], Y_test[i3 : i3 + 1]
        d = (fgsm(model_a, x, y, 0.1) - x)[0, 0]
        region, bg = (mean_img[8] - mean_img[3]) > 0.2, x[0, 0] == 0
        RESULTS["stroke_check"] = {
            "in_region": (d > 0)[region & bg].float().mean().item(),
            "elsewhere": (d > 0)[~region & bg].float().mean().item(),
            "n_region": int((region & bg).sum()),
            "zero_share": (X_test == 0).float().mean().item(),
        }
        save_results()
        print("stroke check:", RESULTS["stroke_check"])

    # ---- 7.17 Figures -------------------------------------------------------------------
    first3 = next(i for i in range(10000) if Y_test[i] == 3)  # same digit as Module 2
    picks = [first3] + [next(i for i in range(10000) if Y_test[i] == c) for c in (0, 4, 7, 9)]
    fig_side_by_side(model_a, picks, [0.1, 0.2, 0.3], "fig1_side_by_side.png")
    fig_accuracy_curves(RESULTS, "fig2_accuracy_vs_eps.png")
    fig_perceptibility(model_a, first3, RESULTS, "fig3_perceptibility.png")
    eps_fm = next(
        e
        for e in [0.1, 0.15, 0.2, 0.25, 0.3]
        if predict(model_a, fgsm(model_a, X_test[first3 : first3 + 1], Y_test[first3 : first3 + 1], e))[
            0
        ].item()
        != 3
    )
    RESULTS["feature_map_eps"] = eps_fm
    fig_feature_maps(
        model_a,
        X_test[first3 : first3 + 1],
        fgsm(model_a, X_test[first3 : first3 + 1], Y_test[first3 : first3 + 1], eps_fm),
        Y_test[first3 : first3 + 1],
        "fig4_feature_maps.png",
    )
    fig_amplification(RESULTS, "fig5_amplification.png")
    fig_gradcam(model_a, picks[:4], 0.15, "fig6_gradcam.png")
    fig_confusion_attack(
        RESULTS["confusion"]["fgsm0.2"], RESULTS["confusion"]["pgd0.1"], conf, "fig7_confusion_confidence.png"
    )
    fig_targeted([RESULTS["targeted"]["0.1"], RESULTS["targeted"]["0.2"]], [0.1, 0.2], "fig8_targeted.png")
    fig_min_eps(RESULTS, "fig9_min_eps.png")
    fig_landscape(model_a, first3, "fig10_landscape.png", RESULTS)
    fig_dynamics(RESULTS, "fig11_dynamics.png")
    fig_universal(model_a, deltas, [0.1, 0.2, 0.3], "fig12_universal.png", RESULTS)
    fig_at_training(RESULTS["models"]["model_a_at"]["history"], "fig13_at_training.png")
    RESULTS["picks"] = picks
    save_results()
    print("done")
