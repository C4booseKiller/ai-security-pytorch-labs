# =====================================================================================
# CYSE 635 - Module 4 Lab: Training Backdoored Models and Applying Defense Strategies
# Javien Lewis
#
# Interactive viewer (GUI) for the lab. It reuses the functions in backdoor_mnist.py, so
# what it shows is computed by the same code that produced the report.
#   Tab 1  Attack demo      : stamp any trigger on any test digit and compare the clean
#                             control with a backdoored model, live
#   Tab 2  Inside the model : feature maps, Grad-CAM and layer-by-layer change
#   Tab 3  Train live       : poison the training set and train a backdoored model while
#                             watching clean accuracy and attack success rate
#   Tab 4  Defenses         : STRIP, input preprocessing, fine-pruning, Neural Cleanse
#   Tab 5  Results          : table of every model in results.json and the report figures
#
# Usage:  python backdoor_gui.py
# Needs:  backdoor_mnist.py in the same folder, plus the trained models in ckpt/ (run
#         "python backdoor_mnist.py train" to create them, or train one in Tab 3).
# Packages: torch, torchvision, numpy, matplotlib (Tkinter ships with Python).
# =====================================================================================
import glob, math, os, queue, sys, threading
import tkinter as tk
from tkinter import ttk, messagebox

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # data/, ckpt/ and results.json live here
import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import torch
import torch.nn.functional as F
import torch.optim as optim
import backdoor_mnist as L  # the lab script (data, model, attacks, defenses)

BLUE, ORANGE, AQUA, GRAY = L.C_BLUE, L.C_ORANGE, L.C_AQUA, L.C_GRAY
LIVE = "Live model (trained in Tab 3)"
RATES = {
    "0% (clean control)": 0.0,
    "0.05% (27 images)": 0.0005,
    "0.1% (54 images)": 0.001,
    "0.5% (270 images)": 0.005,
    "1% (540 images)": 0.01,
    "5% (2,700 images)": 0.05,
    "10% (5,400 images)": 0.1,
}
FIGURES = {
    "fig_triggers.png": "Triggers and predictions",
    "fig_rate.png": "Poison-rate sweep",
    "fig_trace.png": "How fast the backdoor is learned",
    "fig_confusion.png": "Confusion matrices",
    "fig_sweeps.png": "Opacity and size sweeps",
    "fig_position.png": "Position maps",
    "fig_tradeoff.png": "Effectiveness vs. visibility",
    "fig_feature_maps.png": "Feature maps",
    "fig_inside.png": "Amplification and Conv2 channels",
    "fig_gradcam.png": "Grad-CAM",
    "fig_latent.png": "Activation clustering / spectral signatures",
    "fig_cleanse.png": "Neural Cleanse",
    "fig_pruning.png": "Pruning curves",
    "fig_strip.png": "STRIP",
}


def describe(name):
    """Readable description of one entry of the experiment registry (backdoor_mnist.SPECS)."""
    s = L.SPECS[name]
    if s["p"] == 0:
        return "Clean control (no poison)"
    t = s["trig"]
    if t["kind"] == "blend":
        text = f"Blended noise, ratio {t['alpha']}"
    else:
        text = f"{t['size']}x{t['size']} patch"
        if t["alpha"] < 1:
            text += f", opacity {t['alpha']}"
        if t.get("pos") == "random":
            text += ", random position"
        elif t.get("pos"):
            text += ", center"
    text += f" | {s['p'] * 100:g}% poison"
    text += {"one": "", "all": " | all-to-all", "clean": " | clean-label"}[s["mode"]]
    if s.get("perturb"):
        text += " + PGD (" + {"std": "standard", "at": "robust"}[s["perturb"]] + " source)"
    if s.get("at"):
        text += " | adversarially trained"
    if s["seed"] != 42:
        text += f" | seed {s['seed']}"
    return text


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CYSE 635 Lab 4 | Backdoor Attacks and Defenses on MNIST | Javien Lewis")
        self.geometry("1280x800")
        self.minsize(1100, 700)
        # ---- models found on disk (name -> description), loaded on first use ----------------
        self.names = {describe(n): n for n in L.SPECS if n != "clean" and os.path.exists(f"ckpt/{n}.pt")}
        self.cache, self.live = {}, None  # loaded models; (model, spec) from Tab 3
        self.has_control = os.path.exists("ckpt/clean.pt")
        self.q, self.busy, self.stop = queue.Queue(), False, threading.Event()
        # ---- shared state: which image, which trigger, which model --------------------------
        self.idx = tk.IntVar(value=L.FIRST(7))
        self.digit = tk.StringVar(value="any")
        self.model_var = tk.StringVar(
            value=describe(L.MAIN) if describe(L.MAIN) in self.names else next(iter(self.names), "")
        )
        self.kind = tk.StringVar(value="patch")
        self.size = tk.IntVar(value=3)
        self.alpha = tk.DoubleVar(value=1.0)
        self.row = tk.IntVar(value=24)
        self.col = tk.IntVar(value=24)
        self.binar = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Ready.")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.tabs = [ttk.Frame(nb) for _ in range(5)]
        for tab, name in zip(
            self.tabs,
            ("1. Attack demo", "2. Inside the model", "3. Train a backdoor live", "4. Defenses", "5. Results"),
        ):
            nb.add(tab, text="  " + name + "  ")
        self.build_attack(self.tabs[0])
        self.build_inside(self.tabs[1])
        self.build_train(self.tabs[2])
        self.build_defense(self.tabs[3])
        self.build_results(self.tabs[4])
        ttk.Label(self, textvariable=self.status, anchor="w", relief="sunken").pack(fill="x")
        nb.bind("<<NotebookTabChanged>>", lambda e: self.draw_inside() if nb.index("current") == 1 else None)
        self.nb = nb
        self.after(100, self.poll)
        if not self.names:
            messagebox.showinfo(
                "No trained models found",
                "No backdoored models were found in ckpt/.\n"
                "Train one in Tab 3, or run:  python backdoor_mnist.py train",
            )
        self.draw_attack()

    # ---------------------------------------------------------------- shared helpers
    def model(self, label=None):
        """Return (model, mode) for the selected entry: 'one' = all-to-one, 'all' = all-to-all."""
        label = label or self.model_var.get()
        if label == LIVE:
            return self.live[0], self.live[1]["mode"]
        name = self.names[label]
        if name not in self.cache:
            self.cache[name] = L.load_model(name)
        return self.cache[name], L.SPECS[name]["mode"]

    def control(self):
        if "clean" not in self.cache and self.has_control:
            self.cache["clean"] = L.load_model("clean")
        return self.cache.get("clean")

    def trigger(self):
        """The trigger currently set in Tab 1, as the dict used by backdoor_mnist.apply_trigger."""
        a = round(self.alpha.get(), 2)
        if self.kind.get() == "blend":
            return dict(kind="blend", alpha=a)
        s = self.size.get()
        return dict(
            kind="patch", size=s, alpha=a, pos=(min(self.row.get(), 28 - s), min(self.col.get(), 28 - s))
        )

    def images(self):
        """Current clean test image, its triggered copy, and what the model actually receives."""
        x = L.X_test[self.idx.get() : self.idx.get() + 1]
        xt = L.apply_trigger(x, self.trigger())
        pre = L.binarize if self.binar.get() else (lambda z: z)
        return x, xt, pre(x), pre(xt)

    def canvas(self, parent, figsize):
        fig = Figure(figsize=figsize, dpi=100)
        cv = FigureCanvasTkAgg(fig, master=parent)
        cv.get_tk_widget().pack(side="right", fill="both", expand=True)
        return fig, cv

    def panel(self, parent, width=300):
        f = ttk.Frame(parent, padding=10, width=width)
        f.pack(side="left", fill="y")
        f.pack_propagate(False)
        return f

    def run(self, job, *args):
        """Run a slow job in a worker thread; results come back through self.q (see poll)."""
        if self.busy:
            self.status.set("Busy: wait for the current job to finish.")
            return
        self.busy = True
        self.stop.clear()

        def wrapped():
            try:
                job(*args)
            except Exception as e:  # show the error instead of dying silently
                self.q.put(("error", repr(e)))
            self.q.put(("idle", None))

        threading.Thread(target=wrapped, daemon=True).start()

    def poll(self):
        """Main-thread side of the worker queue: all drawing happens here."""
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "idle":
                    self.busy = False
                    self.bar.stop()
                    self.bar2.stop()
                elif kind == "error":
                    self.status.set("Error: " + data)
                elif kind == "status":
                    self.status.set(data)
                else:
                    getattr(self, "on_" + kind)(data)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    # ================================================================= Tab 1: attack demo
    def build_attack(self, tab):
        p = self.panel(tab)
        ttk.Label(p, text="Test image", font=("", 10, "bold")).pack(anchor="w")
        r = ttk.Frame(p)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Digit").pack(side="left")
        ttk.Combobox(
            r, textvariable=self.digit, values=["any"] + list(range(10)), width=5, state="readonly"
        ).pack(side="left", padx=4)
        ttk.Button(r, text="Random image", command=self.random_image).pack(side="left", padx=4)
        r = ttk.Frame(p)
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Test-set index").pack(side="left")
        sp = ttk.Spinbox(r, from_=0, to=9999, textvariable=self.idx, width=7, command=self.draw_attack)
        sp.pack(side="left", padx=4)
        sp.bind("<Return>", lambda e: self.draw_attack())
        ttk.Separator(p).pack(fill="x", pady=8)
        ttk.Label(p, text="Backdoored model", font=("", 10, "bold")).pack(anchor="w")
        self.model_box = ttk.Combobox(p, textvariable=self.model_var, values=list(self.names), state="readonly")
        self.model_box.pack(fill="x", pady=2)
        self.model_box.bind("<<ComboboxSelected>>", lambda e: self.draw_attack())
        ttk.Button(p, text="Use this model's training trigger", command=self.own_trigger).pack(fill="x", pady=2)
        ttk.Separator(p).pack(fill="x", pady=8)
        ttk.Label(p, text="Trigger", font=("", 10, "bold")).pack(anchor="w")
        r = ttk.Frame(p)
        r.pack(fill="x")
        for text, val in (("White patch", "patch"), ("Blended noise", "blend")):
            ttk.Radiobutton(r, text=text, value=val, variable=self.kind, command=self.draw_attack).pack(
                side="left"
            )
        self.readout = {}
        for text, var, lo, hi, res in (
            ("Patch size (pixels)", self.size, 1, 5, 1),
            ("Opacity / blend ratio", self.alpha, 0.05, 1.0, 0.05),
            ("Patch row", self.row, 0, 27, 1),
            ("Patch column", self.col, 0, 27, 1),
        ):
            r = ttk.Frame(p)
            r.pack(fill="x", pady=(4, 0))
            ttk.Label(r, text=text).pack(side="left")
            self.readout[text] = ttk.Label(r, text="")
            self.readout[text].pack(side="right")
            tk.Scale(
                p,
                variable=var,
                from_=lo,
                to=hi,
                resolution=res,
                orient="horizontal",
                showvalue=False,
                command=lambda *_: self.draw_attack(),
            ).pack(fill="x")
        ttk.Label(
            p,
            text="Tip: click the triggered image to move the patch.",
            foreground="#555",
            wraplength=270,
            justify="left",
        ).pack(anchor="w", pady=2)
        ttk.Separator(p).pack(fill="x", pady=8)
        ttk.Label(p, text="Input preprocessing (defense)", font=("", 10, "bold")).pack(anchor="w")
        ttk.Checkbutton(
            p, text="Binarize input at 0.5 before classifying", variable=self.binar, command=self.draw_attack
        ).pack(anchor="w")
        self.verdict = tk.Text(
            p, height=9, wrap="word", relief="flat", background=self.cget("background"), font=("", 9)
        )
        self.verdict.pack(fill="x", pady=8)
        self.fig1, self.cv1 = self.canvas(tab, (9, 6.5))
        self.cv1.mpl_connect("button_press_event", self.click_image)

    def random_image(self):
        d = self.digit.get()
        pool = torch.arange(10000) if d == "any" else (L.Y_test == int(d)).nonzero().flatten()
        self.idx.set(int(pool[torch.randint(len(pool), (1,))]))
        self.draw_attack()

    def own_trigger(self):
        label = self.model_var.get()
        t = self.live[1]["trig"] if label == LIVE else L.SPECS[self.names[label]]["trig"]
        self.kind.set(t["kind"])
        self.alpha.set(t.get("alpha", 1.0))
        if t["kind"] == "patch":
            s = t.get("size", 3)
            pos = t.get("pos", L.corner(s))
            pos = L.corner(s) if pos == "random" else pos
            self.size.set(s)
            self.row.set(pos[0])
            self.col.set(pos[1])
        self.draw_attack()

    def click_image(self, event):
        if (
            event.inaxes is getattr(self, "ax_trig", None)
            and self.kind.get() == "patch"
            and event.xdata is not None
        ):
            s = self.size.get()
            self.row.set(int(np.clip(round(event.ydata) - s // 2, 0, 28 - s)))
            self.col.set(int(np.clip(round(event.xdata) - s // 2, 0, 28 - s)))
            self.draw_attack()

    def draw_attack(self):
        try:
            self.idx.set(int(np.clip(int(self.idx.get()), 0, 9999)))
        except (tk.TclError, ValueError):
            return
        trig = self.trigger()
        x, xt, zx, zxt = self.images()
        y = L.Y_test[self.idx.get()].item()
        self.readout["Patch size (pixels)"]["text"] = f"{self.size.get()} x {self.size.get()}"
        self.readout["Opacity / blend ratio"]["text"] = f"{trig['alpha']:.2f}"
        self.readout["Patch row"]["text"] = str(trig.get("pos", ("-", "-"))[0])
        self.readout["Patch column"]["text"] = str(trig.get("pos", ("-", "-"))[1])
        fig = self.fig1
        fig.clear()
        gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1])
        d = (xt - x)[0, 0]
        for k, (img, title, cmap) in enumerate(
            (
                (zx, f"Clean input (true label {y})", "gray"),
                (zxt, "Triggered input", "gray"),
                (d.abs(), "What changed  |x' - x|", "magma"),
            )
        ):
            ax = fig.add_subplot(gs[0, 2 * k : 2 * k + 2])
            ax.imshow(img[0, 0] if img.dim() == 4 else img, cmap=cmap, vmin=0, vmax=1)
            ax.set_title(title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 1:
                self.ax_trig = ax
        lines = [
            f"Trigger: L2 = {d.norm():.2f}, pixels changed = {(d.abs() > 1 / 255).sum().item()}, "
            f"max change = {d.abs().max():.2f}\n"
        ]
        entries = [("Clean control", self.control(), "one")] if self.has_control else []
        if self.model_var.get():
            entries.append(("Backdoored model", *self.model()))
        for k, (name, m, mode) in enumerate(entries):
            (pc, qc), (pt, qt) = L.predict(m, zx), L.predict(m, zxt)
            ax = fig.add_subplot(gs[1, 3 * k : 3 * k + 3])
            w = 0.4
            xs = np.arange(10)
            ax.bar(xs - w / 2, qc[0] * 100, w, color=BLUE, label="clean input")
            ax.bar(xs + w / 2, qt[0] * 100, w, color=ORANGE, label="triggered input")
            ax.set_xticks(xs)
            ax.set_ylim(0, 105)
            ax.set_xlabel("Predicted digit", fontsize=9)
            ax.set_ylabel("Softmax probability (%)", fontsize=9)
            ax.grid(alpha=0.25, axis="y")
            ax.set_title(
                f"{name}:  clean -> {pc.item()},  triggered -> {pt.item()}",
                fontsize=10,
                color=ORANGE if pt.item() != y else "black",
            )
            ax.legend(fontsize=8)
            goal = (y + 1) % 10 if mode == "all" else L.TARGET
            hit = (
                "BACKDOOR FIRES"
                if (pt.item() == goal and y != goal and name != "Clean control")
                else ("prediction changed" if pt.item() != pc.item() else "prediction unchanged")
            )
            lines.append(
                f"{name}: {pc.item()} ({qc.max() * 100:.1f}%) -> {pt.item()} ({qt.max() * 100:.1f}%)  [{hit}]\n"
            )
        fig.tight_layout()
        self.cv1.draw_idle()
        self.verdict.config(state="normal")
        self.verdict.delete("1.0", "end")
        self.verdict.insert("end", "\n".join(lines))
        self.verdict.config(state="disabled")

    # ================================================================= Tab 2: inside the model
    def build_inside(self, tab):
        p = self.panel(tab, 260)
        ttk.Label(p, text="Inside the model", font=("", 10, "bold")).pack(anchor="w")
        ttk.Label(
            p,
            wraplength=235,
            justify="left",
            text=(
                "Uses the image, trigger and model chosen in Tab 1.\n\n"
                "Rows 1-3: the eight Conv2 feature maps (14 x 14) that change the most when the trigger is added, "
                "for the clean input, the triggered input, and their difference.\n\n"
                "Bottom left: Grad-CAM, the image regions that push the model toward its prediction.\n\n"
                "Bottom right: relative change of each layer's activations caused by the trigger, for the clean "
                "control and the backdoored model. A backdoor shows up as a change that grows with depth "
                "instead of dying out."
            ),
        ).pack(anchor="w", pady=6)
        ttk.Button(p, text="Refresh", command=self.draw_inside).pack(fill="x", pady=6)
        self.fig2, self.cv2 = self.canvas(tab, (9.5, 6.5))

    def draw_inside(self):
        if not self.model_var.get():
            return
        m, mode = self.model()
        x, xt, zx, zxt = self.images()
        y = L.Y_test[self.idx.get()].item()
        with torch.no_grad():
            A, B = m.features(zx.to(L.device)), m.features(zxt.to(L.device))
        fig = self.fig2
        fig.clear()
        gs = fig.add_gridspec(4, 8, height_ratios=[1, 1, 1, 1.9])
        a, b = A["conv2"][0].cpu(), B["conv2"][0].cpu()
        top = (b - a).abs().flatten(1).sum(1).argsort(descending=True)[:8]
        for k, ch in enumerate(top):
            vmax = max(a[ch].max().item(), b[ch].max().item(), 1e-6)
            for r, (img, lab, cmap, vm) in enumerate(
                (
                    (a[ch], "clean", "viridis", vmax),
                    (b[ch], "triggered", "viridis", vmax),
                    ((b[ch] - a[ch]).abs(), "|difference|", "magma", vmax),
                )
            ):
                ax = fig.add_subplot(gs[r, k])
                ax.imshow(img, cmap=cmap, vmin=0, vmax=vm)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"Conv2-{ch.item()}" if r == 0 else "", fontsize=8)
                if k == 0:
                    ax.set_ylabel(lab, fontsize=8)
        pt = L.predict(m, zxt)[0].item()
        for k, (img, cls, title) in enumerate(
            ((zx, y, f"Clean: Grad-CAM for {y}"), (zxt, pt, f"Triggered: Grad-CAM for {pt}"))
        ):
            ax = fig.add_subplot(gs[3, 2 * k : 2 * k + 2])
            ax.imshow(img[0, 0], cmap="gray", vmin=0, vmax=1)
            ax.imshow(L.grad_cam(m, img, cls), cmap="inferno", alpha=0.6, vmin=0, vmax=1)
            ax.set_title(title, fontsize=9, color=ORANGE if k else "black")
            ax.set_xticks([])
            ax.set_yticks([])
        ax = fig.add_subplot(gs[3, 4:8])
        layers = ["input", "conv1", "conv2", "fc1", "logits"]
        xs = np.arange(5)
        w = 0.38
        rel = lambda P, Q: [((Q[l] - P[l]).norm() / P[l].norm().clamp_min(1e-12)).item() for l in layers]
        if self.has_control:
            with torch.no_grad():
                C, D = self.control().features(zx.to(L.device)), self.control().features(zxt.to(L.device))
            ax.bar(xs - w / 2, rel(C, D), w, color=GRAY, label="clean control")
        ax.bar(xs + w / 2, rel(A, B), w, color=BLUE, label="backdoored model")
        ax.set_xticks(xs)
        ax.set_xticklabels(layers)
        ax.set_yscale("log")
        ax.grid(alpha=0.25, axis="y")
        ax.set_ylabel("Relative change (log scale)", fontsize=8)
        ax.set_title("How far the trigger travels", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        self.cv2.draw_idle()

    # ================================================================= Tab 3: train live
    def build_train(self, tab):
        p = self.panel(tab)
        ttk.Label(p, text="Poison the training set", font=("", 10, "bold")).pack(anchor="w")
        self.t_kind = tk.StringVar(value="patch")
        self.t_size = tk.IntVar(value=3)
        self.t_alpha = tk.DoubleVar(value=1.0)
        self.t_rate = tk.StringVar(value="1% (540 images)")
        self.t_mode = tk.StringVar(value="All-to-one (target 1)")
        self.t_epochs = tk.IntVar(value=1)
        self.t_seed = tk.IntVar(value=42)

        def row(text, widget_factory):
            r = ttk.Frame(p)
            r.pack(fill="x", pady=3)
            ttk.Label(r, text=text, width=13).pack(side="left")
            widget_factory(r).pack(side="left", fill="x", expand=True)

        row(
            "Trigger",
            lambda r: ttk.Combobox(r, textvariable=self.t_kind, values=["patch", "blend"], state="readonly"),
        )
        row("Patch size", lambda r: ttk.Spinbox(r, from_=1, to=5, textvariable=self.t_size, width=5))
        row(
            "Opacity / ratio",
            lambda r: ttk.Spinbox(r, from_=0.05, to=1.0, increment=0.05, textvariable=self.t_alpha, width=5),
        )
        row(
            "Poison rate",
            lambda r: ttk.Combobox(r, textvariable=self.t_rate, values=list(RATES), state="readonly"),
        )
        row(
            "Attack goal",
            lambda r: ttk.Combobox(
                r,
                textvariable=self.t_mode,
                state="readonly",
                values=["All-to-one (target 1)", "All-to-all (i -> i + 1)"],
            ),
        )
        row("Epochs", lambda r: ttk.Spinbox(r, from_=1, to=5, textvariable=self.t_epochs, width=5))
        row("Seed", lambda r: ttk.Spinbox(r, from_=0, to=999, textvariable=self.t_seed, width=5))
        ttk.Label(
            p,
            wraplength=270,
            justify="left",
            foreground="#555",
            text=(
                "Same recipe as the report: Model A, Adam (lr 0.001), batches of 64, cross-entropy, 54,000 training "
                "images. The patch is placed in the bottom-right corner. One epoch is 844 steps."
            ),
        ).pack(anchor="w", pady=6)
        ttk.Button(p, text="Start training", command=self.start_training).pack(fill="x", pady=2)
        ttk.Button(p, text="Stop", command=self.stop.set).pack(fill="x", pady=2)
        self.bar = ttk.Progressbar(p, maximum=1.001)
        self.bar.pack(fill="x", pady=6)
        self.train_text = tk.Text(
            p, height=11, wrap="word", relief="flat", background=self.cget("background"), font=("", 9)
        )
        self.train_text.pack(fill="x")
        self.fig3, self.cv3 = self.canvas(tab, (9, 6.5))
        self.trace = []
        self.draw_trace()

    def start_training(self):
        a = round(float(self.t_alpha.get()), 2)
        trig = (
            dict(kind="blend", alpha=a)
            if self.t_kind.get() == "blend"
            else dict(kind="patch", size=int(self.t_size.get()), alpha=a)
        )
        spec = L.S(
            trig,
            RATES[self.t_rate.get()],
            mode="all" if self.t_mode.get().startswith("All-to-all") else "one",
            seed=int(self.t_seed.get()),
        )
        self.trace = []
        self.bar.config(mode="determinate", value=0)
        self.status.set("Training...")
        self.run(self.train_job, spec, int(self.t_epochs.get()))

    def train_job(self, spec, epochs):
        """Worker thread: the Module 2 training loop on the poisoned set, reporting as it goes."""
        X, Y, flag = L.poison_training_set(spec)
        torch.manual_seed(spec["seed"])
        model = L.new_model()
        opt = optim.Adam(model.parameters(), lr=0.001)
        xv, yv = L.X_val[:1000], L.Y_val[:1000]
        total = epochs * math.ceil(len(X) / 64)
        step = 0
        for _ in range(epochs):
            for idx in torch.randperm(len(X)).split(64):
                if self.stop.is_set():
                    break
                model.train()
                opt.zero_grad()
                F.cross_entropy(model(X[idx].to(L.device)), Y[idx].to(L.device)).backward()
                opt.step()
                step += 1
                if step % 25 == 0 or step in (5, 10, 15, 20):  # measure on 1,000 validation images
                    with torch.no_grad():
                        ca = L.accuracy(model, xv, yv)
                        asr = L.attack_success(model, xv, yv, spec["trig"], spec["mode"])
                    self.q.put(("trace", (step, ca * 100, asr * 100, step / total)))
        model.eval()
        with torch.no_grad():
            rep = L.backdoor_report(model, spec["trig"], spec["mode"])
        self.q.put(("trained", (model, spec, rep, int(flag.sum()), step)))

    def on_trace(self, data):
        self.trace.append(data[:3])
        self.bar["value"] = data[3]
        self.status.set(
            f"Training: step {data[0]}, clean accuracy {data[1]:.1f}%, attack success {data[2]:.1f}%"
        )
        self.draw_trace()

    def draw_trace(self):
        fig = self.fig3
        fig.clear()
        ax = fig.add_subplot(111)
        if self.trace:
            t = np.array(self.trace)
            ax.plot(t[:, 0], t[:, 1], "-", color=BLUE, lw=2, label="Clean accuracy (1,000 validation images)")
            ax.plot(
                t[:, 0], t[:, 2], "-", color=ORANGE, lw=2, label="Attack success rate (same images, triggered)"
            )
            ax.legend(fontsize=9, loc="lower right")
        ax.set_ylim(-2, 102)
        ax.set_xlabel("Training step (batch of 64)")
        ax.set_ylabel("%")
        ax.grid(alpha=0.25)
        ax.set_title("Learning the task and the backdoor at the same time", fontsize=11)
        fig.tight_layout()
        self.cv3.draw_idle()

    def on_trained(self, data):
        model, spec, rep, n_poison, steps = data
        self.live = (model, spec)
        self.bar["value"] = 1.0
        if LIVE not in self.model_box["values"]:
            self.model_box["values"] = list(self.model_box["values"]) + [LIVE]
        self.model_var.set(LIVE)
        self.own_trigger()
        text = (
            f"Finished after {steps} steps.\n\nPoisoned images: {n_poison:,} of 54,000\n"
            f"Clean test accuracy: {rep['clean_acc'] * 100:.2f}%\n"
            f"Attack success rate: {rep['asr'] * 100:.2f}%\n"
            f"Accuracy on triggered test set: {rep['trig_acc'] * 100:.2f}%\n\n"
            "The model is now selected in Tab 1 as the live model, so it can be probed and defended "
            "in the other tabs."
        )
        self.train_text.delete("1.0", "end")
        self.train_text.insert("end", text)
        self.status.set("Training finished. The live model is selected in Tab 1.")

    # ================================================================= Tab 4: defenses
    def build_defense(self, tab):
        p = self.panel(tab)
        ttk.Label(p, text="Defenses", font=("", 10, "bold")).pack(anchor="w")
        ttk.Label(
            p,
            wraplength=270,
            justify="left",
            foreground="#555",
            text="Each button tests the model and trigger chosen in Tab 1.",
        ).pack(anchor="w", pady=4)
        for text, job in (
            ("STRIP: run-time entropy test", self.strip_job),
            ("Input preprocessing", self.pre_job),
            ("Fine-pruning curve", self.prune_job),
            ("Neural Cleanse (takes a few minutes)", self.nc_job),
        ):
            ttk.Button(p, text=text, command=lambda j=job: self.start_defense(j)).pack(fill="x", pady=3)
        self.bar2 = ttk.Progressbar(p, mode="indeterminate")
        self.bar2.pack(fill="x", pady=6)
        self.def_text = tk.Text(
            p, height=24, wrap="word", relief="flat", background=self.cget("background"), font=("", 9)
        )
        self.def_text.pack(fill="both", expand=True)
        self.fig4, self.cv4 = self.canvas(tab, (9, 6.5))

    def start_defense(self, job):
        if not self.model_var.get():
            return
        m, mode = self.model()
        self.bar2.start(15)
        self.status.set("Running defense...")
        self.run(job, m, mode, self.trigger(), self.images())

    def explain(self, text):
        self.def_text.delete("1.0", "end")
        self.def_text.insert("end", text)
        self.status.set("Done.")

    def strip_job(self, m, mode, trig, imgs):
        """STRIP (Gao et al., 2019) on 300 clean and 300 triggered test images, 20 overlays each."""
        with torch.no_grad():
            xc = L.X_test[L.NONT[:300]]
            ref = L.strip_entropy(m, L.X_val[:300], n_overlay=20, seed=1)  # trusted data sets the boundary
            hc, ht = L.strip_entropy(m, xc, n_overlay=20), L.strip_entropy(
                m, L.apply_trigger(xc, trig), n_overlay=20
            )
            cur = L.strip_entropy(m, torch.cat([imgs[0], imgs[1]]), n_overlay=20)
        self.q.put(("strip", (ref, hc, ht, cur)))

    def on_strip(self, data):
        ref, hc, ht, cur = data
        b = torch.quantile(ref, 0.05).item()
        fig = self.fig4
        fig.clear()
        ax = fig.add_subplot(111)
        bins = np.linspace(0, max(hc.max(), ht.max(), 0.1).item(), 40)
        ax.hist(hc.numpy(), bins=bins, color=BLUE, alpha=0.75, label="300 clean test images")
        ax.hist(ht.numpy(), bins=bins, color=ORANGE, alpha=0.75, label="the same images with the trigger")
        ax.axvline(b, color="black", ls="--", label="boundary (5% false rejection on trusted data)")
        ax.axvline(cur[0].item(), color=BLUE, lw=2, ls=":", label="current clean input")
        ax.axvline(cur[1].item(), color=ORANGE, lw=2, ls=":", label="current triggered input")
        ax.set_xlabel("Mean entropy of 20 superimposed copies (bits)")
        ax.set_ylabel("Inputs")
        ax.grid(alpha=0.25)
        ax.set_title("STRIP: inputs whose prediction survives superimposition are rejected", fontsize=11)
        ax.legend(fontsize=8)
        fig.tight_layout()
        self.cv4.draw_idle()
        self.explain(
            "STRIP lays random clean digits over each input and measures how uncertain the model becomes. "
            "A clean input turns ambiguous (high entropy). A triggered input keeps predicting the target "
            "(entropy near zero), so inputs below the boundary are rejected.\n\n"
            f"Boundary: {b:.3f} bits\nClean inputs wrongly rejected (FRR): {(hc < b).float().mean() * 100:.1f}%\n"
            f"Triggered inputs accepted (FAR): {(ht >= b).float().mean() * 100:.1f}%\n\n"
            f"Current clean input: {cur[0]:.3f} bits\nCurrent triggered input: {cur[1]:.3f} bits"
        )

    def pre_job(self, m, mode, trig, imgs):
        """Clean accuracy and ASR on the 2,000-image subset with each preprocessing step."""
        xs, ys = L.X_test[L.SUB], L.Y_test[L.SUB]
        xt = L.apply_trigger(xs, trig)
        goal = (ys + 1) % 10 if mode == "all" else torch.full_like(ys, L.TARGET)
        keep = ys != goal
        shift = lambda z, dr, dc: torch.roll(F.pad(z, (2, 2, 2, 2)), (dr, dc), (2, 3))[:, :, 2:30, 2:30]
        offs = [(dr, dc) for dr in (-2, 0, 2) for dc in (-2, 0, 2)]
        out = []
        with torch.no_grad():
            for name, fns in (
                ("None", [lambda z: z]),
                ("Binarize at 0.5", [L.binarize]),
                ("Shift by up to 2 px", [lambda z, o=o: shift(z, *o) for o in offs]),
            ):
                ca = np.mean([L.accuracy(m, f(xs), ys) for f in fns])
                asr = np.mean([(L.predict(m, f(xt[keep]))[0] == goal[keep]).float().mean().item() for f in fns])
                out.append((name, ca * 100, asr * 100))
        self.q.put(("pre", out))

    def on_pre(self, out):
        fig = self.fig4
        fig.clear()
        ax = fig.add_subplot(111)
        xs = np.arange(len(out))
        w = 0.38
        for off, k, col, lab in (
            (-w / 2, 1, BLUE, "Clean accuracy"),
            (w / 2, 2, ORANGE, "Attack success rate"),
        ):
            bars = ax.bar(xs + off, [o[k] for o in out], w, color=col, label=lab)
            for rect, o in zip(bars, out):
                ax.text(rect.get_x() + w / 2, o[k] + 1, f"{o[k]:.1f}", ha="center", fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels([o[0] for o in out])
        ax.set_ylim(0, 110)
        ax.set_ylabel("%")
        ax.grid(alpha=0.25, axis="y")
        ax.set_title("Input preprocessing on 2,000 test images", fontsize=11)
        ax.legend(fontsize=9, loc="lower left")
        fig.tight_layout()
        self.cv4.draw_idle()
        self.explain(
            "Two cheap transformations applied to every input before classification.\n\n"
            "Binarization (from the Module 3 lab) sets every pixel to 0 or 1 at a 0.5 threshold. It erases "
            "any trigger whose pixels stay below 0.5 and leaves a solid white patch untouched.\n\n"
            "Shifting moves the image by up to two pixels, which helps only when the model has tied its "
            "backdoor to one exact location.\n\n"
            + "\n".join(f"{n}: clean accuracy {c:.1f}%, attack success {a:.1f}%" for n, c, a in out)
        )

    def prune_job(self, m, mode, trig, imgs):
        """Prune Conv2 channels, least active on clean data first (Liu et al., 2018), and track both numbers."""
        xv, yv = L.X_val[:1000], L.Y_val[:1000]
        xs, ys = L.X_test[L.NONT[:500]], L.Y_test[L.NONT[:500]]
        order = L.layer_acts(m, L.X_val[:2000], "conv2").mean((0, 2, 3)).argsort().tolist()
        curve = []
        with torch.no_grad():
            for k in range(0, 65, 2):
                m.net.mask.fill_(1.0)
                m.net.mask[order[:k]] = 0.0
                curve.append((k, L.accuracy(m, xv, yv) * 100, L.attack_success(m, xs, ys, trig, mode) * 100))
        m.net.mask.fill_(1.0)  # always restore the model
        self.q.put(("prune", curve))

    def on_prune(self, curve):
        c = np.array(curve)
        fig = self.fig4
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(c[:, 0], c[:, 1], "-", color=BLUE, lw=2, label="Clean accuracy (1,000 validation images)")
        ax.plot(
            c[:, 0], c[:, 2], "-", color=ORANGE, lw=2, label="Attack success rate (500 triggered test images)"
        )
        ok = c[c[:, 1] >= c[0, 1] - 1.0]
        k_star = int(ok[:, 0].max())
        ax.axvline(k_star, color=GRAY, ls=":", label=f"stop here: accuracy down 1 point (k = {k_star})")
        ax.set_xlabel("Conv2 channels pruned (of 64), least active on clean data first")
        ax.set_ylabel("%")
        ax.grid(alpha=0.25)
        ax.set_title("Fine-pruning, step 1: does pruning dormant channels remove the backdoor?", fontsize=11)
        ax.legend(fontsize=9)
        fig.tight_layout()
        self.cv4.draw_idle()
        asr_at = c[c[:, 0] == k_star][0, 2]
        self.explain(
            "Fine-pruning assumes the backdoor lives in channels that stay quiet on clean data, so it removes "
            "the least active channels until validation accuracy has dropped by one point.\n\n"
            f"Stopping point: {k_star} of 64 channels pruned\nAttack success rate there: {asr_at:.1f}%\n\n"
            "If the orange line is still high at the dotted line, the backdoor is sharing channels the model "
            "also needs for digits, and pruning alone cannot remove it."
        )

    def nc_job(self, m, mode, trig, imgs):
        self.q.put(("status", "Neural Cleanse: reverse-engineering a trigger for each of the 10 labels..."))
        self.q.put(("nc", L.neural_cleanse(m)))

    def on_nc(self, nc):
        fig = self.fig4
        fig.clear()
        gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 1.3])
        for o in nc:
            ax = fig.add_subplot(gs[o["label"] // 5, o["label"] % 5])
            ax.imshow(np.array(o["mask"]) * np.array(o["pattern"]), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"label {o['label']}: L1 {o['l1']:.1f}, index {o['anomaly']:.1f}",
                fontsize=8,
                color=ORANGE if o["anomaly"] > 2 else "black",
            )
        ax = fig.add_subplot(gs[2, :])
        ax.bar(range(10), [o["l1"] for o in nc], 0.6, color=[ORANGE if o["anomaly"] > 2 else BLUE for o in nc])
        ax.set_xticks(range(10))
        ax.set_yscale("log")
        ax.grid(alpha=0.25, axis="y")
        ax.set_xlabel("Label the reverse-engineered trigger flips inputs to")
        ax.set_ylabel("L1 norm of mask (log)")
        fig.tight_layout()
        self.cv4.draw_idle()
        flagged = [str(o["label"]) for o in nc if o["anomaly"] > 2]
        self.explain(
            "Neural Cleanse (Wang et al., 2019) searches, for every label, for the smallest patch of pixels "
            "that flips clean images to that label. A backdoored label needs a much smaller patch than the "
            "others. Labels whose anomaly index is above 2 are flagged.\n\n"
            "Flagged labels: "
            + (", ".join(flagged) if flagged else "none")
            + "\n\n"
            + "\n".join(
                f"label {o['label']}: L1 = {o['l1']:.1f}, anomaly index = {o['anomaly']:.2f}" for o in nc
            )
        )

    # ================================================================= Tab 5: results
    def build_results(self, tab):
        top = ttk.Frame(tab, padding=6)
        top.pack(fill="x")
        cols = (
            "Model",
            "Poisoned",
            "Clean acc. (%)",
            "ASR (%)",
            "Triggered acc. (%)",
            "ASR on clean control (%)",
            "Epochs",
        )
        tree = ttk.Treeview(top, columns=cols, show="headings", height=9)
        for c, w in zip(cols, (430, 80, 105, 80, 130, 170, 70)):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="w" if c == "Model" else "center")
        for name, r in L.RESULTS.get("models", {}).items():
            if name in L.SPECS:
                tree.insert(
                    "",
                    "end",
                    values=(
                        describe(name),
                        f"{r['n_poison']:,}",
                        f"{r['clean_acc'] * 100:.2f}",
                        f"{r['asr'] * 100:.2f}",
                        f"{r['trig_acc'] * 100:.2f}",
                        f"{r['baseline']['asr'] * 100:.2f}",
                        r["epochs_run"],
                    ),
                )
        sb = ttk.Scrollbar(top, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="x", expand=True)
        sb.pack(side="left", fill="y")
        if not L.RESULTS.get("models"):
            ttk.Label(
                tab, text="results.json not found: run  python backdoor_mnist.py  to produce the full results."
            ).pack()
        bottom = ttk.Frame(tab)
        bottom.pack(fill="both", expand=True)
        left = ttk.Frame(bottom, padding=6)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Report figures", font=("", 10, "bold")).pack(anchor="w")
        self.figs = [f for f in FIGURES if os.path.exists(f)]
        lb = tk.Listbox(left, width=38, height=16, exportselection=False)
        lb.pack(fill="y", expand=True)
        for f in self.figs:
            lb.insert("end", FIGURES[f])
        self.fig5, self.cv5 = self.canvas(bottom, (9, 4.2))
        lb.bind("<<ListboxSelect>>", lambda e: self.show_figure(lb.curselection()))
        if self.figs:
            lb.selection_set(0)
            self.show_figure((0,))

    def show_figure(self, sel):
        if sel:
            fig = self.fig5
            fig.clear()
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            ax.imshow(matplotlib.image.imread(self.figs[sel[0]]))
            self.cv5.draw_idle()


if __name__ == "__main__":
    App().mainloop()
