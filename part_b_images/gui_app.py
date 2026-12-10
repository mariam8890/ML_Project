"""Minimal, sleek Tkinter GUI for Part B: Flowers Recognition (Classical ML).

Loads saved models once at startup (no retraining inside the GUI).
Allows uploading any flower image or sampling from flowers_data/ and shows
predictions from Bonus Ensemble (Soft Voting, Bagging, Boosting, Stacking),
Logistic Regression, KNN, and K-Means side by side.
"""

import os
import random
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

from flower_inference import FlowerPredictor


THEME = {
    "bg": "#FDF7FA",
    "surface": "#FFFFFF",
    "surface_subtle": "#FDF4F8",
    "surface_accent": "#FFF0F6",
    "border": "#F3DCE6",
    "border_strong": "#EBC7D7",
    "border_accent": "#F5B7D2",
    "ink": "#3D1E2E",
    "text": "#5A3649",
    "muted": "#8E6B7D",
    "primary": "#C84B81",
    "primary_hover": "#B03B6E",
    "secondary": "#FCECF3",
    "secondary_hover": "#F8DCE8",
    "accent": "#C84B81",
    "pill_neutral_bg": "#FCECF3",
    "pill_neutral_fg": "#8E6B7D",
}

BADGE_STYLES = {
    "daisy": ("#EFF6FF", "#1D4ED8"),
    "dandelion": ("#FFFBEB", "#B45309"),
    "rose": ("#FFF1F2", "#BE123C"),
    "sunflower": ("#FEFCE8", "#A16207"),
    "tulip": ("#FDF2F8", "#9D174D"),
    "ham": ("#ECFDF5", "#047857"),
    "spam": ("#FFF1F2", "#BE123C"),
}


def apply_minimal_theme(root: tk.Misc):
    """Apply a clean, flat, minimal theme to ttk widgets."""
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    style.configure(
        "Minimal.TNotebook",
        background=THEME["bg"],
        borderwidth=0,
        tabmargins=[0, 0, 0, 8],
    )
    style.configure(
        "Minimal.TNotebook.Tab",
        background=THEME["bg"],
        foreground=THEME["muted"],
        font=("Segoe UI", 10, "bold"),
        padding=(16, 8),
        borderwidth=0,
        focuscolor=THEME["bg"],
    )
    style.map(
        "Minimal.TNotebook.Tab",
        background=[("selected", THEME["surface"]), ("active", THEME["secondary"])],
        foreground=[("selected", THEME["primary"]), ("active", THEME["ink"])],
    )
    style.configure(
        "Minimal.Horizontal.TProgressbar",
        troughcolor=THEME["secondary"],
        background=THEME["primary"],
        bordercolor=THEME["secondary"],
        lightcolor=THEME["primary"],
        darkcolor=THEME["primary"],
        borderwidth=0,
        thickness=6,
    )
    style.configure(
        "Minimal.TEntry",
        fieldbackground=THEME["surface_subtle"],
        foreground=THEME["ink"],
        bordercolor=THEME["border_strong"],
        lightcolor=THEME["border_strong"],
        darkcolor=THEME["border_strong"],
        padding=(8, 6),
    )
    style.configure(
        "Minimal.TCombobox",
        fieldbackground=THEME["surface_subtle"],
        background=THEME["surface"],
        foreground=THEME["ink"],
        bordercolor=THEME["border_strong"],
        lightcolor=THEME["border_strong"],
        darkcolor=THEME["border_strong"],
        arrowcolor=THEME["muted"],
        padding=(8, 6),
    )


def create_card(parent, bg=None, border=None, padx=18, pady=16):
    """Create a white surface card with a subtle 1px hairline border."""
    return tk.Frame(
        parent,
        bg=bg or THEME["surface"],
        bd=0,
        highlightthickness=1,
        highlightbackground=border or THEME["border"],
        padx=padx,
        pady=pady,
    )


def create_button(parent, text, command, variant="primary", padx=14, pady=8):
    """Create a minimal flat button in primary or secondary style."""
    if variant == "primary":
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=("Segoe UI", 9, "bold"),
            bg=THEME["primary"],
            fg="#FFFFFF",
            activebackground=THEME["primary_hover"],
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=padx,
            pady=pady,
            cursor="hand2",
        )
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=("Segoe UI", 9, "bold"),
        bg=THEME["secondary"],
        fg=THEME["ink"],
        activebackground=THEME["secondary_hover"],
        activeforeground=THEME["ink"],
        relief="flat",
        bd=0,
        highlightthickness=1,
        highlightbackground=THEME["border"],
        padx=padx,
        pady=pady,
        cursor="hand2",
    )


def create_result_card(parent, title, subtitle, accent=False, default_detail="—"):
    """Create a uniform prediction result card with a soft pill badge."""
    card_bg = THEME["surface_accent"] if accent else THEME["surface_subtle"]
    border = THEME["border_accent"] if accent else THEME["border"]
    card = create_card(parent, bg=card_bg, border=border, padx=14, pady=9)
    card.pack(fill="x", pady=(0, 8))

    top = tk.Frame(card, bg=card_bg)
    top.pack(fill="x")

    tk.Label(
        top,
        text=title,
        font=("Segoe UI", 10, "bold"),
        bg=card_bg,
        fg=THEME["ink"],
    ).pack(side="left")

    badge = tk.Label(
        top,
        text="—",
        font=("Segoe UI", 9, "bold"),
        bg=THEME["pill_neutral_bg"],
        fg=THEME["pill_neutral_fg"],
        padx=10,
        pady=2,
    )
    badge.pack(side="right")

    tk.Label(
        card,
        text=subtitle,
        font=("Segoe UI", 8),
        bg=card_bg,
        fg=THEME["muted"],
    ).pack(anchor="w", pady=(2, 2))

    detail = tk.Label(
        card,
        text=default_detail,
        font=("Segoe UI", 9),
        bg=card_bg,
        fg=THEME["text"],
        wraplength=480,
        justify="left",
    )
    detail.pack(anchor="w")
    return badge, detail


def set_pill_badge(label_widget, key: str, text: str = None):
    """Style a prediction pill badge with soft pastel tint and crisp ink."""
    bg, fg = BADGE_STYLES.get(key.lower(), ("#FDF2F8", "#9D174D"))
    label_widget.configure(text=(text or key.upper()), bg=bg, fg=fg)


class FlowersPanel(tk.Frame):
    """Embeddable minimal panel for Part B: Flowers Recognition (Classical ML)."""

    def __init__(self, parent, root_dir=None, show_header=True):
        super().__init__(parent, bg=THEME["bg"])
        self.root_dir = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent
        self.predictor = FlowerPredictor(self.root_dir)
        self.current_image_path = None
        self.preview_photo = None
        self.show_header = show_header

        self._build_ui()

    def _build_ui(self):
        if self.show_header:
            header = tk.Frame(self, bg=THEME["surface"], padx=24, pady=14)
            header.pack(fill="x")
            tk.Label(
                header,
                text="Flowers Recognition",
                font=("Segoe UI", 15, "bold"),
                fg=THEME["ink"],
                bg=THEME["surface"],
            ).pack(anchor="w")
            tk.Label(
                header,
                text="Part B · Classical CV + ML  ·  Classes: " + ", ".join(self.predictor.classes),
                font=("Segoe UI", 9),
                fg=THEME["muted"],
                bg=THEME["surface"],
            ).pack(anchor="w", pady=(2, 0))
            tk.Frame(self, bg=THEME["border"], height=1).pack(fill="x")

        body = tk.Frame(self, bg=THEME["bg"], padx=18, pady=16)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=4)
        body.columnconfigure(1, weight=6)
        body.rowconfigure(0, weight=1)

        # Left card: Image Input & Preview
        left = create_card(body, padx=18, pady=16)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        tk.Label(
            left,
            text="Flower Image",
            font=("Segoe UI", 11, "bold"),
            bg=THEME["surface"],
            fg=THEME["ink"],
        ).pack(anchor="w", pady=(0, 12))

        btn_row = tk.Frame(left, bg=THEME["surface"])
        btn_row.pack(fill="x", pady=(0, 12))
        create_button(btn_row, "Upload Image...", self.choose_image, variant="primary").pack(
            side="left", expand=True, fill="x", padx=(0, 6)
        )
        create_button(btn_row, "Random Sample", self.load_random_sample, variant="secondary").pack(
            side="left", expand=True, fill="x", padx=(6, 0)
        )

        preview_wrap = create_card(
            left, bg=THEME["surface_subtle"], border=THEME["border"], padx=8, pady=8
        )
        preview_wrap.pack(fill="both", expand=True, pady=(0, 10))

        self.preview_label = tk.Label(
            preview_wrap,
            text="Drop or select an image\n(.jpg, .png, .webp)",
            font=("Segoe UI", 9),
            fg=THEME["muted"],
            bg=THEME["surface_subtle"],
            width=34,
            height=15,
        )
        self.preview_label.pack(fill="both", expand=True)

        self.image_info_var = tk.StringVar(value="Waiting for image...")
        tk.Label(
            left,
            textvariable=self.image_info_var,
            font=("Segoe UI", 8),
            bg=THEME["surface"],
            fg=THEME["muted"],
            wraplength=300,
            justify="left",
        ).pack(anchor="w")

        # Right card: Predictions & Probabilities
        right = create_card(body, padx=18, pady=16)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right,
            text="Predictions",
            font=("Segoe UI", 11, "bold"),
            bg=THEME["surface"],
            fg=THEME["ink"],
        ).pack(anchor="w", pady=(0, 10))

        self.model_cards = {}
        self.prob_bars = {}
        has_bonus = self.predictor.bonus_bundle is not None

        km_n_clusters = len(self.predictor.km_bundle.get("cluster_to_class", {})) or 5
        card_specs = []
        if has_bonus:
            card_specs.append((
                "Bonus Ensemble",
                "Bonus · Ensemble Soft Voting",
                "Hybrid LR + RBF SVM + Bagging LR (TTA)",
                True,
            ))
        card_specs.extend([
            (
                "Logistic Regression",
                "Logistic Regression",
                "Hybrid S + Multi-Scale RBF Nystroem (TTA)",
                False,
            ),
            (
                "KNN",
                "KNN Classifier",
                "Supervised NCA Metric Space (TTA)",
                False,
            ),
            (
                "K-Means",
                "K-Means Clustering",
                f"Unsupervised ({km_n_clusters} Clusters → Majority Label)",
                False,
            ),
        ])

        for model_key, display_name, subtitle, is_accent in card_specs:
            acc = self.predictor.test_acc.get(model_key)
            acc_txt = f"  ·  Test Acc {acc * 100:.2f}%" if acc is not None else ""
            self.model_cards[model_key] = create_result_card(
                right,
                title=display_name,
                subtitle=subtitle + acc_txt,
                accent=is_accent,
                default_detail="Select an image to view prediction.",
            )

        prob_frame = tk.Frame(right, bg=THEME["surface"], pady=4)
        prob_frame.pack(fill="both", expand=True)

        prob_title = (
            "Class Probabilities · Bonus Ensemble"
            if has_bonus
            else "Class Probabilities · Logistic Regression"
        )
        tk.Label(
            prob_frame,
            text=prob_title,
            font=("Segoe UI", 9, "bold"),
            bg=THEME["surface"],
            fg=THEME["ink"],
        ).pack(anchor="w", pady=(4, 6))

        for cls in self.predictor.classes:
            row = tk.Frame(prob_frame, bg=THEME["surface"])
            row.pack(fill="x", pady=2)
            tk.Label(
                row,
                text=cls.capitalize(),
                font=("Segoe UI", 9),
                width=11,
                anchor="w",
                bg=THEME["surface"],
                fg=THEME["text"],
            ).pack(side="left")
            bar = ttk.Progressbar(
                row,
                orient="horizontal",
                mode="determinate",
                maximum=100,
                style="Minimal.Horizontal.TProgressbar",
            )
            bar.pack(side="left", fill="x", expand=True, padx=10)
            pct = tk.Label(
                row,
                text="0.0%",
                font=("Segoe UI", 8),
                width=6,
                anchor="e",
                bg=THEME["surface"],
                fg=THEME["muted"],
            )
            pct.pack(side="right")
            self.prob_bars[cls] = (bar, pct)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Select a Flower Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if path:
            self.predict_file(Path(path))

    def load_random_sample(self):
        data_root = self.root_dir / "flowers_data" / "data set flowers" / "flowers"
        if not data_root.exists():
            messagebox.showinfo(
                "Dataset Not Found",
                "Local flowers_data folder not found. Please use 'Upload Image...' instead.",
            )
            return
        candidates = []
        for cls in self.predictor.classes:
            cls_dir = data_root / cls
            if cls_dir.is_dir():
                for fname in os.listdir(cls_dir):
                    fpath = cls_dir / fname
                    if fpath.is_file():
                        candidates.append((fpath, cls))
        if not candidates:
            messagebox.showinfo("No Images", "No images found inside flowers_data.")
            return
        fpath, true_cls = random.choice(candidates)
        self.predict_file(fpath, true_label=true_cls)

    def predict_file(self, path: Path, true_label: str = None):
        try:
            with Image.open(path) as im:
                preview = im.convert("RGB")
                preview.thumbnail((290, 250), Image.Resampling.LANCZOS)
                self.preview_photo = ImageTk.PhotoImage(preview)
                self.preview_label.configure(image=self.preview_photo, text="")

            res = self.predictor.predict(path)
        except Exception as exc:
            messagebox.showerror("Prediction Error", f"Failed to process image:\n{exc}")
            return

        w0, h0 = res["orig_size"]
        info = f"{path.name}  ·  {w0}×{h0} → 128×128"
        if true_label:
            info += f"  ·  Actual: {true_label.upper()}"
        self.image_info_var.set(info)

        if "Bonus Ensemble" in self.model_cards and "Bonus Ensemble" in res:
            b_res = res["Bonus Ensemble"]
            b_pred, b_detail = self.model_cards["Bonus Ensemble"]
            set_pill_badge(b_pred, b_res["label"])
            members_txt = "  ·  ".join(
                f"{name}: {info['label']}"
                for name, info in b_res["members"].items()
            )
            b_detail.configure(
                text=f"Confidence {b_res['confidence'] * 100:.1f}%  |  {members_txt}"
            )

        for mname in ["Logistic Regression", "KNN"]:
            r = res[mname]
            pred_lbl, detail_lbl = self.model_cards[mname]
            set_pill_badge(pred_lbl, r["label"])
            detail_lbl.configure(text=f"Confidence (TTA): {r['confidence'] * 100:.1f}%")

        km_r = res["K-Means"]
        km_pred, km_detail = self.model_cards["K-Means"]
        set_pill_badge(km_pred, km_r["label"])
        km_detail.configure(text=f"Cluster #{km_r['cluster_id']} → {km_r['label']}")

        bar_source = "Bonus Ensemble" if "Bonus Ensemble" in res else "Logistic Regression"
        bar_probs = res[bar_source]["probs"]
        for cls, (bar, pct) in self.prob_bars.items():
            val = bar_probs.get(cls, 0.0) * 100.0
            bar["value"] = val
            pct.configure(text=f"{val:5.1f}%")


class FlowersGUI(tk.Tk):
    """Standalone window wrapper for Part B Flowers Recognition GUI."""

    def __init__(self):
        super().__init__()
        self.title("Flowers Recognition — Part B")
        self.geometry("960x700")
        self.minsize(860, 620)
        self.configure(bg=THEME["bg"])
        apply_minimal_theme(self)
        panel = FlowersPanel(self, root_dir=Path(__file__).resolve().parent, show_header=True)
        panel.pack(fill="both", expand=True)


if __name__ == "__main__":
    app = FlowersGUI()
    app.mainloop()
