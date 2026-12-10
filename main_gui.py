"""Unified minimal Tkinter GUI for the complete Machine Learning Project.

Connects all three project parts in one sleek tabbed window without retraining:
- Part A: Medical Insurance Cost Prediction (Linear Regression, KNN)
- Part B: Flowers Recognition (Bonus Ensemble, Logistic Regression, KNN, K-Means)
- Part C: SMS Spam Detection (Voting Classifier, Logistic Regression, Linear SVM)
"""

import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from project_inference import (
    InsurancePredictor,
    SpamPredictor,
    resolve_project_paths,
)


def _import_part_b_ui(part_b_dir: Path):
    if part_b_dir is not None and str(part_b_dir) not in sys.path:
        sys.path.insert(0, str(part_b_dir))
    import gui_app

    return gui_app


class PartAPanel(tk.Frame):
    """Minimal tab panel for Part A: Medical Cost Regression."""

    def __init__(self, parent, predictor: InsurancePredictor, ui):
        super().__init__(parent, bg=ui.THEME["bg"], padx=18, pady=16)
        self.predictor = predictor
        self.ui = ui
        self.actual_charges = None
        self._build_ui()

    def _build_ui(self):
        t = self.ui.THEME
        self.columnconfigure(0, weight=4)
        self.columnconfigure(1, weight=6)
        self.rowconfigure(0, weight=1)

        left = self.ui.create_card(self, padx=20, pady=18)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        tk.Label(
            left,
            text="Patient & Policy Inputs",
            font=("Segoe UI", 11, "bold"),
            bg=t["surface"],
            fg=t["ink"],
        ).pack(anchor="w", pady=(0, 12))

        self.vars = {
            "age": tk.StringVar(value="33"),
            "sex": tk.StringVar(value="male"),
            "bmi": tk.StringVar(value="28.5"),
            "children": tk.StringVar(value="1"),
            "smoker": tk.StringVar(value="no"),
            "region": tk.StringVar(value="southeast"),
        }

        fields = [
            ("Age (years)", "age", None),
            ("Sex", "sex", self.predictor.SEX_OPTIONS),
            ("BMI", "bmi", None),
            ("Children", "children", None),
            ("Smoker", "smoker", self.predictor.SMOKER_OPTIONS),
            ("Region", "region", self.predictor.REGION_OPTIONS),
        ]

        form = tk.Frame(left, bg=t["surface"])
        form.pack(fill="x", pady=(0, 14))
        form.columnconfigure(1, weight=1)

        for row_idx, (label_text, key, choices) in enumerate(fields):
            tk.Label(
                form,
                text=label_text,
                font=("Segoe UI", 9),
                bg=t["surface"],
                fg=t["text"],
                anchor="w",
            ).grid(row=row_idx, column=0, sticky="w", pady=7, padx=(0, 14))

            if choices is None:
                widget = ttk.Entry(
                    form,
                    textvariable=self.vars[key],
                    font=("Segoe UI", 9),
                    style="Minimal.TEntry",
                )
            else:
                widget = ttk.Combobox(
                    form,
                    textvariable=self.vars[key],
                    values=choices,
                    state="readonly",
                    font=("Segoe UI", 9),
                    style="Minimal.TCombobox",
                )
            widget.grid(row=row_idx, column=1, sticky="ew", pady=7)

        btn_row = tk.Frame(left, bg=t["surface"])
        btn_row.pack(fill="x", pady=(6, 10))
        self.ui.create_button(
            btn_row, "Predict Charges", self.run_prediction, variant="primary"
        ).pack(side="left", expand=True, fill="x", padx=(0, 6))
        self.ui.create_button(
            btn_row, "Random Sample", self.load_sample, variant="secondary"
        ).pack(side="left", expand=True, fill="x", padx=(6, 0))

        self.sample_info_var = tk.StringVar(
            value="Enter patient attributes or load a sample from insurance.csv."
        )
        tk.Label(
            left,
            textvariable=self.sample_info_var,
            font=("Segoe UI", 8),
            bg=t["surface"],
            fg=t["muted"],
            wraplength=300,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        right = self.ui.create_card(self, padx=20, pady=18)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right,
            text="Estimated Annual Charges",
            font=("Segoe UI", 11, "bold"),
            bg=t["surface"],
            fg=t["ink"],
        ).pack(anchor="w", pady=(0, 12))

        self.result_cards = {}
        for model_name, subtitle, is_accent in [
            (
                "Linear Regression",
                "StandardScaler + OneHotEncoder  ·  Test R² 0.781  ·  RMSE $6,118",
                True,
            ),
            (
                "KNN Regressor",
                "k=5, uniform weights  ·  Test R² 0.733  ·  RMSE $6,746",
                False,
            ),
        ]:
            self.result_cards[model_name] = self.ui.create_result_card(
                right,
                title=model_name,
                subtitle=subtitle,
                accent=is_accent,
                default_detail="Click 'Predict Charges' to estimate annual insurance cost.",
            )

        self.compare_var = tk.StringVar(value="")
        tk.Label(
            right,
            textvariable=self.compare_var,
            font=("Segoe UI", 9, "bold"),
            bg=t["surface"],
            fg=t["primary_hover"],
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

    def load_sample(self):
        sample = self.predictor.sample_case()
        for key in ("age", "sex", "bmi", "children", "smoker", "region"):
            self.vars[key].set(str(sample[key]))
        self.actual_charges = sample.get("actual_charges")
        if self.actual_charges is not None:
            self.sample_info_var.set(
                f"Sample from insurance.csv  ·  Actual: ${self.actual_charges:,.2f}"
            )
        else:
            self.sample_info_var.set("Loaded sample case.")
        self.run_prediction(keep_actual=True)

    def run_prediction(self, keep_actual=False):
        if not keep_actual:
            self.actual_charges = None
            self.sample_info_var.set("Custom input values.")

        try:
            age = int(self.vars["age"].get().strip())
            bmi = float(self.vars["bmi"].get().strip())
            children = int(self.vars["children"].get().strip())
            res = self.predictor.predict(
                age=age,
                sex=self.vars["sex"].get(),
                bmi=bmi,
                children=children,
                smoker=self.vars["smoker"].get(),
                region=self.vars["region"].get(),
            )
        except Exception as exc:
            messagebox.showerror("Invalid Input (Part A)", str(exc))
            return

        for model_name, (val_lbl, detail_lbl) in self.result_cards.items():
            pred = res[model_name]
            val_lbl.configure(
                text=f"${pred:,.2f}",
                bg=self.ui.THEME["secondary"],
                fg=self.ui.THEME["primary_hover"],
            )
            if self.actual_charges is not None:
                diff = pred - self.actual_charges
                detail_lbl.configure(
                    text=f"Difference vs actual (${self.actual_charges:,.2f}): {diff:+,.2f}"
                )
            else:
                detail_lbl.configure(text=f"Estimated annual medical charges: ${pred:,.2f}")

        if self.actual_charges is not None:
            self.compare_var.set(f"Dataset Actual Charges: ${self.actual_charges:,.2f}")
        else:
            self.compare_var.set("")


class PartCPanel(tk.Frame):
    """Minimal tab panel for Part C: SMS Spam Detection (Text Classification)."""

    def __init__(self, parent, predictor: SpamPredictor, ui):
        super().__init__(parent, bg=ui.THEME["bg"], padx=18, pady=16)
        self.predictor = predictor
        self.ui = ui
        self._build_ui()

    def _build_ui(self):
        t = self.ui.THEME
        self.columnconfigure(0, weight=5)
        self.columnconfigure(1, weight=5)
        self.rowconfigure(0, weight=1)

        left = self.ui.create_card(self, padx=20, pady=18)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        tk.Label(
            left,
            text="SMS / Text Message",
            font=("Segoe UI", 11, "bold"),
            bg=t["surface"],
            fg=t["ink"],
        ).pack(anchor="w", pady=(0, 10))

        text_wrap = self.ui.create_card(
            left, bg=t["surface_subtle"], border=t["border"], padx=10, pady=10
        )
        text_wrap.pack(fill="both", expand=True, pady=(0, 12))

        self.text_box = tk.Text(
            text_wrap,
            height=10,
            wrap="word",
            font=("Segoe UI", 10),
            bg=t["surface_subtle"],
            fg=t["ink"],
            bd=0,
            highlightthickness=0,
            insertbackground=t["ink"],
        )
        self.text_box.pack(fill="both", expand=True)
        self.text_box.insert("1.0", self.predictor.SAMPLE_SPAM)

        btn_row = tk.Frame(left, bg=t["surface"])
        btn_row.pack(fill="x", pady=(0, 10))

        self.ui.create_button(
            btn_row, "Classify", self.run_classification, variant="primary", padx=12
        ).pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.ui.create_button(
            btn_row,
            "Sample Spam",
            lambda: self._set_sample(self.predictor.SAMPLE_SPAM),
            variant="secondary",
            padx=10,
        ).pack(side="left", expand=True, fill="x", padx=3)
        self.ui.create_button(
            btn_row,
            "Sample Ham",
            lambda: self._set_sample(self.predictor.SAMPLE_HAM),
            variant="secondary",
            padx=10,
        ).pack(side="left", expand=True, fill="x", padx=3)
        self.ui.create_button(
            btn_row, "Clear", self._clear_text, variant="secondary", padx=10
        ).pack(side="left", expand=True, fill="x", padx=(5, 0))

        self.cleaned_var = tk.StringVar(value="Click 'Classify' to preprocess and classify.")
        tk.Label(
            left,
            textvariable=self.cleaned_var,
            font=("Segoe UI", 8),
            bg=t["surface"],
            fg=t["muted"],
            wraplength=370,
            justify="left",
        ).pack(anchor="w")

        right = self.ui.create_card(self, padx=20, pady=18)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right,
            text="Classification",
            font=("Segoe UI", 11, "bold"),
            bg=t["surface"],
            fg=t["ink"],
        ).pack(anchor="w", pady=(0, 10))

        self.model_cards = {}
        for model_name, subtitle, is_accent in [
            (
                "Voting Classifier",
                "Hard Voting (LR + Linear SVM)  ·  Test Acc 97.20%",
                True,
            ),
            (
                "Logistic Regression",
                "TF-IDF (3,462 terms, C=100)  ·  F1 0.8824",
                False,
            ),
            (
                "Linear SVM",
                "LinearSVC (C=1)  ·  Test Acc 97.20%  ·  F1 0.8824",
                False,
            ),
        ]:
            self.model_cards[model_name] = self.ui.create_result_card(
                right,
                title=model_name,
                subtitle=subtitle,
                accent=is_accent,
                default_detail="Waiting for classification...",
            )

        prob_box = tk.Frame(right, bg=t["surface"], pady=6)
        prob_box.pack(fill="x")
        tk.Label(
            prob_box,
            text="Class Probabilities · Logistic Regression",
            font=("Segoe UI", 9, "bold"),
            bg=t["surface"],
            fg=t["ink"],
        ).pack(anchor="w", pady=(2, 6))

        self.prob_bars = {}
        for cls in ("ham", "spam"):
            row = tk.Frame(prob_box, bg=t["surface"])
            row.pack(fill="x", pady=2)
            tk.Label(
                row,
                text=cls.upper(),
                font=("Segoe UI", 9, "bold"),
                width=7,
                anchor="w",
                bg=t["surface"],
                fg=t["text"],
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
                bg=t["surface"],
                fg=t["muted"],
            )
            pct.pack(side="right")
            self.prob_bars[cls] = (bar, pct)

    def _set_sample(self, text: str):
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", text)
        self.run_classification()

    def _clear_text(self):
        self.text_box.delete("1.0", "end")
        self.cleaned_var.set("Enter a message and click 'Classify'.")

    def run_classification(self):
        message = self.text_box.get("1.0", "end").strip()
        try:
            res = self.predictor.predict(message)
        except Exception as exc:
            messagebox.showerror("Classification Error (Part C)", str(exc))
            return

        cleaned_preview = res["cleaned_text"] or "(no tokens remaining)"
        self.cleaned_var.set(
            f"Cleaned ({res['vocab_hits']} TF-IDF terms): {cleaned_preview}"
        )

        vot_lbl = res["Voting Classifier"]["label"]
        badge, detail = self.model_cards["Voting Classifier"]
        self.ui.set_pill_badge(badge, vot_lbl)
        detail.configure(text=f"Combined hard vote decision: {vot_lbl.upper()}")

        lr_res = res["Logistic Regression"]
        badge, detail = self.model_cards["Logistic Regression"]
        self.ui.set_pill_badge(badge, lr_res["label"])
        detail.configure(text=f"Confidence: {lr_res['confidence'] * 100:.1f}%")

        svm_res = res["Linear SVM"]
        badge, detail = self.model_cards["Linear SVM"]
        self.ui.set_pill_badge(badge, svm_res["label"])
        detail.configure(text=f"Decision margin: {svm_res['margin']:+.3f}")

        for cls, (bar, pct) in self.prob_bars.items():
            val = lr_res["probs"].get(cls, 0.0) * 100.0
            bar["value"] = val
            pct.configure(text=f"{val:5.1f}%")


class UnifiedProjectGUI(tk.Tk):
    """Main minimal window unifying Part A, Part B, and Part C."""

    def __init__(self, base_dir=None):
        super().__init__()
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
        self.paths = resolve_project_paths(self.base_dir)
        self.ui = _import_part_b_ui(self.paths["part_b"])

        self.title("ML Project — Unified Studio")
        self.geometry("1020x730")
        self.minsize(900, 650)
        self.configure(bg=self.ui.THEME["bg"])
        self.ui.apply_minimal_theme(self)
        self._build_ui()

    def _build_missing_tab(self, parent, message: str):
        frame = tk.Frame(parent, bg=self.ui.THEME["bg"], padx=24, pady=24)
        card = self.ui.create_card(frame, padx=20, pady=20)
        card.pack(fill="x")
        tk.Label(
            card,
            text=message,
            font=("Segoe UI", 10),
            bg=self.ui.THEME["surface"],
            fg="#B91C1C",
            justify="left",
        ).pack(anchor="w")
        return frame

    def _build_ui(self):
        t = self.ui.THEME
        header = tk.Frame(self, bg=t["surface"], padx=24, pady=14)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Machine Learning Project",
            font=("Segoe UI", 15, "bold"),
            fg=t["ink"],
            bg=t["surface"],
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Part A · Medical Cost Regression   |   Part B · Flowers Recognition + Bonus   |   Part C · SMS Spam",
            font=("Segoe UI", 9),
            fg=t["muted"],
            bg=t["surface"],
        ).pack(anchor="w", pady=(2, 0))
        tk.Frame(self, bg=t["border"], height=1).pack(fill="x")

        notebook = ttk.Notebook(self, style="Minimal.TNotebook")
        notebook.pack(fill="both", expand=True, padx=14, pady=(10, 12))

        try:
            if self.paths["part_a"] is None:
                raise FileNotFoundError("Part A folder (part_a_regression) was not found.")
            part_a_tab = PartAPanel(notebook, InsurancePredictor(self.paths["part_a"]), self.ui)
        except Exception as exc:
            part_a_tab = self._build_missing_tab(notebook, f"Part A unavailable:\n{exc}")
        notebook.add(part_a_tab, text="  Part A · Medical Cost  ")

        try:
            if self.paths["part_b"] is None:
                raise FileNotFoundError("Part B folder (part_b_images) was not found.")
            part_b_tab = self.ui.FlowersPanel(
                notebook, root_dir=self.paths["part_b"], show_header=False
            )
        except Exception as exc:
            part_b_tab = self._build_missing_tab(notebook, f"Part B unavailable:\n{exc}")
        notebook.add(part_b_tab, text="  Part B · Flowers  ")

        try:
            if self.paths["part_c"] is None:
                raise FileNotFoundError("Part C folder (part_c_text) was not found.")
            part_c_tab = PartCPanel(notebook, SpamPredictor(self.paths["part_c"]), self.ui)
        except Exception as exc:
            part_c_tab = self._build_missing_tab(notebook, f"Part C unavailable:\n{exc}")
        notebook.add(part_c_tab, text="  Part C · SMS Spam  ")


if __name__ == "__main__":
    app = UnifiedProjectGUI()
    app.mainloop()
