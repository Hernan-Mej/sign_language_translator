"""
evaluate_model.py — Evaluador visual de modelos de lenguaje de señas.

Independiente del módulo de traducción. Lee los archivos _results.json y
muestra métricas detalladas en una interfaz con pestañas, una gráfica por tab.

Uso:
    python evaluate_model.py                   # abre la GUI
    python evaluate_model.py --model <nombre>  # carga modelo directamente
    python evaluate_model.py --list            # lista modelos disponibles
"""

import argparse
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np

MODELS_DIR = Path(__file__).parent / "models"

# Paleta de colores consistente
CLR = {
    "train":   "#2196F3",
    "val":     "#FF5722",
    "train2":  "#4CAF50",
    "val2":    "#FF9800",
    "prec":    "#42A5F5",
    "recall":  "#66BB6A",
    "f1":      "#FFA726",
    "dist":    "#7E57C2",
    "bg":      "#1e1e2e",
    "surface": "#2a2a3e",
    "text":    "#cdd6f4",
    "accent":  "#89b4fa",
    "muted":   "#6c7086",
}

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": CLR["surface"],
    "axes.facecolor":   "#313244",
    "axes.edgecolor":   CLR["muted"],
    "axes.labelcolor":  CLR["text"],
    "xtick.color":      CLR["text"],
    "ytick.color":      CLR["text"],
    "text.color":       CLR["text"],
    "grid.color":       "#45475a",
    "legend.facecolor": "#313244",
    "legend.edgecolor": CLR["muted"],
})


# ══════════════════════════════════════════════════════════════════════════════
# Descubrimiento de modelos
# ══════════════════════════════════════════════════════════════════════════════

def discover_models() -> list[dict]:
    found = []
    if not MODELS_DIR.exists():
        return found
    for folder in sorted(MODELS_DIR.iterdir()):
        if not folder.is_dir():
            continue
        for rf in folder.glob("*_results.json"):
            model_name = rf.stem.replace("_results", "")
            h5_files = list(folder.glob("*.h5"))
            found.append({
                "name": model_name,
                "folder": folder,
                "results_path": rf,
                "has_h5": bool(h5_files),
                "h5_files": h5_files,
            })
    return found


def list_models() -> None:
    models = discover_models()
    if not models:
        print("No se encontraron modelos en:", MODELS_DIR)
        return
    print(f"\nModelos disponibles en {MODELS_DIR}:\n")
    for i, m in enumerate(models, 1):
        h5 = f"[{len(m['h5_files'])} .h5]" if m["has_h5"] else "[sin .h5]"
        print(f"  {i}. {m['name']}  {h5}")
        print(f"     {m['results_path']}")
    print()


def load_results(model_info: dict) -> dict:
    with open(model_info["results_path"], encoding="utf-8") as f:
        return json.load(f)


def _class_labels(data: dict) -> list[str]:
    sign_map = data.get("sign_map", {})
    n = data.get("num_classes", len(sign_map))
    return [sign_map.get(str(i), str(i)) for i in range(n)]


# ══════════════════════════════════════════════════════════════════════════════
# Funciones de dibujo — cada una recibe un Figure vacía y la rellena
# ══════════════════════════════════════════════════════════════════════════════

def draw_training(fig: plt.Figure, data: dict) -> None:
    """Tab 1 — Curvas de accuracy y loss lado a lado."""
    history = data.get("training_history", {})
    axes = fig.subplots(1, 2)
    ax_acc, ax_loss = axes

    if not history:
        for ax in axes:
            ax.text(0.5, 0.5, "Sin historial de entrenamiento",
                    ha="center", va="center", transform=ax.transAxes, fontsize=12)
        return

    epochs = range(1, len(history.get("accuracy", [])) + 1)

    if "accuracy" in history:
        ax_acc.plot(epochs, history["accuracy"], label="Entrenamiento",
                    color=CLR["train"], lw=2)
    if "val_accuracy" in history:
        ax_acc.plot(epochs, history["val_accuracy"], label="Validación",
                    color=CLR["val"], lw=2, linestyle="--")
    ax_acc.set_title("Exactitud por época")
    ax_acc.set_xlabel("Época")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(bottom=max(0, min((history.get("accuracy") or [0])) - 0.05))
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    if "loss" in history:
        ax_loss.plot(epochs, history["loss"], label="Entrenamiento",
                     color=CLR["train2"], lw=2)
    if "val_loss" in history:
        ax_loss.plot(epochs, history["val_loss"], label="Validación",
                     color=CLR["val2"], lw=2, linestyle="--")
    ax_loss.set_title("Pérdida por época")  # noqa: F841
    ax_loss.set_xlabel("Época")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    fig.suptitle("Historial de entrenamiento", fontsize=14, fontweight="bold",
                 color=CLR["accent"])
    fig.tight_layout(rect=[0, 0, 1, 0.95])


def draw_convergence(fig: plt.Figure, data: dict) -> None:
    """Tab 2 — Zoom de convergencia + panel de early stopping."""
    history = data.get("training_history", {})
    val_acc = history.get("val_accuracy", [])

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35,
                           left=0.08, right=0.97, top=0.90, bottom=0.08)
    ax_full  = fig.add_subplot(gs[0, :])
    ax_zoom  = fig.add_subplot(gs[1, 0])
    ax_delta = fig.add_subplot(gs[1, 1])

    if len(val_acc) < 3:
        ax_full.text(0.5, 0.5, "Historial insuficiente",
                     ha="center", va="center", transform=ax_full.transAxes)
        return

    epochs_all = list(range(1, len(val_acc) + 1))
    tr_acc = history.get("accuracy", [])
    best_idx = int(np.argmax(val_acc))

    # Panel superior: historia completa con marker en mejor época
    if tr_acc:
        ax_full.plot(epochs_all, tr_acc, color=CLR["train"], lw=1.5, label="Train acc", alpha=0.7)
    ax_full.plot(epochs_all, val_acc, color=CLR["val"], lw=2, label="Val acc", linestyle="--")
    ax_full.axvline(best_idx + 1, color="#a6e3a1", linestyle=":", lw=2,
                    label=f"Mejor época {best_idx + 1} ({val_acc[best_idx]:.4f})")
    ax_full.set_title("Historia completa de accuracy")
    ax_full.set_xlabel("Época")
    ax_full.set_ylabel("Accuracy")
    ax_full.legend(fontsize=8)
    ax_full.grid(alpha=0.3)

    # Panel zoom: últimas 30 épocas
    window = min(30, len(val_acc))
    z_epochs = epochs_all[-window:]
    z_val = val_acc[-window:]
    z_tr  = tr_acc[-window:] if tr_acc else []
    if z_tr:
        ax_zoom.plot(z_epochs, z_tr, color=CLR["train"], lw=1.5, label="Train")
    ax_zoom.plot(z_epochs, z_val, color=CLR["val"], lw=2, linestyle="--", label="Val")
    ax_zoom.set_title(f"Zoom — últimas {window} épocas")
    ax_zoom.set_xlabel("Época")
    ax_zoom.set_ylabel("Accuracy")
    ax_zoom.legend(fontsize=8)
    ax_zoom.grid(alpha=0.3)

    # Panel delta: mejora de val_acc por época
    deltas = np.diff(val_acc)
    d_epochs = epochs_all[1:]
    colors_d = [CLR["train2"] if d >= 0 else CLR["val"] for d in deltas]
    ax_delta.bar(d_epochs, deltas, color=colors_d, alpha=0.8, width=0.8)
    ax_delta.axhline(0, color=CLR["muted"], lw=0.8)
    ax_delta.set_title("Δ Val accuracy por época")
    ax_delta.set_xlabel("Época")
    ax_delta.set_ylabel("Cambio")
    ax_delta.grid(axis="y", alpha=0.3)

    fig.suptitle("Análisis de convergencia", fontsize=14, fontweight="bold",
                 color=CLR["accent"])


def draw_confusion(fig: plt.Figure, data: dict) -> None:
    """Tab 3 — Matriz de confusión, figura completa."""
    cm_raw = data.get("evaluation", {}).get("confusion_matrix")
    ax = fig.add_subplot(111)

    if cm_raw is None:
        ax.text(0.5, 0.5, "Sin matriz de confusión", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        return

    cm = np.array(cm_raw)
    labels = _class_labels(data)
    n = len(labels)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, where=row_sums != 0)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Proporción", color=CLR["text"])
    cbar.ax.yaxis.set_tick_params(color=CLR["text"])

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicción", fontsize=11)
    ax.set_ylabel("Real", fontsize=11)

    thresh = 0.5
    for i in range(n):
        for j in range(n):
            val = cm_norm[i, j]
            count = int(cm[i, j])
            color = "white" if val > thresh else CLR["text"]
            ax.text(j, i, f"{val:.2f}\n({count})", ha="center", va="center",
                    fontsize=8, color=color)

    fig.suptitle("Matriz de confusión (normalizada por fila)",
                 fontsize=14, fontweight="bold", color=CLR["accent"])
    fig.tight_layout(rect=[0, 0, 1, 0.95])


def draw_per_class(fig: plt.Figure, data: dict) -> None:
    """Tab 4 — Precision / Recall / F1 por clase + tabla de soporte."""
    report = data.get("evaluation", {}).get("classification_report", {})
    labels = _class_labels(data)
    n = len(labels)

    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[3, 1],
                           hspace=0.45, left=0.08, right=0.97, top=0.90, bottom=0.12)
    ax_bars = fig.add_subplot(gs[0])
    ax_tbl  = fig.add_subplot(gs[1])

    if not report:
        ax_bars.text(0.5, 0.5, "Sin reporte de clasificación",
                     ha="center", va="center", transform=ax_bars.transAxes)
        return

    precision, recall, f1, support = [], [], [], []
    for i in range(n):
        cls = report.get(str(i), {})
        precision.append(cls.get("precision", 0))
        recall.append(cls.get("recall", 0))
        f1.append(cls.get("f1-score", 0))
        support.append(int(cls.get("support", 0)))

    x = np.arange(n)
    w = 0.26
    ax_bars.bar(x - w, precision, w, label="Precision", color=CLR["prec"],  alpha=0.88)
    ax_bars.bar(x,     recall,    w, label="Recall",    color=CLR["recall"], alpha=0.88)
    b_f1 = ax_bars.bar(x + w, f1, w, label="F1-score",  color=CLR["f1"],    alpha=0.88)

    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels(labels, rotation=40, ha="right")
    ax_bars.set_ylim(0, 1.12)
    ax_bars.set_ylabel("Score")
    ax_bars.legend(loc="lower right")
    ax_bars.grid(axis="y", alpha=0.3)

    for bar, score in zip(b_f1, f1):
        ax_bars.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                     f"{score:.2f}", ha="center", va="bottom", fontsize=7,
                     color=CLR["text"])

    # Tabla de soporte
    ax_tbl.axis("off")
    col_labels = ["Clase", "Precision", "Recall", "F1", "Soporte"]
    rows = [[labels[i], f"{precision[i]:.3f}", f"{recall[i]:.3f}",
             f"{f1[i]:.3f}", str(support[i])] for i in range(n)]
    tbl = ax_tbl.table(cellText=rows, colLabels=col_labels,
                       loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.3)
    for key, cell in tbl.get_celld().items():
        row = key[0]
        cell.set_facecolor("#313244" if row % 2 == 0 else "#2a2a3e")
        cell.set_edgecolor(CLR["muted"])
        cell.set_text_props(color=CLR["text"])

    fig.suptitle("Métricas por clase", fontsize=14, fontweight="bold",
                 color=CLR["accent"])


def draw_global(fig: plt.Figure, data: dict) -> None:
    """Tab 5 — Métricas globales + resumen del modelo."""
    metrics = data.get("evaluation", {}).get("metrics", {})
    report  = data.get("evaluation", {}).get("classification_report", {})

    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.4,
                           left=0.07, right=0.97, top=0.88, bottom=0.08)
    ax_bars = fig.add_subplot(gs[0])
    ax_info = fig.add_subplot(gs[1])

    # Barras de métricas
    values = {}
    for key in ("accuracy", "top_3_accuracy", "top_5_accuracy"):
        if key in metrics:
            label = {"accuracy": "Accuracy", "top_3_accuracy": "Top-3 Accuracy",
                     "top_5_accuracy": "Top-5 Accuracy"}[key]
            values[label] = metrics[key]
    for avg_key in ("macro avg", "weighted avg"):
        entry = report.get(avg_key, {})
        prefix = "Macro" if "macro" in avg_key else "Weighted"
        for m in ("precision", "recall", "f1-score"):
            if m in entry:
                values[f"{prefix} {m}"] = entry[m]

    if values:
        names  = list(values.keys())
        scores = list(values.values())
        bar_colors = plt.cm.RdYlGn(np.array(scores))  # type: ignore[attr-defined]
        bars = ax_bars.barh(names, scores, color=bar_colors, edgecolor=CLR["surface"],
                            height=0.55)
        ax_bars.set_xlim(0, 1.15)
        ax_bars.axvline(1.0, color=CLR["muted"], linestyle="--", lw=0.9, alpha=0.6)
        ax_bars.grid(axis="x", alpha=0.3)
        ax_bars.set_xlabel("Score")
        ax_bars.set_title("Métricas globales")
        for bar, score in zip(bars, scores):
            ax_bars.text(score + 0.012, bar.get_y() + bar.get_height() / 2,
                         f"{score:.4f}", va="center", fontsize=9, color=CLR["text"])

    # Panel de info del modelo
    ax_info.axis("off")
    info = {
        "Nombre":          data.get("model_name", "—"),
        "Clases":          str(data.get("num_classes", "—")),
        "Seq. length":     str(data.get("sequence_length", "—")),
        "Feature dim":     str(data.get("feature_dim", "—")),
        "Train samples":   str(data.get("training_samples", "—")),
        "Val samples":     str(data.get("validation_samples", "—")),
        "Test samples":    str(data.get("test_samples", "—")),
    }
    dur = data.get("duration_seconds")
    if dur:
        info["Duración train"] = f"{dur / 3600:.2f} h"

    gpu = data.get("gpu_config", {})
    info["GPU"] = gpu.get("gpu_name") or ("No disponible")

    y_start = 0.92
    step = 0.085
    ax_info.text(0.05, y_start + 0.03, "Información del modelo",
                 fontsize=12, fontweight="bold", color=CLR["accent"],
                 transform=ax_info.transAxes)
    for i, (k, v) in enumerate(info.items()):
        y = y_start - i * step
        ax_info.text(0.05, y, f"{k}:", fontsize=10, color=CLR["muted"],
                     transform=ax_info.transAxes)
        ax_info.text(0.50, y, v, fontsize=10, color=CLR["text"],
                     transform=ax_info.transAxes)

    fig.suptitle("Resumen del modelo", fontsize=14, fontweight="bold",
                 color=CLR["accent"])


def draw_distribution(fig: plt.Figure, data: dict) -> None:
    """Tab 6 — Distribución de predicciones vs real en test set."""
    preds  = data.get("evaluation", {}).get("predictions")
    labels = _class_labels(data)
    n      = len(labels)
    report = data.get("evaluation", {}).get("classification_report", {})

    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.4,
                           left=0.07, right=0.97, top=0.88, bottom=0.15)
    ax_pred   = fig.add_subplot(gs[0])
    ax_support = fig.add_subplot(gs[1])

    # Distribución de predicciones
    if preds is not None:
        preds_arr = np.array(preds)
        counts = [int(np.sum(preds_arr == i)) for i in range(n)]
        bars = ax_pred.bar(labels, counts, color=CLR["dist"], alpha=0.85, edgecolor=CLR["surface"])
        ax_pred.set_xticklabels(labels, rotation=45, ha="right")
        ax_pred.set_ylabel("Muestras")
        ax_pred.set_title("Distribución de predicciones (test)")
        ax_pred.grid(axis="y", alpha=0.3)
        for bar, cnt in zip(bars, counts):
            ax_pred.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                         str(cnt), ha="center", va="bottom", fontsize=8, color=CLR["text"])
    else:
        ax_pred.text(0.5, 0.5, "Sin predicciones guardadas",
                     ha="center", va="center", transform=ax_pred.transAxes)

    # Soporte real por clase (del classification report)
    supports = []
    for i in range(n):
        supports.append(int(report.get(str(i), {}).get("support", 0)))

    if any(s > 0 for s in supports):
        bar_colors = plt.cm.viridis(np.linspace(0.2, 0.9, n))  # type: ignore[attr-defined]
        bars2 = ax_support.bar(labels, supports, color=bar_colors, alpha=0.85,
                               edgecolor=CLR["surface"])
        ax_support.set_xticklabels(labels, rotation=45, ha="right")
        ax_support.set_ylabel("Muestras reales")
        ax_support.set_title("Soporte real por clase (test)")
        ax_support.grid(axis="y", alpha=0.3)
        for bar, cnt in zip(bars2, supports):
            ax_support.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                            str(cnt), ha="center", va="bottom", fontsize=8, color=CLR["text"])
    else:
        ax_support.text(0.5, 0.5, "Sin datos de soporte",
                        ha="center", va="center", transform=ax_support.transAxes)

    fig.suptitle("Distribución de muestras", fontsize=14, fontweight="bold",
                 color=CLR["accent"])


# ══════════════════════════════════════════════════════════════════════════════
# Ventana principal con tabs
# ══════════════════════════════════════════════════════════════════════════════

TABS_DEF = [
    ("Entrenamiento",  draw_training),
    ("Convergencia",   draw_convergence),
    ("Confusión",      draw_confusion),
    ("Por clase",      draw_per_class),
    ("Resumen",        draw_global),
    ("Distribución",   draw_distribution),
]


class EvaluatorApp(tk.Tk):
    def __init__(self, models: list[dict], initial_model: dict | None = None) -> None:
        super().__init__()
        self.title("Evaluador de Modelos — Lenguaje de Señas")
        self.configure(bg=CLR["bg"])
        self.geometry("1200x760")
        self.minsize(900, 600)

        self._models = models
        self._model_names = [m["name"] for m in models]
        self._current_data: dict = {}
        self._figures: list[plt.Figure] = []
        self._canvases: list[FigureCanvasTkAgg] = []

        self._build_header()
        self._build_notebook()
        self._build_statusbar()

        # Cargar modelo inicial
        target = initial_model or models[0]
        idx = next((i for i, m in enumerate(models) if m["name"] == target["name"]), 0)
        self._model_var.set(self._model_names[idx])
        self._load_model(target)

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=CLR["surface"], pady=8)
        header.pack(fill="x", side="top")

        tk.Label(header, text="Evaluador de Modelos LSC",
                 bg=CLR["surface"], fg=CLR["accent"],
                 font=("DejaVu Sans", 14, "bold")).pack(side="left", padx=16)

        # Selector de modelo (derecha)
        right = tk.Frame(header, bg=CLR["surface"])
        right.pack(side="right", padx=12)

        tk.Label(right, text="Modelo:", bg=CLR["surface"],
                 fg=CLR["muted"], font=("DejaVu Sans", 10)).pack(side="left", padx=(0, 6))

        self._model_var = tk.StringVar()
        combo = ttk.Combobox(right, textvariable=self._model_var,
                             values=self._model_names, state="readonly",
                             width=36, font=("DejaVu Sans", 10))
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", self._on_model_change)

        ttk.Button(right, text="Guardar pestaña (PNG)",
                   command=self._save_active_tab).pack(side="left", padx=(10, 0))

    def _build_notebook(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TNotebook",
                        background=CLR["bg"], borderwidth=0)
        style.configure("TNotebook.Tab",
                        background=CLR["surface"], foreground=CLR["muted"],
                        padding=[14, 6], font=("DejaVu Sans", 10))
        style.map("TNotebook.Tab",
                  background=[("selected", CLR["bg"])],
                  foreground=[("selected", CLR["accent"])],
                  expand=[("selected", [1, 1, 1, 0])])

        self._notebook = ttk.Notebook(self)
        self._notebook.pack(fill="both", expand=True, padx=0, pady=0)

        self._tab_frames: list[tk.Frame] = []
        for tab_name, _ in TABS_DEF:
            frame = tk.Frame(self._notebook, bg=CLR["surface"])
            self._notebook.add(frame, text=f"  {tab_name}  ")
            self._tab_frames.append(frame)

    def _build_statusbar(self) -> None:
        self._status_var = tk.StringVar(value="Listo")
        bar = tk.Label(self, textvariable=self._status_var,
                       bg=CLR["bg"], fg=CLR["muted"],
                       font=("DejaVu Sans", 9), anchor="w", padx=10, pady=3)
        bar.pack(fill="x", side="bottom")

    # ── Carga y renderizado ───────────────────────────────────────────────────

    def _load_model(self, model_info: dict) -> None:
        self._status_var.set(f"Cargando {model_info['name']}…")
        self.update_idletasks()

        self._current_data = load_results(model_info)
        self._current_model_info = model_info
        self._render_all_tabs()

        acc = self._current_data.get("evaluation", {}).get("metrics", {}).get("accuracy")
        acc_str = f"  |  Accuracy test: {acc*100:.2f}%" if acc else ""
        n_cls = self._current_data.get("num_classes", "?")
        self._status_var.set(
            f"Modelo: {model_info['name']}  |  Clases: {n_cls}{acc_str}"
        )

    def _render_all_tabs(self) -> None:
        # Destruir figuras anteriores
        for fig in self._figures:
            plt.close(fig)
        self._figures.clear()
        self._canvases.clear()

        # Limpiar frames
        for frame in self._tab_frames:
            for widget in frame.winfo_children():
                widget.destroy()

        for i, (_, draw_fn) in enumerate(TABS_DEF):
            frame = self._tab_frames[i]
            fig = plt.Figure(figsize=(12, 7), facecolor=CLR["surface"])
            try:
                draw_fn(fig, self._current_data)
            except Exception as exc:  # noqa: BLE001
                ax = fig.add_subplot(111)
                ax.text(0.5, 0.5, f"Error al renderizar:\n{exc}",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=11, color="#f38ba8")

            canvas = FigureCanvasTkAgg(fig, master=frame)
            canvas.draw()

            toolbar_frame = tk.Frame(frame, bg=CLR["bg"])
            toolbar_frame.pack(side="bottom", fill="x")
            toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
            toolbar.config(bg=CLR["bg"])
            toolbar.update()

            canvas.get_tk_widget().pack(fill="both", expand=True)

            self._figures.append(fig)
            self._canvases.append(canvas)

    # ── Eventos ───────────────────────────────────────────────────────────────

    def _on_model_change(self, _event=None) -> None:
        name = self._model_var.get()
        model_info = next((m for m in self._models if m["name"] == name), None)
        if model_info:
            self._load_model(model_info)

    def _save_active_tab(self) -> None:
        idx = self._notebook.index(self._notebook.select())
        tab_name = TABS_DEF[idx][0].lower().replace(" ", "_")
        model_name = self._current_model_info["name"]
        out_path = self._current_model_info["folder"] / f"{model_name}_{tab_name}.png"

        fig = self._figures[idx]
        fig.savefig(out_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        self._status_var.set(f"Guardado: {out_path}")
        print(f"Pestaña guardada: {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Entrada principal
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluador visual de modelos de lenguaje de señas.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Nombre del modelo a cargar al inicio.")
    parser.add_argument("--list", "-l", action="store_true",
                        help="Lista los modelos disponibles y sale.")
    args = parser.parse_args()

    if args.list:
        list_models()
        sys.exit(0)

    if not MODELS_DIR.exists():
        print(f"ERROR: No se encontró el directorio de modelos: {MODELS_DIR}")
        sys.exit(1)

    models = discover_models()
    if not models:
        print(f"ERROR: No se encontraron modelos con _results.json en {MODELS_DIR}")
        sys.exit(1)

    initial = None
    if args.model:
        initial = next((m for m in models if m["name"] == args.model), None)
        if initial is None:
            print(f"ERROR: Modelo '{args.model}' no encontrado.")
            list_models()
            sys.exit(1)

    app = EvaluatorApp(models, initial_model=initial)
    app.mainloop()


if __name__ == "__main__":
    main()
