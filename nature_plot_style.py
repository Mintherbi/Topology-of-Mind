"""Shared Nature-style plotting defaults for the Visual TDA notebooks."""

from __future__ import annotations

from typing import Any


NATURE_COLORS = {
    "blue": "#3B5B92",
    "orange": "#D9822B",
    "green": "#2F7D5B",
    "red": "#B84A4A",
    "purple": "#6F5B9A",
    "teal": "#2D7F8E",
    "gray": "#5F6670",
    "light_gray": "#D7DCE2",
    "black": "#1F2328",
}

NATURE_PALETTE = [
    NATURE_COLORS["blue"],
    NATURE_COLORS["orange"],
    NATURE_COLORS["green"],
    NATURE_COLORS["red"],
    NATURE_COLORS["purple"],
    NATURE_COLORS["teal"],
    NATURE_COLORS["gray"],
]

NATURE_CMAPS = {
    "sequential": "cividis",
    "diverging": "RdBu_r",
    "density": "magma",
    "time": "viridis",
}


def _coerce_savefig_kwargs(kwargs: dict[str, Any], min_dpi: int) -> dict[str, Any]:
    dpi_value = kwargs.get("dpi")
    if isinstance(dpi_value, (int, float)):
        kwargs["dpi"] = max(int(dpi_value), min_dpi)
    elif dpi_value is None:
        kwargs["dpi"] = min_dpi

    kwargs.setdefault("bbox_inches", "tight")
    kwargs.setdefault("pad_inches", 0.02)
    kwargs.setdefault("facecolor", "white")
    return kwargs


def enforce_nature_savefig(min_dpi: int = 300) -> None:
    """Make notebook exports publication-ready even when older cells pass low dpi."""
    import matplotlib.figure as figure_module
    import matplotlib.pyplot as plt

    if not getattr(plt.savefig, "_visual_tda_nature_wrapped", False):
        original_pyplot_savefig = plt.savefig

        def pyplot_savefig(*args: Any, **kwargs: Any) -> Any:
            return original_pyplot_savefig(*args, **_coerce_savefig_kwargs(kwargs, min_dpi))

        pyplot_savefig._visual_tda_nature_wrapped = True  # type: ignore[attr-defined]
        plt.savefig = pyplot_savefig  # type: ignore[assignment]

    if not getattr(figure_module.Figure.savefig, "_visual_tda_nature_wrapped", False):
        original_figure_savefig = figure_module.Figure.savefig

        def figure_savefig(self: Any, *args: Any, **kwargs: Any) -> Any:
            return original_figure_savefig(self, *args, **_coerce_savefig_kwargs(kwargs, min_dpi))

        figure_savefig._visual_tda_nature_wrapped = True  # type: ignore[attr-defined]
        figure_module.Figure.savefig = figure_savefig  # type: ignore[assignment]


def set_nature_style(*, font_scale: float = 1.0, min_savefig_dpi: int = 300) -> list[str]:
    """Apply compact, colorblind-conscious plotting defaults for paper figures."""
    import matplotlib as mpl
    from cycler import cycler

    base_font = 7.5 * font_scale
    label_font = 8.0 * font_scale
    title_font = 8.5 * font_scale

    mpl.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": min_savefig_dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": base_font,
            "axes.titlesize": title_font,
            "axes.labelsize": label_font,
            "xtick.labelsize": base_font,
            "ytick.labelsize": base_font,
            "legend.fontsize": base_font,
            "legend.title_fontsize": label_font,
            "axes.titleweight": "regular",
            "axes.labelweight": "regular",
            "axes.edgecolor": NATURE_COLORS["black"],
            "axes.labelcolor": NATURE_COLORS["black"],
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": NATURE_COLORS["light_gray"],
            "grid.linewidth": 0.35,
            "grid.alpha": 0.55,
            "grid.linestyle": "-",
            "xtick.color": NATURE_COLORS["black"],
            "ytick.color": NATURE_COLORS["black"],
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            "patch.linewidth": 0.5,
            "scatter.edgecolors": "none",
            "image.cmap": NATURE_CMAPS["sequential"],
            "axes.prop_cycle": cycler(color=NATURE_PALETTE),
            "legend.frameon": False,
            "legend.handlelength": 1.4,
            "legend.borderaxespad": 0.3,
            "figure.constrained_layout.use": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    try:
        import seaborn as sns

        sns.set_theme(
            context="paper",
            style="ticks",
            palette=NATURE_PALETTE,
            rc={"axes.grid": True, "grid.color": NATURE_COLORS["light_gray"]},
        )
    except ImportError:
        pass

    enforce_nature_savefig(min_savefig_dpi)
    return NATURE_PALETTE


def clean_axes(ax: Any | None = None, *, grid: bool = True) -> Any:
    """Apply final axis polish to a single Matplotlib axes object."""
    import matplotlib.pyplot as plt

    target = ax if ax is not None else plt.gca()
    target.spines["top"].set_visible(False)
    target.spines["right"].set_visible(False)
    target.grid(grid, color=NATURE_COLORS["light_gray"], linewidth=0.35, alpha=0.55)
    target.tick_params(direction="out", length=2.5, width=0.6, colors=NATURE_COLORS["black"])
    return target


__all__ = [
    "NATURE_COLORS",
    "NATURE_PALETTE",
    "NATURE_CMAPS",
    "clean_axes",
    "enforce_nature_savefig",
    "set_nature_style",
]