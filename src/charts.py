from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


class Charts:
    """Static PNG charts: side-by-side panels, one y-axis each."""

    def __init__(self, folder: Path):
        self.folder = folder

    def lines(self, name, title, labels, panels, xlabel) -> str:
        """panels: {panel title: {series: values}}"""
        figure, axes = self._figure(title, len(panels))
        for axis, (panel, series) in zip(axes, panels.items()):
            for color, (label, values) in zip(COLORS, series.items()):
                axis.plot(labels, values, marker="o", markersize=7, linewidth=2, color=color, label=label)
            self._style(axis, panel, xlabel)
        return self._save(figure, axes, name)

    def bars(self, name, title, labels, panels, xlabel, stacked=False) -> str:
        figure, axes = self._figure(title, len(panels))
        for axis, (panel, series) in zip(axes, panels.items()):
            width = 0.6 if stacked else 0.7 / len(series)
            bottom = [0] * len(labels)
            for n, (color, (label, values)) in enumerate(zip(COLORS, series.items())):
                offset = 0 if stacked else (n - (len(series) - 1) / 2) * width
                axis.bar([i + offset for i in range(len(labels))], values, width, label=label, color=color,
                         bottom=bottom if stacked else None, edgecolor="white", linewidth=1)
                bottom = [b + v for b, v in zip(bottom, values)]
            axis.set_xticks(range(len(labels)), labels)
            self._style(axis, panel, xlabel)
        return self._save(figure, axes, name)

    @staticmethod
    def _figure(title, count):
        figure, axes = plt.subplots(1, count, figsize=(max(9, 5.5 * count), 4.6), squeeze=False)
        figure.suptitle(title, x=0.01, ha="left", fontsize=13)
        return figure, axes[0]

    @staticmethod
    def _style(axis, panel, xlabel):
        axis.set_title(panel, fontsize=11, loc="left")
        axis.set_xlabel(xlabel)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axis.set_axisbelow(True)

    def _save(self, figure, axes, name) -> str:
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False, fontsize=9)
        figure.tight_layout(rect=(0, 0.07, 1, 1))
        figure.savefig(self.folder / f"{name}.png", dpi=160)
        plt.close(figure)
        return f"![{name}]({name}.png)"
