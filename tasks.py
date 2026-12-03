"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
from matplotlib.colors import ListedColormap


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Plot predicted Iris classes and the measured samples in feature space."""
    class_names = ("setosa", "versicolor", "virginica")
    point_colors = ("#2878B5", "#F28E2B", "#59A14F")
    region_colors = ("#CFE4F3", "#FAD8B2", "#CFE8CC")

    ax.contourf(
        xx,
        yy,
        region,
        levels=np.arange(-0.5, 3.5, 1),
        cmap=ListedColormap(region_colors),
        alpha=0.8,
    )

    for class_id, (class_name, color) in enumerate(
        zip(class_names, point_colors)
    ):
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            c=color,
            edgecolors="black",
            linewidths=0.6,
            s=36,
            label=class_name,
        )

    ax.set(
        xlim=(xx.min(), xx.max()),
        ylim=(yy.min(), yy.max()),
        xlabel="Petal length (cm)",
        ylabel="Petal width (cm)",
        title="Predicted regions and observed species",
    )
    ax.legend(title="Observed species", loc="upper left")
    ax.grid(alpha=0.2)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Plot one prediction-probability map for each Iris class."""
    if probabilities.shape[-1] != len(class_names):
        raise ValueError("Probability columns must match the supplied class names.")

    levels = np.linspace(0.0, 1.0, 11)
    for class_index, (ax, class_name) in enumerate(zip(axes, class_names)):
        probability_map = ax.contourf(
            xx,
            yy,
            probabilities[:, :, class_index],
            levels=levels,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        colorbar = ax.figure.colorbar(
            probability_map,
            ax=ax,
            ticks=np.linspace(0.0, 1.0, 6),
        )
        colorbar.set_label("Predicted probability")

        ax.set(
            xlim=(xx.min(), xx.max()),
            ylim=(yy.min(), yy.max()),
            xlabel="Petal length (cm)",
            ylabel="Petal width (cm)",
            title=f"P({class_name})",
        )


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    raise NotImplementedError("TODO C: 3D decision boundary")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    raise NotImplementedError("TODO D: 3D probability view")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
