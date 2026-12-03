"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FormatStrFormatter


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
    """Plot measured flowers and the fitted P(virginica) = 0.5 plane."""
    w2, w3, w4 = model.coef_[0]
    intercept = model.intercept_[0]
    if np.isclose(w4, 0.0):
        raise ValueError("Cannot solve the decision plane for petal width.")

    feature_ranges = np.ptp(X, axis=0)
    padding = 0.05 * feature_ranges
    lower = X.min(axis=0) - padding
    upper = X.max(axis=0) + padding

    x2_values = np.linspace(lower[0], upper[0], 45)
    x3_values = np.linspace(lower[1], upper[1], 45)
    x2_grid, x3_grid = np.meshgrid(x2_values, x3_values)
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + intercept) / w4

    x4_visible = np.where(
        (x4_grid >= lower[2]) & (x4_grid <= upper[2]),
        x4_grid,
        np.nan,
    )
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_visible,
        color="#7F8C8D",
        alpha=0.28,
        linewidth=0,
        antialiased=True,
        shade=False,
    )

    species = (
        (1, "Versicolor (measured)", "#D08A50"),
        (2, "Virginica (measured)", "#55A995"),
    )
    for class_id, label, color in species:
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            c=color,
            edgecolors="none",
            s=22,
            alpha=0.72,
            depthshade=False,
            label=label,
        )

    probe_x2 = 3.0
    probe_x3 = 5.0
    boundary_x4 = -(w2 * probe_x2 + w3 * probe_x3 + intercept) / w4
    probe_x4 = np.array([1.20, boundary_x4, 1.90])
    ax.plot(
        np.full(3, probe_x2),
        np.full(3, probe_x3),
        probe_x4,
        color="#4D5288",
        linestyle="--",
        linewidth=1.5,
    )
    ax.scatter(
        np.full(3, probe_x2),
        np.full(3, probe_x3),
        probe_x4,
        c=("#C45A0A", "#4D5288", "#00866E"),
        marker="D",
        s=150,
        edgecolors="#263238",
        linewidths=1.0,
        depthshade=False,
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        borderaxespad=0,
    )

    ax.set(
        xlim=(lower[0], upper[0]),
        ylim=(lower[1], upper[1]),
        zlim=(lower[2], upper[2]),
        xlabel=r"$x_2$ · sepal width (cm)",
        ylabel=r"$x_3$ · petal length (cm)",
        zlabel=r"$x_4$ · petal width (cm)",
    )
    ax.set_box_aspect((1.1, 1.4, 1.0))
    ax.view_init(elev=24, azim=-125)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Color a 3D probe grid by the fitted probability of virginica."""
    virginica_columns = np.flatnonzero(model.classes_ == 2)
    if virginica_columns.size != 1:
        raise ValueError("The fitted model must contain virginica class 2.")
    virginica_column = virginica_columns[0]

    # Match the probe volume and tick ranges shown in the Task 3 reference.
    lower = np.array([2.0, 3.0, 1.0])
    upper = np.array([3.8, 7.0, 2.6])
    x2_values = np.linspace(lower[0], upper[0], 11)
    x3_values = np.linspace(lower[1], upper[1], 15)
    x4_values = np.linspace(lower[2], upper[2], 11)
    x2_grid, x3_grid, x4_grid = np.meshgrid(
        x2_values,
        x3_values,
        x4_values,
        indexing="ij",
    )
    probes = np.column_stack(
        (x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel())
    )
    probabilities = model.predict_proba(probes)[:, virginica_column]

    probability_points = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=probabilities,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        marker="s",
        s=9,
        alpha=0.28,
        edgecolors="none",
        depthshade=False,
    )

    species = (
        (1, "versicolor (observed)", "#D95F02"),
        (2, "virginica (observed)", "#009E73"),
    )
    for class_id, label, color in species:
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            c=color,
            marker="o",
            s=34,
            edgecolors="#202020",
            linewidths=0.6,
            depthshade=False,
            label=label,
        )

    colorbar = ax.figure.colorbar(
        probability_points,
        ax=ax,
        pad=0.12,
        shrink=0.72,
        ticks=(0.0, 0.5, 1.0),
    )
    colorbar.set_label("P(virginica) at probe")

    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02))
    ax.set(
        xlim=(lower[0], upper[0]),
        ylim=(lower[1], upper[1]),
        zlim=(lower[2], upper[2]),
        xlabel=r"$x_2$ · sepal width (cm)",
        ylabel=r"$x_3$ · petal length (cm)",
        zlabel=r"$x_4$ · petal width (cm)",
        title="P(virginica) on a 3D probe grid",
    )
    ax.set_box_aspect((1.1, 1.4, 1.0))
    ax.view_init(elev=24, azim=-125)
    ax.set_xticks(np.arange(2.0, 3.76, 0.25))
    ax.set_yticks(np.arange(3.0, 7.01, 0.5))
    ax.set_zticks(np.arange(1.0, 2.61, 0.2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
