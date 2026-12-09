from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

IDX_1 = 0
IDX_2 = 9

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "thermal_history.npz"
FIG_DIR = BASE_DIR.parents[1] / "figures" / "hw07"

VMIN, VMAX = 17.0, 170.0
ELEV_MAIN, AZIM_MAIN = 28, -55


def load_data(data_path):
    with np.load(data_path, allow_pickle=False) as d:
        x_m = d["x_m"]
        z_m = d["z_m"]
        ages_ma = d["ages_ma"]
        temp_c = d["temperature_C"]
        active = d["active"]

    assert x_m.shape == (46,) and z_m.shape == (112,) and ages_ma.shape == (18,)
    assert temp_c.shape == (18, 112, 46) and active.shape == (18, 112, 46)
    assert np.all(np.diff(x_m) > 0) and np.all(np.diff(z_m) > 0) and np.all(np.diff(ages_ma) < 0)
    assert set(np.unique(active)).issubset({0, 1})
    assert np.all(np.isfinite(temp_c[active == 1])) and np.all(np.isnan(temp_c[active == 0]))
    return x_m, z_m, ages_ma, temp_c, active


def find_control_points(k, x_m, z_m, temp_c, active):
    rows = np.where(np.any(active[k] == 1, axis=1))[0]
    j_list = [int(rows[0]), int(rows[len(rows) // 2]), int(rows[-1])]
    epoch_pts = {}
    for lbl, j in zip(["A", "B", "C"], j_list):
        cols = np.where(active[k, j] == 1)[0]
        i = int(cols[len(cols) // 2])
        epoch_pts[lbl] = (j, i, float(x_m[i]), float(z_m[j]), float(temp_c[k, j, i]))
    return epoch_pts


def build_comparison(X, Z, x_lim, z_lim, box_aspect, x_m, z_m, ages_ma, epochs, frames, pts, fig_dir):
    fig = plt.figure(figsize=(18, 10))
    fig.subplots_adjust(left=0.05, right=0.94, bottom=0.07, top=0.92, wspace=0.32, hspace=0.28)

    for r, k in enumerate(epochs):
        T = frames[k]
        age = f"{ages_ma[k]:.1f} Ma"

        # 2D Map
        ax1 = fig.add_subplot(2, 3, r * 3 + 1)
        im = ax1.pcolormesh(X, Z, T, shading="nearest", cmap="viridis", vmin=VMIN, vmax=VMAX)
        ax1.set_xlim(x_lim)
        ax1.set_ylim(z_lim)
        ax1.invert_yaxis()
        ax1.set_aspect("equal")
        ax1.set(xlabel="x, m", ylabel="z, m", title=f"2D Map ({age})")
        fig.colorbar(im, ax=ax1, label="Temperature, °C", shrink=0.78, pad=0.04)

        for lbl, (j, i, xv, zv, tv) in pts[k].items():
            ax1.scatter(xv, zv, c="red", edgecolor="white", s=45, zorder=5, clip_on=False)
            dy = 140 if lbl == "A" else 0
            ax1.text(xv + 45, zv + dy, lbl, color="white", fontweight="bold", fontsize=9,
                     va="center", bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65), zorder=6)

        # 3D Surface
        ax2 = fig.add_subplot(2, 3, r * 3 + 2, projection="3d")
        ax2.computed_zorder = False
        sf = ax2.plot_surface(X, Z, T, cmap="viridis", vmin=VMIN, vmax=VMAX,
                              rcount=len(z_m), ccount=len(x_m), edgecolor="none", zorder=1)
        ax2.set(xlim=x_lim, ylim=z_lim, zlim=(VMIN, VMAX),
                xlabel="x, m", ylabel="z, m", zlabel="Temperature, °C", title=f"3D Surface ({age})")
        ax2.view_init(elev=ELEV_MAIN, azim=AZIM_MAIN)
        ax2.set_box_aspect(box_aspect)
        fig.colorbar(sf, ax=ax2, label="Temperature, °C", shrink=0.62, pad=0.14)

        for lbl, (j, i, xv, zv, tv) in pts[k].items():
            ax2.scatter(xv, zv, tv, c="red", edgecolor="white", s=45, depthshade=False, zorder=10)
            ax2.text(xv, zv, tv + 7, lbl, color="red", fontweight="bold", fontsize=10, zorder=11)

        # 3D Wireframe
        ax3 = fig.add_subplot(2, 3, r * 3 + 3, projection="3d")
        ax3.plot_wireframe(X, Z, T, rstride=1, cstride=1, color="teal", linewidth=0.5)
        ax3.set(xlim=x_lim, ylim=z_lim, zlim=(VMIN, VMAX),
                xlabel="x, m", ylabel="z, m", zlabel="Temperature, °C", title=f"3D Wireframe ({age})")
        ax3.view_init(elev=ELEV_MAIN, azim=AZIM_MAIN)
        ax3.set_box_aspect(box_aspect)

    fig.savefig(fig_dir / "comparison.png", dpi=200)
    fig.savefig(fig_dir / "comparison.svg")
    plt.close(fig)


def build_camera(X, Z, x_lim, z_lim, box_aspect, x_m, z_m, ages_ma, k_exp, frames, pts, fig_dir):
    fig_c = plt.figure(figsize=(15, 6.5))
    fig_c.subplots_adjust(left=0.04, right=0.93, bottom=0.08, top=0.88, wspace=0.28)

    for idx, (el, az, name) in enumerate([
        (20, 125, "Occluded view (slope hides domain)"),
        (32, -55, "Clear view (full slope visible)"),
    ], 1):
        ax = fig_c.add_subplot(1, 2, idx, projection="3d")
        ax.computed_zorder = False
        sf = ax.plot_surface(X, Z, frames[k_exp], cmap="viridis", vmin=VMIN, vmax=VMAX,
                             rcount=len(z_m), ccount=len(x_m), edgecolor="none", zorder=1)
        ax.set(xlim=x_lim, ylim=z_lim, zlim=(VMIN, VMAX),
               xlabel="x, m", ylabel="z, m", zlabel="Temperature, °C",
               title=f"{name}\nelev={el}, azim={az} ({ages_ma[k_exp]:.1f} Ma)")
        ax.view_init(elev=el, azim=az)
        ax.set_box_aspect(box_aspect)
        fig_c.colorbar(sf, ax=ax, label="Temperature, °C", shrink=0.65, pad=0.14)

        for lbl, (j, i, xv, zv, tv) in pts[k_exp].items():
            ax.scatter(xv, zv, tv, c="red", edgecolor="white", s=45, depthshade=False, zorder=10)
            ax.text(xv, zv, tv + 7, lbl, color="red", fontweight="bold", fontsize=10, zorder=11)

    fig_c.savefig(fig_dir / "camera.png", dpi=200)
    plt.close(fig_c)


def build_mask_error(X, Z, x_lim, z_lim, box_aspect, x_m, z_m, ages_ma, temp_c, active, k_exp, frames, fig_dir):
    T_err = np.where(active[k_exp] == 1, temp_c[k_exp], 0.0)
    fig_e = plt.figure(figsize=(15, 6.5))
    fig_e.subplots_adjust(left=0.04, right=0.93, bottom=0.08, top=0.88, wspace=0.28)

    for idx, (arr, ttl) in enumerate([
        (frames[k_exp], f"Valid: outside domain NaN ({ages_ma[k_exp]:.1f} Ma)"),
        (T_err, f"Invalid: outside domain T = 0 ({ages_ma[k_exp]:.1f} Ma)"),
    ], 1):
        ax = fig_e.add_subplot(1, 2, idx, projection="3d")
        sf = ax.plot_surface(X, Z, arr, cmap="viridis", vmin=0.0, vmax=VMAX,
                             rcount=len(z_m), ccount=len(x_m), edgecolor="none")
        ax.set(xlim=x_lim, ylim=z_lim, zlim=(0.0, VMAX),
               xlabel="x, m", ylabel="z, m", zlabel="Temperature, °C", title=ttl)
        ax.view_init(elev=ELEV_MAIN, azim=AZIM_MAIN)
        ax.set_box_aspect(box_aspect)
        fig_e.colorbar(sf, ax=ax, label="Temperature, °C", shrink=0.65, pad=0.14)

    fig_e.savefig(fig_dir / "mask_error.png", dpi=200)
    plt.close(fig_e)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x_m, z_m, ages_ma, temp_c, active = load_data(DATA_PATH)

    X, Z = np.meshgrid(x_m, z_m, indexing="xy")
    assert X.shape == (112, 46) and Z.shape == (112, 46)
    assert X[10, 5] == x_m[5] and Z[10, 5] == z_m[10]
    assert X[50, 30] == x_m[30] and Z[50, 30] == z_m[50]

    dx = float(x_m[1] - x_m[0])
    dz = float(z_m[1] - z_m[0])
    x_lim = (float(x_m[0] - 0.5 * dx), float(x_m[-1] + 0.5 * dx))
    z_lim = (float(z_m[0] - 0.5 * dz), float(z_m[-1] + 0.5 * dz))
    box_aspect = (1.0, (z_lim[1] - z_lim[0]) / (x_lim[1] - x_lim[0]), 0.85)

    epochs = [IDX_1, IDX_2]
    frames = {}
    pts = {}

    for k in epochs:
        T = np.where(active[k] == 1, temp_c[k], np.nan)
        frames[k] = T
        pts[k] = find_control_points(k, x_m, z_m, temp_c, active)
        print(f"Epoch k={k} ({ages_ma[k]:.2f} Ma): active={np.sum(active[k]==1)}, "
              f"min={np.nanmin(T):.2f}, max={np.nanmax(T):.2f} °C")
        for lbl, (j, i, xv, zv, tv) in pts[k].items():
            print(f"  {lbl}: j={j}, i={i}, x={xv:.1f}, z={zv:.1f}, T={tv:.2f}")

    ij, ii = np.argwhere(active[IDX_2] == 0)[0]
    print(f"\nInactive cell in k={IDX_2} [{ij}, {ii}]: x={x_m[ii]:.1f}, z={z_m[ij]:.1f}, T={temp_c[IDX_2, ij, ii]}")

    build_comparison(X, Z, x_lim, z_lim, box_aspect, x_m, z_m, ages_ma, epochs, frames, pts, FIG_DIR)
    build_camera(X, Z, x_lim, z_lim, box_aspect, x_m, z_m, ages_ma, IDX_2, frames, pts, FIG_DIR)
    build_mask_error(X, Z, x_lim, z_lim, box_aspect, x_m, z_m, ages_ma, temp_c, active, IDX_2, frames, FIG_DIR)

    # GIF animation
    fig_g = plt.figure(figsize=(13, 5.5))
    fig_g.subplots_adjust(left=0.06, right=0.92, bottom=0.10, top=0.90, wspace=0.25)
    ax_g1 = fig_g.add_subplot(1, 2, 1)
    ax_g2 = fig_g.add_subplot(1, 2, 2, projection="3d")

    def step(k):
        ax_g1.clear()
        ax_g2.clear()
        Tk = np.where(active[k] == 1, temp_c[k], np.nan)
        ax_g1.pcolormesh(X, Z, Tk, shading="nearest", cmap="viridis", vmin=VMIN, vmax=VMAX)
        ax_g1.set_xlim(x_lim)
        ax_g1.set_ylim(z_lim)
        ax_g1.invert_yaxis()
        ax_g1.set_aspect("equal")
        ax_g1.set(xlabel="x, m", ylabel="z, m", title=f"2D Map ({ages_ma[k]:.1f} Ma)")
        ax_g2.plot_surface(X, Z, Tk, cmap="viridis", vmin=VMIN, vmax=VMAX,
                           rcount=len(z_m), ccount=len(x_m), edgecolor="none")
        ax_g2.set(xlim=x_lim, ylim=z_lim, zlim=(VMIN, VMAX),
                  xlabel="x, m", ylabel="z, m", zlabel="Temperature, °C", title=f"3D Surface ({ages_ma[k]:.1f} Ma)")
        ax_g2.view_init(elev=ELEV_MAIN, azim=AZIM_MAIN)
        ax_g2.set_box_aspect(box_aspect)

    animation = FuncAnimation(fig_g, step, frames=len(ages_ma), interval=500)
    animation.save(FIG_DIR / "thermal_history.gif", writer=PillowWriter(fps=2))
    plt.close(fig_g)
    print("DONE!")


if __name__ == "__main__":
    main()