# File: ecosystem_sim.py
# This script runs a spatial ecosystem simulation where zebras, rhinos, and lions move across
# a habitat map made of grassland, forest, and river areas. It models how each species spreads
# out, grows, competes, hunts, and struggles with habitat-specific limits over time, then saves
# snapshot images of the populations into a PDF.

from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap, BoundaryNorm

# --------------------------
#     Model Parameters     |
# --------------------------
r_z = 0.85
r_r = 0.30
gamma = 0.75

beta_z = 0.30
h_z = 0.05
delta_z = 0.15

beta_r = 0.015
h_r = 0.12
delta_r = 0.04
juvenile_frac = 0.10

alpha_zr = 0.20
alpha_rz = 0.03
mu_forest = 0.02

D_z_grass = 0.30
D_z_forest = 0.12
D_z_river = 0.03

D_r_grass = 0.10
D_r_forest = 0.025
D_r_river = 0.05

D_l_grass = 1.25
D_l_forest = 0.60
D_l_river = 0.08

territory_strength = 0.08

food_half = 12.0
starve_max = 0.18

map_scale_m_per_cell = 25.0
zebra_river_access_width_m = 40.0
rhino_river_access_width_m = 30.0
lion_river_access_width_m = 50.0

mu_z_river = 0.03
mu_r_river = 0.04
mu_l_river = 0.02

# Forest rhino growth is modeled as a fraction of normal rhino growth
rhino_forest_growth_scale = 0.50

# Optional preview of classified habitat map before simulation
show_habitat_preview = False


# ----------------------------------------
#     Habitat Loading/Classification     |
# ----------------------------------------
def load_habitat_map(img_path):
    """
    This function loads a habitat image and turns it into a numeric habitat map. In the map,
    0 represents grassland, 1 represents forest, and 2 represents river. It can work with
    grayscale images, single channel images, standard RGB images, and images with extra
    channels such as RGBA. After the image is normalized to values between 0 and 1, the
    function classifies each pixel based on its color. A pixel is treated as river when
    blue is strong and clearly the dominant color. It is treated as forest when green is
    strong and dominant, as long as it was not already classified as river. Any remaining
    pixels are treated as grassland.
    """

    img = mpimg.imread(img_path)
    img = np.asarray(img)

    # Grayscale -> RGB
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)

    # Single channel -> RGB
    if img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)

    # RGBA or extra channels -> keep only RGB
    if img.ndim == 3 and img.shape[2] >= 4:
        img = img[:, :, :3]

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Unsupported image shape: {img.shape}. Expected HxWx3 (or RGBA / grayscale).")

    img = img.astype(np.float32)

    # Normalize uint8-like images from [0,255] to [0,1]
    if img.max() > 1.0:
        img = img/255.0

    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]

    H, W, _ = img.shape
    habitat_map = np.zeros((H, W), dtype=np.uint8)

    river_mask = (b > 0.5) & (b > g) & (b > r)
    forest_mask = (g > 0.6) & (g > r) & (~river_mask)

    habitat_map[forest_mask] = 1
    habitat_map[river_mask] = 2

    return habitat_map


def preview_habitat_map(habitat_map):
    cmap = ListedColormap([
        "#fff6cf",  # grassland
        "#b4d98a",  # forest
        "#0079c3",  # river
    ])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    plt.figure(figsize=(8, 6))
    plt.imshow(habitat_map, origin="lower", interpolation="nearest", cmap=cmap, norm=norm,)
    plt.title("Classified habitat map")

    cbar = plt.colorbar(ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Grassland", "Forest", "River"])

    plt.tight_layout()

    # Show window without blocking the rest of the program
    plt.show(block=False)
    plt.pause(0.1)

# ----------------------
#     Mask Helpers     |
# ----------------------
def expand_mask_one_step(mask):
    """
    This function takes a mask and expands it outward by one cell using the four direct
    neighboring positions. In other words, each cell can extend to the cell above it, below
    it, to the left, and to the right.
    """
    expanded = mask.copy()

    expanded[:, 1:] |= mask[:, :-1]
    expanded[:, :-1] |= mask[:, 1:]
    expanded[1:, :] |= mask[:-1, :]
    expanded[:-1, :] |= mask[1:, :]

    return expanded


def river_access_mask(river_mask, crossing_depth_cells):
    """
    This function creates a mask showing which river cells are reachable for species specific
    drinking or crossing behavior. A river cell is considered accessible if it is close enough
    to non river land, based on the number of cells given by crossing_depth_cells. To determine
    this, the function repeatedly expands outward using the four direct neighboring cells
    until it marks the river cells that fall within that allowed distance.
    """
    nonriver = ~river_mask
    expanded = nonriver.copy()

    for _ in range(crossing_depth_cells):
        expanded = expand_mask_one_step(expanded)

    return river_mask & expanded

# -------------------
#     Diffusion     |
# -------------------
def diffusion_variable_neumann(U, D_map, allowed_mask, dx=1.0, dy=1.0):
    """
    This function computes diffusion when the diffusion rate can vary from place to place.
    It also applies zero flux behavior at the outer boundaries and at habitat barriers,
    which means movement does not pass through those edges and instead stays contained
    within the allowed region.
    """
    U_l = np.empty_like(U)
    U_r = np.empty_like(U)
    U_u = np.empty_like(U)
    U_d = np.empty_like(U)

    D_l = np.empty_like(D_map)
    D_r = np.empty_like(D_map)
    D_u = np.empty_like(D_map)
    D_d = np.empty_like(D_map)

    M_l = np.empty_like(allowed_mask)
    M_r = np.empty_like(allowed_mask)
    M_u = np.empty_like(allowed_mask)
    M_d = np.empty_like(allowed_mask)

    U_l[:, 1:] = U[:, :-1]
    U_l[:, 0] = U[:, 0]
    U_r[:, :-1] = U[:, 1:]
    U_r[:, -1] = U[:, -1]
    U_u[1:, :] = U[:-1, :]
    U_u[0, :] = U[0, :]
    U_d[:-1, :] = U[1:, :]
    U_d[-1, :] = U[-1, :]

    D_l[:, 1:] = D_map[:, :-1]
    D_l[:, 0] = D_map[:, 0]
    D_r[:, :-1] = D_map[:, 1:]
    D_r[:, -1] = D_map[:, -1]
    D_u[1:, :] = D_map[:-1, :]
    D_u[0, :] = D_map[0, :]
    D_d[:-1, :] = D_map[1:, :]
    D_d[-1, :] = D_map[-1, :]

    M_l[:, 1:] = allowed_mask[:, :-1]
    M_l[:, 0] = allowed_mask[:, 0]
    M_r[:, :-1] = allowed_mask[:, 1:]
    M_r[:, -1] = allowed_mask[:, -1]
    M_u[1:, :] = allowed_mask[:-1, :]
    M_u[0, :] = allowed_mask[0, :]
    M_d[:-1, :] = allowed_mask[1:, :]
    M_d[-1, :] = allowed_mask[-1, :]

    D_xm = 0.5 * (D_map + D_l) * (allowed_mask & M_l)
    D_xp = 0.5 * (D_map + D_r) * (allowed_mask & M_r)
    D_ym = 0.5 * (D_map + D_u) * (allowed_mask & M_u)
    D_yp = 0.5 * (D_map + D_d) * (allowed_mask & M_d)

    x_diffusion = (D_xp * (U_r - U) - D_xm * (U - U_l)) / (dx * dx)
    y_diffusion = (D_yp * (U_d - U) - D_ym * (U - U_u)) / (dy * dy)
    
    return x_diffusion + y_diffusion



# -----------------
#      Output     |
# -----------------
def save_snapshots_to_pdf(snapshots, pdf_path, times=None, num_snapshots=5):
    if not snapshots:
        return

    idxs = np.linspace(0, len(snapshots) - 1, min(num_snapshots, len(snapshots)), dtype=int,)

    z_vmax = max(1e-12, max(s[0].max() for s in snapshots))
    r_vmax = max(1e-12, max(s[1].max() for s in snapshots))
    l_vmax = max(1e-12, max(s[2].max() for s in snapshots))

    with PdfPages(pdf_path) as pdf:
        for k, idx in enumerate(idxs):
            z_data, r_data, l_data = snapshots[idx]
            fig, axs = plt.subplots(1, 3, figsize=(16, 5))

            if times is not None:
                title_suffix = f"t = {times[idx]:.2f}"
            else:
                title_suffix = f"Snapshot {k + 1}"

            im0 = axs[0].imshow(z_data, cmap="Greens", origin="lower",interpolation="nearest", vmin=0, vmax=z_vmax,)
            axs[0].set_title(f"Zebras ({title_suffix})")
            plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

            im1 = axs[1].imshow(r_data, cmap="Blues", origin="lower", interpolation="nearest", vmin=0, vmax=r_vmax,)
            axs[1].set_title(f"Rhinos ({title_suffix})")
            plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

            im2 = axs[2].imshow(l_data, cmap="Reds", origin="lower", interpolation="nearest", vmin=0, vmax=l_vmax,)
            axs[2].set_title(f"Lions ({title_suffix})")
            plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

def parse_args():
    parser = argparse.ArgumentParser(description="Run the zebra-rhino-lion reaction-diffusion simulation.")

    parser.add_argument("image", type=Path, help="Map image file (the output PDF will be saved in the same folder)",)

    parser.add_argument("--snapshots", type=int, default=40, help="Maximum number of snapshots to save to the PDF",)

    preview_group = parser.add_mutually_exclusive_group()
    preview_group.add_argument("--preview", dest="preview", action="store_true", help="Show classified habitat map before simulation",)
    preview_group.add_argument("--no-preview", dest="preview", action="store_false", help="Do not show classified habitat map before simulation",)

    parser.set_defaults(preview=show_habitat_preview)
    return parser.parse_args()


# ---------------------------
#      Main Simulation      |
# ---------------------------
def main():
    args = parse_args()

    img_path = args.image.expanduser().resolve()
    num_snapshots_requested = max(1, args.snapshots)

    if not img_path.exists():
        raise FileNotFoundError(f"Habitat image not found: {img_path}")

    # Output PDF goes in the same folder as the image
    pdf_path = img_path.with_name(f"{img_path.stem}_snapshots.pdf")

    # Load habitat map
    habitat_map = load_habitat_map(img_path)

    if args.preview:
        preview_habitat_map(habitat_map)

    H, W = habitat_map.shape
    dx = 1.0
    dy = 1.0

    # -------------------------
    #      Habitat masks      |
    # -------------------------
    grass_mask = habitat_map == 0
    forest_mask = habitat_map == 1
    river_mask = habitat_map == 2
    land_mask = grass_mask | forest_mask

    # -----------------------------------------------------
    #      Convert river widths from meters to cells      |
    # -----------------------------------------------------
    zebra_crossing_depth_cells = max(1, int(np.ceil(zebra_river_access_width_m / map_scale_m_per_cell)))
    rhino_crossing_depth_cells = max(1, int(np.ceil(rhino_river_access_width_m / map_scale_m_per_cell)))
    lion_crossing_depth_cells = max(1, int(np.ceil(lion_river_access_width_m / map_scale_m_per_cell)))

    z_river_access_mask = river_access_mask(river_mask, zebra_crossing_depth_cells)
    r_river_access_mask = river_access_mask(river_mask, rhino_crossing_depth_cells)
    l_river_access_mask = river_access_mask(river_mask, lion_crossing_depth_cells)

    print(f"Zebra river access depth = {zebra_crossing_depth_cells} cells")
    print(f"Rhino river access depth = {rhino_crossing_depth_cells} cells")
    print(f"Lion river access depth  = {lion_crossing_depth_cells} cells")

    # -----------------------------------
    #      Species occupancy masks      |
    # -----------------------------------
    z_mask = land_mask | z_river_access_mask
    r_mask = land_mask | r_river_access_mask
    l_mask = land_mask | l_river_access_mask

    # -------------------------------
    #      Carrying capacities      |
    # -------------------------------
    K_z_map = np.zeros((H, W), dtype=float)
    K_z_map[grass_mask] = 120.0
    K_z_map[forest_mask] = 45.0
    K_z_map[z_river_access_mask] = 1.0

    K_r_map = np.zeros((H, W), dtype=float)
    K_r_map[grass_mask] = 35.0
    K_r_map[forest_mask] = 8.0
    K_r_map[r_river_access_mask] = 1.0

    K_l_map = np.zeros((H, W), dtype=float)
    K_l_map[grass_mask] = 18.0
    K_l_map[forest_mask] = 10.0
    K_l_map[l_river_access_mask] = 1.0

    # --------------------------
    #      Diffusion maps      |
    # --------------------------
    D_z_map = np.zeros((H, W), dtype=float)
    D_z_map[grass_mask] = D_z_grass
    D_z_map[forest_mask] = D_z_forest
    D_z_map[z_river_access_mask] = D_z_river

    D_r_map = np.zeros((H, W), dtype=float)
    D_r_map[grass_mask] = D_r_grass
    D_r_map[forest_mask] = D_r_forest
    D_r_map[r_river_access_mask] = D_r_river

    D_l_map = np.zeros((H, W), dtype=float)
    D_l_map[grass_mask] = D_l_grass
    D_l_map[forest_mask] = D_l_forest
    D_l_map[l_river_access_mask] = D_l_river

    # -------------------------------
    #      Initial populations      |
    # -------------------------------
    rng = np.random.default_rng(0)

    zebra_random_field = rng.random((H, W))
    rhino_random_field = rng.random((H, W))
    lion_random_field = rng.random((H, W))

    z_population = np.where(land_mask, 0.4 * K_z_map * zebra_random_field, 0.0)
    r_population = np.where(land_mask, 0.4 * K_r_map * rhino_random_field, 0.0)
    l_population = np.where(land_mask, 0.3 * K_l_map * lion_random_field, 0.0)

    # -------------------------------
    #      Time-step selection      |
    # -------------------------------
    T = 70.0

    D_max = max(D_z_map.max(), D_r_map.max(), D_l_map.max())
    dt_diffusion = dx * dx / (4.0 * D_max)

    R_max = max(r_z, r_r, gamma)
    dt_reaction = 1.0 / (10.0 * R_max)

    dt_candidate = 0.2 * min(dt_diffusion, dt_reaction)
    dt_candidate = min(0.005, dt_candidate)

    Nt = int(np.ceil(T / dt_candidate))
    dt = T / Nt

    print(f"Adjusted dt = {dt:.6f}, Nt = {Nt}")

    # ------------------------------
    #      Snapshots/progress      |
    # ------------------------------
    snapshots = []
    snapshot_times = []

    snapshot_interval = max(1, Nt // num_snapshots_requested)
    progress_interval = max(1, Nt // 10)

    # ---------------------------------
    #      Time integration loop      |
    # ---------------------------------
    for n in range(Nt):
        zebra_diffusion = diffusion_variable_neumann(z_population, D_z_map, z_mask, dx, dy)
        rhino_diffusion = diffusion_variable_neumann(r_population, D_r_map, r_mask, dx, dy)
        lion_diffusion = diffusion_variable_neumann(l_population, D_l_map, l_mask, dx, dy)

        # --------------------------
        #      Zebra dynamics      |
        # --------------------------
        zebra_growth = np.zeros_like(z_population)

        z_land = z_population[land_mask]
        r_land = r_population[land_mask]
        K_z_land = K_z_map[land_mask]

        zebra_competition_term = z_land + alpha_zr * r_land
        zebra_capacity_fraction = zebra_competition_term / (K_z_land + 1e-9)
        zebra_logistic_factor = 1.0 - zebra_capacity_fraction
        zebra_land_growth = r_z * z_land * zebra_logistic_factor

        zebra_growth[land_mask] = zebra_land_growth

        z_river = z_population[z_river_access_mask]
        zebra_river_stress = mu_z_river * z_river
        zebra_growth[z_river_access_mask] = -zebra_river_stress

        zebra_predation_numerator = beta_z * z_population * l_population
        zebra_predation_denominator = 1.0 + beta_z * h_z * z_population + 1e-9
        zebra_predation = zebra_predation_numerator / zebra_predation_denominator

        # --------------------------
        #      Rhino dynamics      |
        # --------------------------
        rhino_growth = np.zeros_like(r_population)

        r_grass = r_population[grass_mask]
        z_grass = z_population[grass_mask]
        K_r_grass = K_r_map[grass_mask]

        rhino_grass_competition = r_grass + alpha_rz * z_grass
        rhino_grass_capacity_fraction = rhino_grass_competition / (K_r_grass + 1e-9)
        rhino_grass_logistic_factor = 1.0 - rhino_grass_capacity_fraction
        rhino_grass_growth = r_r * r_grass * rhino_grass_logistic_factor

        rhino_growth[grass_mask] = rhino_grass_growth

        r_forest = r_population[forest_mask]
        z_forest = z_population[forest_mask]
        K_r_forest = K_r_map[forest_mask]

        rhino_forest_competition = r_forest + alpha_rz * z_forest
        rhino_forest_capacity_fraction = rhino_forest_competition / (K_r_forest + 1e-9)
        rhino_forest_logistic_factor = 1.0 - rhino_forest_capacity_fraction

        rhino_forest_birth_rate = rhino_forest_growth_scale * r_r
        rhino_forest_growth_part = (rhino_forest_birth_rate * r_forest * rhino_forest_logistic_factor)
        rhino_forest_stress_part = 0.5 * mu_forest * r_forest

        rhino_growth[forest_mask] = rhino_forest_growth_part - rhino_forest_stress_part

        r_river = r_population[r_river_access_mask]
        rhino_river_stress = mu_r_river * r_river
        rhino_growth[r_river_access_mask] = -rhino_river_stress

        juvenile_rhinos = juvenile_frac * r_population
        rhino_predation_numerator = beta_r * juvenile_rhinos * l_population
        rhino_predation_denominator = 1.0 + beta_r * h_r * juvenile_rhinos + 1e-9
        rhino_predation = rhino_predation_numerator / rhino_predation_denominator

        # -------------------------
        #      Lion dynamics      |
        # -------------------------
        lion_growth_from_zebras = delta_z * zebra_predation
        lion_growth_from_rhinos = delta_r * rhino_predation

        juvenile_rhinos_available = juvenile_frac * r_population
        prey_available = z_population + juvenile_rhinos_available

        lion_base_mortality = gamma * l_population

        lion_starvation_fraction = food_half / (prey_available + food_half + 1e-9)
        lion_starvation = starve_max * l_population * lion_starvation_fraction

        lion_density_fraction = np.zeros_like(l_population)
        lion_density_fraction[l_mask] = l_population[l_mask] / (K_l_map[l_mask] + 1e-9)
        lion_territory_penalty = (territory_strength * l_population * lion_density_fraction)

        lion_river_penalty = np.zeros_like(l_population)
        l_river = l_population[l_river_access_mask]
        lion_river_stress = mu_l_river * l_river
        lion_river_penalty[l_river_access_mask] = lion_river_stress

        # --------------------------------
        #      Total rate of change      |
        # --------------------------------
        zebra_total_change = zebra_diffusion + zebra_growth - zebra_predation
        rhino_total_change = rhino_diffusion + rhino_growth - rhino_predation
        lion_total_growth = lion_growth_from_zebras + lion_growth_from_rhinos
        lion_total_loss = (lion_base_mortality + lion_starvation + lion_territory_penalty + lion_river_penalty)
        lion_total_change = lion_diffusion + lion_total_growth - lion_total_loss

        # --------------------------------
        #      Forward Euler update      |
        # --------------------------------
        z_new = z_population + dt * zebra_total_change
        r_new = r_population + dt * rhino_total_change
        l_new = l_population + dt * lion_total_change

        if not np.isfinite(z_new).all():
            raise RuntimeError(f"Non-finite zebra values detected at step {n}")
        if not np.isfinite(r_new).all():
            raise RuntimeError(f"Non-finite rhino values detected at step {n}")
        if not np.isfinite(l_new).all():
            raise RuntimeError(f"Non-finite lion values detected at step {n}")

        neg_z = np.count_nonzero(z_new < 0.0)
        neg_r = np.count_nonzero(r_new < 0.0)
        neg_l = np.count_nonzero(l_new < 0.0)

        if (neg_z + neg_r + neg_l) > 0 and n % progress_interval == 0:
            print(f"Warning: negative values before clipping at step {n} "
            	  f"(z={neg_z}, r={neg_r}, l={neg_l})")

        z_new = np.clip(z_new, 0.0, None)
        r_new = np.clip(r_new, 0.0, None)
        l_new = np.clip(l_new, 0.0, None)

        z_new = np.where(z_mask, z_new, 0.0)
        r_new = np.where(r_mask, r_new, 0.0)
        l_new = np.where(l_mask, l_new, 0.0)

        z_population = z_new
        r_population = r_new
        l_population = l_new

        if (n % snapshot_interval == 0) or (n == Nt - 1):
            snapshots.append((z_population.copy(), r_population.copy(), l_population.copy(),))
            snapshot_times.append((n + 1) * dt)

        if n % progress_interval == 0:
            percent_done = 100.0 * (n + 1) / Nt
            print(f"Time step {n + 1}/{Nt} ({percent_done:.1f}%)...")

    # ---------------------------
    #      Save output PDF      |
    # ---------------------------
    number_of_snapshots = min(num_snapshots_requested, len(snapshots))
    save_snapshots_to_pdf(snapshots, pdf_path, times=snapshot_times, num_snapshots=number_of_snapshots,)

    print(f"Simulation complete. Snapshots saved to: {pdf_path}")

if __name__ == "__main__":
    main()