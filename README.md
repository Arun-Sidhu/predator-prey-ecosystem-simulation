# Ecosystem Simulation

A habitat aware reaction diffusion simulation in Python that models how zebras, rhinos, and lions spread, compete, hunt, and decline across a 2D landscape built from an input map image.

This project combines image based habitat classification, ecological population dynamics, numerical simulation, and scientific visualization in one end to end workflow. It takes a terrain map as input, converts it into grassland, forest, and river regions, simulates three interacting animal populations over time, and saves the results as a multi page PDF of spatial population snapshots.

## Why this project stands out

This is more than a basic plotting script. It demonstrates several skills that translate well to technical and research oriented work.

- Spatial modeling on a 2D grid
- Image preprocessing and habitat classification
- Reaction diffusion simulation with variable coefficients
- Numerical stability aware timestep selection
- Scientific computing with NumPy
- Data visualization with Matplotlib
- Reproducible experiments through fixed random seeding
- End to end output generation for analysis and presentation

## Project summary

The simulation tracks three species with different ecological roles.

- **Zebras** grow logistically, diffuse through the habitat, compete with rhinos, and are preyed on by lions.
- **Rhinos** grow more slowly, compete with zebras, experience habitat specific stress, and expose only their juvenile fraction to lion predation.
- **Lions** move quickly across land, gain population from available prey, and lose population through mortality, starvation, territory pressure, and river related stress.

The landscape is not uniform. Each cell belongs to one of three habitat classes.

- **Grassland**
- **Forest**
- **River**

Those classes determine where each species can live, how quickly it can move, and what carrying capacity or stress it experiences.

## Visuals

### Habitat map used by the simulation

This map is classified into grassland, forest, and river cells before the simulation begins.

![Habitat map](river_map.png)

### Simulation output

The script saves a PDF of zebra, rhino, and lion population heatmaps over time.

- [View the full snapshot PDF](snapshots.pdf)

In the sample output, each PDF page contains three side by side heatmaps labeled for zebras, rhinos, and lions at a specific time step. The early pages begin around `t = 0.01`, and later pages show how the spatial distributions evolve as the populations diffuse and interact over time. Based on the uploaded sample, zebras and rhinos develop smoother habitat shaped density patterns while lions remain more broadly distributed but are suppressed in river dominated regions.

## How it works

### 1. Habitat classification

The program reads an image and converts it into a numeric habitat map.

- Blue dominant pixels become river
- Green dominant pixels become forest
- Remaining pixels become grassland

It supports grayscale, single channel, RGB, and RGBA style inputs.

### 2. Habitat masks and river access

After classification, the script builds masks for grassland, forest, river, and land. It also computes species specific river access masks, which let each species enter only a limited depth of river cells based on its configured crossing width.

### 3. Variable diffusion

Each species diffuses across the grid with habitat specific diffusion values. Movement is constrained by zero flux style behavior at the outer boundary and by habitat barriers that species are not allowed to cross.

### 4. Population dynamics

The model includes several interacting ecological effects.

- Logistic growth
- Zebra rhino competition
- Lion predation on zebras
- Lion predation on juvenile rhinos
- Forest stress for rhinos
- River stress for all species
- Lion mortality
- Lion starvation based on available prey
- Lion territory pressure at high density

### 5. Time integration

The simulation uses a forward Euler update and chooses a conservative timestep based on both diffusion and reaction scale limits. During the run, it checks for non finite values, clips negative populations to zero, and enforces habitat masks after every update.

### 6. Output generation

At selected intervals, the script stores population snapshots for all three species and saves them into a PDF in the same folder as the input image.

## Repository contents

- `ecosystem_sim.py` runs the full simulation
- `river_map.png` example habitat map
- `snapshots.pdf` example simulation output

## Requirements

Install the dependencies with:

```bash
pip install numpy matplotlib
```

This project uses:

- Python 3
- NumPy
- Matplotlib

## Usage

Run the simulation from the terminal like this:

```bash
python ecosystem_sim.py /path/to/your/map_image.png
```

Choose how many snapshots to keep in the output PDF:

```bash
python ecosystem_sim.py /path/to/your/map_image.png --snapshots 20
```

Preview the classified habitat map before the simulation starts:

```bash
python ecosystem_sim.py /path/to/your/map_image.png --preview
```

Skip the preview explicitly:

```bash
python ecosystem_sim.py /path/to/your/map_image.png --no-preview
```

## Command line arguments

### Required

- `image`  
  Path to the habitat image file

### Optional

- `--snapshots`  
  Maximum number of snapshots to save to the PDF  
  Default is `40`

- `--preview`  
  Show the classified habitat map before the simulation begins

- `--no-preview`  
  Do not show the classified habitat map before the simulation begins

## Example output naming

If the input image is:

```text
savanna_map.png
```

the output PDF will be:

```text
savanna_map_snapshots.pdf
```

## Main model ideas

This script uses several groups of parameters to control behavior.

- Species growth and mortality
- Predation and handling effects
- Competition coefficients
- Habitat specific diffusion constants
- Carrying capacities by habitat
- River access widths
- Habitat stress penalties
- Lion starvation and territory penalties

These parameters can be edited directly in `ecosystem_sim.py` to explore different ecological scenarios.

## What this project demonstrates

From a portfolio perspective, this project shows that you can:

- Build a complete simulation pipeline from raw input to visual output
- Translate domain rules into a working numerical model
- Work with matrix based scientific computing
- Design configurable systems with interpretable parameters
- Produce research style outputs that are easy to inspect and present

## Limitations

This is an exploratory ecological model rather than a real world validated forecasting system.

A few important limitations are:

- Habitat classification depends on fixed color thresholds
- The numerical method is simple forward Euler integration
- Biological parameters are hand tuned rather than fitted to field data
- The model does not include seasonality, weather, disease, or migration memory

## Possible extensions

- Add more species or food sources
- Add seasonal forcing
- Add parameter files instead of hard coded constants
- Replace PDF only output with animations or videos
- Add calibration against real habitat or population data
- Compare multiple maps in batch mode

## Quick start

```bash
pip install numpy matplotlib
python ecosystem_sim.py river_map.png --snapshots 20 --preview
```

## Resume style one liner

Python ecosystem simulation that classifies habitat from an image and models zebra, rhino, and lion population dynamics with reaction diffusion equations, habitat constraints, and PDF snapshot output.
