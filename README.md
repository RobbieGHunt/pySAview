# pySAview

A desktop viewer, live **pySAred 1.5.3** data-reduction interface, and off-specular 2D map explorer for ILL SuperADAM neutron reflectometry NeXus (`.nxs`) files and pySAred / pySAred_EH reduced outputs (`.dat` and `*_Data_reduction_summary.txt`). Original measurement files are strictly read-only — all ROIs, reductions, and calibrations stay in memory per scan and are written only to separate exports or self-contained `.pysaview.h5` sessions.

## Installation and launch

### Standalone binaries (recommended)

Download pre-built packages from **[GitHub Releases](https://github.com/RobbieGHunt/pySAview/releases)**:

- **Windows (x64):** `pySAview-windows-x64.zip` — extract and run `pySAview\pySAview.exe`.
- **macOS (Apple Silicon):** `pySAview-macos-arm64.dmg` — open and drag `pySAview.app` to Applications.
- **Linux (x64):** `pySAview-linux-x64.tar.xz` — extract and run `./pySAview/pySAview` (if Qt6 runtime libraries are missing on minimal systems, install them with the `apt-get` command below).

### From source (Python 3.12)

**Windows (PowerShell):**

```powershell
git clone https://github.com/RobbieGHunt/pySAview.git
cd pySAview
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
pySAview\run.bat
```

Use `pySAview\run.bat` (no console window) or `.venv\Scripts\pysaview.exe`. If startup fails, run `pySAview\run_debug.bat` to keep the console open.

**macOS & Linux:**

```bash
# Ubuntu / Debian Qt6 runtime libraries (Linux only):
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  libegl1 libgl1 libxkbcommon0 libdbus-1-3 libxcb-cursor0 libfontconfig1

git clone https://github.com/RobbieGHunt/pySAview.git
cd pySAview
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/pysaview
```

Open scan files or a saved session directly from the command line:

```bash
python -m pySAview path/to/scan.nxs          # or path/to/analysis.pysaview.h5
```

## 5-minute quick start

1. Launch **pySAview**.
2. Press **`Ctrl+E`** (**File ▸ Open Example Scans (5572 & 5594)**) to load two bundled polarized SuperADAM `.nxs` scans and inspect spin-separated reflectivity curves immediately in **Scan Charts**.
3. Open **File ▸ Open Example pySAred Reduced Scan (5560)** to overlay a pre-reduced `.dat` scan directly against the live `.nxs` curves without double-normalizing.
4. Switch to **Detector Image** (`Ctrl+3`) to inspect frames and adjust Signal / Background ROIs, or **2D Map** (`Ctrl+4`) to explore `α_i vs α_f` / `Qx vs Qz` maps, curvature alignment, and draggable 1D cuts.

See the **[User Guide](docs/user_guide.md)** for step-by-step recipes for every plot type, a SuperADAM/PNR glossary, and FAQ.

## Tabs and workflows

Load files via **File ▸ Open / Add File(s)…** (`Ctrl+O`, appends by default), **File ▸ Set Import Folder…** (`Ctrl+Shift+I`, with incremental **Refresh** `Shift+F5`), or drag-and-drop. Check scans in **Loaded Scans** to compare them on the chart; click a scan row to make it active.

| Tab | What you can do |
| --- | --- |
| **File Hierarchy** (`Ctrl+1`) | Browse NeXus HDF5 groups/datasets or reduced scan contents; preview 1D curves, 2D images (`viridis` default), tables, text, and attributes (`Ctrl+F` search). |
| **Scan Charts** (`Ctrl+2`) | Plot `θ` or `Q` reflectivity curves; compare raw `.nxs` and pre-reduced `.dat` scans across pure unpolarized **NR**, 2-channel (`u`/`d`), and 4-channel (`uu`/`ud`/`dd`/`du`) scans with auto-filtered channel style groups (**`Auto \| NR \| 2 \| 4 \| All`**), distinct spin symbols & symbol picker (`NR` ●, `u`/`uu` ●, `d`/`dd` ■, `ud` ▲, `du` ◆; vary by spin or scan), safe shade range (`0.35–0.90`), and waterfall offsets (spanning checked scans evenly); run per-scan **pySAred 1.5.3** reduction (overillumination, curvature, resizable BKG ROI, `θ₀`, Auto Plateau → 1, resolution, trimming) with copy/reset controls. |
| **Detector Image** (`Ctrl+3`) | Scrub frames across unpolarized NR (auto-detected when `Flipper1` does not switch), 2-channel (`u`/`d`), 4-channel (`uu`/`ud`/`dd`/`du`), or pooled-sum views with a linked colorbar (`viridis` default) and **Lock Levels** / **Auto Levels**; define fixed or peak-tracked Signal ROI (`Apply` to update chart) and freely resizable Background ROI (`k = A_sig / A_bkg`, live updates); inspect/export X & Y profiles with Log Y. |
| **2D Map** (`Ctrl+4`) | View Y-integrated off-specular heatmaps (`X pixel vs θ` default, `X pixel vs point`, `α_i vs α_f`, `Qx vs Qz`) with 3-tier both-sides transmitted-beam (including analyzer low-2θ scans) or manual pySAred angle calibration, unpolarized NR / 2- & 4-channel spin selection / pooled sums / spin asymmetry, non-destructive per-spin sample curvature, display-only **Smooth** mode, and draggable 1D cuts + ROI-summed profile with TSV export & clipboard copy. |
| **Metadata & Motors** (`Ctrl+5`) | Inspect experiment metadata, auto-detected polarization mode (`NR`, 2-ch PNR, 4-ch PNR with `pol_tr`/`ana_tr` motor positions), sample environment, motor positions, and parsed pySAred reduction summaries (`Ctrl+F` search). |

## Sessions (`File ▸ Save Session` / `Open Session…`)

Save your entire analysis workspace into a single portable, compressed **`.pysaview.h5`** bundle. A session embeds the raw NeXus HDF5 trees (preserving original gzip-compressed chunks losslessly) and pre-reduced `.dat`/summary data alongside every scan's Signal/Background ROI, reduction parameters, angle calibration, checked overlays, and plot settings. Reopen or share that single file anywhere — it streams read-only directly from disk with no external raw files required and never modifies original measurement files.

Personal UI defaults (theme, live UI & plot font sizes, HiDPI scale, default colormaps/symbols, auto-refresh, export defaults, and last-used open/save/export/ROI/session directories) are stored separately in **File ▸ Preferences…** (`Ctrl+,`).

## Exporting

All outputs live under **File ▸ Export** (or plot context menus / cut toolbars) and are guarded so no loaded measurement file can ever be overwritten. Tab-delimited exports include `#` metadata headers, full-precision unshifted linear values (readable with `pandas.read_csv(path, sep="\t", comment="#")`), and never bake in waterfall offsets, log scales, smoothing, or asymmetry blanking.

| Export | Contents |
| --- | --- |
| **Reflectivity Data (TSV)** (`Ctrl+Shift+E`) | Plotted Scan Charts curves with per-scan ROI & reduction metadata, step index, X, Y, 1σ `StdUncertainty`, plotted `LowerBound`/`UpperBound`, and optional `ResolutionSigma`. |
| **pySAred Reflectivity (`.dat`)…** | Headerless 3- or 4-column `.dat` files (`angle  I  dI  [Resolution_sigma]`) in `Qz`, `Degrees`, or `Radians` using canonical SFM naming (`{stem}_{pol} () SFM.dat`) + companion `*_SFM_Data_reduction_summary.txt`. |
| **Reflectivity / 2D Map Image** | Publication figures as PNG or SVG (also via right-click ▸ **Export Image…** on any plot). |
| **Off-Specular Map Data (TSV)** | Active map in current axes, spin/sum/asymmetry (`PartnerFrame` included for paired modes), curvature, and normalization with 1σ `StdUncertainty`. |
| **1D Cuts & Detector Profiles** | **Export Cuts (TSV)…** / **Copy Cut** in **2D Map** and **Export TSV** / **Copy** on **Detector Image** X/Y profiles. |
| **ROI Definition (`.roi.json`)** | Fixed or tracked Signal ROI sidecars saved/loaded explicitly per scan in **Detector Image**. |

## Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+O` | Open / Add File(s)… |
| `Ctrl+S` / `Ctrl+Shift+S` / `Ctrl+Shift+O` | Save Session / Save Session As… / Open Session… |
| `Ctrl+E` | Open Example Scans (`5572` & `5594`) |
| `Ctrl+Shift+I` / `Shift+F5` | Set Import Folder… / Refresh Import Folder |
| `F5` / `Ctrl+W` | Reload Active File / Unload Active File |
| `Ctrl+Shift+E` / `Ctrl+Shift+B` | Export Reflectivity Data (TSV) / Batch Export Checked Scans (`Export All…`) |
| `Ctrl+,` / `Ctrl+B` / `Ctrl+D` / `F1` / `F2` | Preferences / Toggle Sidebar / Dark Mode / Quick Guide / Keyboard & Plot Shortcuts |
| `Ctrl+1` – `Ctrl+5` | Switch tabs (Hierarchy, Charts, Detector, 2D Map, Metadata) |
| `Ctrl+Tab` / `Ctrl+Shift+Tab` | Next / previous top-level tab |
| `L` / `Shift+L` / `Q` / `F` | **Plots:** Log Y or Log intensity (`L`, all plot tabs), Log X (`Shift+L`), toggle `θ`↔`Q` (`Q`), Fit view (`F`, all plot tabs) |
| `Left` / `Right` | **Detector Image:** Step previous / next frame |
| `Ctrl+F` | **File Hierarchy & Metadata:** Focus search box |
| `Left-drag` / `Right-drag` / `Wheel` | **PyQtGraph plots:** Pan (or box-zoom), zoom X & Y independently, zoom around cursor (drag/wheel on an axis zooms only that axis; click `A` or right-click for menu) |

## Documentation

- **[User Guide — How to Get Each Plot](docs/user_guide.md)** — Practical recipes for 1D reflectivity, multi-scan overlays, ROIs, full pySAred reduction, 2D maps, sessions, glossary, and FAQ.
- **[Data Reduction (pySAred 1.5.3)](docs/reduction.md)** — Exact pipeline order, overillumination, curvature shearing, resizable BKG ROI, resolution formulas, and `.dat` I/O.
- **[Off-Specular Maps & Angle Calibration](docs/off_specular.md)** — Transmitted-beam and pySAred flat-detector calibration, `Qx`–`Qz` kinematics, smooth display mode, 4-channel spin sums & asymmetry.
- **[Normalization & Uncertainty](docs/normalization.md)** — Exposure normalization modes, pySAred 1.5.3 error propagation, 2D Map first-order uncertainty, and exact Garwood/Clopper-Pearson intervals.

## Development and tests

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
$env:QT_QPA_PLATFORM = "offscreen"
.venv\Scripts\python.exe -m pytest
```

Local Windows standalone bundles build with [pySAview/packaging/build.ps1](pySAview/packaging/build.ps1). Pushing a version tag (`v*`) triggers automated Windows, macOS, and Linux builds and publishes a GitHub Release via [.github/workflows/build-packages.yml](.github/workflows/build-packages.yml).

## License

MIT — see [LICENSE](LICENSE).
