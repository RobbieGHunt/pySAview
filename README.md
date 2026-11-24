# pySAview

A desktop viewer for ILL SuperADAM neutron reflectometry NeXus (`.nxs`) files
and pySAred / pySAred_EH reduced reflectivity outputs (`.dat` and
`*_Data_reduction_summary.txt`). Inspect file structure, view detector images,
and plot, reduce, or compare raw and reduced scans.

## Installation and launch

Requires **Python 3.12**. On Windows:

```powershell
git clone https://github.com/RobbieGHunt/pySAview.git
cd pySAview
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pySAview
```

After installation, launch with **`pySAview\run.bat`** (no console window) or
`.venv\Scripts\pysaview.exe`. If the application fails to start, run
`pySAview\run_debug.bat`, which keeps a console open to show the error. To open
a file directly:

```powershell
.venv\Scripts\python.exe -m pySAview "C:\path\to\scan.nxs"
```

## Using pySAview

Use **Open File(s)…** (appends selected files by default without unloading existing scans), **Set Folder…**, or drag-and-drop (files or a folder) to load scans, and **Unload** (`Ctrl+W` / `Delete`) to remove scans.
Setting an **Import Folder** (**File ▸ Set Import Folder…**, `Ctrl+Shift+I`, or the sidebar **Set Folder…**
button) imports all supported `.nxs` and pySAred reduced files in that directory; clicking **Refresh**
(`Shift+F5`) checks for new files, file-size or modification-time changes (including growing scans
written externally), new/changed reduced channel siblings, and removed files, re-importing only what
changed while leaving untouched scans and per-scan ROI/reduction settings intact. Select an active
file for inspection and check files in **Loaded Scans** to compare them on the chart.

| Tab | Purpose |
| --- | --- |
| **File Hierarchy** | Browse datasets and attributes; preview data as plots, images, tables or text. |
| **Scan Charts** | Plot selected channels, compare scans, separate spin states, normalize counts, and apply per-scan pySAred 1.5.3 data reduction (overillumination, curvature, background subtraction, angle offset, resolution, scale factor, trimming). |
| **Detector Image** | Browse detector frames (or pooled u + d pairs), define or track a signal ROI and optional width/Y-locked background ROI, inspect profiles and apply ROI counts to the chart. |
| **2D Map** | Heatmap of every detector frame integrated along Y (full height, scan ROI or custom rows), shown as X pixel versus θ (default) or scan point, α_i versus α_f or Qx versus Qz, with spin selection, pooled u + d sum or spin asymmetry, per-scan sample curvature alignment, live ROI-summed profile cut, normalization and draggable cuts. |
| **Metadata & Motors** | View experiment details, sample environment and instrument positions. |

Chart processing follows **pySAred 1.5.3 / pySAred_EH** conventions, including angle-to-Q conversion,
time or monitor normalization, selectable **1σ–6σ** display error bounds (defaulting to
**1σ**), and per-scan data reduction in the **Reduction** sub-tab. Spin separation uses
Flipper ON/0 for **d/down** (`dd`) and OFF/1 for **u/up** (`uu`), and is forward-compatible
with 4-channel polarization analyzer scans (`uu`, `ud`, `dd`, `du`). Pre-reduced pySAred
`.dat` and summary `.txt` files can be opened directly, inspected in **Scan Charts**,
**File Hierarchy**, and **Metadata & Motors**, and overlaid against live-reduced `.nxs` scans
without double-normalizing.

**Chart Display Options** controls spin colormaps, a shared shade range, lines,
markers, axis fonts, legend visibility and waterfall offsets.

Every plot toolbar uses the same icon buttons (pan, box zoom, zoom in/out, fit,
export image); hover a button for its name.

### Exporting

**File ▸ Export** collects the exports:

| Entry | Contents |
| --- | --- |
| **Reflectivity Data (tab-delimited)** (Ctrl+Shift+E) | The curves plotted in Scan Charts, each scan with its own ROI and reduction settings: step index, X, Y, 1σ standard uncertainty, plotted interval bounds and optional `ResolutionSigma`. `#` header lines record normalization, wavelength, reduction parameters, the processing description, warnings and each curve's source file and uncertainty method. |
| **pySAred Reflectivity (.dat)…** | Space-delimited 3- or 4-column headerless `.dat` file(s) (`angle  I  dI  [Resolution_sigma]`) plus companion `*_SFM_Data_reduction_summary.txt` matching pySAred / pySAred_EH SFM naming (`{stem}_{pol} () SFM.dat` with `uu`/`dd` for 2-channel and `uu`/`ud`/`dd`/`du` for 4-channel analyzer scans) in Qz, Degrees or Radians. |
| **Reflectivity Plot Image** | The chart as PNG or SVG. |
| **Off-Specular Map Data (tab-delimited)** | The active scan's map in the current axes (X pixel vs point or θ, α_i/α_f, or Qx/Qz), spin selection or asymmetry, curvature and normalization: one row per frame and pixel with its coordinates, value and 1σ uncertainty. |
| **Off-Specular Map Image** | The map as PNG or SVG. |

Data files are tab-separated text with `#` comment lines, readable by
spreadsheets and e.g. `pandas.read_csv(path, sep="\t", comment="#")`. Display
settings (log colour/axis scales, waterfall offsets, asymmetry low-count
blanking) are never applied to exported values. Right-click any plot and choose
**Export Image…** to save just that plot. Exports never overwrite a loaded
measurement file.

ROI definitions can be saved and loaded as JSON files. File loading supports
progress and cancellation. Persistent user preferences (**File ▸ Preferences…**, `Ctrl+,`)
let you configure theme, live UI font size, HiDPI UI scaling, default plot font size,
window size memory, automatic import-folder refresh, export defaults (light-background
figures, PNG scale, default `.dat` angle unit, resolution column, and export folder),
and one-click **Reset to Defaults**.

See [Normalization and uncertainty](docs/normalization.md) and
[Data reduction (pySAred 1.5.3)](docs/reduction.md) for calculation methods,
standalone reduction scripts and statistical conventions.

The α_i–α_f view is calibrated per scan from the direct beam visible in the
detector images; see [Off-specular angle calibration](docs/off_specular.md).

## Development and tests

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
$env:QT_QPA_PLATFORM = "offscreen"
.venv\Scripts\python.exe -m pytest
```

Windows executable builds use [pySAview/packaging/build.ps1](pySAview/packaging/build.ps1).

## License

See [LICENSE](LICENSE).
