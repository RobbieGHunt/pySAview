# pySAview User Guide — How to Get Each Plot

This guide walks through the main workflows in **pySAview** so you can go from raw SuperADAM NeXus (`.nxs`) files or pre-reduced pySAred (`.dat`) outputs to publication-ready plots and reduced datasets in minutes.

> **Core safety guarantee:** Original measurement files (`.nxs`, `.dat`, `.txt`) are strictly **read-only**. Every ROI, reduction step, and angle calibration lives per scan in memory and is saved only to separate output files or self-contained `.pysaview.h5` sessions.

---

## 1. Quick 1D Reflectivity Curve (θ or Q)

1. **Load data:** Click **Open File(s)…** (`Ctrl+O`), drag-and-drop `.nxs` files onto the window, or press **`Ctrl+E`** (**File ▸ Open Example Scans (5572 & 5594)**) to try bundled polarized scans right away.
2. **Open Scan Charts (`Ctrl+2`):** Checked scans in the **Loaded Scans** sidebar appear automatically.
3. **Configure the axes and normalization:**
   - **X Axis:** Choose **`Q`** (momentum transfer, `Å⁻¹`) or **`th`** (sample angle `θ`, `°`). Press **`Q`** in the plot to toggle between them.
   - **Y Axis:** Choose **`ROI_Counts`** (detector counts integrated over each scan's Signal ROI).
   - **Normalization:** Select **Counts / Monitor1** (recommended for reflectometry; **Time** or **Monitor norm. cps** are also available).
   - **Wavelength `λ (Å)`:** Confirm the neutron wavelength (default `5.21 Å`; example `005560` uses `5.183 Å`).
   - **Spin:** Leave on **Split** to separate polarized channels (`u`/`d` for 2-channel scans; `uu`/`ud`/`dd`/`du` for 4-channel `Flipper2` scans), or filter to a single state, **NSF** (`uu`/`dd`), **SF** (`ud`/`du`), or **Combined / Unpolarized (NR)**. Pure unpolarized NR scans (where `Flipper1` stays constant across written frames, such as `003526.nxs`) are detected automatically, plotted as `NR (unpolarized)`, and exported as a single unpolarized `.dat` file without `_uu`/`_dd` suffixes.
   - **Display:** Toggle **Log Y** (`L`), **Log X** (`Shift+L`), **Error Bars** (`1σ` default; adjustable `1σ`–`6σ`), and press **`F`** to fit the axes.

---

## 2. Comparing Multiple Scans & Pre-Reduced pySAred `.dat` Files

1. **Add more scans:** **File ▸ Open / Add File(s)…** (`Ctrl+O`) appends new files without unloading existing scans. For live beamtime monitoring, use **File ▸ Set Import Folder…** (`Ctrl+Shift+I`) and click **Refresh** (`Shift+F5`) — or enable auto-refresh in **File ▸ Preferences…** (`Ctrl+,`) — to pick up new or growing scans without disturbing existing ROIs.
2. **Include pre-reduced pySAred scans:** Open any pySAred / pySAred_EH `.dat` file(s) or companion `*_Data_reduction_summary.txt` (try **File ▸ Open Example pySAred Reduced Scan (5560)**). Sibling spin channels (`uu`, `dd`, `ud`, `du`) merge automatically into one logical scan and plot **as-is** right alongside live-reduced `.nxs` scans without being double-normalized.
3. **Control overlays:** Use the checkboxes in **Loaded Scans** to show/hide scans on the chart; click a scan's row to make it the **active scan** for Detector, 2D Map, and Reduction controls.
4. **Keep overlaid curves legible (`Chart Display Options`):**
   - **Channel style filter (`Auto | NR | 2 | 4 | All`):** Starts in **`Auto`**, showing only the colormap/style groups used by the curves currently being plotted (e.g. just `NR` for unpolarized/combined plots, `d`+`u` for 2-ch PNR, or `d`+`u`+`ud`+`du` for 4-ch PNR). Click **`NR`**, **`2`**, **`4`**, or **`All`** to inspect or edit any channel group on demand without altering plotted curves or saved styles.
   - **Symbols:** Each channel family has a distinct default marker (`NR` ●, `u`/`uu` ●, `d`/`dd` ■, `ud` ▲, `du` ◆) and its own **Symbol** dropdown. Switch **Vary symbols by** between **Spin state** (default) and **Scan** (one marker per file).
   - **Colormaps & shade range:** Pick a colormap per channel family (including **`NR — Unpolarized / Combined`**) and adjust the shared shade slider (default **`0.35–0.90`** so overlaid scans never sample near-white or near-black; keyboard-accessible with `Space`, `Left`/`Right`, `Home`/`End`).
   - **Waterfall:** Enable **Waterfall** (log decades or linear offset) to separate overlapping curves visually. In Waterfall mode, the colormap spans evenly across the currently **checked** scans in scan-number order. Waterfall offsets are **display-only** — the data table and exported files remain unshifted.

---

## 3. Inspecting Detector Frames & Setting Signal + Background ROIs

1. **Open Detector Image (`Ctrl+3`)** for the active raw `.nxs` scan.
2. **Browse frames:** Drag the frame slider or press **`Left` / `Right`** to step frames. Use the **Spin** filter (`All`, `u`/`d`, 4-channel `uu`/`ud`/`dd`/`du`, or pooled sum) to inspect individual spin states (on pure unpolarized NR scans the spin filter disables automatically on `All Frames` and labels frames `NR (unpolarized)`).
3. **Control intensity scaling:** The linked colorbar defaults to **`viridis`**. Tick **Lock Levels** to freeze the intensity range while scrubbing frames (avoiding frame-to-frame flashing), or click **Auto Levels** to re-scale to the current frame.
4. **Set the Signal ROI (yellow box):**
   - Drag or resize the yellow box on the detector (or enter exact pixel bounds in **X/Y Min/Max**), **or** click **Auto-Fit ROI** to track a drifting reflection peak frame by frame.
   - Click **Apply ROI to Scan Chart** to integrate the full detector stack into `ROI_Counts` and update **Scan Charts** and **2D Map**.
   - *Why does Signal ROI require clicking **Apply**?* Re-integrating the full 3D NeXus detector volume across every frame can read tens of megabytes from HDF5; requiring **Apply** keeps dragging smooth and lets you inspect a manually adjusted or loaded (`.roi.json`) ROI before committing it.
   - Click **Reset to File ROI** to revert to the ROI stored in the NeXus file, or use **Save ROI…** / **Load ROI…** to save/reuse a fixed ROI definition as JSON.
5. **Set the Background ROI (dashed cyan box):**
   - Tick **Enable background ROI subtraction**. The box initializes to pySAred's default `[x0 − 2w, x0 − w]` matching the Signal ROI's height and width (`k = 1`).
   - Drag or resize it freely in both X and Y. If its pixel area differs from the Signal ROI, counts and uncertainties scale automatically by `k = A_sig / A_bkg` (an overlap warning appears if the two boxes intersect).
   - *Live updates:* Unlike the Signal ROI, toggling or moving the **Background ROI** updates **Scan Charts** and **2D Map** immediately so you can judge background subtraction live.
6. **Inspect & export 1D detector profiles:** Use the X and Y integrated profile plots below the detector; toggle **Log Y**, export as tab-delimited text (**Export TSV**), or copy to the clipboard (**Copy**).

---

## 4. Full pySAred 1.5.3 Data Reduction & `.dat` Export

Every control in **Scan Charts ▸ Reduction** applies strictly to the **active scan** (named at the top of the panel). Follow this order for a complete pySAred 1.5.3 reduction:

1. **Normalization & wavelength:** In **Scan Charts**, choose **Counts / Monitor1** and confirm **Wavelength `λ (Å)`**.
2. **Signal & Background ROIs:** Verify the Signal ROI (and optional Background ROI) in **Detector Image** (use the **Open in Detector Image** shortcut button). If grazing-angle intensity spills into the BKG box at low angle, set **Skip BKG below Qz** (`Å⁻¹`).
3. **Sample curvature (`γ`, rad):** If Kiessig fringes tilt across detector X pixels due to a bent substrate, click **Open in 2D Map**, enable **ROI-summed profile** in the cuts panel, and tune **Sample curvature** until the fringes sharpen. The value syncs live with the **Reduction** tab (requires a fixed Signal ROI; reset to `0` to revert).
4. **Sample angle offset (`θ₀`, °):** Enter any zero-angle offset (`θ_corr = θ − θ₀`).
5. **Overillumination (footprint) correction:** Tick **Overillumination correction**, enter **Sample length (mm)**, and verify `D1` (default `2300 mm`), `D2` (`290 mm`), and the detected `s1h`/`s2h` slit widths. Tick **Show `c₀` curve** to inspect the footprint factor directly on the plot.
6. **Absolute scale (`R = 1`):** Enable **Scale factor** and either enter a known direct-beam/reference scale or click **Auto (Plateau → 1)** to estimate the total-external-reflection plateau below the critical edge `Q_c` (watch the note underneath for sloped-plateau warnings if overillumination needs tuning).
7. **Resolution & trimming:** Choose **pySAred** (default, uses projected footprint width) or **Original Sared (`0.68`)** resolution, confirm `Δλ/λ` (default `0.004`), and optionally trim noisy endpoints with **Skip left / right** or **Remove zeros**.
8. **Reuse or reset:** Click **Copy Settings to Checked Scans** to copy the active scan's reduction settings to other checked raw `.nxs` scans (pre-reduced scans are automatically skipped), or **Reset Reduction Settings** to restore defaults on the active scan.
9. **Export:**
   - **Export pySAred .dat…** (or **File ▸ Export ▸ pySAred Reflectivity (.dat)…**): writes headerless 3- or 4-column `.dat` files (`angle  I  dI  [Resolution_sigma]`) in **Qz**, **Degrees**, or **Radians**, using canonical SFM naming (`{stem}_{pol} () SFM.dat`) plus a companion `{stem}_SFM_Data_reduction_summary.txt`.
   - **File ▸ Export ▸ Reflectivity Data (tab-delimited)…** (`Ctrl+Shift+E`): writes a `#`-commented TSV table containing step indices, unshifted X/Y, 1σ `StdUncertainty`, plotted `LowerBound`/`UpperBound`, and optional `ResolutionSigma`.

For full mathematical formulas and verification notes, see [Data Reduction (pySAred 1.5.3)](reduction.md) and [Normalization & Uncertainty](normalization.md).

---

## 5. 2D Off-Specular Maps (`Pixel vs θ`, `α_i vs α_f`, `Qx vs Qz`, Curvature, Asymmetry & Cuts)

1. **Open 2D Map (`Ctrl+4`)** for the active raw `.nxs` scan.
2. **Choose Y integration & normalization:** Integrate detector frames across the **Full detector**, the **Scan ROI Y rows**, or **Custom Y rows**, and normalize by **Raw**, **Time**, or **Counts / Monitor1**.
3. **Choose Spin mode:**
   - On pure unpolarized NR scans (non-switching `Flipper1`), the spin selector locks to **All Frames** (`NR`) and renders `X pixel vs θ`, `α_i vs α_f`, and `Qx vs Qz` directly.
   - On polarized scans, **All frames** is only allowed in `X pixel vs point`. For angle- and `θ`-mapped views, select a single spin state (`u`/`d`, or 4-channel `uu`/`ud`/`dd`/`du`), a pooled sum (`u + d`, or NSF `uu + dd` / SF `ud + du`), or **Spin asymmetry** (`(I_u − I_d)/(I_u + I_d)` / NSF / SF).
   - For **Spin asymmetry**, **Counts / Monitor1** is recommended to correct for u/d monitor drift; adjust the low-count blanking threshold (display-only; exported tables are unblanked).
4. **Choose Axes & Angle Calibration:**
   - **`X pixel vs θ`** (default, exact `θ` strips) or **`X pixel vs point`**.
   - **`α_i vs α_f`** or **`Qx vs Qz`**: calibrated automatically per scan from the transmitted beam (**Transmitted-beam fit**, default — automatically searches both sides of specular and includes a low-2θ analyzer fallback for 4-channel scans; check the fit summary in the Calibration panel and confirm the dotted magenta transmitted-beam line and dash-dot specular line match the data). To match classic pySAred flat-detector geometry instead, switch to **pySAred geometry** and enter manual sample-to-detector distance `L` (default `2500 mm`) and detector width `W` (`300 mm`).
5. **Display options:**
   - Default colormap is **`viridis`** (`RdBu_r` diverging in Spin Asymmetry mode). Toggle **Log Scale** for intensity maps.
   - In `α_i vs α_f` and `Qx vs Qz`, tick **Smooth** (radius `σ = 0.0–4.0 px`) for display-only inverse-bilinear re-binning with edge-preserving bilateral denoising (eliminates flat-quad boxing without modifying numerical cuts or TSV exports).
   - Unticking **Show fit / reference lines** in `α`/`Q` modes hides all reference and ROI overlays for an unobstructed map.
6. **1D Cuts & Export:**
   - Click **Drop Cut Lines**, **Horizontal**, or **Vertical** (or **Crosshair** in the plot toolbar), then click or drag on the map to extract live 1D cuts (constant `θ`/point, `α_i`/`α_f`, or constant `Qx`/`Qz`). Tick **ROI-summed profile** to inspect the X-integrated Signal ROI intensity (especially useful while tuning **Sample curvature**).
   - Click **Export Cuts (TSV)…** or **Copy Cut** in the cuts panel to save or copy the active 1D profiles.
   - Use **File ▸ Export ▸ Off-Specular Map Data** (TSV) or **Off-Specular Map Image** (PNG/SVG) to save the full 2D map.

For calibration algorithms, kinematics, and smoothing details, see [Off-Specular Maps & Angle Calibration](off_specular.md).

---

## 6. Saving & Sharing Self-Contained Sessions (`.pysaview.h5`)

- **Save (`File ▸ Save Session…`):** Bundles every loaded scan — including the full raw NeXus HDF5 trees (preserving original gzip-compressed chunks losslessly) and any pre-reduced `.dat`/summary data — together with per-scan Signal/Background ROIs, reduction parameters, angle calibrations, checked overlays, and plot/view settings into a single compressed **`.pysaview.h5`** file.
- **Reopen or share (`File ▸ Open Session…`, drag-and-drop, or CLI):** Opens read-only directly from the `.pysaview.h5` file without extracting temporary files or needing the original raw `.nxs`/`.dat` files on disk — ideal for sharing an analysis with collaborators or archiving a paper figure.
- **Safe overwrite:** Saving over an existing `.pysaview.h5` session updates it atomically; pySAview always refuses to overwrite any `.nxs`, `.dat`, or `.txt` measurement file.

---

## 7. SuperADAM & PNR Glossary

| Term | Meaning in pySAview |
| --- | --- |
| **Unpolarized NR** | Detected automatically when `Flipper1` is absent or stays constant across written frames (e.g. `pol_tr` translated out of the beam). Plotted with the `NR` style group and exported without `_uu`/`_dd` suffixes. |
| **`Flipper1`** | Incident-beam spin flipper: **`0` = ON = `d` (`dd`)**, **`1` = OFF = `u` (`uu`)**. |
| **`Flipper2`** | Reflected-beam polarization analyzer flipper (4-channel PNR): `(F1, F2) = (1,1) → uu`, `(1,0) → ud`, `(0,0) → dd`, `(0,1) → du`. |
| **NSF vs SF** | **Non-Spin-Flip** (`uu`, `dd`; neutron spin preserved) vs **Spin-Flip** (`ud`, `du`; neutron spin flipped by in-plane magnetization perpendicular to the guide field). |
| **SFM vs Batch** | pySAred export modes: **Single File Mode** (`{base}_{pol} ({db}) SFM.dat` + `*_SFM_Data_reduction_summary.txt`) vs **Batch** (`{base}_psd_{pol} ({db}).dat`). Both are read automatically. |
| **`k = A_sig / A_bkg`** | Exact pixel-area ratio between the Signal ROI and Background ROI. Scales background subtraction (`I_net = I − k·I_bkg`, `dI = √(max(I, 0) + k²·I_bkg)`); equals `1` when both ROIs have the same pixel area. |
| **`c₀`** | Trapezoidal beam overillumination (footprint) factor in `(0, 1]`. Dividing `I` and `dI` by `c₀` corrects for beam spill-off at grazing angles when the beam footprint exceeds sample length `L`. |
| **`γ`** | Sample curvature shear angle (radians) applied per spin state across ROI columns to straighten Kiessig fringes tilted by a curved substrate (`γ = 0` restores exact uncorrected counts). |
| **`Auto (Plateau → 1)`** | Robust estimator of the total-external-reflection plateau (`R = 1` for `Qz < Q_c`) used to scale reflectivity when no direct-beam scan is available; shares the pre-edge region below `min(Q_c)` across spin channels. |
| **`r_ref`** | Fixed user-chosen reference monitor count rate (`counts/s`) for **Monitor norm. cps** (`r_ref · N / M`). Shared identically across all overlaid scans as a display convention; adds no extra uncertainty. |
| **`Qx` sign convention** | `Qx = (2π / λ)(cos α_f − cos α_i)` displayed in `10⁻³ Å⁻¹`, `Qz = (2π / λ)(sin α_f + sin α_i)`. Note: classic pySAred plots `−Qx`. |

---

## 8. Common Gotchas & FAQ

- **Why didn't changing the ROI or reduction settings affect my other loaded scans?**
  Every scan owns its Signal ROI, Background ROI, reduction parameters, and angle calibration independently — settings are never silently inherited when switching or adding scans. To reuse settings intentionally, use **Copy Settings to Checked Scans** (Reduction tab) or **Save ROI… / Load ROI…** (Detector Image).
- **Why does pySAview say Sample Curvature was skipped?**
  Curvature shearing operates across a **fixed** ROI column window. If you ran **Auto-Fit ROI** (which creates a per-frame **tracked** ROI), curvature is safely skipped with a notice. Click **Reset to File ROI** or drag/apply a fixed Signal ROI to use curvature correction.
- **What is the difference between Preferences (`Ctrl+,`) and Sessions (`.pysaview.h5`)?**
  **Preferences** remember your personal UI defaults across launches (theme, UI/plot font sizes, HiDPI scale, default colormaps/symbols, auto-refresh, export defaults, and last-used open/save/export/ROI/session directories) and never store scan data or ROIs. **Sessions** save a complete, portable analysis workspace (embedded scans, per-scan ROIs, reduction parameters, calibrations, and view state).
- **How do I read exported TSV files in Python or Excel?**
  All tab-delimited exports start with `#` metadata comment lines followed by a tab-separated header row at full floating-point precision (unshifted and linear — waterfall offsets, log scales, smoothing, and asymmetry blanking are never baked into numerical exports):
  ```python
  import pandas as pd
  df = pd.read_csv("scan_reflectivity.txt", sep="\t", comment="#")
  ```
  In Excel, open via **Data ▸ From Text/CSV** with Tab delimiter (the `#` lines at the top document the exact normalization, wavelength, ROI, and reduction parameters).
- **Why did zero or negative points (or lower error bars) disappear on Log Y?**
  Logarithmic axes cannot display zero or negative values. pySAview omits nonpositive coordinates and nonpositive lower error bounds from the log rendering rather than clipping them to invented numbers; switch to linear Y or check the data table / exported TSV to inspect every point.
