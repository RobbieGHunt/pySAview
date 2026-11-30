# Data reduction (pySAred 1.5.3)

`pySAview` implements the reflectometry data reduction routines of Alexey Klechikov's
**pySAred v1.5.3** (`pySAred_V1.5.3.py`). Each physical correction lives in its own
small, standalone, pure-NumPy module under `pySAview/core/reduction/` so every formula can be
audited independently without stepping through GUI code.

All transformations are computed **in memory** from read-only NeXus/HDF5 measurement
files and stored per scan in `ScanData.reduction_params` (`ReductionParams`). Reduction
settings are **never automatically inherited** when loading or switching to another
scan; explicit cloning via **Copy Settings to Checked Scans** creates independent copies
on checked raw scans (skipping pre-reduced files), and **Reset Reduction Settings**
restores the active scan's parameters to defaults.

## Module layout

| Module | Physical step | Reference in `pySAred_V1.5.3.py` |
| --- | --- | --- |
| `pySAview/core/reduction/overillumination.py` | Trapezoidal beam footprint factor `c₀` and projected width `fwhm_proj`; Nomad `s1h`/`s2h` extraction | `f_overilluminationCorrCoeff` |
| `pySAview/core/reduction/curvature.py` | ROI shear-and-regrid sample curvature correction (per spin state, reversible) | `f_SFM_reflectivityPreview_load` |
| `pySAview/core/reduction/background.py` | Second Background ROI geometry (freely resizable with area ratio `k = A_sig / A_bkg`) and BKG subtraction with `Qz` cutoff | `f_button_reduceSFM` / BKG ROI |
| `pySAview/core/reduction/plateau.py` | Automated pre-critical-edge total-reflection plateau (`R = 1`) scale factor estimator (robust to low-Q spikes, slopes, and dual-spin critical edges) | Extension (no direct beam) |
| `pySAview/core/reduction/resolution.py` | Gaussian 1σ resolution (`σ_Qz`, `σ_θ`) in both `pySAred` (`FWHM_proj`) and Gunnar `Sared` (`0.68`) modes | `f_button_reduceSFM` |
| `pySAview/core/reduction/pysared.py` | Per-scan `ReductionParams` dataclass, pySAred 1.5.3 normalization/error pipeline, and curve trimming | `f_button_reduceSFM` |
| `pySAview/core/export_tables.py` | Tab-delimited reflectivity export (`ResolutionSigma` + metadata) and pySAred 3/4-column `.dat` writer | `f_button_reduceSFM` `.dat` writer |

## Pipeline order

For each checked scan in **Scan Charts**, reduction runs in the exact order used by
pySAred 1.5.3:

1. **ROI & curvature integration** (`pySAview/core/reduction/curvature.py`)
   - When `curvature_rad == 0`, signal counts come from the selected channel (e.g.
     `ROI_Counts`) and, when enabled, background counts come from integrating the
     2nd Background ROI over its own freely resized Y rows `[by0, by1)` and X columns
     `[bx0, bx1)` (defaulting to the Signal ROI's Y rows `[sy0, sy1)` and width `w`
     with area ratio `k = 1`).
   - When `curvature_rad != 0` and plotting `ROI_Counts` (requires a fixed Signal ROI;
     skipped with a notice if a tracked ROI is active), the Y-integrated detector map is
     sheared **per spin state** (`Flipper1`, or all 4 `(Flipper1, Flipper2)` channels
     `uu`, `ud`, `dd`, `du` when `Flipper2` is active; excluding unwritten frames) inside
     the signal ROI columns — and independently inside the BKG ROI columns over its own
     `[by0, by1)` rows when enabled — before summing across X.
2. **Sample angle offset**
   - `θ_corr = θ − θ₀` (degrees). Both `Q = (4π / λ) sin(θ_corr)` and displayed `th`
     use `θ_corr`.
3. **Background subtraction** (`pySAview/core/reduction/background.py`)
   - Applied **before** monitor or dwell-time normalization, matching pySAred 1.5.3.
   - Supports freely resizable background boxes via exact pixel-area scaling `k = A_sig / A_bkg` (reduces to `k = 1` when the Signal and Background ROIs have equal area):
     - For points with `Qz > bkg_skip_qz` and `I_bkg > 0`:
       ```
       dI = sqrt(max(I, 0) + k² · I_bkg)
       I  = I - k · I_bkg
       ```
   - Points with `Qz <= bkg_skip_qz` or `I_bkg <= 0` are left unchanged.
4. **Monitor / dwell-time normalization** (`pySAview/core/reduction/pysared.py`)
   - Uses the pySAred 1.5.3 counting error convention (`dI = 1` when `I == 0`,
     `sqrt(I)` when `I > 0`), propagated through monitor counts or dwell time.
     See [Normalization and uncertainty](normalization.md).
5. **Overillumination (footprint) correction** (`pySAview/core/reduction/overillumination.py`)
   - Computes the trapezoidal beam footprint factor `c₀ ∈ (0, 1]` and projected slit
     width `fwhm_proj` from per-step `s1h`/`s2h` (falling back to Nomad
     `entry0/SUPERADAM/VirtualSlit/{s1h,s2h}_actual_width`), sample length `L`,
     and slit-to-sample distances `D1 = 2300 mm` and `D2 = 290 mm`.
   - When enabled, both intensity and uncertainty are divided by `c₀`:
     `I ← I / c₀`, `dI ← dI / c₀`.
   - Optionally overlays `c₀` on the chart as a dashed amber curve.
6. **Scale factor & automated pre-critical-edge normalization** (`pySAview/core/reduction/plateau.py`)
   - When enabled, divides `I` and `dI` by a manual `scale_factor > 0` (direct-beam
     reference normalization is not currently bundled).
   - **Auto (Plateau → 1)** estimates the total-external-reflection plateau below
     the critical edge `Q_c` (`R(Q_z < Q_c) = 1`) after active background,
     curvature, monitor/time, and overillumination corrections. It trims low-`Q`
     transmitted-beam/`1/θ` blow-up spikes, detects the critical-edge drop, evaluates
     the pre-edge trend robustly via Theil–Sen regression (flagging sloped
     plateaus when overillumination is off or miscalibrated), and shares the region
     below `min(Q_c)` across spin channels on polarized scans.
7. **Instrumental resolution** (`pySAview/core/reduction/resolution.py`)
   - **pySAred (default)**:
     ```
     d_alpha = arctan((s1h + fwhm_proj) / (2 * (D1 - D2)))
     Res_FWHM(Qz)  = sqrt(k0² * (cos²(θ) * d_alpha² + (Δλ/λ)² * sin²(θ)))
     Res_FWHM(rad) = d_alpha
     Res_FWHM(deg) = degrees(d_alpha)
     σ = Res_FWHM / (2 * sqrt(2 * ln 2))
     ```
     where `k0 = 2π / λ` (matching `pySAred_V1.5.3.py` and
     `pySAview/core/reduction/resolution.py`) and `fwhm_proj` is the footprint-clipped
     slit width when overillumination is active (otherwise `s2h`).
   - **Original Gunnar `Sared` (`0.68`)**:
     ```
     Qz = 2 * k0 * sin(θ) = (4π / λ) * sin(θ)
     Res_FWHM(Qz) = sqrt(k0² * cos²(θ) * 0.68² * (s1h² + s2h²) / (D1 - D2)² + (Δλ/λ)² * Qz²)
     σ = Res_FWHM / (2 * sqrt(2 * ln 2))
     ```
     Note: `Original Sared (0.68)` mode always outputs **`Qz` (`Å⁻¹`)** resolution
     regardless of the selected export angle unit (`Qz`, `Degrees`, or `Radians`),
     matching `pySAred 1.5.3`.
8. **Per-curve point trimming** (`trim_curve_mask`)
   - Optionally skips `skip_left` leading points, `skip_right` trailing points,
     and/or `I == 0` points independently on each sorted spin curve.

## Sample curvature equivalence & safety

In `pySAred 1.5.3`, shearing an `(N, W)` ROI slice by angle `γ` (radians) shifts column
`x` along the scan-point axis by `x * tan(γ)`, anchors the origin at
`zero_level = round((W / 2) * tan(γ) - min_y)`, and linearly interpolates onto
`y_target = min_y + arange(zero_level, zero_level + N)` with `0` outside support.

Because the sheared rectangle is a convex parallelogram on integer `x` columns,
`pySAview/core/reduction/curvature.py` evaluates exact per-column 1D linear interpolation
(`np.interp`) onto `y_target`. This agrees with `scipy.interpolate.griddata(..., method="linear")`
to `<= 1.4e-14` everywhere `griddata` succeeds, avoids `pySAred 1.5.3`'s off-by-one
`np.mgrid` shape bug at specific `(W, γ)` combinations, and never mutates the underlying
cached detector map — setting `γ = 0` always restores the exact original data.

On polarized scans with interleaved frames, `apply_curvature_by_spin` separates all 4
channels (`uu`, `ud`, `dd`, `du`) when `Flipper2` is active — in both **Scan Charts**
and **2D Map** — and separates 2-channel `Flipper1` (`0` = `d`, `1` = `u`) otherwise
(ignoring unwritten frames) before shearing so opposite spin states are never
interpolated together.

## Background ROI geometry

In **Detector Image**, enabling **Background ROI (pySAred 1.5.3)** displays a dashed cyan
box initialized to the Signal ROI's vertical `[y0, y1)` range and pixel width `w = x1 - x0`
at `[x0 - 2w, x0 - w]` (one ROI-width gap to the left of the signal ROI, falling back to
`[x1 + w, x1 + 2w]` near the left edge of the detector).

The background box can be freely dragged and resized in both X and Y (via corner handles
or spinboxes). When its pixel area differs from the Signal ROI, background counts are
scaled by `k = A_sig / A_bkg` (`I_net = I_sig - k · I_bkg`, `dI = sqrt(max(I_sig, 0) + k² · I_bkg)`).
Using a wider background box reduces statistical noise (`k < 1`), while changing its Y
range assumes the background is uniform vertically across the detector. Adjusting or
toggling the Background ROI updates **Scan Charts** and draws matching dashed cyan bounds
on **2D Map**. Overlapping the Signal and Background ROIs displays an explicit warning.

## Exporting and reading pySAred `.dat` and summary `.txt` files

### Exporting

**File ▸ Export ▸ pySAred Reflectivity (.dat)…** (or **Export pySAred .dat…** in the
**Scan Charts ▸ Reduction** tab) writes space-delimited, headerless `.dat` files and a
companion `*_SFM_Data_reduction_summary.txt` file matching **pySAred 1.5.3 / pySAred_EH v1.1.0**:

- 4 columns when **Include resolution σ column** is enabled: `angle  I  dI  Resolution_sigma`
- 3 columns when disabled: `angle  I  dI`
- Selectable angle coordinate: **Qz (Å⁻¹)**, **Degrees (°)**, or **Radians (rad)**
- Polarized outputs follow the pySAred SFM filename convention `{stem}_{pol} () SFM.dat` in
  canonical order (`uu`, `dd` for 2-channel NSF measurements where `u` → `uu` and `d` → `dd`;
  `uu`, `ud`, `dd`, `du` for 4-channel analyzer measurements), accompanied by
  `{stem}_SFM_Data_reduction_summary.txt` recording wavelength, export angle, corrections,
  ROI bounds, slit openings, and exported/skipped point counts.
- Negative intensities are omitted (matching pySAred SFM).
- Every output `.dat` and summary `.txt` path is checked by `validate_output_path` so no
  loaded `.nxs`/`.h5`, `.dat`, or `.txt` source file can ever be overwritten.

### Reading pySAred reduced data

`pySAview/core/pysared_reader.py` opens reduced pySAred / pySAred_EH reflectivity outputs
read-only via **File ▸ Open / Add File(s)…**, **File ▸ Set Import Folder…**,
drag-and-drop, or the command line:

- Supports Single File Mode (`{base}_{pol} ({db}) SFM.dat`), Batch mode
  (`{base}_psd_{pol} ({db}).dat`, `{base}_psd ({db}).dat`), generic 3- or 4-column `.dat`
  files, and companion summary files (`*_SFM_Data_reduction_summary.txt` /
  `*_Data_reduction_summary.txt`).
- Automatically groups sibling polarization channels (`uu`, `dd`, `ud`, `du`, including
  unequal channel point counts) from the same scan into one logical `ScanData` so all
  channels share a single session entry, symbol, shade position, and waterfall offset.
- Reads exact `Export angle` (`Qz`, `Degrees`, `Radians`), `Wavelength`, `Component order`,
  corrections, ROI, and slit metadata from companion summary files (resolving moved folders
  by sibling filename); standalone `.dat` files without a summary default to `Qz` with an
  explicit note.
- Pre-reduced scans are plotted as-is (with selectable `1σ`–`6σ` display error bars around
  the stored 1σ `dI`), never double-normalized or re-reduced, and can be overlaid directly
  against raw `.nxs` scans reduced live in **Scan Charts**.
