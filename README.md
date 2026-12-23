# mascotdia-prep

Generate **Mascot Server 3.2 DIA** multi-`PEPMASS` MGF peak lists directly from **Thermo Orbitrap** and **Thermo Orbitrap Astral** DIA data (`.raw`, `.mzML`, `.mzML.gz`) on Linux and macOS — **without Mascot Distiller**.

## Background

Mascot Server 3.2 introduces spectrum-centric DIA database searching (`Mascot DIA`). Rather than requiring a proprietary binary format from Mascot Distiller, Mascot Server 3.2 consumes an extended MGF peak list with:

1. `DATA_INDEPENDENT_ACQUISITION=1` in the file header (enabling Mascot 3.2's noise-resistant chimeric DIA scoring model).
2. Multiple `PEPMASS=<m/z> <intensity> <charge>+` entries inside each `BEGIN IONS ... END IONS` block (one per candidate precursor inside that scan's DIA isolation window) alongside `RTINSECONDS=` for built-in **MS²Rescore (DeepLC + MS²PIP) + Percolator** rescoring.

`mascotdia-prep` replaces Mascot Distiller's raw preprocessing and two-stage precursor detection in a standalone Numba-accelerated CLI tool:

- **Native Thermo `.raw` & streaming `.mzML`/`.mzML.gz` readers**: Uses Thermo's cross-platform `.NET 8` `RawFileReader` (`coreclr`, including `MassAnalyzerASTMS` for **Orbitrap Astral**) with full 64-bit `m/z` precision, or streams `.mzML`/`.mzML.gz` (supporting zlib, MS-Numpress, unit-exact `RTINSECONDS`, and fallback parabolic centroiding for profile scans).
- **Stage 1 — Full-scan MS1 Averagine deconvolution**: De-isotopes each full Orbitrap MS1 survey scan *before* slicing by DIA isolation bounds (preserving the ~35% of narrow 2 Th Astral window precursors near the upper window boundary whose `M+1`/`M+2` peaks fall outside the window), resolves interleaved chimeric envelopes via upper-capped Averagine subtraction, and merges persistent precursors across flanking MS1 cycles.
- **Stage 2a — MS2 unfragmented precursor rescue**: Detects residual unfragmented precursor isotope clusters inside the MS2 isolation window when selective narrow-window ion accumulation in the Astral analyzer captures low-abundance peptides missed in full-scan MS1.
- **Stage 2b — MS2 complementary `b+/y+` pair `MH+` voting**: Infers missing precursors directly from disjoint complementary fragment pairs summing to `MH+ + H+` within narrow 2–10 Th isolation window mass bands.
- **MS2 `13C` de-isotoping & cleanup**: Strips non-monoisotopic `13C` fragment peaks while preserving native `1+`/`2+` fragment `m/z` coordinates for Mascot + MS²PIP (`--ms2-deisotope keep_mz`, or optional `decharge_mh` / `off`), removes residual unfragmented precursor peaks inside the isolation window, and applies windowed top-*N*-per-100-Da noise filtering.

## Installation

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). For direct Thermo `.raw` reading (especially **Orbitrap Astral** `.raw` files), install the `.NET 8+` runtime (`brew install dotnet` on macOS, or `dotnet-runtime-8.0` on Linux); `.mzML` and `.mzML.gz` inputs require no external runtime.

```bash
uv sync
```

## Usage

```bash
# Inspect scan counts, analyzers (FTMS / Astral), and DIA window widths
uv run mascotdia-prep inspect path/to/AstralDIA_run.raw

# Convert a Thermo .raw or .mzML file (auto-detects 'astral' vs 'orbitrap' preset)
uv run mascotdia-prep convert path/to/AstralDIA_run.raw -o AstralDIA_mascot.mgf -j 6

# Batch-convert a folder of Astral .raw files into gzip-compressed MGFs
uv run mascotdia-prep convert /path/to/raw_folder/ -o /path/to/mgf_out/ --preset astral --gzip -j 8
```

## Submitting to Mascot Server 3.2

Upload the generated `.mgf` via Mascot Server 3.2 (`ms-searchform.exe`, `nph-mascot.exe`, or Mascot Daemon). `DATA_INDEPENDENT_ACQUISITION=1` is embedded in the MGF header; enable **Percolator / MS²Rescore** in your Mascot 3.2 search settings for optimal DIA peptide and protein identification sensitivity.

> **Note on Quantification:** Mascot Server 3.2 performs DIA peptide/protein identification and FDR rescoring, whereas XIC-based MS1 quantification in Matrix Science's suite lives in Mascot Distiller. Pair Mascot 3.2 `.dat`/`mzIdentML` outputs with an external quantification tool (e.g., FlashLFQ, IonQuant, OpenMS, or Skyline) if MS1/MS2 LFQ is required.

## Development

```bash
uv run ruff check src tests
uv run pytest -v
```
