# mascotdia-prep

Generate **Mascot Server 3.2 DIA** multi-`PEPMASS` MGF peak lists and perform **precursor-ion DIA XIC quantification** (ready for **ProteoBench** upload) directly from **Thermo Orbitrap** and **Thermo Orbitrap Astral** DIA data (`.raw`, `.mzML`, `.mzML.gz`) on Linux and macOS — **without Mascot Distiller**.

## Background

Mascot Server 3.2 introduces spectrum-centric DIA database searching (`Mascot DIA`). Rather than requiring a proprietary binary format from Mascot Distiller, Mascot Server 3.2 consumes an extended MGF peak list with:

1. `DATA_INDEPENDENT_ACQUISITION=1` in the file header (enabling Mascot 3.2's noise-resistant chimeric DIA scoring model).
2. Multiple `PEPMASS=<m/z> <intensity> <charge>+` entries inside each `BEGIN IONS ... END IONS` block (one per candidate precursor inside that scan's DIA isolation window) alongside `RTINSECONDS=` for built-in **MS²Rescore (DeepLC + MS²PIP) + Percolator** rescoring.

`mascotdia-prep` replaces Mascot Distiller's raw preprocessing, two-stage precursor detection, and label-free precursor-ion quantification in a standalone Numba-accelerated CLI tool:

- **Native Thermo `.raw` & streaming `.mzML`/`.mzML.gz` readers**: Uses Thermo's cross-platform `.NET 8` `RawFileReader` (`coreclr`, including `MassAnalyzerASTMS` for **Orbitrap Astral**) with full 64-bit `m/z` precision, or streams `.mzML`/`.mzML.gz` (supporting zlib, MS-Numpress, unit-exact `RTINSECONDS`, and fallback parabolic centroiding for profile scans).
- **Chromatographic MS1/MS2 Apex Gating (`--apex-cycles`)**: Tracks each precursor across consecutive DIA cycles and emits `PEPMASS=` queries only around its local chromatographic elution apex (shrinking 2 Th Astral DIA MGFs by ~4–5× and speeding up Mascot Server 3.2 searches without diluting FDR on LC peak tails).
- **Two-Stage Precursor Detection**:
  - *Stage 1:* Full-scan Orbitrap MS1 Averagine deconvolution (with FTMS sinc-ringing sideband suppression) *before* slicing by DIA window bounds.
  - *Stage 2a & 2b:* Rescues low-MS1 peptides directly from Astral MS2 spectra via residual unfragmented precursor isotope envelopes and disjoint complementary `b+/y+` fragment pair `MH+` voting.
- **Precursor-Ion DIA XIC Quantification & ProteoBench Export (`mascotdia-prep quantify`)**:
  - Parses Mascot Server 3.2 exports in **`mzIdentML` (`.mzid`/`.mzid.gz`)**, **CSV (`export_dat_2.pl`)**, and **`.dat`** formats (converting modifications to **ProForma 2.0** and filtering decoys at 1% FDR).
  - Performs nonlinear cross-run retention-time alignment and targeted XIC integration across all replicates using either **MS2 top-6 co-eluting `b/y` fragment XIC areas** (`--quant-signal ms2`, default, with Pearson co-elution interference rejection) or **MS1 `M0..M+2` isotope XIC areas** (`--quant-signal ms1`).
  - Outputs a ready-to-upload **ProteoBench Custom `.tsv`** (`Sequence`, `Modified sequence`, `Charge`, `Proteins`, plus un-imputed per-run intensities) and companion `.params.txt` file.

## Installation

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). For direct Thermo `.raw` reading (especially **Orbitrap Astral** `.raw` files), install the `.NET 8+` runtime (`brew install dotnet` on macOS, or `dotnet-runtime-8.0` on Linux); `.mzML` and `.mzML.gz` inputs require no external runtime.

```bash
uv sync
```

## End-to-End ProteoBench MascotDIA Workflow

```bash
# 1. Inspect an Orbitrap or Astral DIA .raw / .mzML file
uv run mascotdia-prep inspect path/to/LFQ_Astral_DIA_15min_50ng_Condition_A_REP1.raw

# 2. Batch-convert all 6 benchmark .raw files into compact apex-gated Mascot 3.2 MGFs
uv run mascotdia-prep convert /path/to/astral_raws/ -o /path/to/mgf_out/ -j 8

# 3. Search the 6 MGFs on Mascot Server 3.2 against the ProteoBench HYE FASTA
#    Recommended settings for Astral DIA:
#      - Precursor tolerance: 5 ppm (#13C = 0)
#      - Fragment tolerance:  20 ppm
#      - Instrument:          ESI-QUAD-TOF (or Orbitrap HCD)
#      - Fixed / Variable:    Carbamidomethyl (C) / Oxidation (M)
#      - Machine learning:    Percolator + MS2Rescore ON, Target FDR = 1%
#    Export results as mzIdentML 1.2 (.mzid) or CSV.

# 4. Quantify precursor ions across all 6 .raw files and export ProteoBench Custom TSV
#    (default --quant-signal ms2 integrates top-6 co-eluting b/y fragment XICs;
#     use --quant-signal ms1 to compare Orbitrap MS1 isotope XIC quantification!)
uv run mascotdia-prep quantify \
    --mascot /path/to/mascot_exports/ \
    --raw /path/to/astral_raws/ \
    --output proteobench_mascotdia_ms2.tsv \
    --quant-signal ms2 \
    -j 8
```

## Development

```bash
uv run ruff check src tests
uv run pytest -v
```
