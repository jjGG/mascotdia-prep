"""Command-line interface for generating Mascot Server 3.2 DIA peak lists."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Annotated, Literal

import cyclopts
import numpy as np
from cyclopts import Parameter
from loguru import logger
from rich.console import Console
from rich.table import Table

from mascotdia_prep.mascot_io import (
    MascotPSM,
    load_fasta_accession_map,
    parse_mascot_results,
    remap_psm_accessions,
)
from mascotdia_prep.mgf_writer import (
    convert_run_to_mascot_dia_mgf,
    median_isolation_width,
)
from mascotdia_prep.models import ConversionConfig, ConversionStats, Ms2DeisotopeMode
from mascotdia_prep.proteobench_io import (
    ProteoBenchLayout,
    write_proteobench_params_file,
    write_proteobench_tsv,
)
from mascotdia_prep.quantification import (
    IonQuantTable,
    QuantificationConfig,
    QuantSignal,
    build_precursor_ion_library,
    quantify_run_precursor_ions,
)
from mascotdia_prep.readers import load_ms_run

CliPreset = Literal["auto", "astral", "orbitrap"]
CliQuantSignal = Literal["ms2", "ms1", "both"]

app = cyclopts.App(
    name="mascotdia-prep",
    help=(
        "Generate Mascot Server 3.2 DIA multi-PEPMASS MGF peak lists from Thermo "
        "Orbitrap and Astral (.raw / .mzML / .mzML.gz) without Mascot Distiller."
    ),
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    """Configure loguru stderr sink."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | {message}",
    )


def _is_hidden_path(path: Path, root: Path) -> bool:
    """Return True if any relative path component starts with '.' (e.g. .venv, .git)."""
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    return any(part.startswith(".") for part in rel_parts)


def _discover_inputs(inputs: list[Path]) -> list[Path]:
    """Recursively expand input file paths and folders into `.raw` / `.mzML` files."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    valid_exts = (".raw", ".mzml", ".mzml.gz")
    for item in inputs:
        if not item.exists():
            raise FileNotFoundError(f"Input path not found: {item}")
        if item.is_dir():
            for child in sorted(item.rglob("*")):
                if (
                    child.is_file()
                    and not _is_hidden_path(child, item)
                    and child.name.lower().endswith(valid_exts)
                ):
                    real = child.resolve()
                    if real not in seen:
                        seen.add(real)
                        resolved.append(child)
        else:
            real = item.resolve()
            if real not in seen:
                seen.add(real)
                resolved.append(item)

    if resolved:
        return resolved
    raise ValueError("No .raw, .mzML, or .mzML.gz files found in provided inputs.")


def _discover_mascot_files(inputs: list[Path]) -> list[Path]:
    """Recursively expand paths/folders into Mascot `.mzid`, `.csv`, or `.dat`."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    valid_exts = (".mzid", ".mzid.gz", ".csv", ".dat")
    for item in inputs:
        if not item.exists():
            raise FileNotFoundError(f"Mascot result path not found: {item}")
        if item.is_dir():
            for child in sorted(item.rglob("*")):
                if (
                    child.is_file()
                    and not _is_hidden_path(child, item)
                    and child.name.lower().endswith(valid_exts)
                ):
                    real = child.resolve()
                    if real not in seen:
                        seen.add(real)
                        resolved.append(child)
        else:
            real = item.resolve()
            if real not in seen:
                seen.add(real)
                resolved.append(item)
    if not resolved:
        raise ValueError(
            "No Mascot result files (.mzid, .mzid.gz, .csv, .dat) found in inputs."
        )
    return resolved


def _discover_optional_fasta(
    explicit_fasta: Path | None,
    search_roots: list[Path],
) -> Path | None:
    """Return explicit `--fasta` or first `.fasta`/`.fa` found under `search_roots`."""
    if explicit_fasta is not None:
        if not explicit_fasta.exists():
            raise FileNotFoundError(f"FASTA file not found: {explicit_fasta}")
        return explicit_fasta
    for item in search_roots:
        if item.is_dir():
            for child in sorted(item.rglob("*")):
                if (
                    child.is_file()
                    and not _is_hidden_path(child, item)
                    and child.name.lower().endswith((".fasta", ".fa"))
                ):
                    return child
    return None


def _resolve_output_path(
    input_file: Path,
    output: Path | None,
    batch_mode: bool,
    compress_gz: bool,
) -> Path:
    """Determine destination `.mgf` or `.mgf.gz` path for an input run."""
    ext = ".mgf.gz" if compress_gz else ".mgf"
    stem = input_file.name
    for suf in (".mzml.gz", ".mzML.gz", ".mzml", ".mzML", ".raw", ".RAW"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break

    if output is None:
        return input_file.with_name(f"{stem}_mascotdia{ext}")

    if batch_mode or output.is_dir() or output.suffix == "":
        output.mkdir(parents=True, exist_ok=True)
        return output / f"{stem}_mascotdia{ext}"

    return output


def _build_effective_config(
    preset: CliPreset,
    is_astral: bool,
    med_window_da: float,
    ms1_ppm: float | None,
    ms2_ppm: float | None,
    min_charge: int | None,
    max_charge: int | None,
    ms1_cycles: int | None,
    max_precursors: int | None,
    ms2_deisotope: Ms2DeisotopeMode | None,
    unfragmented: bool | None,
    complementary: bool | None,
    strip_window_ms2: bool | None,
    apex_cycles: int | None,
    apex_window_s: float | None,
    top_n_per_100da: int | None,
    max_ms2_peaks: int | None,
    min_ms2_peaks: int | None,
    processes: int,
) -> ConversionConfig:
    """Build a `ConversionConfig` from auto/explicit preset plus user overrides."""
    if preset == "auto":
        chosen = "astral" if (is_astral or (0.0 < med_window_da <= 4.5)) else "orbitrap"
    else:
        chosen = preset

    base = ConversionConfig.from_preset(chosen)
    updates: dict[str, object] = {"raw_reader_processes": processes}
    if ms1_ppm is not None:
        updates["ms1_ppm"] = ms1_ppm
    if ms2_ppm is not None:
        updates["ms2_ppm"] = ms2_ppm
    if min_charge is not None:
        updates["min_charge"] = min_charge
    if max_charge is not None:
        updates["max_charge"] = max_charge
    if ms1_cycles is not None:
        updates["ms1_flanking_cycles"] = ms1_cycles
    if max_precursors is not None:
        updates["max_precursors_per_scan"] = max_precursors
    if ms2_deisotope is not None:
        updates["ms2_deisotope"] = ms2_deisotope
    if unfragmented is not None:
        updates["enable_ms2_unfragmented"] = unfragmented
    if complementary is not None:
        updates["enable_ms2_complementary"] = complementary
    if strip_window_ms2 is not None:
        updates["strip_isolation_window_ms2"] = strip_window_ms2
    if apex_cycles is not None:
        updates["apex_max_cycles"] = apex_cycles
    if apex_window_s is not None:
        updates["apex_window_seconds"] = apex_window_s
    if top_n_per_100da is not None:
        updates["top_n_per_100da"] = top_n_per_100da
    if max_ms2_peaks is not None:
        updates["max_ms2_peaks"] = max_ms2_peaks
    if min_ms2_peaks is not None:
        updates["min_ms2_peaks"] = min_ms2_peaks

    return base.model_copy(update=updates)


def _render_stats_table(
    stats: ConversionStats,
    preset_used: str,
    written_paths: list[Path],
    total_wall_s: float,
) -> None:
    """Print a Rich summary table for a converted run."""
    table = Table(
        title=f"Mascot 3.2 DIA MGF Summary — {stats.source_name}",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    total_bytes = sum(p.stat().st_size for p in written_paths if p.exists())
    size_mb = total_bytes / (1024.0 * 1024.0)
    rate = stats.n_ms2_scans_total / max(total_wall_s, 1e-6)

    table.add_row("Detected Mass Analyzers", ", ".join(stats.analyzers) or "Unknown")
    table.add_row("Active Preset", preset_used)
    table.add_row("Median Isolation Window", f"{stats.median_window_width_da:.2f} Th")
    table.add_row("MS1 Survey Scans", f"{stats.n_ms1_scans:,}")
    table.add_row("MS2 DIA Scans (Total)", f"{stats.n_ms2_scans_total:,}")
    table.add_row("MS2 DIA Scans Written", f"{stats.n_ms2_scans_written:,}")
    table.add_row(
        "MS2 Skipped (< min peaks / 0 precursors)",
        f"{stats.n_ms2_skipped_few_peaks:,} / {stats.n_ms2_skipped_no_precursors:,}",
    )
    table.add_row(
        "Total Mascot Queries (PEPMASS lines)",
        f"{stats.total_precursors_written:,}",
    )
    table.add_row(
        "Mean Precursors / Written Scan",
        f"{stats.mean_precursors_per_written_scan:.2f}",
    )
    table.add_row(
        "Precursors by Stage (MS1 / MS2-Unfrag / MS2-b+y)",
        f"{stats.precursors_from_ms1:,} / "
        f"{stats.precursors_from_ms2_unfragmented:,} / "
        f"{stats.precursors_from_ms2_complementary:,}",
    )
    table.add_row(
        "Output File(s)",
        ", ".join(str(p) for p in written_paths) + f" ({size_mb:.2f} MiB)",
    )
    table.add_row(
        "Total Time (Deconv + MGF / incl. IO)",
        f"{stats.elapsed_seconds:.2f}s / {total_wall_s:.2f}s ({rate:,.0f} MS2/s)",
    )
    console.print(table)


@app.command
def convert(
    inputs: Annotated[
        list[Path],
        Parameter(help="One or more Thermo .raw / .mzML / .mzML.gz files or folders."),
    ],
    *,
    output: Annotated[
        Path | None,
        Parameter(
            name=["--output", "-o"],
            help="Output .mgf/.mgf.gz file (single input) or output directory.",
        ),
    ] = None,
    preset: Annotated[
        CliPreset,
        Parameter(
            name=["--preset", "-p"],
            help=(
                "Instrument preset: 'auto' (detects Astral vs Orbitrap), "
                "'astral', or 'orbitrap'."
            ),
        ),
    ] = "auto",
    ms1_ppm: Annotated[
        float | None,
        Parameter(help="Override Orbitrap MS1 mass tolerance in ppm."),
    ] = None,
    ms2_ppm: Annotated[
        float | None,
        Parameter(help="Override MS2 fragment mass tolerance in ppm."),
    ] = None,
    min_charge: Annotated[
        int | None,
        Parameter(help="Minimum precursor charge state (default: 2)."),
    ] = None,
    max_charge: Annotated[
        int | None,
        Parameter(help="Maximum precursor charge state (default: 5)."),
    ] = None,
    ms1_cycles: Annotated[
        int | None,
        Parameter(help="Flanking MS1 cycles inspected on each side of an MS2 scan."),
    ] = None,
    max_precursors: Annotated[
        int | None,
        Parameter(help="Maximum PEPMASS entries written per MS2 spectrum."),
    ] = None,
    ms2_deisotope: Annotated[
        Ms2DeisotopeMode | None,
        Parameter(
            help=(
                "MS2 fragment de-isotoping: 'keep_mz' (default), "
                "'decharge_mh', or 'off'."
            )
        ),
    ] = None,
    unfragmented: Annotated[
        bool | None,
        Parameter(help="Enable/disable Stage 2a MS2 unfragmented precursor rescue."),
    ] = None,
    complementary: Annotated[
        bool | None,
        Parameter(help="Enable/disable Stage 2b complementary b+/y+ pair rescue."),
    ] = None,
    strip_window_ms2: Annotated[
        bool | None,
        Parameter(help="Strip residual unfragmented precursor peaks from MS2 output."),
    ] = None,
    apex_cycles: Annotated[
        int | None,
        Parameter(
            help=(
                "Keep only N DIA cycles around each precursor's chromatographic MS1 "
                "apex (default: 2; 0 disables apex filtering)."
            )
        ),
    ] = None,
    apex_window_s: Annotated[
        float | None,
        Parameter(
            help="Sliding RT half-window (s) used to locate local MS1 elution apex."
        ),
    ] = None,
    top_n_per_100da: Annotated[
        int | None,
        Parameter(help="Maximum MS2 peaks retained per 100 Da window."),
    ] = None,
    max_ms2_peaks: Annotated[
        int | None,
        Parameter(help="Maximum total MS2 fragment peaks per spectrum."),
    ] = None,
    min_ms2_peaks: Annotated[
        int | None,
        Parameter(help="Minimum cleaned MS2 peaks required to write a spectrum."),
    ] = None,
    split_queries: Annotated[
        int,
        Parameter(
            help=(
                "Split output into multiple MGFs when PEPMASS count exceeds N "
                "(0 = single file)."
            )
        ),
    ] = 0,
    gzip_output: Annotated[
        bool,
        Parameter(name=["--gzip", "-z"], help="Write gzip-compressed .mgf.gz output."),
    ] = False,
    processes: Annotated[
        int,
        Parameter(
            name=["--processes", "-j"],
            help="Worker processes for native Thermo .raw loading.",
        ),
    ] = 4,
    verbose: Annotated[
        bool,
        Parameter(name=["--verbose", "-v"], help="Enable debug logging."),
    ] = False,
) -> None:
    """Convert Thermo Orbitrap / Astral DIA file(s) into Mascot Server 3.2 DIA MGF."""
    _configure_logging(verbose)
    files = _discover_inputs(inputs)
    batch_mode = len(files) > 1
    loader_cfg = ConversionConfig(raw_reader_processes=processes)

    for file_path in files:
        t_start = time.perf_counter()
        run = load_ms_run(file_path, config=loader_cfg)
        med_win = median_isolation_width(run)
        eff_cfg = _build_effective_config(
            preset=preset,
            is_astral=run.is_astral,
            med_window_da=med_win,
            ms1_ppm=ms1_ppm,
            ms2_ppm=ms2_ppm,
            min_charge=min_charge,
            max_charge=max_charge,
            ms1_cycles=ms1_cycles,
            max_precursors=max_precursors,
            ms2_deisotope=ms2_deisotope,
            unfragmented=unfragmented,
            complementary=complementary,
            strip_window_ms2=strip_window_ms2,
            apex_cycles=apex_cycles,
            apex_window_s=apex_window_s,
            top_n_per_100da=top_n_per_100da,
            max_ms2_peaks=max_ms2_peaks,
            min_ms2_peaks=min_ms2_peaks,
            processes=processes,
        )
        out_path = _resolve_output_path(
            input_file=file_path,
            output=output,
            batch_mode=batch_mode,
            compress_gz=gzip_output,
        )
        logger.info(
            "Processing '{}' (preset={}, analyzers={}, median_window={:.2f} Th)...",
            file_path.name,
            eff_cfg.preset,
            ",".join(run.analyzers),
            med_win,
        )
        stats, written = convert_run_to_mascot_dia_mgf(
            run=run,
            output_path=out_path,
            config=eff_cfg,
            split_max_queries=split_queries,
        )
        total_wall = time.perf_counter() - t_start
        _render_stats_table(
            stats=stats,
            preset_used=eff_cfg.preset,
            written_paths=written,
            total_wall_s=total_wall,
        )


@app.command
def inspect(
    input_file: Annotated[
        Path,
        Parameter(help="Thermo .raw, .mzML, or .mzML.gz file to inspect."),
    ],
    *,
    processes: Annotated[
        int,
        Parameter(
            name=["--processes", "-j"], help="Worker processes for .raw loading."
        ),
    ] = 4,
    verbose: Annotated[
        bool,
        Parameter(name=["--verbose", "-v"], help="Enable debug logging."),
    ] = False,
) -> None:
    """Inspect DIA scan structure, analyzers, and isolation windows of an MS file."""
    _configure_logging(verbose)
    cfg = ConversionConfig(raw_reader_processes=processes)
    run = load_ms_run(input_file, config=cfg)

    peak_counts = np.diff(run.peak_offsets)
    ms1_mask = run.ms_levels == 1
    ms2_mask = run.ms_levels == 2

    med_ms1_peaks = float(np.median(peak_counts[ms1_mask])) if np.any(ms1_mask) else 0.0
    med_ms2_peaks = float(np.median(peak_counts[ms2_mask])) if np.any(ms2_mask) else 0.0
    rt_min = float(np.min(run.rt_seconds)) / 60.0 if run.n_scans > 0 else 0.0
    rt_max = float(np.max(run.rt_seconds)) / 60.0 if run.n_scans > 0 else 0.0

    valid_win = ms2_mask & (run.isolation_upper_mz > run.isolation_lower_mz)
    if np.any(valid_win):
        widths = run.isolation_upper_mz[valid_win] - run.isolation_lower_mz[valid_win]
        win_min = float(np.min(widths))
        win_med = float(np.median(widths))
        win_max = float(np.max(widths))
        mz_span_lo = float(np.min(run.isolation_lower_mz[valid_win]))
        mz_span_hi = float(np.max(run.isolation_upper_mz[valid_win]))
        centers = np.round(
            0.5
            * (run.isolation_lower_mz[valid_win] + run.isolation_upper_mz[valid_win]),
            2,
        )
        n_unique_win = int(np.unique(centers).size)
    else:
        win_min = win_med = win_max = mz_span_lo = mz_span_hi = 0.0
        n_unique_win = 0

    recommended = "astral" if (run.is_astral or (0.0 < win_med <= 4.5)) else "orbitrap"

    table = Table(
        title=f"DIA Acquisition Overview — {input_file.name}",
        show_header=True,
        header_style="bold green",
    )
    table.add_column("Property", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Mass Analyzers", ", ".join(run.analyzers))
    table.add_row("Orbitrap Astral Detected", "Yes" if run.is_astral else "No")
    table.add_row("Recommended Preset", recommended)
    table.add_row(
        "Total Scans (MS1 / MS2)", f"{run.n_scans:,} ({run.n_ms1:,} / {run.n_ms2:,})"
    )
    if run.n_ms1 > 0:
        table.add_row("Mean MS2 Scans per MS1 Cycle", f"{run.n_ms2 / run.n_ms1:.1f}")
    table.add_row("Retention Time Span", f"{rt_min:.2f} – {rt_max:.2f} min")
    table.add_row("DIA Isolation Range", f"{mz_span_lo:.2f} – {mz_span_hi:.2f} m/z")
    table.add_row("Unique DIA Windows", f"{n_unique_win:,}")
    table.add_row(
        "Window Width (Min / Median / Max)",
        f"{win_min:.2f} / {win_med:.2f} / {win_max:.2f} Th",
    )
    table.add_row(
        "Median Centroid Peaks (MS1 / MS2)",
        f"{med_ms1_peaks:,.0f} / {med_ms2_peaks:,.0f}",
    )
    console.print(table)


@app.command
def quantify(
    *,
    mascot: Annotated[
        list[Path],
        Parameter(
            name=["--mascot", "-m"],
            consume_multiple=True,
            help=(
                "One or more Mascot Server 3.2 exports (.mzid, .mzid.gz, .csv, .dat) "
                "or folders."
            ),
        ),
    ],
    raw: Annotated[
        list[Path],
        Parameter(
            name=["--raw", "-r"],
            consume_multiple=True,
            help="One or more Thermo .raw / .mzML / .mzML.gz files or folders.",
        ),
    ],
    fasta: Annotated[
        Path | None,
        Parameter(
            name=["--fasta", "-f"],
            help=(
                "Optional ProteoBench FASTA file (auto-detected if placed in --raw "
                "folder) to ensure full species-tagged protein IDs."
            ),
        ),
    ] = None,
    output: Annotated[
        Path,
        Parameter(
            name=["--output", "-o"],
            help="Destination ProteoBench Custom .tsv file path.",
        ),
    ] = Path("proteobench_mascotdia_ions.tsv"),
    quant_signal: Annotated[
        CliQuantSignal,
        Parameter(
            name=["--quant-signal", "-s"],
            help=(
                "XIC signal per precursor ion: 'ms2' (top-N co-eluting b/y fragment "
                "XICs, default), 'ms1' (M0..M+2 Orbitrap isotope XICs), or 'both' "
                "(writes both *_ms2.tsv and *_ms1.tsv in a single RAW read pass)."
            ),
        ),
    ] = "ms2",
    fdr: Annotated[
        float,
        Parameter(help="Maximum PSM FDR q-value retained (default: 0.01)."),
    ] = 0.01,
    ms1_ppm: Annotated[
        float,
        Parameter(help="MS1 isotope XIC mass tolerance in ppm."),
    ] = 8.0,
    ms2_ppm: Annotated[
        float,
        Parameter(help="MS2 b/y fragment XIC mass tolerance in ppm."),
    ] = 15.0,
    top_n_fragments: Annotated[
        int,
        Parameter(help="Number of top co-eluting b/y fragment XIC areas summed."),
    ] = 6,
    min_fragments: Annotated[
        int,
        Parameter(help="Minimum co-eluting b/y transitions required in MS2 mode."),
    ] = 3,
    min_corr: Annotated[
        float,
        Parameter(help="Minimum fragment Pearson co-elution correlation."),
    ] = 0.65,
    direct_rt_window_s: Annotated[
        float,
        Parameter(help="RT extraction half-window (s) for directly identified ions."),
    ] = 15.0,
    aligned_rt_window_s: Annotated[
        float,
        Parameter(help="RT extraction half-window (s) for cross-run aligned ions."),
    ] = 25.0,
    layout: Annotated[
        ProteoBenchLayout,
        Parameter(help="ProteoBench table layout: 'wide' (default) or 'long'."),
    ] = "wide",
    processes: Annotated[
        int,
        Parameter(
            name=["--processes", "-j"], help="Worker processes for .raw loading."
        ),
    ] = 4,
    verbose: Annotated[
        bool,
        Parameter(name=["--verbose", "-v"], help="Enable debug logging."),
    ] = False,
) -> None:
    """Quantify Mascot 3.2 DIA precursor ions across runs and export ProteoBench TSV."""
    _configure_logging(verbose)
    t0 = time.perf_counter()

    mascot_files = _discover_mascot_files(mascot)
    raw_files = _discover_inputs(raw)

    all_psms: list[MascotPSM] = []
    for m_path in mascot_files:
        all_psms.extend(parse_mascot_results(m_path, fdr_threshold=fdr))

    if not all_psms:
        raise ValueError(
            f"No target PSMs passed FDR <= {fdr} across {len(mascot_files)} file(s)."
        )

    fasta_file = _discover_optional_fasta(fasta, [*raw, *mascot])
    if fasta_file is not None:
        logger.info(
            "Using FASTA '{}' to verify species-tagged protein IDs.", fasta_file.name
        )
        acc_map = load_fasta_accession_map(fasta_file)
        all_psms = remap_psm_accessions(all_psms, acc_map)

    ions = build_precursor_ion_library(all_psms)
    logger.info(
        "Built experiment library of {} unique precursor ions from {} PSMs.",
        len(ions),
        len(all_psms),
    )

    signals_to_run: tuple[QuantSignal, ...] = (
        ("ms2", "ms1") if quant_signal == "both" else (quant_signal,)
    )
    configs_by_sig = {
        sig: QuantificationConfig(
            signal=sig,
            fdr_threshold=fdr,
            ms1_ppm=ms1_ppm,
            ms2_ppm=ms2_ppm,
            top_n_fragments=top_n_fragments,
            min_coeluting_fragments=min_fragments,
            min_fragment_correlation=min_corr,
            direct_rt_window_s=direct_rt_window_s,
            aligned_rt_window_s=aligned_rt_window_s,
        )
        for sig in signals_to_run
    }
    loader_cfg = ConversionConfig(raw_reader_processes=processes)

    run_names: list[str] = []
    cols_by_sig: dict[QuantSignal, list[np.ndarray]] = {
        sig: [] for sig in signals_to_run
    }
    for r_path in raw_files:
        ms_run = load_ms_run(r_path, config=loader_cfg)
        run_names.append(ms_run.source_name)
        for sig in signals_to_run:
            logger.info(
                "Quantifying {} precursor ions in '{}' (signal={})...",
                len(ions),
                ms_run.source_name,
                sig,
            )
            areas = quantify_run_precursor_ions(ms_run, ions, configs_by_sig[sig])
            cols_by_sig[sig].append(areas)

    elapsed = time.perf_counter() - t0
    for sig in signals_to_run:
        out_path = (
            output.with_name(f"{output.stem}_{sig}{output.suffix or '.tsv'}")
            if quant_signal == "both"
            else output
        )
        intensity_matrix = np.column_stack(cols_by_sig[sig])
        quant_table = IonQuantTable(
            ions=ions,
            run_names=tuple(run_names),
            intensities=intensity_matrix,
        )

        n_written = write_proteobench_tsv(quant_table, out_path, layout=layout)
        params_path = out_path.with_suffix(".params.txt")
        write_proteobench_params_file(
            params_path=params_path,
            config=configs_by_sig[sig],
            run_names=quant_table.run_names,
            n_total_psms=len(all_psms),
            n_library_ions=len(ions),
            n_quantified_ions=n_written,
        )

        summary = Table(
            title=f"Mascot 3.2 DIA Precursor-Ion Quantification ({sig.upper()})",
            show_header=True,
            header_style="bold magenta",
        )
        summary.add_column("Metric / Run", style="bold")
        summary.add_column("Value", justify="right")
        summary.add_row("Quantification Signal", f"{sig.upper()} XIC area")
        summary.add_row(
            f"Validated Target PSMs (FDR <= {fdr:.2%})", f"{len(all_psms):,}"
        )
        summary.add_row("Library Precursor Ions", f"{len(ions):,}")
        summary.add_row("Quantified Precursor Ions (>=1 run)", f"{n_written:,}")
        full_comp = int(np.sum(np.all(intensity_matrix > 0.0, axis=1)))
        summary.add_row("Complete Precursor Ions (all runs)", f"{full_comp:,}")
        for j, rname in enumerate(run_names):
            cnt = int(np.sum(intensity_matrix[:, j] > 0.0))
            pct = 100.0 * cnt / max(1, len(ions))
            summary.add_row(f"  {rname}", f"{cnt:,} ({pct:.1f}%)")
        summary.add_row("ProteoBench TSV Output", str(out_path))
        summary.add_row("Parameters Log", str(params_path))
        summary.add_row("Total Wall Time", f"{elapsed:.2f}s")
        console.print(summary)


def main() -> None:
    """Entry point for the `mascotdia-prep` console script."""
    app()


if __name__ == "__main__":
    main()
