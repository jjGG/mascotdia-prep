"""ProteoBench DIA precursor-ion Custom TSV and parameter log writers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from mascotdia_prep.quantification import IonQuantTable, QuantificationConfig

ProteoBenchLayout = Literal["wide", "long"]


def write_proteobench_tsv(
    table: IonQuantTable,
    output_path: Path,
    layout: ProteoBenchLayout = "wide",
) -> int:
    """Write an `IonQuantTable` to a ProteoBench-compatible Custom tab-delimited file.

    Unquantified runs (`intensity <= 0`) are left blank (`""`) with zero missing-value
    imputation, and decoy hits are excluded upstream during library construction.

    Args:
        table: Quantified precursor-ion table across MS runs.
        output_path: Destination `.tsv` path.
        layout: Either `"wide"` (one intensity column per MS run, default for Custom
            uploads) or `"long"` (`Raw file` + `Intensity` rows).

    Returns:
        Number of precursor ions written with `>= 1` quantified run.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_written_ions = 0

    with output_path.open("w", encoding="utf-8") as fh:
        if layout == "wide":
            header = [
                "Sequence",
                "Modified sequence",
                "Charge",
                "Proteins",
                *table.run_names,
            ]
            fh.write("\t".join(header) + "\n")

            for i, ion in enumerate(table.ions):
                row_vals = table.intensities[i]
                if not np.any(row_vals > 0.0):
                    continue
                n_written_ions += 1
                prots_str = ";".join(ion.proteins)
                quant_cells = [f"{val:.2f}" if val > 0.0 else "" for val in row_vals]
                fh.write(
                    f"{ion.stripped_sequence}\t{ion.modified_sequence}\t"
                    f"{ion.charge}\t{prots_str}\t" + "\t".join(quant_cells) + "\n"
                )
        else:
            fh.write(
                "Raw file\tSequence\tModified sequence\tCharge\tProteins\tIntensity\n"
            )
            for i, ion in enumerate(table.ions):
                row_vals = table.intensities[i]
                if not np.any(row_vals > 0.0):
                    continue
                n_written_ions += 1
                prots_str = ";".join(ion.proteins)
                for j, rname in enumerate(table.run_names):
                    val = float(row_vals[j])
                    if val > 0.0:
                        fh.write(
                            f"{rname}\t{ion.stripped_sequence}\t"
                            f"{ion.modified_sequence}\t{ion.charge}\t"
                            f"{prots_str}\t{val:.2f}\n"
                        )

    return n_written_ions


def write_proteobench_params_file(
    params_path: Path,
    config: QuantificationConfig,
    run_names: tuple[str, ...],
    n_total_psms: int,
    n_library_ions: int,
    n_quantified_ions: int,
) -> None:
    """Write a companion workflow parameters text file for ProteoBench submission."""
    params_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Software: Mascot Server 3.2 (Mascot DIA) + mascotdia-prep 0.1.0",
        "Peak List Generator: mascotdia-prep (DATA_INDEPENDENT_ACQUISITION=1)",
        f"Quantification Engine: mascotdia-prep quantify (signal={config.signal})",
        f"PSM FDR Threshold: {config.fdr_threshold}",
        f"MS1 Mass Tolerance (ppm): {config.ms1_ppm}",
        f"MS2 Mass Tolerance (ppm): {config.ms2_ppm}",
        f"Top-N Co-eluting MS2 b/y Fragments: {config.top_n_fragments}",
        f"Min Co-eluting MS2 Fragments: {config.min_coeluting_fragments}",
        f"Min Fragment Pearson Correlation: {config.min_fragment_correlation}",
        f"Direct RT Window (+/- s): {config.direct_rt_window_s}",
        f"Aligned Cross-Run RT Window (+/- s): {config.aligned_rt_window_s}",
        "Missing Value Imputation: None",
        f"Validated Target PSMs Loaded: {n_total_psms}",
        f"Precursor Ions in Library: {n_library_ions}",
        f"Precursor Ions Quantified (>=1 run): {n_quantified_ions}",
        f"Quantified Runs ({len(run_names)}): {', '.join(run_names)}",
    ]
    params_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
