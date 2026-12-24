"""Domain value objects and configuration models for Mascot DIA peak list generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

PresetName = Literal["astral", "orbitrap", "custom"]
Ms2DeisotopeMode = Literal["keep_mz", "decharge_mh", "off"]
PrecursorSource = Literal["ms1", "ms2_unfragmented", "ms2_complementary"]


class ConversionConfig(BaseModel):
    """Validated configuration for DIA precursor detection and MGF formatting.

    Attributes:
        preset: Instrument preset used as baseline ("astral", "orbitrap", or "custom").
        ms1_ppm: Mass tolerance in ppm for Orbitrap MS1 isotope spacing and merging.
        ms2_ppm: Mass tolerance in ppm for MS2 fragment de-isotoping and b/y sums.
        min_charge: Minimum precursor charge state to consider.
        max_charge: Maximum precursor charge state to consider.
        ms1_flanking_cycles: Number of flanking MS1 cycles on each side of an MS2 scan
            to inspect for eluting precursors (1 = preceding and following MS1 scans).
        window_edge_margin_da: Quadrupole transmission margin (Da) outside nominal
            isolation bounds included after full-scan MS1 de-isotoping.
        min_isotope_cosine: Minimum cosine similarity against theoretical Averagine
            isotope distribution (0.0 to 1.0).
        min_ms1_peaks_in_envelope: Minimum isotope peaks required for an MS1 envelope.
        max_precursors_per_scan: Maximum `PEPMASS` entries emitted per MS2 scan.
        enable_ms2_unfragmented: Enable Stage 2a detection of residual unfragmented
            precursor isotope clusters inside the MS2 isolation window.
        enable_ms2_complementary: Enable Stage 2b complementary b/y fragment pair
            `MH+` voting when fewer than `max_precursors_per_scan` precursors are found.
        max_complementary_window_da: Maximum isolation window width (Da) for Stage 2b
            b/y pair voting (most specific on narrow 2-10 Th Astral/narrow-DIA windows).
        min_complementary_pairs: Minimum distinct fragment pairs agreeing on the same
            `MH+` within `ms2_ppm` to emit a Stage 2b precursor candidate.
        complementary_top_peaks: Number of top de-isotoped MS2 peaks used for pairwise
            complementary b/y voting.
        ms2_deisotope: MS2 fragment de-isotoping strategy:
            - "keep_mz": Strip 13C M+1/M+2 peaks (summing intensity into M0) while
              keeping native fragment m/z; annotate 3rd-column charge when z >= 3.
            - "decharge_mh": De-isotope and convert multi-charged fragments to singly
              protonated MH+ m/z.
            - "off": Keep raw centroided fragment peaks without de-isotoping.
        strip_isolation_window_ms2: Remove residual unfragmented precursor peaks inside
            the isolation window `[lower - 0.15, upper + 1.25]` from output fragments.
        apex_max_cycles: Number of DIA cycles kept around each precursor's local
            chromatographic elution apex (`1` = single closest apex cycle, `2` = +/-1
            cycle around apex, `0` = disable apex gating and emit all cycles).
        apex_window_seconds: Half-width (seconds) of the sliding RT window used to
            locate each precursor's local MS1 chromatographic apex.
        top_n_per_100da: Maximum MS2 fragment peaks kept per 100 Da window.
        max_ms2_peaks: Maximum total MS2 fragment peaks written per spectrum.
        min_ms2_peaks: Minimum cleaned MS2 fragment peaks required to emit a spectrum.
        default_isolation_width_da: Fallback isolation width (Da) only if an mzML file
            omits window offsets and cycle spacing cannot be inferred.
        raw_reader_processes: Worker processes used when reading native Thermo .raw.
    """

    preset: PresetName = "astral"
    ms1_ppm: float = Field(default=8.0, gt=0.5, le=100.0)
    ms2_ppm: float = Field(default=15.0, gt=1.0, le=500.0)
    min_charge: int = Field(default=2, ge=1, le=8)
    max_charge: int = Field(default=5, ge=1, le=10)
    ms1_flanking_cycles: int = Field(default=1, ge=1, le=5)
    window_edge_margin_da: float = Field(default=0.25, ge=0.0, le=2.0)
    min_isotope_cosine: float = Field(default=0.85, ge=0.5, le=0.999)
    min_ms1_peaks_in_envelope: int = Field(default=2, ge=2, le=5)
    max_precursors_per_scan: int = Field(default=6, ge=1, le=50)
    enable_ms2_unfragmented: bool = True
    enable_ms2_complementary: bool = True
    max_complementary_window_da: float = Field(default=10.0, gt=0.5, le=50.0)
    min_complementary_pairs: int = Field(default=3, ge=2, le=20)
    complementary_top_peaks: int = Field(default=50, ge=10, le=150)
    ms2_deisotope: Ms2DeisotopeMode = "keep_mz"
    strip_isolation_window_ms2: bool = True
    apex_max_cycles: int = Field(default=2, ge=0, le=20)
    apex_window_seconds: float = Field(default=4.5, gt=1.0, le=120.0)
    top_n_per_100da: int = Field(default=14, ge=1, le=200)
    max_ms2_peaks: int = Field(default=200, ge=10, le=5000)
    min_ms2_peaks: int = Field(default=8, ge=1, le=500)
    default_isolation_width_da: float = Field(default=2.0, gt=0.2, le=100.0)
    raw_reader_processes: int = Field(default=4, ge=1, le=32)

    @model_validator(mode="after")
    def _validate_charge_bounds(self) -> ConversionConfig:
        if self.min_charge > self.max_charge:
            raise ValueError(
                f"min_charge ({self.min_charge}) must not exceed "
                f"max_charge ({self.max_charge})."
            )
        return self

    @classmethod
    def from_preset(cls, preset: PresetName) -> ConversionConfig:
        """Construct a configuration initialized for a Thermo instrument family.

        Args:
            preset: Either "astral" (Orbitrap Astral narrow-window DIA), "orbitrap"
                (Exploris / Q Exactive / Lumos wider-window DIA), or "custom".

        Returns:
            A validated ConversionConfig with preset defaults.
        """
        match preset:
            case "astral":
                return cls(
                    preset="astral",
                    ms1_ppm=8.0,
                    ms2_ppm=15.0,
                    min_charge=2,
                    max_charge=5,
                    ms1_flanking_cycles=1,
                    window_edge_margin_da=0.25,
                    min_isotope_cosine=0.85,
                    max_precursors_per_scan=6,
                    enable_ms2_unfragmented=True,
                    enable_ms2_complementary=True,
                    max_complementary_window_da=10.0,
                    min_complementary_pairs=3,
                    ms2_deisotope="keep_mz",
                    apex_max_cycles=2,
                    apex_window_seconds=4.5,
                    top_n_per_100da=14,
                    max_ms2_peaks=200,
                    min_ms2_peaks=8,
                    default_isolation_width_da=2.0,
                )
            case "orbitrap":
                return cls(
                    preset="orbitrap",
                    ms1_ppm=10.0,
                    ms2_ppm=15.0,
                    min_charge=2,
                    max_charge=5,
                    ms1_flanking_cycles=1,
                    window_edge_margin_da=0.25,
                    min_isotope_cosine=0.85,
                    max_precursors_per_scan=12,
                    enable_ms2_unfragmented=True,
                    enable_ms2_complementary=True,
                    max_complementary_window_da=12.0,
                    min_complementary_pairs=4,
                    ms2_deisotope="keep_mz",
                    apex_max_cycles=2,
                    apex_window_seconds=10.0,
                    top_n_per_100da=15,
                    max_ms2_peaks=250,
                    min_ms2_peaks=8,
                    default_isolation_width_da=8.0,
                )
            case "custom":
                return cls(preset="custom")


@dataclass(slots=True, frozen=True)
class PrecursorCandidate:
    """A monoisotopic precursor candidate assigned to a DIA MS2 isolation window.

    Attributes:
        mz: Monoisotopic precursor m/z.
        intensity: Summed monoisotopic envelope intensity (or pseudo-intensity).
        charge: Positive integer charge state (e.g. 2 for 2+).
        score: Ranking confidence score incorporating envelope cosine and persistence.
        source: Detection stage that identified this precursor.
    """

    mz: float
    intensity: float
    charge: int
    score: float
    source: PrecursorSource


@dataclass(slots=True, frozen=True)
class MSRun:
    """Compact CSR-backed representation of a centroided LC-MS/MS DIA acquisition.

    All peak arrays are concatenated into flat contiguous NumPy buffers indexed by
    `peak_offsets[i] : peak_offsets[i + 1]` for scan `i`, keeping memory low and
    allowing direct Numba kernel access across 250,000+ Astral DIA scans.

    Attributes:
        source_name: Run stem name (used in Mascot `TITLE=` lines).
        scan_numbers: 1-based instrument scan numbers, shape `(n_scans,)` int32.
        ms_levels: MS level per scan (1 or 2), shape `(n_scans,)` int8.
        rt_seconds: Retention time in seconds, shape `(n_scans,)` float64.
        isolation_lower_mz: Lower isolation bound for MS2 scans (-1.0 for MS1), float64.
        isolation_upper_mz: Upper isolation bound for MS2 scans (-1.0 for MS1), float64.
        analyzers: Unique mass analyzer labels observed in the run.
        peak_offsets: CSR offsets into peak arrays, shape `(n_scans + 1,)`.
        peak_mz: Concatenated centroided m/z values (sorted per scan), float64.
        peak_intensity: Concatenated positive peak intensities, float32.
    """

    source_name: str
    scan_numbers: np.ndarray
    ms_levels: np.ndarray
    rt_seconds: np.ndarray
    isolation_lower_mz: np.ndarray
    isolation_upper_mz: np.ndarray
    analyzers: tuple[str, ...]
    peak_offsets: np.ndarray
    peak_mz: np.ndarray
    peak_intensity: np.ndarray

    @property
    def n_scans(self) -> int:
        """Total number of scans in the run."""
        return int(self.ms_levels.shape[0])

    @property
    def n_ms1(self) -> int:
        """Number of MS1 survey scans."""
        return int(np.sum(self.ms_levels == 1))

    @property
    def n_ms2(self) -> int:
        """Number of MS2 fragmentation scans."""
        return int(np.sum(self.ms_levels == 2))

    @property
    def is_astral(self) -> bool:
        """Whether an Orbitrap Astral mass analyzer was detected in the run."""
        return any(
            "astral" in a.lower() or "astms" in a.lower() for a in self.analyzers
        )


@dataclass(slots=True, frozen=True)
class ConversionStats:
    """Summary metrics from a DIA-to-Mascot-MGF conversion run."""

    source_name: str
    analyzers: tuple[str, ...]
    n_ms1_scans: int
    n_ms2_scans_total: int
    n_ms2_scans_written: int
    n_ms2_skipped_few_peaks: int
    n_ms2_skipped_no_precursors: int
    median_window_width_da: float
    total_precursors_written: int
    precursors_from_ms1: int
    precursors_from_ms2_unfragmented: int
    precursors_from_ms2_complementary: int
    elapsed_seconds: float

    @property
    def mean_precursors_per_written_scan(self) -> float:
        """Average number of PEPMASS lines per emitted BEGIN IONS block."""
        if self.n_ms2_scans_written == 0:
            return 0.0
        return self.total_precursors_written / self.n_ms2_scans_written
