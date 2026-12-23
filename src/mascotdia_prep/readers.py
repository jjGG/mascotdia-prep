"""Thermo .raw (via .NET 8 RawFileReader) and streaming .mzML/.mzML.gz readers."""

from __future__ import annotations

import base64
import gzip
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import BinaryIO

import numba
import numpy as np
from loguru import logger
from lxml import etree

from mascotdia_prep.models import ConversionConfig, MSRun

_SCAN_NUM_RE = re.compile(r"scan=(\d+)")
_FILTER_PRECURSOR_RE = re.compile(r"ms2\s+([0-9]+(?:\.[0-9]+)?)@", re.IGNORECASE)

# Mass analyzer labels indexed by Thermo FilterEnums.MassAnalyzerType integer values.
_THERMO_ANALYZER_LABELS: dict[int, str] = {
    0: "ITMS",
    1: "TQMS",
    2: "SQMS",
    3: "TOFMS",
    4: "FTMS",
    5: "Sector",
    7: "Astral",
}


def load_ms_run(path: Path, config: ConversionConfig) -> MSRun:
    """Load a Thermo `.raw`, `.mzML`, or `.mzML.gz` DIA run into flat CSR buffers.

    Args:
        path: Path to `.raw`, `.mzML`, or `.mzML.gz` file.
        config: Conversion configuration controlling reader worker count and fallbacks.

    Returns:
        An `MSRun` containing sorted centroided peaks and DIA isolation bounds.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If the file extension is unsupported.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input MS file does not exist: {path}")

    lower_name = path.name.lower()
    if lower_name.endswith(".raw"):
        return load_thermo_raw(path, config=config)
    if lower_name.endswith(".mzml") or lower_name.endswith(".mzml.gz"):
        return load_mzml(
            path,
            default_isolation_width_da=config.default_isolation_width_da,
        )

    raise ValueError(
        f"Unsupported input format '{path.name}'. Expected Thermo .raw, .mzML, "
        "or .mzML.gz."
    )


def _configure_coreclr_for_thermo() -> str | None:
    """Prefer .NET 8 `coreclr` before importing `alpharaw` so Astral RAW files work.

    `alpharaw` defaults to trying `mono` before `coreclr`, which loads an older
    `netfx` v1.0.0.0 Thermo DLL lacking `MassAnalyzerASTMS` (Orbitrap Astral).
    Selecting `coreclr` when available loads Thermo's .NET 8 v8.0.37+ assemblies.

    Returns:
        Selected runtime name ("coreclr" or "mono"/"netfx"), or None if unavailable.
    """
    explicit = os.environ.get("ALPHARAW_DOTNET_RUNTIME")
    if explicit:
        return explicit

    try:
        import clr_loader

        clr_loader.get_coreclr()
        os.environ["ALPHARAW_DOTNET_RUNTIME"] = "coreclr"
        return "coreclr"
    except Exception:
        pass

    try:
        import clr_loader

        clr_loader.get_mono()
        return "mono"
    except Exception:
        return None


def _read_thermo_raw_chunk(
    args: tuple[str, int, int],
) -> dict[str, np.ndarray | set[str]]:
    """Read a contiguous 1-based scan range from a Thermo RAW file."""
    raw_path_str, start_scan, stop_scan = args
    _configure_coreclr_for_thermo()

    from alpharaw.raw_access import pythermorawfilereader

    if not pythermorawfilereader.HAS_DOTNET:
        raise RuntimeError(
            "Thermo .NET RawFileReader assemblies could not be initialized."
        )

    rawfile = pythermorawfilereader.RawFileReader(raw_path_str)
    n_chunk = stop_scan - start_scan

    scan_numbers = np.empty(n_chunk, dtype=np.int32)
    ms_levels = np.empty(n_chunk, dtype=np.int8)
    rt_seconds = np.empty(n_chunk, dtype=np.float64)
    iso_lower = np.full(n_chunk, -1.0, dtype=np.float64)
    iso_upper = np.full(n_chunk, -1.0, dtype=np.float64)
    peak_counts = np.empty(n_chunk, dtype=np.int64)
    mz_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []
    analyzers: set[str] = set()

    try:
        for idx, scan_num in enumerate(range(start_scan, stop_scan)):
            scan_numbers[idx] = scan_num
            # Retention time from Thermo RawFileReader is in minutes -> convert to s.
            rt_seconds[idx] = float(rawfile.RTFromScanNum(scan_num)) * 60.0
            ms_order = int(rawfile.GetMSOrderForScanNum(scan_num))
            scan_event = rawfile.GetScanEventForScanNum(scan_num)
            analyzer_id = int(scan_event.MassAnalyzer)
            analyzers.add(_THERMO_ANALYZER_LABELS.get(analyzer_id, f"ID{analyzer_id}"))

            masses, intensities = rawfile.GetCentroidMassListFromScanNum(scan_num)
            masses_f64 = np.asarray(masses, dtype=np.float64)
            intens_f32 = np.asarray(intensities, dtype=np.float32)

            if masses_f64.size > 0:
                keep = intens_f32 > 0.0
                masses_f64 = masses_f64[keep]
                intens_f32 = intens_f32[keep]
                if masses_f64.size > 1 and not np.all(
                    masses_f64[:-1] <= masses_f64[1:]
                ):
                    order = np.argsort(masses_f64)
                    masses_f64 = masses_f64[order]
                    intens_f32 = intens_f32[order]

            peak_counts[idx] = masses_f64.size
            mz_chunks.append(masses_f64)
            int_chunks.append(intens_f32)

            if ms_order >= 2:
                center_mz = float(scan_event.GetReaction(0).PrecursorMass)
                width_mz = float(scan_event.GetIsolationWidth(0))
                if center_mz > 0.0:
                    ms_levels[idx] = 2
                    half_w = max(width_mz * 0.5, 0.25)
                    iso_lower[idx] = center_mz - half_w
                    iso_upper[idx] = center_mz + half_w
                else:
                    ms_levels[idx] = 1
            else:
                ms_levels[idx] = 1
    finally:
        rawfile.Close()

    return {
        "scan_numbers": scan_numbers,
        "ms_levels": ms_levels,
        "rt_seconds": rt_seconds,
        "iso_lower": iso_lower,
        "iso_upper": iso_upper,
        "peak_counts": peak_counts,
        "peak_mz": (
            np.concatenate(mz_chunks) if mz_chunks else np.empty(0, dtype=np.float64)
        ),
        "peak_intensity": (
            np.concatenate(int_chunks) if int_chunks else np.empty(0, dtype=np.float32)
        ),
        "analyzers": analyzers,
    }


def load_thermo_raw(path: Path, config: ConversionConfig) -> MSRun:
    """Load a native Thermo `.raw` file (Orbitrap / Orbitrap Astral) into `MSRun`.

    Uses Thermo's cross-platform .NET 8 `RawFileReader` bundled with `alpharaw` when
    `.NET` is available; otherwise falls back to `ThermoRawFileParser` CLI conversion.

    Args:
        path: Path to the Thermo `.raw` file.
        config: Conversion configuration.

    Returns:
        Populated `MSRun` with full 64-bit m/z precision.
    """
    runtime = _configure_coreclr_for_thermo()
    if runtime is None:
        return _load_thermo_raw_via_cli_fallback(path, config)

    if runtime != "coreclr":
        logger.warning(
            "Using '{}' runtime instead of .NET 8 'coreclr'. Pre-Astral Orbitrap RAW "
            "files are supported, but Orbitrap Astral RAW files require .NET 8+ "
            "(dotnet) or pre-converted .mzML.",
            runtime,
        )

    from alpharaw.raw_access import pythermorawfilereader

    if not pythermorawfilereader.HAS_DOTNET:
        return _load_thermo_raw_via_cli_fallback(path, config)

    rawfile = pythermorawfilereader.RawFileReader(str(path))
    first_scan = int(rawfile.FirstSpectrumNumber)
    last_scan = int(rawfile.LastSpectrumNumber)
    rawfile.Close()

    total_scans = last_scan - first_scan + 1
    logger.info(
        "Reading Thermo RAW '{}' ({} scans, runtime={})...",
        path.name,
        total_scans,
        pythermorawfilereader.DOTNET_RUNTIME,
    )

    n_workers = min(config.raw_reader_processes, max(1, total_scans // 2500))
    if n_workers <= 1:
        chunks = [_read_thermo_raw_chunk((str(path), first_scan, last_scan + 1))]
    else:
        boundaries = np.linspace(
            first_scan, last_scan + 1, n_workers + 1, dtype=np.int64
        )
        tasks = [
            (str(path), int(boundaries[i]), int(boundaries[i + 1]))
            for i in range(n_workers)
            if boundaries[i] < boundaries[i + 1]
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(tasks)) as pool:
            chunks = pool.map(_read_thermo_raw_chunk, tasks)

    peak_counts = np.concatenate([c["peak_counts"] for c in chunks])  # type: ignore[arg-type]
    peak_offsets = np.empty(peak_counts.size + 1, dtype=np.int64)
    peak_offsets[0] = 0
    np.cumsum(peak_counts, out=peak_offsets[1:])

    analyzers_set: set[str] = set()
    for c in chunks:
        analyzers_set.update(c["analyzers"])  # type: ignore[arg-type]

    return MSRun(
        source_name=path.stem,
        scan_numbers=np.concatenate([c["scan_numbers"] for c in chunks]),  # type: ignore[arg-type]
        ms_levels=np.concatenate([c["ms_levels"] for c in chunks]),  # type: ignore[arg-type]
        rt_seconds=np.concatenate([c["rt_seconds"] for c in chunks]),  # type: ignore[arg-type]
        isolation_lower_mz=np.concatenate([c["iso_lower"] for c in chunks]),  # type: ignore[arg-type]
        isolation_upper_mz=np.concatenate([c["iso_upper"] for c in chunks]),  # type: ignore[arg-type]
        analyzers=tuple(sorted(analyzers_set)),
        peak_offsets=peak_offsets,
        peak_mz=np.concatenate([c["peak_mz"] for c in chunks]),  # type: ignore[arg-type]
        peak_intensity=np.concatenate([c["peak_intensity"] for c in chunks]),  # type: ignore[arg-type]
    )


def _load_thermo_raw_via_cli_fallback(path: Path, config: ConversionConfig) -> MSRun:
    """Fallback to ThermoRawFileParser CLI if no .NET runtime is installed."""
    parser_bin = shutil.which("ThermoRawFileParser") or shutil.which(
        "ThermoRawFileParser.sh"
    )
    if parser_bin is None:
        raise RuntimeError(
            f"Cannot read Thermo RAW file '{path.name}': neither a .NET 8 runtime "
            "(`dotnet`) nor `ThermoRawFileParser` (>=1.4.3) was found on PATH. "
            "Install .NET 8 (`brew install dotnet` / `apt install dotnet-runtime-8.0`) "
            "or convert to centroided .mzML first."
        )

    with tempfile.TemporaryDirectory(prefix="mascotdia_raw_") as tmp_dir:
        out_mzml = Path(tmp_dir) / f"{path.stem}.mzML"
        logger.info("Converting '{}' via {}...", path.name, parser_bin)
        subprocess.run(
            [parser_bin, f"-i={path}", f"-b={out_mzml}", "-f=1"],
            check=True,
        )
        run = load_mzml(
            out_mzml,
            default_isolation_width_da=config.default_isolation_width_da,
        )
        return MSRun(
            source_name=path.stem,
            scan_numbers=run.scan_numbers,
            ms_levels=run.ms_levels,
            rt_seconds=run.rt_seconds,
            isolation_lower_mz=run.isolation_lower_mz,
            isolation_upper_mz=run.isolation_upper_mz,
            analyzers=run.analyzers,
            peak_offsets=run.peak_offsets,
            peak_mz=run.peak_mz,
            peak_intensity=run.peak_intensity,
        )


@numba.njit(cache=True)
def _centroid_profile_spectrum(
    mzs: np.ndarray, intensities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Parabolic 3-point local-maximum centroiding for profile scans."""
    n = mzs.shape[0]
    if n < 3:
        keep = intensities > 0.0
        return mzs[keep], intensities[keep]

    out_mz = np.empty(n, dtype=np.float64)
    out_int = np.empty(n, dtype=np.float32)
    count = 0

    for i in range(1, n - 1):
        y1 = float(intensities[i])
        if y1 <= 0.0:
            continue
        y0 = float(intensities[i - 1])
        y2 = float(intensities[i + 1])
        if y1 > y0 and y1 >= y2:
            x0 = mzs[i - 1]
            x1 = mzs[i]
            x2 = mzs[i + 1]
            # Only fit parabola when adjacent profile samples are contiguous (< 0.1 Da).
            if (x2 - x0) < 0.15 and (y0 > 0.0 or y2 > 0.0):
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    delta = 0.5 * (y0 - y2) / denom
                    if -0.5 <= delta <= 0.5:
                        step = 0.5 * (x2 - x0)
                        out_mz[count] = x1 + delta * step
                        out_int[count] = np.float32(y1 - 0.25 * (y0 - y2) * delta)
                        count += 1
                        continue
            out_mz[count] = x1
            out_int[count] = np.float32(y1)
            count += 1

    return out_mz[:count], out_int[:count]


@numba.njit(cache=True)
def _decode_numpress_pic(data: np.ndarray) -> np.ndarray:
    """Decode MS-Numpress positive-integer-compression (PIC) byte buffer."""
    n_bytes = data.shape[0]
    out = np.empty(n_bytes * 2 + 4, dtype=np.float64)
    ri = 0
    half = 0
    out_idx = 0

    while True:
        # Read next nibble.
        if half == 0:
            if ri >= n_bytes:
                break
            count = data[ri] >> 4
            half = 1
        else:
            count = data[ri] & 0xF
            ri += 1
            half = 0

        if count == 0x8:
            out[out_idx] = 0.0
            out_idx += 1
            continue

        val = np.uint64(0)
        if count < 0x8:
            n_nibbles = 8 - count
            for i in range(n_nibbles):
                if half == 0:
                    if ri >= n_bytes:
                        break
                    nib = data[ri] >> 4
                    half = 1
                else:
                    nib = data[ri] & 0xF
                    ri += 1
                    half = 0
                val |= np.uint64(nib) << np.uint64(4 * i)
        else:
            tz = count - 8
            n_nibbles = 8 - tz
            for i in range(n_nibbles):
                if half == 0:
                    if ri >= n_bytes:
                        break
                    nib = data[ri] >> 4
                    half = 1
                else:
                    nib = data[ri] & 0xF
                    ri += 1
                    half = 0
                val |= np.uint64(nib) << np.uint64(4 * (i + tz))

        out[out_idx] = float(val)
        out_idx += 1

    return out[:out_idx]


def _decode_numpress_slof(raw_bytes: bytes) -> np.ndarray:
    """Decode MS-Numpress short-logged-float (SLOF) byte buffer."""
    if len(raw_bytes) < 8:
        return np.empty(0, dtype=np.float64)
    fixed_point = float(np.frombuffer(raw_bytes[:8], dtype=">f8")[0])
    if fixed_point <= 0.0 or not math.isfinite(fixed_point):
        return np.empty(0, dtype=np.float64)
    u16 = np.frombuffer(raw_bytes[8:], dtype="<u2").astype(np.float64)
    return np.exp(u16 / fixed_point) - 1.0


@numba.njit(cache=True)
def _decode_numpress_linear_body(data: np.ndarray, fixed_point: float) -> np.ndarray:
    """Decode MS-Numpress linear-prediction encoded m/z array."""
    n_bytes = data.shape[0]
    if n_bytes < 8 or fixed_point <= 0.0:
        return np.empty(0, dtype=np.float64)
    if n_bytes < 16:
        v0 = np.int64(0)
        for i in range(4):
            v0 |= np.int64(data[8 + i]) << np.int64(8 * i)
        res = np.empty(1, dtype=np.float64)
        res[0] = float(v0) / fixed_point
        return res

    ints = np.empty(n_bytes * 2 + 4, dtype=np.int64)
    v0 = np.int64(0)
    v1 = np.int64(0)
    for i in range(4):
        v0 |= np.int64(data[8 + i]) << np.int64(8 * i)
        v1 |= np.int64(data[12 + i]) << np.int64(8 * i)
    ints[0] = v0
    ints[1] = v1
    out_idx = 2

    ri = 16
    half = 0
    while True:
        if half == 0:
            if ri >= n_bytes:
                break
            head = data[ri] >> 4
            half = 1
        else:
            head = data[ri] & 0xF
            ri += 1
            half = 0

        if head == 0x8:
            if half == 0 and ri >= n_bytes:
                break
            diff = np.int64(0)
        elif head < 0x8:
            n_nib = 8 - head
            uval = np.uint32(0)
            ok = True
            for i in range(n_nib):
                if half == 0:
                    if ri >= n_bytes:
                        ok = False
                        break
                    nib = data[ri] >> 4
                    half = 1
                else:
                    nib = data[ri] & 0xF
                    ri += 1
                    half = 0
                uval |= np.uint32(nib) << np.uint32(4 * (n_nib - 1 - i))
            if not ok:
                break
            sign_bit = np.uint32(1) << np.uint32(4 * n_nib - 1)
            if (uval & sign_bit) != 0:
                mask = ~((np.uint32(1) << np.uint32(4 * n_nib)) - np.uint32(1))
                uval |= mask
            diff = np.int64(np.int32(uval))
        else:
            tz = head - 8
            n_nib = 8 - tz
            uval = np.uint32(0)
            ok = True
            for i in range(n_nib):
                if half == 0:
                    if ri >= n_bytes:
                        ok = False
                        break
                    nib = data[ri] >> 4
                    half = 1
                else:
                    nib = data[ri] & 0xF
                    ri += 1
                    half = 0
                uval |= np.uint32(nib) << np.uint32(4 * (n_nib - 1 - i) + 4 * tz)
            if not ok:
                break
            sign_bit = np.uint32(1) << np.uint32(31)
            if (uval & sign_bit) != 0:
                diff = np.int64(np.int32(uval))
            else:
                diff = np.int64(uval)

        ints[out_idx] = 2 * ints[out_idx - 1] - ints[out_idx - 2] + diff
        out_idx += 1

    out = np.empty(out_idx, dtype=np.float64)
    for i in range(out_idx):
        out[i] = float(ints[i]) / fixed_point
    return out


def _decode_binary_array(
    b64_text: str | None,
    cv_accessions: set[str],
) -> np.ndarray:
    """Decode an mzML `<binaryDataArray>` element into a 1D float64 NumPy array."""
    if not b64_text:
        return np.empty(0, dtype=np.float64)
    raw = base64.b64decode(b64_text)
    if not raw:
        return np.empty(0, dtype=np.float64)

    # Decompress zlib when standard zlib or zlib+numpress CV terms are present.
    zlib_terms = {"MS:1000574", "MS:1002746", "MS:1002747", "MS:1002748"}
    if cv_accessions & zlib_terms:
        raw = zlib.decompress(raw)
        if not raw:
            return np.empty(0, dtype=np.float64)

    if "MS:1002312" in cv_accessions or "MS:1002746" in cv_accessions:
        if len(raw) < 8:
            return np.empty(0, dtype=np.float64)
        fp = float(np.frombuffer(raw[:8], dtype=">f8")[0])
        return _decode_numpress_linear_body(np.frombuffer(raw, dtype=np.uint8), fp)
    if "MS:1002313" in cv_accessions or "MS:1002747" in cv_accessions:
        return _decode_numpress_pic(np.frombuffer(raw, dtype=np.uint8))
    if "MS:1002314" in cv_accessions or "MS:1002748" in cv_accessions:
        return _decode_numpress_slof(raw)

    if "MS:1000521" in cv_accessions:
        return np.frombuffer(raw, dtype="<f4").astype(np.float64)
    # Default 64-bit IEEE float ("MS:1000523").
    return np.frombuffer(raw, dtype="<f8").copy()


def _infer_missing_isolation_half_width(
    targets: np.ndarray,
    default_width_da: float,
) -> float:
    """Infer half-isolation width from unique DIA window target spacing if omitted."""
    valid = targets[targets > 0.0]
    if valid.size < 4:
        return default_width_da * 0.5
    unique_centers = np.unique(np.round(valid, 2))
    if unique_centers.size < 3:
        return default_width_da * 0.5
    diffs = np.diff(unique_centers)
    reasonable = diffs[(diffs >= 0.4) & (diffs <= 100.0)]
    if reasonable.size == 0:
        return default_width_da * 0.5
    return float(np.median(reasonable)) * 0.5


def load_mzml(
    path: Path,
    default_isolation_width_da: float = 2.0,
) -> MSRun:
    """Stream an `.mzML` or `.mzML.gz` DIA run into compact CSR arrays.

    Args:
        path: Path to `.mzML` or `.mzML.gz`.
        default_isolation_width_da: Fallback full window width (Da) only used if the
            file omits `MS:1000828`/`MS:1000829` offsets and spacing cannot be inferred.

    Returns:
        Populated `MSRun` with retention times normalized to seconds.
    """
    source_name = path.name
    for suffix in (".mzml.gz", ".mzML.gz", ".mzml", ".mzML"):
        if source_name.endswith(suffix):
            source_name = source_name[: -len(suffix)]
            break

    logger.info("Streaming mzML '{}'...", path.name)

    scan_numbers_list: list[int] = []
    ms_levels_list: list[int] = []
    rt_seconds_list: list[float] = []
    iso_target_list: list[float] = []
    iso_lower_list: list[float] = []
    iso_upper_list: list[float] = []
    has_offsets_list: list[bool] = []
    peak_counts_list: list[int] = []
    mz_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []
    analyzers_found: set[str] = set()
    warned_profile = False

    fh: BinaryIO
    if path.name.lower().endswith(".gz"):
        fh = gzip.open(path, "rb")  # type: ignore[assignment]
    else:
        fh = path.open("rb")

    with fh:
        context = etree.iterparse(
            fh,
            events=("end",),
            tag=("{*}instrumentConfiguration", "{*}spectrum"),
        )
        spec_counter = 0
        for _, elem in context:
            local_name = etree.QName(elem).localname
            if local_name == "instrumentConfiguration":
                for cv in elem.iter("{*}cvParam"):
                    acc = cv.get("accession", "")
                    name = cv.get("name", "")
                    if acc == "MS:1003379" or "astral" in name.lower():
                        analyzers_found.add("Astral")
                    elif acc == "MS:1000484" or "orbitrap" in name.lower():
                        analyzers_found.add("FTMS")
                    elif acc in {"MS:1000079", "MS:1000264"}:
                        analyzers_found.add(name or acc)
                elem.clear()
                continue

            # Process <spectrum> element.
            spec_counter += 1
            spec_id = elem.get("id", "")
            m_scan = _SCAN_NUM_RE.search(spec_id)
            scan_num = int(m_scan.group(1)) if m_scan else spec_counter

            ms_level = 1
            is_profile = False
            rt_sec = 0.0
            filter_str = ""

            for cv in elem.findall("{*}cvParam"):
                acc = cv.get("accession", "")
                if acc == "MS:1000511":
                    ms_level = int(cv.get("value", "1"))
                elif acc == "MS:1000128":
                    is_profile = True
                elif acc == "MS:1000127":
                    is_profile = False

            scan_el = elem.find(".//{*}scan")
            if scan_el is not None:
                for cv in scan_el.findall("{*}cvParam"):
                    acc = cv.get("accession", "")
                    if acc == "MS:1000016":
                        val = float(cv.get("value", "0.0"))
                        unit_acc = cv.get("unitAccession", "")
                        unit_name = cv.get("unitName", "").lower()
                        if unit_acc == "UO:0000031" or "min" in unit_name:
                            rt_sec = val * 60.0
                        else:
                            rt_sec = val
                    elif acc == "MS:1000512":
                        filter_str = cv.get("value", "")
                        upper_f = filter_str.upper()
                        if "ASTMS" in upper_f or "ASTRAL" in upper_f:
                            analyzers_found.add("Astral")
                        elif "FTMS" in upper_f:
                            analyzers_found.add("FTMS")
                        elif "ITMS" in upper_f:
                            analyzers_found.add("ITMS")

            target_mz = -1.0
            lower_off = -1.0
            upper_off = -1.0
            if ms_level >= 2:
                iso_el = elem.find(".//{*}isolationWindow")
                if iso_el is not None:
                    for cv in iso_el.findall("{*}cvParam"):
                        acc = cv.get("accession", "")
                        if acc == "MS:1000827":
                            target_mz = float(cv.get("value", "-1.0"))
                        elif acc == "MS:1000828":
                            lower_off = float(cv.get("value", "-1.0"))
                        elif acc == "MS:1000829":
                            upper_off = float(cv.get("value", "-1.0"))

                if target_mz <= 0.0:
                    for cv in elem.findall(".//{*}selectedIon/{*}cvParam"):
                        if cv.get("accession") == "MS:1000744":
                            target_mz = float(cv.get("value", "-1.0"))
                            break

                if target_mz <= 0.0 and filter_str:
                    m_prec = _FILTER_PRECURSOR_RE.search(filter_str)
                    if m_prec:
                        target_mz = float(m_prec.group(1))

            mzs = np.empty(0, dtype=np.float64)
            intens = np.empty(0, dtype=np.float64)
            for bda in elem.findall(".//{*}binaryDataArray"):
                cvs = {
                    cv.get("accession", "")
                    for cv in bda.findall("{*}cvParam")
                    if cv.get("accession")
                }
                bin_el = bda.find("{*}binary")
                b64_txt = (
                    bin_el.text.strip()
                    if (bin_el is not None and bin_el.text)
                    else None
                )
                if "MS:1000514" in cvs:
                    mzs = _decode_binary_array(b64_txt, cvs)
                elif "MS:1000515" in cvs:
                    intens = _decode_binary_array(b64_txt, cvs)

            n_pts = min(mzs.size, intens.size)
            if n_pts > 0:
                mzs = mzs[:n_pts]
                intens_f32 = intens[:n_pts].astype(np.float32)
                if mzs.size > 1 and not np.all(mzs[:-1] <= mzs[1:]):
                    order = np.argsort(mzs)
                    mzs = mzs[order]
                    intens_f32 = intens_f32[order]

                if is_profile:
                    if not warned_profile:
                        logger.warning(
                            "Detected profile spectra in '{}'; applying automatic "
                            "parabolic local-maximum centroiding. Vendor peak picking "
                            "during RAW->mzML conversion is recommended.",
                            path.name,
                        )
                        warned_profile = True
                    mzs, intens_f32 = _centroid_profile_spectrum(mzs, intens_f32)
                else:
                    keep = intens_f32 > 0.0
                    mzs = mzs[keep]
                    intens_f32 = intens_f32[keep]
            else:
                mzs = np.empty(0, dtype=np.float64)
                intens_f32 = np.empty(0, dtype=np.float32)

            scan_numbers_list.append(scan_num)
            ms_levels_list.append(2 if ms_level >= 2 else 1)
            rt_seconds_list.append(rt_sec)
            iso_target_list.append(target_mz)
            if (
                ms_level >= 2
                and target_mz > 0.0
                and lower_off > 0.0
                and upper_off > 0.0
            ):
                iso_lower_list.append(target_mz - lower_off)
                iso_upper_list.append(target_mz + upper_off)
                has_offsets_list.append(True)
            else:
                iso_lower_list.append(-1.0)
                iso_upper_list.append(-1.0)
                has_offsets_list.append(False)

            peak_counts_list.append(mzs.size)
            mz_chunks.append(mzs)
            int_chunks.append(intens_f32)

            elem.clear()
            while elem.getprevious() is not None:
                parent = elem.getparent()
                if parent is None:
                    break
                del parent[0]

    ms_levels_arr = np.array(ms_levels_list, dtype=np.int8)
    iso_lower_arr = np.array(iso_lower_list, dtype=np.float64)
    iso_upper_arr = np.array(iso_upper_list, dtype=np.float64)
    iso_targets_arr = np.array(iso_target_list, dtype=np.float64)
    has_offsets_arr = np.array(has_offsets_list, dtype=np.bool_)

    missing_mask = (ms_levels_arr == 2) & (~has_offsets_arr) & (iso_targets_arr > 0.0)
    if np.any(missing_mask):
        inferred_half = _infer_missing_isolation_half_width(
            iso_targets_arr[ms_levels_arr == 2],
            default_isolation_width_da,
        )
        logger.warning(
            "{} MS2 scans in '{}' lacked explicit isolation window offsets; "
            "using inferred +/- {:.2f} Da (+/- half-width).",
            int(np.sum(missing_mask)),
            path.name,
            inferred_half,
        )
        iso_lower_arr[missing_mask] = iso_targets_arr[missing_mask] - inferred_half
        iso_upper_arr[missing_mask] = iso_targets_arr[missing_mask] + inferred_half

    peak_counts_arr = np.array(peak_counts_list, dtype=np.int64)
    peak_offsets = np.empty(peak_counts_arr.size + 1, dtype=np.int64)
    peak_offsets[0] = 0
    np.cumsum(peak_counts_arr, out=peak_offsets[1:])

    return MSRun(
        source_name=source_name,
        scan_numbers=np.array(scan_numbers_list, dtype=np.int32),
        ms_levels=ms_levels_arr,
        rt_seconds=np.array(rt_seconds_list, dtype=np.float64),
        isolation_lower_mz=iso_lower_arr,
        isolation_upper_mz=iso_upper_arr,
        analyzers=tuple(sorted(analyzers_found)) if analyzers_found else ("FTMS",),
        peak_offsets=peak_offsets,
        peak_mz=(
            np.concatenate(mz_chunks) if mz_chunks else np.empty(0, dtype=np.float64)
        ),
        peak_intensity=(
            np.concatenate(int_chunks) if int_chunks else np.empty(0, dtype=np.float32)
        ),
    )
