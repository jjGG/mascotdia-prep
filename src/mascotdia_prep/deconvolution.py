"""Numba-accelerated two-stage DIA precursor detection and MS2 peak processing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np

from mascotdia_prep.models import ConversionConfig, MSRun

PROTON_MASS = 1.00727646688
C13_C12_DELTA = 1.003354835

# Source tags used inside Numba arrays:
# 0 = Stage 1 (MS1 isotope envelope)
# 1 = Stage 2a (MS2 unfragmented precursor envelope inside isolation window)
# 2 = Stage 2b (MS2 complementary b/y pair MH+ voting)
SOURCE_MS1 = np.int8(0)
SOURCE_MS2_UNFRAG = np.int8(1)
SOURCE_MS2_COMP = np.int8(2)


@dataclass(slots=True, frozen=True)
class ProcessedMS2Batch:
    """CSR-packed processed DIA MS2 spectra ready for high-speed MGF serialization.

    Attributes:
        ms2_scan_indices: Indices into `MSRun` for each emitted MS2 spectrum.
        prec_offsets: CSR offsets into precursor arrays, shape `(n_written + 1,)`.
        prec_mz: Emitted precursor monoisotopic m/z values, float64.
        prec_intensity: Emitted precursor intensities, float32.
        prec_charge: Emitted precursor charges, int8.
        prec_source: Source stage ID (0=ms1, 1=ms2_unfrag, 2=ms2_comp), int8.
        frag_offsets: CSR offsets into cleaned fragments, shape `(n_written + 1,)`.
        frag_mz: Cleaned MS2 fragment m/z values, float64.
        frag_intensity: Cleaned MS2 fragment intensities, float32.
        frag_charge: Detected MS2 fragment charges (0 if unknown/unannotated), int8.
        n_skipped_few_peaks: Count of MS2 scans skipped due to `< min_ms2_peaks`.
        n_skipped_no_precursors: Count of MS2 scans skipped due to 0 precursors.
    """

    ms2_scan_indices: np.ndarray
    prec_offsets: np.ndarray
    prec_mz: np.ndarray
    prec_intensity: np.ndarray
    prec_charge: np.ndarray
    prec_source: np.ndarray
    frag_offsets: np.ndarray
    frag_mz: np.ndarray
    frag_intensity: np.ndarray
    frag_charge: np.ndarray
    n_skipped_few_peaks: int
    n_skipped_no_precursors: int


@numba.njit(cache=True)
def _averagine_ratios(neutral_mass: float) -> tuple[float, float, float, float]:
    """Return unnormalized Averagine relative intensities `(r0, r1, r2, r3)`.

    Derived from Averagine (C4.9384 H7.7583 N1.3577 O1.4773 S0.0417, 111.1254 Da):
    - `lambda1 = 0.0005413 * M` (13C + 15N + 2H + 17O + 33S)
    - `lambda2_extra = 0.0000440 * M` (34S + 18O +2 Da contribution)
    """
    m = max(neutral_mass, 150.0)
    lam1 = 0.0005413 * m
    lam2_extra = 0.0000440 * m
    r0 = 1.0
    r1 = lam1
    r2 = 0.5 * lam1 * lam1 + lam2_extra
    r3 = (1.0 / 6.0) * lam1 * lam1 * lam1 + lam1 * lam2_extra
    return r0, r1, r2, r3


@numba.njit(cache=True)
def _find_peak_in_window(
    mzs: np.ndarray,
    work_int: np.ndarray,
    target_mz: float,
    tol_da: float,
) -> int:
    """Return index of strongest unconsumed peak in `[target - tol, target + tol]`."""
    low = target_mz - tol_da
    high = target_mz + tol_da
    left = np.searchsorted(mzs, low, side="left")
    n = mzs.shape[0]
    best_idx = -1
    best_int = 0.0
    idx = left
    while idx < n and mzs[idx] <= high:
        val = work_int[idx]
        if val > best_int:
            best_int = val
            best_idx = idx
        idx += 1
    return best_idx


@numba.njit(cache=True)
def _suppress_ftms_sidebands(
    mzs: np.ndarray,
    intensities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Suppress Orbitrap FTMS apodization ringing side-lobes around strong peaks.

    At 240k resolution (@ m/z 200), FT peak width scales as `(mz / 200)^1.5` and
    sinc-ringing shoulders appear within ~0.004-0.014 Da of intense peaks at <25%
    relative height. Removing these shoulders prevents 3x duplicate PEPMASS queries
    (`M0 - 5 mDa`, `M0`, `M0 + 5 mDa`) around bright peptides.
    """
    n = mzs.shape[0]
    if n < 2:
        return mzs, intensities

    keep = np.ones(n, dtype=np.bool_)
    for i in range(n):
        yi = float(intensities[i])
        mzi = mzs[i]
        # Scale FT ringing radius with Orbitrap FWHM ~ m/z^1.5 (0.011 Da at m/z 400).
        scale = math.pow(max(mzi, 200.0) / 400.0, 1.5)
        win_da = min(0.030, max(0.008, 0.011 * scale))
        thresh = yi * 4.0

        # Check left neighbors within win_da.
        j = i - 1
        suppressed = False
        while j >= 0 and (mzi - mzs[j]) <= win_da:
            if float(intensities[j]) >= thresh:
                suppressed = True
                break
            j -= 1

        if not suppressed:
            j = i + 1
            while j < n and (mzs[j] - mzi) <= win_da:
                if float(intensities[j]) >= thresh:
                    suppressed = True
                    break
                j += 1

        if suppressed:
            keep[i] = False

    kept = 0
    for i in range(n):
        if keep[i]:
            kept += 1
    if kept == n:
        return mzs, intensities

    out_mz = np.empty(kept, dtype=np.float64)
    out_int = np.empty(kept, dtype=np.float32)
    pos = 0
    for i in range(n):
        if keep[i]:
            out_mz[pos] = mzs[i]
            out_int[pos] = intensities[i]
            pos += 1
    return out_mz, out_int


@numba.njit(cache=True)
def deisotope_ms1_scan(
    mzs: np.ndarray,
    intensities: np.ndarray,
    ppm_tol: float,
    min_charge: int,
    max_charge: int,
    min_cosine: float,
    min_peaks_in_env: int,
    max_m1_interference_ratio: float = 25.0,
    min_rel_basepeak: float = 5e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detect monoisotopic precursor envelopes across a full centroided scan.

    Suppresses FTMS ringing side-lobes, sweeps left-to-right, tests charges from
    `max_charge` down to `min_charge`, caps moderately overlapped M+k peaks while
    rejecting tiny baseline blips adjacent to >=25x monster peaks, and subtracts
    fitted theoretical intensities.

    Returns:
        Tuple `(env_mz, env_sum_int, env_charge, env_cosine)` sorted by `env_mz`.
    """
    if mzs.shape[0] < min_peaks_in_env:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float32),
        )

    mzs, intensities = _suppress_ftms_sidebands(mzs, intensities)
    n = mzs.shape[0]
    if n < min_peaks_in_env:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float32),
        )

    work = intensities.astype(np.float64).copy()
    max_peak = 0.0
    for i in range(n):
        if work[i] > max_peak:
            max_peak = work[i]
    noise_floor = max(1e-3, max_peak * min_rel_basepeak)

    out_mz = np.empty(n, dtype=np.float64)
    out_int = np.empty(n, dtype=np.float32)
    out_z = np.empty(n, dtype=np.int8)
    out_cos = np.empty(n, dtype=np.float32)
    out_count = 0

    iso_indices = np.empty(4, dtype=np.int64)
    theo_arr = np.empty(4, dtype=np.float64)
    obs_capped = np.empty(4, dtype=np.float64)
    best_indices = np.empty(4, dtype=np.int64)
    best_theo = np.empty(4, dtype=np.float64)

    for i in range(n):
        i0 = work[i]
        if i0 <= noise_floor or i0 < 0.25 * float(intensities[i]):
            continue

        mz0 = mzs[i]
        tol_da = max(mz0 * ppm_tol * 1e-6, 0.0015)

        best_z = 0
        best_rank_score = -1.0
        best_cos = 0.0
        best_matched = 0

        for z in range(max_charge, min_charge - 1, -1):
            step = C13_C12_DELTA / float(z)

            # Guard against calling a residual M+1 peak as a new M0 when a strong
            # unsubtracted peak sits at mz0 - step.
            prev_idx = _find_peak_in_window(mzs, work, mz0 - step, tol_da)
            if prev_idx >= 0:
                prev_mass = float(z) * (mzs[prev_idx] - PROTON_MASS)
                _, prev_r1, _, _ = _averagine_ratios(prev_mass)
                if work[prev_idx] * prev_r1 >= 0.65 * i0:
                    continue

            neutral_mass = float(z) * (mz0 - PROTON_MASS)
            if neutral_mass < 250.0 or neutral_mass > 12000.0:
                continue

            r0, r1, r2, r3 = _averagine_ratios(neutral_mass)
            theo_arr[0] = r0
            theo_arr[1] = r1
            theo_arr[2] = r2
            theo_arr[3] = r3

            iso_indices[0] = i
            obs_capped[0] = i0
            n_matched = 1

            for k in range(1, 4):
                target_k = mz0 + float(k) * step
                idx_k = _find_peak_in_window(
                    mzs, work, target_k, tol_da * (1.0 + 0.15 * float(k))
                )
                iso_indices[k] = idx_k
                if idx_k >= 0:
                    raw_ik = work[idx_k]
                    # Cap excess intensity from co-eluting overlapping peptides,
                    # but never inflate missing/weak peaks.
                    cap_ik = i0 * theo_arr[k] * 1.35
                    obs_capped[k] = raw_ik if raw_ik < cap_ik else cap_ik
                    n_matched += 1
                else:
                    obs_capped[k] = 0.0

            # M+1 must always be present and within plausible physical bounds.
            if iso_indices[1] < 0 or obs_capped[1] < 0.15 * i0 * r1:
                continue
            raw_i1 = work[iso_indices[1]]
            if raw_i1 > max_m1_interference_ratio * i0 * max(r1, 0.20):
                continue
            # When M+1 is heavily interfered (>2.5x expected), require tighter
            # intra-scan differential isotope spacing so baseline blips ~7 ppm off
            # from a 100x stronger neighbor peak do not borrow its envelope.
            if raw_i1 > 2.5 * i0 * max(r1, 0.20):
                m1_err = abs((mzs[iso_indices[1]] - mz0) - step)
                if m1_err > max(mz0 * ppm_tol * 0.55 * 1e-6, 0.0012):
                    continue
            if n_matched < min_peaks_in_env:
                continue

            # Evaluate Averagine cosine across expected isotopes (always k=0..2,
            # plus k=3 when expected r3 >= 0.15 or observed).
            eval_len = 4 if (r3 >= 0.15 or iso_indices[3] >= 0) else 3
            dot = 0.0
            norm_obs = 0.0
            norm_theo = 0.0
            for k in range(eval_len):
                o_k = obs_capped[k]
                t_k = i0 * theo_arr[k]
                dot += o_k * t_k
                norm_obs += o_k * o_k
                norm_theo += t_k * t_k

            if norm_obs <= 0.0 or norm_theo <= 0.0:
                continue
            cos_val = dot / math.sqrt(norm_obs * norm_theo)
            if cos_val < min_cosine:
                continue

            rank_score = cos_val * (1.0 + 0.05 * float(n_matched) + 0.015 * float(z))
            if rank_score > best_rank_score:
                best_rank_score = rank_score
                best_z = z
                best_cos = cos_val
                best_matched = n_matched
                for k in range(4):
                    best_indices[k] = iso_indices[k]
                    best_theo[k] = theo_arr[k]

        if best_z > 0 and best_matched >= min_peaks_in_env:
            # Subtract theoretical envelope contribution so overlapping heavier
            # peptides sitting on M+1/M+2 remain intact for subsequent iterations.
            sum_env = 0.0
            for k in range(4):
                idx_k = best_indices[k]
                if idx_k >= 0:
                    contrib = i0 * best_theo[k]
                    actual = work[idx_k]
                    used = actual if actual < contrib else contrib
                    sum_env += used
                    if k == 0 or actual <= contrib * 1.35:
                        work[idx_k] = 0.0
                    else:
                        rem = actual - contrib
                        work[idx_k] = rem if rem > noise_floor else 0.0

            out_mz[out_count] = mz0
            out_int[out_count] = np.float32(sum_env)
            out_z[out_count] = np.int8(best_z)
            out_cos[out_count] = np.float32(best_cos)
            out_count += 1

    return (
        out_mz[:out_count],
        out_int[:out_count],
        out_z[:out_count],
        out_cos[:out_count],
    )


@numba.njit(cache=True)
def _precompute_all_ms1_envelopes(
    ms1_indices: np.ndarray,
    peak_offsets: np.ndarray,
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    ppm_tol: float,
    min_charge: int,
    max_charge: int,
    min_cosine: float,
    min_peaks_in_env: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """De-isotope every MS1 scan once and pack results into a CSR table."""
    n_ms1 = ms1_indices.shape[0]
    counts = np.empty(n_ms1, dtype=np.int64)

    # First estimate upper bound or collect into flat preallocated buffers.
    # Upper bound on envelopes per MS1 scan is <= number of MS1 peaks / 2.
    total_ms1_peaks = 0
    for m in range(n_ms1):
        s = ms1_indices[m]
        total_ms1_peaks += peak_offsets[s + 1] - peak_offsets[s]

    cap = max(16, total_ms1_peaks // 2 + 16)
    buf_mz = np.empty(cap, dtype=np.float64)
    buf_int = np.empty(cap, dtype=np.float32)
    buf_z = np.empty(cap, dtype=np.int8)
    buf_cos = np.empty(cap, dtype=np.float32)
    cursor = 0

    for m in range(n_ms1):
        s = ms1_indices[m]
        p_start = peak_offsets[s]
        p_stop = peak_offsets[s + 1]
        emz, eint, ez, ecos = deisotope_ms1_scan(
            peak_mz[p_start:p_stop],
            peak_intensity[p_start:p_stop],
            ppm_tol,
            min_charge,
            max_charge,
            min_cosine,
            min_peaks_in_env,
        )
        k = emz.shape[0]
        counts[m] = k
        if k > 0:
            buf_mz[cursor : cursor + k] = emz
            buf_int[cursor : cursor + k] = eint
            buf_z[cursor : cursor + k] = ez
            buf_cos[cursor : cursor + k] = ecos
            cursor += k

    env_offsets = np.empty(n_ms1 + 1, dtype=np.int64)
    env_offsets[0] = 0
    for m in range(n_ms1):
        env_offsets[m + 1] = env_offsets[m] + counts[m]

    return (
        env_offsets,
        buf_mz[:cursor].copy(),
        buf_int[:cursor].copy(),
        buf_z[:cursor].copy(),
        buf_cos[:cursor].copy(),
    )


@numba.njit(cache=True)
def _compute_ms1_local_apex_rts(
    ms1_rts: np.ndarray,
    env_offsets: np.ndarray,
    env_mz: np.ndarray,
    env_int: np.ndarray,
    env_z: np.ndarray,
    ppm_tol: float,
    half_window_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Find local chromatographic apex RT and MS1 scan hit count per MS1 envelope."""
    n_ms1 = ms1_rts.shape[0]
    n_env = env_mz.shape[0]
    apex_rts = np.empty(n_env, dtype=np.float64)
    trace_hits = np.ones(n_env, dtype=np.int16)
    if n_ms1 == 0 or n_env == 0:
        return apex_rts, trace_hits

    for m in range(n_ms1):
        rt_m = ms1_rts[m]
        lo_m = m
        while lo_m > 0 and (rt_m - ms1_rts[lo_m - 1]) <= half_window_s:
            lo_m -= 1
        hi_m = m
        while hi_m + 1 < n_ms1 and (ms1_rts[hi_m + 1] - rt_m) <= half_window_s:
            hi_m += 1

        e_start = env_offsets[m]
        e_stop = env_offsets[m + 1]
        for e in range(e_start, e_stop):
            mze = env_mz[e]
            ze = env_z[e]
            tol_da = max(mze * ppm_tol * 1.6 * 1e-6, 0.004)

            best_int = float(env_int[e])
            best_rt = rt_m
            hits = 1

            for m2 in range(lo_m, hi_m + 1):
                if m2 == m:
                    continue
                s2 = env_offsets[m2]
                t2 = env_offsets[m2 + 1]
                if s2 >= t2:
                    continue
                sub = env_mz[s2:t2]
                idx = int(np.searchsorted(sub, mze - tol_da, side="left"))
                matched_scan = False
                while s2 + idx < t2 and env_mz[s2 + idx] <= mze + tol_da:
                    abs2 = s2 + idx
                    if env_z[abs2] == ze:
                        matched_scan = True
                        v2 = float(env_int[abs2])
                        if v2 > best_int:
                            best_int = v2
                            best_rt = ms1_rts[m2]
                    idx += 1
                if matched_scan:
                    hits += 1

            apex_rts[e] = best_rt
            trace_hits[e] = np.int16(min(hits, 30000))

    return apex_rts, trace_hits


@numba.njit(cache=True)
def _build_same_window_links(
    ms_levels: np.ndarray,
    iso_lower: np.ndarray,
    iso_upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Link each MS2 scan to the previous and next MS2 scan of the same DIA window."""
    n_scans = ms_levels.shape[0]
    prev_link = np.full(n_scans, -1, dtype=np.int64)
    next_link = np.full(n_scans, -1, dtype=np.int64)

    # Quantize window center to 0.1 Da bins (0..30000 -> covers up to 3000 m/z).
    max_bin = 30000
    last_seen = np.full(max_bin, -1, dtype=np.int64)
    deltas = np.empty(n_scans, dtype=np.float64)
    n_deltas = 0

    for s in range(n_scans):
        if ms_levels[s] != 2 or iso_lower[s] <= 0.0:
            continue
        center = 0.5 * (iso_lower[s] + iso_upper[s])
        b = int(round(center * 10.0))
        if 0 <= b < max_bin:
            prev_s = last_seen[b]
            if prev_s >= 0:
                prev_link[s] = prev_s
                next_link[prev_s] = s
                deltas[n_deltas] = float(s - prev_s)
                n_deltas += 1
            last_seen[b] = s

    med_step_scans = 300.0
    if n_deltas > 0:
        med_step_scans = float(np.median(deltas[:n_deltas]))
    return prev_link, next_link, med_step_scans


@numba.njit(cache=True)
def clean_and_deisotope_ms2(
    mzs: np.ndarray,
    intensities: np.ndarray,
    low_iso_mz: float,
    high_iso_mz: float,
    strip_window: bool,
    deisotope_mode: int,
    ms2_ppm: float,
    max_frag_charge: int,
    top_n_per_100da: int,
    max_peaks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean, optionally de-isotope/de-charge, and dynamic-window filter an MS2 scan.

    Args:
        mzs: Sorted ascending MS2 centroided m/z values.
        intensities: Positive MS2 peak intensities.
        low_iso_mz: Lower bound of the DIA isolation window.
        high_iso_mz: Upper bound of the DIA isolation window.
        strip_window: Whether to remove residual unfragmented peaks in the window.
        deisotope_mode: 0 = off, 1 = keep_mz (strip 13C M+1/M+2, keep M0 m/z),
            2 = decharge_mh (convert z >= 2 envelopes to MH+ m/z).
        ms2_ppm: Fragment mass tolerance in ppm.
        max_frag_charge: Highest fragment charge tested during MS2 de-isotoping.
        top_n_per_100da: Maximum peaks retained per 100 Da m/z bin.
        max_peaks: Global cap on retained peaks per MS2 scan.

    Returns:
        Tuple `(out_mz, out_int, out_charge)` sorted ascending by `out_mz`.
    """
    n_in = mzs.shape[0]
    if n_in == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int8),
        )

    # Step 1: Optionally strip residual unfragmented precursor peaks in window.
    filt_mz = np.empty(n_in, dtype=np.float64)
    filt_int = np.empty(n_in, dtype=np.float64)
    n = 0
    strip_lo = low_iso_mz - 0.15
    strip_hi = high_iso_mz + 1.25
    for i in range(n_in):
        mz_i = mzs[i]
        if strip_window and low_iso_mz > 0.0 and strip_lo <= mz_i <= strip_hi:
            continue
        if intensities[i] > 0.0:
            filt_mz[n] = mz_i
            filt_int[n] = float(intensities[i])
            n += 1

    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int8),
        )

    filt_mz = filt_mz[:n]
    filt_int = filt_int[:n]

    # Step 2: Optional 13C fragment de-isotoping.
    deiso_mz = np.empty(n, dtype=np.float64)
    deiso_int = np.empty(n, dtype=np.float32)
    deiso_z = np.empty(n, dtype=np.int8)
    n_deiso = 0

    if deisotope_mode == 0:
        for i in range(n):
            deiso_mz[i] = filt_mz[i]
            deiso_int[i] = np.float32(filt_int[i])
            deiso_z[i] = np.int8(0)
        n_deiso = n
    else:
        work = filt_int.copy()
        for i in range(n):
            i0 = work[i]
            if i0 <= 0.0:
                continue
            mz0 = filt_mz[i]
            tol_da = max(mz0 * ms2_ppm * 1e-6, 0.002)

            matched_z = 0
            sum_int = i0
            max_z_try = min(max_frag_charge, 3)

            for z in range(max_z_try, 0, -1):
                step = C13_C12_DELTA / float(z)
                idx1 = _find_peak_in_window(filt_mz, work, mz0 + step, tol_da)
                if idx1 < 0:
                    continue
                i1 = work[idx1]
                frag_mass = float(z) * (mz0 - PROTON_MASS)
                if frag_mass < 70.0:
                    continue
                _, r1, r2, _ = _averagine_ratios(frag_mass)
                # Accept 13C M+1 when intensity ratio is physically plausible for
                # a single fragment envelope (avoid merging unrelated adjacent ions).
                if i1 < 0.25 * i0 * r1 or i1 > 2.2 * i0 * max(r1, 0.15):
                    continue

                matched_z = z
                contrib1 = min(i1, i0 * r1 * 1.4)
                sum_int += contrib1
                rem1 = i1 - i0 * r1 * 1.25
                work[idx1] = rem1 if rem1 > 0.05 * i1 else 0.0

                idx2 = _find_peak_in_window(
                    filt_mz, work, mz0 + 2.0 * step, tol_da * 1.2
                )
                if idx2 >= 0 and work[idx2] <= 2.5 * i0 * max(r2, 0.05):
                    contrib2 = min(work[idx2], i0 * r2 * 1.5)
                    sum_int += contrib2
                    rem2 = work[idx2] - i0 * r2 * 1.3
                    work[idx2] = rem2 if rem2 > 0.05 * work[idx2] else 0.0
                break

            if deisotope_mode == 2 and matched_z >= 2:
                out_m = float(matched_z) * mz0 - float(matched_z - 1) * PROTON_MASS
                out_c = np.int8(1)
            else:
                out_m = mz0
                out_c = np.int8(matched_z)

            deiso_mz[n_deiso] = out_m
            deiso_int[n_deiso] = np.float32(sum_int)
            deiso_z[n_deiso] = out_c
            n_deiso += 1

        deiso_mz = deiso_mz[:n_deiso]
        deiso_int = deiso_int[:n_deiso]
        deiso_z = deiso_z[:n_deiso]

        if deisotope_mode == 2 and n_deiso > 1:
            order = np.argsort(deiso_mz)
            deiso_mz = deiso_mz[order]
            deiso_int = deiso_int[order]
            deiso_z = deiso_z[order]

    # Step 3: Windowed top-N per 100 Da bin, then global max_peaks cap.
    if n_deiso <= top_n_per_100da and n_deiso <= max_peaks:
        return deiso_mz[:n_deiso], deiso_int[:n_deiso], deiso_z[:n_deiso]

    keep_mask = np.zeros(n_deiso, dtype=np.bool_)
    bin_start = 0
    while bin_start < n_deiso:
        bin_upper = math.floor(deiso_mz[bin_start] / 100.0 + 1.0) * 100.0
        bin_end = bin_start + 1
        while bin_end < n_deiso and deiso_mz[bin_end] < bin_upper:
            bin_end += 1

        bin_len = bin_end - bin_start
        if bin_len <= top_n_per_100da:
            keep_mask[bin_start:bin_end] = True
        else:
            sub_order = np.argsort(deiso_int[bin_start:bin_end])
            for j in range(bin_len - top_n_per_100da, bin_len):
                keep_mask[bin_start + sub_order[j]] = True
        bin_start = bin_end

    kept_count = 0
    for i in range(n_deiso):
        if keep_mask[i]:
            kept_count += 1

    kmz = np.empty(kept_count, dtype=np.float64)
    kint = np.empty(kept_count, dtype=np.float32)
    kz = np.empty(kept_count, dtype=np.int8)
    pos = 0
    for i in range(n_deiso):
        if keep_mask[i]:
            kmz[pos] = deiso_mz[i]
            kint[pos] = deiso_int[i]
            kz[pos] = deiso_z[i]
            pos += 1

    if kept_count > max_peaks:
        top_order = np.argsort(kint)[kept_count - max_peaks :]
        top_sorted = np.sort(top_order)
        kmz = kmz[top_sorted]
        kint = kint[top_sorted]
        kz = kz[top_sorted]

    return kmz, kint, kz


@numba.njit(cache=True)
def detect_complementary_by_precursors(
    frag_mz: np.ndarray,
    frag_int: np.ndarray,
    frag_z: np.ndarray,
    low_mz: float,
    high_mz: float,
    min_charge: int,
    max_charge: int,
    ms2_ppm: float,
    min_pairs: int,
    top_k_peaks: int,
    max_candidates: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Infer missing precursors directly from complementary b+/y+ fragment pairs.

    For any singly protonated complementary fragment pair `(b_k+, y_{n-k}+)` of a
    precursor with charge `z` inside `[low_mz, high_mz]`:
        `MH+ = b_k+ + y_{n-k}+ - PROTON_MASS`
    must fall inside `[z * low_mz - (z - 1) * H+, z * high_mz - (z - 1) * H+]`.
    On 2-4 Th Astral DIA windows this band is only 4-12 Da wide, allowing fast
    disjoint-pair voting with minimal random background collisions.

    Returns:
        Tuple `(cand_mz, cand_int, cand_charge, cand_score)`.
    """
    n_frag = frag_mz.shape[0]
    if n_frag < min_pairs * 2:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float64),
        )

    # Select up to top_k_peaks putative 1+ (or unannotated) fragments, sorted by m/z.
    eligible = np.empty(n_frag, dtype=np.int64)
    n_elig = 0
    for i in range(n_frag):
        if frag_z[i] <= 1:
            eligible[n_elig] = i
            n_elig += 1

    if n_elig < min_pairs * 2:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float64),
        )

    eligible = eligible[:n_elig]
    if n_elig > top_k_peaks:
        elig_ints = np.empty(n_elig, dtype=np.float32)
        for i in range(n_elig):
            elig_ints[i] = frag_int[eligible[i]]
        keep_sub = np.sort(np.argsort(elig_ints)[n_elig - top_k_peaks :])
        eligible = eligible[keep_sub]
        n_elig = top_k_peaks

    sub_mz = np.empty(n_elig, dtype=np.float64)
    sub_int = np.empty(n_elig, dtype=np.float64)
    for i in range(n_elig):
        idx = eligible[i]
        sub_mz[i] = frag_mz[idx]
        sub_int[i] = float(frag_int[idx])

    max_z = min(max_charge, 4)
    max_possible = max(16, max_candidates * 4)
    out_mz = np.empty(max_possible, dtype=np.float64)
    out_int = np.empty(max_possible, dtype=np.float32)
    out_z = np.empty(max_possible, dtype=np.int8)
    out_score = np.empty(max_possible, dtype=np.float64)
    out_count = 0

    max_pairs = (n_elig * (n_elig - 1)) // 2
    pair_mh = np.empty(max_pairs, dtype=np.float64)
    pair_w = np.empty(max_pairs, dtype=np.float64)
    pair_a = np.empty(max_pairs, dtype=np.int32)
    pair_b = np.empty(max_pairs, dtype=np.int32)
    used_peaks = np.zeros(n_elig, dtype=np.bool_)

    for z in range(min_charge, max_z + 1):
        zf = float(z)
        mh_min = zf * low_mz - (zf - 1.0) * PROTON_MASS
        mh_max = zf * high_mz - (zf - 1.0) * PROTON_MASS
        if mh_max <= mh_min or mh_max < 350.0:
            continue

        n_pairs = 0
        for a in range(n_elig - 1):
            mz_a = sub_mz[a]
            # Require complementary partner b > a in valid m/z range.
            target_lo = mh_min + PROTON_MASS - mz_a
            target_hi = mh_max + PROTON_MASS - mz_a
            if target_hi <= mz_a:
                continue
            b_start = max(a + 1, int(np.searchsorted(sub_mz, target_lo, side="left")))
            for b in range(b_start, n_elig):
                mz_b = sub_mz[b]
                if mz_b > target_hi:
                    break
                # Avoid trivial water/ammonia neutral-loss near-symmetric artifacts.
                if abs(mz_b - mz_a) < 19.0:
                    continue
                mh_val = mz_a + mz_b - PROTON_MASS
                pair_mh[n_pairs] = mh_val
                pair_w[n_pairs] = sub_int[a] + sub_int[b]
                pair_a[n_pairs] = np.int32(a)
                pair_b[n_pairs] = np.int32(b)
                n_pairs += 1

        if n_pairs < min_pairs:
            continue

        order = np.argsort(pair_mh[:n_pairs])
        s_mh = pair_mh[:n_pairs][order]
        s_w = pair_w[:n_pairs][order]
        s_a = pair_a[:n_pairs][order]
        s_b = pair_b[:n_pairs][order]

        # Sliding window cluster search with disjoint-peak enforcement.
        idx = 0
        while idx < n_pairs:
            center_mh = s_mh[idx]
            tol_mh = max(center_mh * ms2_ppm * 1e-6 * 1.4, 0.008)
            end = idx + 1
            while end < n_pairs and (s_mh[end] - center_mh) <= 2.0 * tol_mh:
                end += 1

            if (end - idx) >= min_pairs:
                used_peaks[:] = False
                disjoint = 0
                w_sum = 0.0
                mh_weighted = 0.0
                for k in range(idx, end):
                    pa = s_a[k]
                    pb = s_b[k]
                    if not used_peaks[pa] and not used_peaks[pb]:
                        used_peaks[pa] = True
                        used_peaks[pb] = True
                        disjoint += 1
                        wk = s_w[k]
                        w_sum += wk
                        mh_weighted += s_mh[k] * wk

                if disjoint >= min_pairs and w_sum > 0.0:
                    mean_mh = mh_weighted / w_sum
                    prec_mz = (mean_mh + (zf - 1.0) * PROTON_MASS) / zf
                    if low_mz <= prec_mz <= high_mz and out_count < max_possible:
                        out_mz[out_count] = prec_mz
                        out_int[out_count] = np.float32(w_sum)
                        out_z[out_count] = np.int8(z)
                        # Stage 2b candidates rank below confirmed MS1 envelopes
                        # unless strongly supported by many disjoint b/y pairs.
                        out_score[out_count] = (
                            0.45 * math.log1p(w_sum) * (1.0 + 0.25 * float(disjoint))
                        )
                        out_count += 1
                        idx = end
                        continue
            idx += 1

    if out_count <= max_candidates:
        return (
            out_mz[:out_count],
            out_int[:out_count],
            out_z[:out_count],
            out_score[:out_count],
        )

    top_idx = np.argsort(out_score[:out_count])[out_count - max_candidates :]
    return (
        out_mz[top_idx],
        out_int[top_idx],
        out_z[top_idx],
        out_score[top_idx],
    )


@numba.njit(cache=True)
def _is_duplicate_or_isotope_alias(
    cand_mz: float,
    cand_z: int,
    existing_mz: np.ndarray,
    existing_z: np.ndarray,
    n_existing: int,
    ppm_tol: float,
    check_1da_alias: bool,
) -> int:
    """Return index of matching existing candidate (or -1 if distinct)."""
    # Merge same-charge precursors within Mascot's effective precursor tolerance
    # (~15 ppm minimum) so residual sidebands never create duplicate queries.
    eff_ppm = max(ppm_tol * 1.8, 15.0)
    tol_da = max(cand_mz * eff_ppm * 1e-6, 0.006)
    step = C13_C12_DELTA / float(cand_z)
    for j in range(n_existing):
        if existing_z[j] != cand_z:
            continue
        diff = abs(existing_mz[j] - cand_mz)
        if diff <= tol_da:
            return j
        if check_1da_alias and abs(diff - step) <= tol_da * 1.2:
            return j
    return -1


@numba.njit(cache=True)
def _process_all_ms2_numba(
    ms_levels: np.ndarray,
    rt_seconds: np.ndarray,
    iso_lower: np.ndarray,
    iso_upper: np.ndarray,
    peak_offsets: np.ndarray,
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    ms1_indices: np.ndarray,
    ms1_env_offsets: np.ndarray,
    ms1_env_mz: np.ndarray,
    ms1_env_int: np.ndarray,
    ms1_env_z: np.ndarray,
    ms1_env_cos: np.ndarray,
    ms1_env_apex_rt: np.ndarray,
    ms1_env_trace_hits: np.ndarray,
    prev_win_scan: np.ndarray,
    next_win_scan: np.ndarray,
    max_apex_dt_s: float,
    ms1_ppm: float,
    ms2_ppm: float,
    min_charge: int,
    max_charge: int,
    flanking_cycles: int,
    edge_margin_da: float,
    min_cosine: float,
    min_env_peaks: int,
    max_prec_per_scan: int,
    enable_stage2_unfrag: bool,
    enable_stage2_comp: bool,
    max_comp_window_da: float,
    min_comp_pairs: int,
    comp_top_peaks: int,
    deisotope_mode: int,
    strip_window_ms2: bool,
    top_n_per_100da: int,
    max_ms2_peaks: int,
    min_ms2_peaks: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
]:
    """Compiled end-to-end two-stage DIA MS2 processing loop across an entire run."""
    n_scans = ms_levels.shape[0]
    n_ms1 = ms1_indices.shape[0]

    ms2_indices = np.empty(n_scans, dtype=np.int64)
    n_ms2_total = 0
    for s in range(n_scans):
        if ms_levels[s] == 2:
            ms2_indices[n_ms2_total] = s
            n_ms2_total += 1
    ms2_indices = ms2_indices[:n_ms2_total]

    written_scans = np.empty(n_ms2_total, dtype=np.int64)
    prec_counts = np.empty(n_ms2_total, dtype=np.int64)
    frag_counts = np.empty(n_ms2_total, dtype=np.int64)

    prec_cap = max(32, n_ms2_total * max_prec_per_scan)
    all_prec_mz = np.empty(prec_cap, dtype=np.float64)
    all_prec_int = np.empty(prec_cap, dtype=np.float32)
    all_prec_z = np.empty(prec_cap, dtype=np.int8)
    all_prec_src = np.empty(prec_cap, dtype=np.int8)
    prec_cursor = 0

    frag_cap = max(64, min(peak_mz.shape[0] + 64, n_ms2_total * max_ms2_peaks + 64))
    all_frag_mz = np.empty(frag_cap, dtype=np.float64)
    all_frag_int = np.empty(frag_cap, dtype=np.float32)
    all_frag_z = np.empty(frag_cap, dtype=np.int8)
    frag_cursor = 0

    # Per-scan scratch candidate buffers.
    cand_cap = 128
    c_mz_wsum = np.empty(cand_cap, dtype=np.float64)
    c_int_sum = np.empty(cand_cap, dtype=np.float64)
    c_int_max = np.empty(cand_cap, dtype=np.float64)
    c_mz = np.empty(cand_cap, dtype=np.float64)
    c_z = np.empty(cand_cap, dtype=np.int8)
    c_cos = np.empty(cand_cap, dtype=np.float64)
    c_hits = np.empty(cand_cap, dtype=np.int32)
    c_src = np.empty(cand_cap, dtype=np.int8)
    c_score = np.empty(cand_cap, dtype=np.float64)
    c_apex_rt = np.empty(cand_cap, dtype=np.float64)
    pruned_mz = np.empty(cand_cap, dtype=np.float64)
    pruned_z = np.empty(cand_cap, dtype=np.int8)
    require_multi_ms1 = max_apex_dt_s > 0.0 and n_ms1 >= 12

    n_written = 0
    skipped_few_peaks = 0
    skipped_no_prec = 0

    for idx_m2 in range(n_ms2_total):
        s = ms2_indices[idx_m2]
        lo_win = iso_lower[s]
        hi_win = iso_upper[s]
        if lo_win <= 0.0 or hi_win <= lo_win:
            skipped_no_prec += 1
            continue

        p_start = peak_offsets[s]
        p_stop = peak_offsets[s + 1]
        if (p_stop - p_start) < min_ms2_peaks:
            skipped_few_peaks += 1
            continue

        raw_m2_mz = peak_mz[p_start:p_stop]
        raw_m2_int = peak_intensity[p_start:p_stop]

        # Clean & de-isotope MS2 spectrum first so empty/noisy scans exit early.
        fmz, fint, fz = clean_and_deisotope_ms2(
            raw_m2_mz,
            raw_m2_int,
            lo_win,
            hi_win,
            strip_window_ms2,
            deisotope_mode,
            ms2_ppm,
            max_charge,
            top_n_per_100da,
            max_ms2_peaks,
        )
        if fmz.shape[0] < min_ms2_peaks:
            skipped_few_peaks += 1
            continue

        query_lo = lo_win - edge_margin_da
        query_hi = hi_win + edge_margin_da
        n_cand = 0
        n_pruned = 0

        # Stage 1: Collect & merge monoisotopic envelopes from flanking MS1 scans.
        if n_ms1 > 0:
            right_m1 = int(np.searchsorted(ms1_indices, s, side="left"))
            m_start = max(0, right_m1 - flanking_cycles)
            m_stop = min(n_ms1, right_m1 + flanking_cycles)

            for m in range(m_start, m_stop):
                e_start = ms1_env_offsets[m]
                e_stop = ms1_env_offsets[m + 1]
                if e_start >= e_stop:
                    continue
                sub_emz = ms1_env_mz[e_start:e_stop]
                idx_l = int(np.searchsorted(sub_emz, query_lo, side="left"))
                idx_r = int(np.searchsorted(sub_emz, query_hi, side="right"))

                for rel in range(idx_l, idx_r):
                    abs_e = e_start + rel
                    emz_val = ms1_env_mz[abs_e]
                    eint_val = float(ms1_env_int[abs_e])
                    ez_val = int(ms1_env_z[abs_e])
                    ecos_val = float(ms1_env_cos[abs_e])
                    eapex_rt = ms1_env_apex_rt[abs_e]
                    ehits = int(ms1_env_trace_hits[abs_e])

                    if require_multi_ms1 and ehits < 2 and ecos_val < 0.965:
                        if n_pruned < cand_cap:
                            pruned_mz[n_pruned] = emz_val
                            pruned_z[n_pruned] = np.int8(ez_val)
                            n_pruned += 1
                        continue

                    if (
                        max_apex_dt_s > 0.0
                        and abs(rt_seconds[s] - eapex_rt) > max_apex_dt_s
                    ):
                        if n_pruned < cand_cap:
                            pruned_mz[n_pruned] = emz_val
                            pruned_z[n_pruned] = np.int8(ez_val)
                            n_pruned += 1
                        continue

                    match_j = _is_duplicate_or_isotope_alias(
                        emz_val,
                        ez_val,
                        c_mz,
                        c_z,
                        n_cand,
                        ms1_ppm,
                        False,
                    )
                    if match_j >= 0:
                        c_mz_wsum[match_j] += emz_val * eint_val
                        c_int_sum[match_j] += eint_val
                        if eint_val > c_int_max[match_j]:
                            c_int_max[match_j] = eint_val
                            c_apex_rt[match_j] = eapex_rt
                        if ecos_val > c_cos[match_j]:
                            c_cos[match_j] = ecos_val
                        c_mz[match_j] = c_mz_wsum[match_j] / c_int_sum[match_j]
                        c_hits[match_j] += 1
                    elif n_cand < cand_cap:
                        c_mz_wsum[n_cand] = emz_val * eint_val
                        c_int_sum[n_cand] = eint_val
                        c_int_max[n_cand] = eint_val
                        c_mz[n_cand] = emz_val
                        c_z[n_cand] = np.int8(ez_val)
                        c_cos[n_cand] = ecos_val
                        c_hits[n_cand] = 1
                        c_src[n_cand] = SOURCE_MS1
                        c_apex_rt[n_cand] = eapex_rt
                        n_cand += 1

        for j in range(n_cand):
            persistence = 1.0 + 0.35 * float(c_hits[j] - 1)
            c_score[j] = math.log1p(c_int_max[j]) * c_cos[j] * persistence

        # Stage 2a: Residual unfragmented precursor isotope envelopes inside MS2 window.
        if enable_stage2_unfrag and n_cand < max_prec_per_scan and n_cand < cand_cap:
            ms2_max_int = 0.0
            for k_i in range(raw_m2_int.shape[0]):
                if float(raw_m2_int[k_i]) > ms2_max_int:
                    ms2_max_int = float(raw_m2_int[k_i])
            min_unfrag_int = ms2_max_int * 0.02

            w_l = int(np.searchsorted(raw_m2_mz, query_lo - 0.1, side="left"))
            w_r = int(np.searchsorted(raw_m2_mz, query_hi + 1.6, side="right"))
            if (w_r - w_l) >= min_env_peaks:
                u_mz, u_int, u_z, u_cos = deisotope_ms1_scan(
                    raw_m2_mz[w_l:w_r],
                    raw_m2_int[w_l:w_r],
                    ms2_ppm,
                    min_charge,
                    max_charge,
                    max(min_cosine, 0.90),
                    min_env_peaks,
                    2.2,
                    0.02,
                )
                for u in range(u_mz.shape[0]):
                    umz_val = u_mz[u]
                    uint_val = float(u_int[u])
                    if (
                        umz_val < query_lo
                        or umz_val > query_hi
                        or uint_val < min_unfrag_int
                    ):
                        continue
                    uz_val = int(u_z[u])
                    ucos_val = float(u_cos[u])

                    # Do not re-add an off-apex tail precursor already pruned by MS1.
                    if (
                        n_pruned > 0
                        and _is_duplicate_or_isotope_alias(
                            umz_val,
                            uz_val,
                            pruned_mz,
                            pruned_z,
                            n_pruned,
                            ms2_ppm,
                            True,
                        )
                        >= 0
                    ):
                        continue

                    # When apex gating is active, also require Stage 2a unfragmented
                    # precursor to be a local MS2 intensity apex across adjacent cycles
                    # of the same DIA window.
                    if max_apex_dt_s > 0.0:
                        tol_u = max(umz_val * ms2_ppm * 1.5 * 1e-6, 0.005)
                        is_ms2_apex = True
                        prev_s = prev_win_scan[s]
                        if prev_s >= 0:
                            ps0 = peak_offsets[prev_s]
                            ps1 = peak_offsets[prev_s + 1]
                            p_idx = _find_peak_in_window(
                                peak_mz[ps0:ps1],
                                peak_intensity[ps0:ps1].astype(np.float64),
                                umz_val,
                                tol_u,
                            )
                            if (
                                p_idx >= 0
                                and float(peak_intensity[ps0 + p_idx]) > uint_val * 1.05
                            ):
                                is_ms2_apex = False
                        next_s = next_win_scan[s]
                        if is_ms2_apex and next_s >= 0:
                            ns0 = peak_offsets[next_s]
                            ns1 = peak_offsets[next_s + 1]
                            n_idx = _find_peak_in_window(
                                peak_mz[ns0:ns1],
                                peak_intensity[ns0:ns1].astype(np.float64),
                                umz_val,
                                tol_u,
                            )
                            if (
                                n_idx >= 0
                                and float(peak_intensity[ns0 + n_idx]) > uint_val * 1.05
                            ):
                                is_ms2_apex = False
                        if not is_ms2_apex:
                            continue

                    match_j = _is_duplicate_or_isotope_alias(
                        umz_val,
                        uz_val,
                        c_mz,
                        c_z,
                        n_cand,
                        ms2_ppm,
                        True,
                    )
                    if match_j >= 0:
                        c_score[match_j] *= 1.15
                    elif n_cand < cand_cap:
                        c_mz[n_cand] = umz_val
                        c_int_max[n_cand] = uint_val
                        c_z[n_cand] = np.int8(uz_val)
                        c_cos[n_cand] = ucos_val
                        c_hits[n_cand] = 1
                        c_src[n_cand] = SOURCE_MS2_UNFRAG
                        c_score[n_cand] = 0.80 * math.log1p(uint_val) * ucos_val
                        n_cand += 1

        # Stage 2b: Complementary b+/y+ pair MH+ voting on narrow windows.
        # When apex gating is active, only run Stage 2b on local 3-cycle MS2 TIC apexes.
        allow_stage2_comp = enable_stage2_comp
        if allow_stage2_comp and max_apex_dt_s > 0.0:
            cur_tic = 0.0
            for fi in range(fint.shape[0]):
                cur_tic += float(fint[fi])
            prev_s = prev_win_scan[s]
            if prev_s >= 0:
                p_tic = 0.0
                for pi in range(peak_offsets[prev_s], peak_offsets[prev_s + 1]):
                    p_tic += float(peak_intensity[pi])
                if p_tic > cur_tic * 1.15:
                    allow_stage2_comp = False
            next_s = next_win_scan[s]
            if allow_stage2_comp and next_s >= 0:
                n_tic = 0.0
                for ni in range(peak_offsets[next_s], peak_offsets[next_s + 1]):
                    n_tic += float(peak_intensity[ni])
                if n_tic > cur_tic * 1.15:
                    allow_stage2_comp = False

        win_width = hi_win - lo_win
        if (
            allow_stage2_comp
            and win_width <= max_comp_window_da
            and n_cand < max_prec_per_scan
            and n_cand < cand_cap
        ):
            slots_left = max_prec_per_scan - n_cand
            bmz, bint, bz, bscore = detect_complementary_by_precursors(
                fmz,
                fint,
                fz,
                query_lo,
                query_hi,
                min_charge,
                max_charge,
                ms2_ppm,
                min_comp_pairs,
                comp_top_peaks,
                slots_left,
            )
            for b in range(bmz.shape[0]):
                bmz_val = bmz[b]
                bz_val = int(bz[b])
                if (
                    n_pruned > 0
                    and _is_duplicate_or_isotope_alias(
                        bmz_val,
                        bz_val,
                        pruned_mz,
                        pruned_z,
                        n_pruned,
                        ms2_ppm * 1.5,
                        True,
                    )
                    >= 0
                ):
                    continue
                match_j = _is_duplicate_or_isotope_alias(
                    bmz_val,
                    bz_val,
                    c_mz,
                    c_z,
                    n_cand,
                    ms2_ppm * 1.5,
                    True,
                )
                if match_j >= 0:
                    c_score[match_j] *= 1.10
                elif n_cand < cand_cap:
                    c_mz[n_cand] = bmz_val
                    c_int_max[n_cand] = float(bint[b])
                    c_z[n_cand] = np.int8(bz_val)
                    c_src[n_cand] = SOURCE_MS2_COMP
                    c_score[n_cand] = bscore[b]
                    n_cand += 1

        if n_cand == 0:
            skipped_no_prec += 1
            continue

        # Select top `max_prec_per_scan` candidates by score, then order by m/z.
        if n_cand > max_prec_per_scan:
            sel = np.argsort(c_score[:n_cand])[n_cand - max_prec_per_scan :]
        else:
            sel = np.arange(n_cand)

        sel_mzs = c_mz[sel]
        mz_order = np.argsort(sel_mzs)
        sel = sel[mz_order]
        k_prec = sel.shape[0]
        k_frag = fmz.shape[0]

        # Grow output buffers dynamically if needed.
        if prec_cursor + k_prec > all_prec_mz.shape[0]:
            new_cap = max(all_prec_mz.shape[0] * 2, prec_cursor + k_prec + 1024)
            tmp_mz = np.empty(new_cap, dtype=np.float64)
            tmp_int = np.empty(new_cap, dtype=np.float32)
            tmp_z = np.empty(new_cap, dtype=np.int8)
            tmp_src = np.empty(new_cap, dtype=np.int8)
            tmp_mz[:prec_cursor] = all_prec_mz[:prec_cursor]
            tmp_int[:prec_cursor] = all_prec_int[:prec_cursor]
            tmp_z[:prec_cursor] = all_prec_z[:prec_cursor]
            tmp_src[:prec_cursor] = all_prec_src[:prec_cursor]
            all_prec_mz = tmp_mz
            all_prec_int = tmp_int
            all_prec_z = tmp_z
            all_prec_src = tmp_src

        if frag_cursor + k_frag > all_frag_mz.shape[0]:
            new_fcap = max(all_frag_mz.shape[0] * 2, frag_cursor + k_frag + 8192)
            tf_mz = np.empty(new_fcap, dtype=np.float64)
            tf_int = np.empty(new_fcap, dtype=np.float32)
            tf_z = np.empty(new_fcap, dtype=np.int8)
            tf_mz[:frag_cursor] = all_frag_mz[:frag_cursor]
            tf_int[:frag_cursor] = all_frag_int[:frag_cursor]
            tf_z[:frag_cursor] = all_frag_z[:frag_cursor]
            all_frag_mz = tf_mz
            all_frag_int = tf_int
            all_frag_z = tf_z

        for p in range(k_prec):
            j = sel[p]
            all_prec_mz[prec_cursor + p] = c_mz[j]
            all_prec_int[prec_cursor + p] = np.float32(c_int_max[j])
            all_prec_z[prec_cursor + p] = c_z[j]
            all_prec_src[prec_cursor + p] = c_src[j]
        prec_cursor += k_prec

        all_frag_mz[frag_cursor : frag_cursor + k_frag] = fmz
        all_frag_int[frag_cursor : frag_cursor + k_frag] = fint
        all_frag_z[frag_cursor : frag_cursor + k_frag] = fz
        frag_cursor += k_frag

        written_scans[n_written] = s
        prec_counts[n_written] = k_prec
        frag_counts[n_written] = k_frag
        n_written += 1

    prec_offsets = np.empty(n_written + 1, dtype=np.int64)
    frag_offsets = np.empty(n_written + 1, dtype=np.int64)
    prec_offsets[0] = 0
    frag_offsets[0] = 0
    for w in range(n_written):
        prec_offsets[w + 1] = prec_offsets[w] + prec_counts[w]
        frag_offsets[w + 1] = frag_offsets[w] + frag_counts[w]

    return (
        written_scans[:n_written].copy(),
        prec_offsets,
        all_prec_mz[:prec_cursor].copy(),
        all_prec_int[:prec_cursor].copy(),
        all_prec_z[:prec_cursor].copy(),
        all_prec_src[:prec_cursor].copy(),
        frag_offsets,
        all_frag_mz[:frag_cursor].copy(),
        all_frag_int[:frag_cursor].copy(),
        all_frag_z[:frag_cursor].copy(),
        skipped_few_peaks,
        skipped_no_prec,
    )


def process_dia_run(run: MSRun, config: ConversionConfig) -> ProcessedMS2Batch:
    """Execute full two-stage DIA precursor detection and MS2 cleanup on `MSRun`.

    Args:
        run: Centroided DIA acquisition data.
        config: Validated conversion configuration.

    Returns:
        CSR-packed `ProcessedMS2Batch` ready for Mascot 3.2 DIA MGF export.
    """
    ms1_indices = np.flatnonzero(run.ms_levels == 1).astype(np.int64)

    (
        ms1_env_offsets,
        ms1_env_mz,
        ms1_env_int,
        ms1_env_z,
        ms1_env_cos,
    ) = _precompute_all_ms1_envelopes(
        ms1_indices=ms1_indices,
        peak_offsets=run.peak_offsets,
        peak_mz=run.peak_mz,
        peak_intensity=run.peak_intensity,
        ppm_tol=config.ms1_ppm,
        min_charge=config.min_charge,
        max_charge=config.max_charge,
        min_cosine=config.min_isotope_cosine,
        min_peaks_in_env=config.min_ms1_peaks_in_envelope,
    )

    ms1_rts = run.rt_seconds[ms1_indices] if ms1_indices.size > 0 else np.empty(0)
    prev_win_scan, next_win_scan, med_step_scans = _build_same_window_links(
        run.ms_levels,
        run.isolation_lower_mz,
        run.isolation_upper_mz,
    )

    if config.apex_max_cycles > 0 and run.n_scans > 1:
        total_rt_span = max(1.0, float(np.max(run.rt_seconds) - np.min(run.rt_seconds)))
        mean_scan_dt = total_rt_span / float(max(1, run.n_scans - 1))
        cycle_time_s = max(0.30, med_step_scans * mean_scan_dt)
        max_apex_dt_s = (0.60 + 0.50 * float(config.apex_max_cycles - 1)) * cycle_time_s
        ms1_env_apex_rt, ms1_env_trace_hits = _compute_ms1_local_apex_rts(
            ms1_rts=ms1_rts,
            env_offsets=ms1_env_offsets,
            env_mz=ms1_env_mz,
            env_int=ms1_env_int,
            env_z=ms1_env_z,
            ppm_tol=config.ms1_ppm,
            half_window_s=config.apex_window_seconds,
        )
    else:
        max_apex_dt_s = 0.0
        ms1_env_apex_rt = np.zeros(ms1_env_mz.shape[0], dtype=np.float64)
        ms1_env_trace_hits = np.ones(ms1_env_mz.shape[0], dtype=np.int16)

    match config.ms2_deisotope:
        case "off":
            deiso_mode = 0
        case "keep_mz":
            deiso_mode = 1
        case "decharge_mh":
            deiso_mode = 2

    (
        written_scans,
        prec_offsets,
        prec_mz,
        prec_int,
        prec_z,
        prec_src,
        frag_offsets,
        frag_mz,
        frag_int,
        frag_z,
        skipped_few,
        skipped_noprec,
    ) = _process_all_ms2_numba(
        ms_levels=run.ms_levels,
        rt_seconds=run.rt_seconds,
        iso_lower=run.isolation_lower_mz,
        iso_upper=run.isolation_upper_mz,
        peak_offsets=run.peak_offsets,
        peak_mz=run.peak_mz,
        peak_intensity=run.peak_intensity,
        ms1_indices=ms1_indices,
        ms1_env_offsets=ms1_env_offsets,
        ms1_env_mz=ms1_env_mz,
        ms1_env_int=ms1_env_int,
        ms1_env_z=ms1_env_z,
        ms1_env_cos=ms1_env_cos,
        ms1_env_apex_rt=ms1_env_apex_rt,
        ms1_env_trace_hits=ms1_env_trace_hits,
        prev_win_scan=prev_win_scan,
        next_win_scan=next_win_scan,
        max_apex_dt_s=max_apex_dt_s,
        ms1_ppm=config.ms1_ppm,
        ms2_ppm=config.ms2_ppm,
        min_charge=config.min_charge,
        max_charge=config.max_charge,
        flanking_cycles=config.ms1_flanking_cycles,
        edge_margin_da=config.window_edge_margin_da,
        min_cosine=config.min_isotope_cosine,
        min_env_peaks=config.min_ms1_peaks_in_envelope,
        max_prec_per_scan=config.max_precursors_per_scan,
        enable_stage2_unfrag=config.enable_ms2_unfragmented,
        enable_stage2_comp=config.enable_ms2_complementary,
        max_comp_window_da=config.max_complementary_window_da,
        min_comp_pairs=config.min_complementary_pairs,
        comp_top_peaks=config.complementary_top_peaks,
        deisotope_mode=deiso_mode,
        strip_window_ms2=config.strip_isolation_window_ms2,
        top_n_per_100da=config.top_n_per_100da,
        max_ms2_peaks=config.max_ms2_peaks,
        min_ms2_peaks=config.min_ms2_peaks,
    )

    return ProcessedMS2Batch(
        ms2_scan_indices=written_scans,
        prec_offsets=prec_offsets,
        prec_mz=prec_mz,
        prec_intensity=prec_int,
        prec_charge=prec_z,
        prec_source=prec_src,
        frag_offsets=frag_offsets,
        frag_mz=frag_mz,
        frag_intensity=frag_int,
        frag_charge=frag_z,
        n_skipped_few_peaks=int(skipped_few),
        n_skipped_no_precursors=int(skipped_noprec),
    )
