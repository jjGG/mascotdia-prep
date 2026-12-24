"""Numba-accelerated precursor-ion XIC quantification (MS2 b/y and MS1 isotopes)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numba
import numpy as np
from loguru import logger
from pydantic import BaseModel, Field

from mascotdia_prep.deconvolution import C13_C12_DELTA, PROTON_MASS, _averagine_ratios
from mascotdia_prep.mascot_io import MascotPSM
from mascotdia_prep.models import MSRun

QuantSignal = Literal["ms2", "ms1"]
H2O_MASS = 18.010564684

_AA_MONO_MASS: dict[str, float] = {
    "A": 71.03711378,
    "R": 156.10111102,
    "N": 114.04292744,
    "D": 115.02694302,
    "C": 103.00918478,
    "E": 129.04259308,
    "Q": 128.05857750,
    "G": 57.02146372,
    "H": 137.05891186,
    "I": 113.08406396,
    "L": 113.08406396,
    "K": 128.09496300,
    "M": 131.04048490,
    "F": 147.06841390,
    "P": 97.05276384,
    "S": 87.03202840,
    "T": 101.04767846,
    "W": 186.07931294,
    "Y": 163.06332852,
    "V": 99.06841390,
    "U": 150.95363508,
    "O": 237.14772686,
}

_UNIMOD_MONO_MASS: dict[str, float] = {
    "carbamidomethyl": 57.02146372,
    "oxidation": 15.99491462,
    "acetyl": 42.01056468,
    "phospho": 79.96633052,
    "deamidated": 0.98401558,
    "gln->pyro-glu": -17.02654910,
    "glu->pyro-glu": -18.01056468,
    "pyro-carbamidomethyl": 39.99491462,
    "ammonia-loss": -17.02654910,
    "dehydrated": -18.01056468,
    "methyl": 14.01565006,
    "dimethyl": 28.03130012,
    "trimethyl": 42.04695018,
    "gg": 114.04292744,
    "carbamyl": 43.00581366,
    "formyl": 27.99491462,
    "amidated": -0.98401558,
    "propionyl": 56.02621474,
    "succinyl": 100.01604398,
    "tmt6plex": 229.16293200,
    "tmtpro": 304.20714600,
    "itraq4plex": 144.10206300,
    "itraq8plex": 304.20536000,
}


class QuantificationConfig(BaseModel):
    """Configuration for cross-run precursor-ion DIA XIC quantification.

    Attributes:
        signal: XIC signal integrated per precursor ion ("ms2" top-N co-eluting b/y
            fragment XICs, or "ms1" M0..M+2 precursor isotope XICs).
        fdr_threshold: Maximum PSM FDR q-value retained when building ion library.
        ms1_ppm: Mass tolerance in ppm for MS1 M0/M+1/M+2 XIC extraction.
        ms2_ppm: Mass tolerance in ppm for MS2 b/y fragment XIC extraction.
        top_n_fragments: Number of top co-eluting b/y fragment XIC areas summed.
        min_coeluting_fragments: Minimum co-eluting b/y fragments required in MS2 mode.
        min_fragment_correlation: Minimum Pearson correlation to consensus elution
            shape required to retain a fragment transition.
        direct_rt_window_s: Half-width (s) around observed PSM RT in runs where the
            precursor ion was directly identified by Mascot.
        aligned_rt_window_s: Half-width (s) around RT-aligned consensus RT in runs
            quantified via cross-run RT transfer.
        max_peak_half_width_s: Maximum elution peak half-width (s) from detected apex.
    """

    signal: QuantSignal = "ms2"
    fdr_threshold: float = Field(default=0.01, gt=0.0, le=0.5)
    ms1_ppm: float = Field(default=8.0, gt=0.5, le=100.0)
    ms2_ppm: float = Field(default=15.0, gt=1.0, le=200.0)
    top_n_fragments: int = Field(default=6, ge=1, le=20)
    min_coeluting_fragments: int = Field(default=3, ge=1, le=12)
    min_fragment_correlation: float = Field(default=0.65, ge=0.0, le=0.99)
    direct_rt_window_s: float = Field(default=15.0, gt=2.0, le=120.0)
    aligned_rt_window_s: float = Field(default=25.0, gt=3.0, le=180.0)
    max_peak_half_width_s: float = Field(default=10.0, gt=1.5, le=60.0)


@dataclass(slots=True, frozen=True)
class PrecursorIonEntry:
    """Unique `(Modified sequence, Charge)` precursor ion in the experiment library.

    Attributes:
        stripped_sequence: Unmodified amino-acid sequence.
        modified_sequence: ProForma 2.0 modified sequence.
        charge: Precursor positive charge state.
        proteins: Sorted tuple of target protein accessions.
        mono_mz: Exact monoisotopic precursor m/z.
        fragment_mzs: Sorted theoretical b/y product-ion m/z values for DIA MS2 XICs.
        consensus_rt_s: Consensus retention time (seconds) across identified runs.
        run_observed_rt_s: Direct Mascot median PSM RT (seconds) per run stem.
    """

    stripped_sequence: str
    modified_sequence: str
    charge: int
    proteins: tuple[str, ...]
    mono_mz: float
    fragment_mzs: np.ndarray
    consensus_rt_s: float
    run_observed_rt_s: dict[str, float]


@dataclass(slots=True, frozen=True)
class IonQuantTable:
    """Experiment-wide precursor-ion quantification matrix across runs.

    Attributes:
        ions: Ordered list of `PrecursorIonEntry` rows.
        run_names: Ordered tuple of quantified MS run stems (columns).
        intensities: Float64 matrix of shape `(len(ions), len(run_names))` where
            `0.0` / `np.nan` denotes unquantified (missing) values.
    """

    ions: list[PrecursorIonEntry]
    run_names: tuple[str, ...]
    intensities: np.ndarray


def _resolve_mod_mass(tag: str) -> float:
    """Resolve a ProForma `[Tag]` modification name or `[+15.9949]` mass delta."""
    clean = tag.strip()
    key = clean.lower()
    if key in _UNIMOD_MONO_MASS:
        return _UNIMOD_MONO_MASS[key]
    if key.startswith("unimod:"):
        raise ValueError(
            f"Unsupported raw numeric UNIMOD accession '[{clean}]'; use Unimod name "
            "or mass shift."
        )
    try:
        return float(clean)
    except ValueError as exc:
        raise ValueError(
            f"Unrecognized ProForma modification '[{clean}]' during mass calculation."
        ) from exc


def parse_proforma_residue_masses(
    proforma_seq: str,
) -> tuple[str, np.ndarray, float, float]:
    """Parse a ProForma 2.0 sequence into stripped sequence and per-site masses.

    Args:
        proforma_seq: ProForma sequence such as `[Acetyl]-AC[Carbamidomethyl]K`.

    Returns:
        Tuple `(stripped_seq, residue_masses, nterm_mod_mass, cterm_mod_mass)`.
    """
    s = proforma_seq.strip()
    n = len(s)
    idx = 0
    nterm_mass = 0.0
    cterm_mass = 0.0
    aas: list[str] = []
    res_masses: list[float] = []

    # Optional N-terminal `[Mod]-` prefix.
    while idx < n and s[idx] == "[":
        end_b = s.find("]", idx + 1)
        if end_b < 0:
            raise ValueError(f"Unclosed '[' in ProForma string: {proforma_seq}")
        nterm_mass += _resolve_mod_mass(s[idx + 1 : end_b])
        idx = end_b + 1
    if idx < n and s[idx] == "-":
        idx += 1

    while idx < n:
        ch = s[idx]
        if ch == "-":
            # Remaining `[Mod]` tags belong to C-terminus.
            idx += 1
            while idx < n and s[idx] == "[":
                end_b = s.find("]", idx + 1)
                if end_b < 0:
                    raise ValueError(f"Unclosed '[' in ProForma string: {proforma_seq}")
                cterm_mass += _resolve_mod_mass(s[idx + 1 : end_b])
                idx = end_b + 1
            break

        if ch == "[":
            end_b = s.find("]", idx + 1)
            if end_b < 0 or not res_masses:
                raise ValueError(f"Malformed '[' in ProForma string: {proforma_seq}")
            res_masses[-1] += _resolve_mod_mass(s[idx + 1 : end_b])
            idx = end_b + 1
            continue

        aa = ch.upper()
        if aa not in _AA_MONO_MASS:
            raise ValueError(
                f"Unknown amino acid '{ch}' in ProForma string: {proforma_seq}"
            )
        aas.append(aa)
        res_masses.append(_AA_MONO_MASS[aa])
        idx += 1

    return "".join(aas), np.array(res_masses, dtype=np.float64), nterm_mass, cterm_mass


def compute_ion_masses_and_fragments(
    proforma_seq: str,
    charge: int,
    max_candidates: int = 16,
) -> tuple[float, np.ndarray]:
    """Compute monoisotopic precursor m/z and diagnostic b/y product-ion m/z array.

    Prioritizes `y_3+..y_{L-1}+` and `b_3+..b_{L-1}+` transitions (plus `b_2+/y_2+`
    on short peptides and `2+` fragments on `z >= 3` precursors) outside the precursor
    isolation region.
    """
    _, res_masses, nterm_m, cterm_m = parse_proforma_residue_masses(proforma_seq)
    length = int(res_masses.shape[0])
    neutral_mass = float(nterm_m + np.sum(res_masses) + cterm_m + H2O_MASS)
    mono_mz = (neutral_mass + float(charge) * PROTON_MASS) / float(charge)

    if length < 2:
        return mono_mz, np.empty(0, dtype=np.float64)

    prefixes = np.cumsum(res_masses[:-1]) + nterm_m
    scored_frags: list[tuple[float, float]] = []

    min_ord = 2 if length <= 7 else 3
    for k in range(1, length):
        pref_m = float(prefixes[k - 1])
        # b_k (1+)
        b_ord = k
        b1_mz = pref_m + PROTON_MASS
        if b_ord >= min_ord and 200.0 <= b1_mz <= 1500.0:
            if not (mono_mz - 1.5 <= b1_mz <= mono_mz + 2.5):
                # Prefer mid-to-high mass y and b fragments cleanly above noise.
                priority = 1.0 + 0.02 * float(min(b_ord, 10))
                scored_frags.append((priority, b1_mz))

        # y_{L-k} (1+)
        y_ord = length - k
        y_neutral = neutral_mass - pref_m
        y1_mz = y_neutral + PROTON_MASS
        if y_ord >= min_ord and 200.0 <= y1_mz <= 1500.0:
            if not (mono_mz - 1.5 <= y1_mz <= mono_mz + 2.5):
                # y-ions in HCD (Orbitrap / Astral) are typically strongest & cleanest.
                priority = 2.0 + 0.03 * float(min(y_ord, 12))
                scored_frags.append((priority, y1_mz))

        if charge >= 3 and y_ord >= 5:
            y2_mz = (y_neutral + 2.0 * PROTON_MASS) * 0.5
            if 220.0 <= y2_mz <= 1200.0 and not (
                mono_mz - 1.5 <= y2_mz <= mono_mz + 2.5
            ):
                scored_frags.append((0.8 + 0.01 * float(y_ord), y2_mz))

    if not scored_frags:
        return mono_mz, np.empty(0, dtype=np.float64)

    scored_frags.sort(key=lambda item: item[0], reverse=True)
    chosen_mzs: list[float] = []
    for _, fmz in scored_frags:
        if all(abs(fmz - existing) > 0.02 for existing in chosen_mzs):
            chosen_mzs.append(fmz)
            if len(chosen_mzs) >= max_candidates:
                break

    chosen_mzs.sort()
    return mono_mz, np.array(chosen_mzs, dtype=np.float64)


def build_precursor_ion_library(psms: list[MascotPSM]) -> list[PrecursorIonEntry]:
    """Aggregate PSMs across runs into unique `(Modified sequence, Charge)` ions."""
    grouped_prots: dict[tuple[str, int], set[str]] = {}
    grouped_stripped: dict[tuple[str, int], str] = {}
    grouped_rts: dict[tuple[str, int], dict[str, list[float]]] = {}

    for psm in psms:
        key = (psm.modified_sequence, psm.charge)
        grouped_stripped[key] = psm.stripped_sequence
        grouped_prots.setdefault(key, set()).update(psm.proteins)
        if psm.rt_seconds > 0.0:
            grouped_rts.setdefault(key, {}).setdefault(psm.run_name, []).append(
                psm.rt_seconds
            )

    entries: list[PrecursorIonEntry] = []
    skipped_ambiguous = 0
    for mod_seq, chg in sorted(grouped_stripped):
        stripped = grouped_stripped[(mod_seq, chg)]
        if any(aa not in _AA_MONO_MASS for aa in stripped):
            skipped_ambiguous += 1
            continue
        try:
            mono_mz, frag_mzs = compute_ion_masses_and_fragments(mod_seq, chg)
        except ValueError:
            skipped_ambiguous += 1
            continue
        run_rt_lists = grouped_rts.get((mod_seq, chg), {})
        run_med_rts = {
            rname: float(np.median(vals))
            for rname, vals in run_rt_lists.items()
            if vals
        }
        consensus_rt = (
            float(np.median(list(run_med_rts.values()))) if run_med_rts else 0.0
        )
        entries.append(
            PrecursorIonEntry(
                stripped_sequence=stripped,
                modified_sequence=mod_seq,
                charge=chg,
                proteins=tuple(sorted(grouped_prots[(mod_seq, chg)])),
                mono_mz=mono_mz,
                fragment_mzs=frag_mzs,
                consensus_rt_s=consensus_rt,
                run_observed_rt_s=run_med_rts,
            )
        )

    if skipped_ambiguous > 0:
        logger.warning(
            "Skipped {} precursor ion(s) with ambiguous amino-acid codes (e.g. X/B/Z) "
            "or unsupported modification tags.",
            skipped_ambiguous,
        )
    return entries


def align_expected_rts_for_run(
    ions: list[PrecursorIonEntry],
    run_name: str,
    run_min_rt_s: float,
    run_max_rt_s: float,
    direct_window_s: float,
    aligned_window_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(target_rt_s, half_window_s)` for every library ion in `run_name`."""
    n = len(ions)
    target_rts = np.empty(n, dtype=np.float64)
    half_wins = np.empty(n, dtype=np.float64)

    anchor_cons: list[float] = []
    anchor_shift: list[float] = []
    for ion in ions:
        if ion.consensus_rt_s > 0.0 and run_name in ion.run_observed_rt_s:
            obs_rt = ion.run_observed_rt_s[run_name]
            anchor_cons.append(ion.consensus_rt_s)
            anchor_shift.append(obs_rt - ion.consensus_rt_s)

    if len(anchor_cons) >= 12:
        ac = np.array(anchor_cons, dtype=np.float64)
        ash = np.array(anchor_shift, dtype=np.float64)
        # Reject gross RT outliers (> 4 * MAD) before fitting knot curve.
        med_s = float(np.median(ash))
        mad_s = max(1.0, float(np.median(np.abs(ash - med_s))) * 1.4826)
        inliers = np.abs(ash - med_s) <= 4.0 * mad_s
        ac = ac[inliers]
        ash = ash[inliers]

        if ac.size >= 12:
            n_knots = min(20, max(4, ac.size // 10))
            quantiles = np.linspace(0.0, 1.0, n_knots + 1)
            edges = np.quantile(ac, quantiles)
            knot_x: list[float] = []
            knot_y: list[float] = []
            for k in range(n_knots):
                lo_e = edges[k]
                hi_e = edges[k + 1]
                mask = (ac >= lo_e) & (ac <= hi_e if k == n_knots - 1 else ac < hi_e)
                if np.any(mask):
                    knot_x.append(float(np.median(ac[mask])))
                    knot_y.append(float(np.median(ash[mask])))
            kx = np.array(knot_x, dtype=np.float64)
            ky = np.array(knot_y, dtype=np.float64)
        else:
            kx = np.array([0.0], dtype=np.float64)
            ky = np.array([med_s], dtype=np.float64)
    elif anchor_shift:
        kx = np.array([0.0], dtype=np.float64)
        ky = np.array([float(np.median(anchor_shift))], dtype=np.float64)
    else:
        kx = np.array([0.0], dtype=np.float64)
        ky = np.array([0.0], dtype=np.float64)

    mid_run_rt = 0.5 * (run_min_rt_s + run_max_rt_s)
    full_half_span = max(30.0, 0.5 * (run_max_rt_s - run_min_rt_s))

    for i, ion in enumerate(ions):
        if run_name in ion.run_observed_rt_s and ion.run_observed_rt_s[run_name] > 0.0:
            target_rts[i] = ion.run_observed_rt_s[run_name]
            half_wins[i] = direct_window_s
        elif ion.consensus_rt_s > 0.0:
            shift = float(np.interp(ion.consensus_rt_s, kx, ky))
            pred = ion.consensus_rt_s + shift
            target_rts[i] = min(run_max_rt_s, max(run_min_rt_s, pred))
            half_wins[i] = aligned_window_s
        else:
            target_rts[i] = mid_run_rt
            half_wins[i] = full_half_span

    return target_rts, half_wins


@numba.njit(cache=True)
def _sum_peak_intensity_in_ppm(
    mzs: np.ndarray,
    intensities: np.ndarray,
    target_mz: float,
    ppm_tol: float,
) -> float:
    """Sum peak intensity inside `[target_mz * (1 - ppm), target_mz * (1 + ppm)]`."""
    tol = max(target_mz * ppm_tol * 1e-6, 0.002)
    lo = target_mz - tol
    hi = target_mz + tol
    idx = int(np.searchsorted(mzs, lo, side="left"))
    n = mzs.shape[0]
    acc = 0.0
    while idx < n and mzs[idx] <= hi:
        acc += float(intensities[idx])
        idx += 1
    return acc


@numba.njit(cache=True)
def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation coefficient between two equal-length 1D slices."""
    n = x.shape[0]
    if n < 2:
        return 0.0
    mx = 0.0
    my = 0.0
    for i in range(n):
        mx += x[i]
        my += y[i]
    mx /= float(n)
    my /= float(n)

    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for i in range(n):
        dx = x[i] - mx
        dy = y[i] - my
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
    denom = math.sqrt(dx2 * dy2)
    if denom <= 1e-12:
        return 0.0
    return num / denom


@numba.njit(cache=True)
def _quantify_ms2_batch_numba(
    ms_levels: np.ndarray,
    rt_seconds: np.ndarray,
    iso_lower: np.ndarray,
    iso_upper: np.ndarray,
    peak_offsets: np.ndarray,
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    ion_mono_mz: np.ndarray,
    frag_offsets: np.ndarray,
    frag_mzs: np.ndarray,
    target_rts: np.ndarray,
    half_wins: np.ndarray,
    ms2_ppm: float,
    top_n_frags: int,
    min_coeluting_frags: int,
    min_frag_corr: float,
    max_peak_half_s: float,
) -> np.ndarray:
    """Integrate top-N co-eluting b/y fragment XIC areas across DIA MS2 scans."""
    n_ions = ion_mono_mz.shape[0]
    out_areas = np.zeros(n_ions, dtype=np.float64)
    n_scans = ms_levels.shape[0]
    if n_scans == 0 or n_ions == 0:
        return out_areas

    for p in range(n_ions):
        f_start = frag_offsets[p]
        f_stop = frag_offsets[p + 1]
        n_f = int(f_stop - f_start)
        if n_f == 0:
            continue

        eff_min_f = min(min_coeluting_frags, n_f)
        mono_mz = ion_mono_mz[p]
        rt_c = target_rts[p]
        hw = half_wins[p]

        s_lo = int(np.searchsorted(rt_seconds, rt_c - hw, side="left"))
        s_hi = int(np.searchsorted(rt_seconds, rt_c + hw, side="right"))
        if s_hi - s_lo < 2:
            continue

        # Collect matching DIA window MS2 scans in the RT window.
        win_scans = np.empty(s_hi - s_lo, dtype=np.int64)
        n_t = 0
        for s in range(s_lo, s_hi):
            if ms_levels[s] == 2 and iso_lower[s] <= mono_mz <= iso_upper[s]:
                win_scans[n_t] = s
                n_t += 1

        if n_t < 2:
            continue

        rts_t = np.empty(n_t, dtype=np.float64)
        xic_raw = np.zeros((n_t, n_f), dtype=np.float64)
        for t in range(n_t):
            sc = win_scans[t]
            rts_t[t] = rt_seconds[sc]
            ps = peak_offsets[sc]
            pe = peak_offsets[sc + 1]
            if pe > ps:
                smz = peak_mz[ps:pe]
                sint = peak_intensity[ps:pe]
                for f in range(n_f):
                    xic_raw[t, f] = _sum_peak_intensity_in_ppm(
                        smz, sint, frag_mzs[f_start + f], ms2_ppm
                    )

        # 3-point smoothing `[0.25, 0.50, 0.25]` for robust apex & boundary finding.
        xic_sm = np.empty((n_t, n_f), dtype=np.float64)
        for f in range(n_f):
            if n_t == 2:
                xic_sm[0, f] = 0.75 * xic_raw[0, f] + 0.25 * xic_raw[1, f]
                xic_sm[1, f] = 0.25 * xic_raw[0, f] + 0.75 * xic_raw[1, f]
            else:
                xic_sm[0, f] = 0.75 * xic_raw[0, f] + 0.25 * xic_raw[1, f]
                for t in range(1, n_t - 1):
                    xic_sm[t, f] = (
                        0.25 * xic_raw[t - 1, f]
                        + 0.50 * xic_raw[t, f]
                        + 0.25 * xic_raw[t + 1, f]
                    )
                xic_sm[n_t - 1, f] = (
                    0.25 * xic_raw[n_t - 2, f] + 0.75 * xic_raw[n_t - 1, f]
                )

        # Score each timepoint by co-eluting fragment multiplicity and RT proximity.
        best_t = -1
        best_score = 0.0
        tot_sm = np.zeros(n_t, dtype=np.float64)
        sigma_rt = max(3.0, 0.65 * hw)
        for t in range(n_t):
            n_act = 0
            s_val = 0.0
            for f in range(n_f):
                v = xic_sm[t, f]
                s_val += v
                if xic_raw[t, f] > 0.0:
                    n_act += 1
            tot_sm[t] = s_val
            if n_act >= eff_min_f and s_val > 0.0:
                dt_norm = (rts_t[t] - rt_c) / sigma_rt
                rt_w = math.exp(-0.5 * dt_norm * dt_norm)
                sc_t = s_val * math.pow(float(n_act), 1.5) * rt_w
                if sc_t > best_score:
                    best_score = sc_t
                    best_t = t

        if best_t < 0:
            continue

        apex_rt = rts_t[best_t]
        apex_tot = tot_sm[best_t]
        cut_tot = apex_tot * 0.10

        t_left = best_t
        while t_left > 0:
            if (apex_rt - rts_t[t_left - 1]) > max_peak_half_s:
                break
            if tot_sm[t_left - 1] <= cut_tot:
                t_left -= 1
                break
            if t_left < best_t and tot_sm[t_left - 1] > tot_sm[t_left] * 1.25:
                break
            t_left -= 1

        t_right = best_t
        while t_right + 1 < n_t:
            if (rts_t[t_right + 1] - apex_rt) > max_peak_half_s:
                break
            if tot_sm[t_right + 1] <= cut_tot:
                t_right += 1
                break
            if t_right > best_t and tot_sm[t_right + 1] > tot_sm[t_right] * 1.25:
                break
            t_right += 1

        if t_right <= t_left:
            if best_t > 0:
                t_left = best_t - 1
            elif best_t + 1 < n_t:
                t_right = best_t + 1
            else:
                continue

        # Build consensus normalized elution profile across `[t_left : t_right + 1]`.
        win_len = t_right - t_left + 1
        consensus_prof = np.zeros(win_len, dtype=np.float64)
        n_active_apex = 0
        for f in range(n_f):
            ap_f = xic_sm[best_t, f]
            if ap_f > 0.0:
                n_active_apex += 1
                inv_ap = 1.0 / ap_f
                for k in range(win_len):
                    consensus_prof[k] += xic_sm[t_left + k, f] * inv_ap

        if n_active_apex < eff_min_f:
            continue

        # Filter out interfered transitions via Pearson correlation to consensus shape
        # and integrate trapezoidal peak area on raw fragment XICs.
        frag_areas = np.empty(n_f, dtype=np.float64)
        n_good = 0
        for f in range(n_f):
            if xic_sm[best_t, f] <= 0.0:
                continue
            if win_len >= 3:
                corr_f = _pearson_corr(xic_sm[t_left : t_right + 1, f], consensus_prof)
                if corr_f < min_frag_corr:
                    continue

            area_f = 0.0
            for t in range(t_left, t_right):
                dt = max(0.0, rts_t[t + 1] - rts_t[t])
                area_f += 0.5 * (xic_raw[t, f] + xic_raw[t + 1, f]) * dt
            if area_f > 0.0:
                frag_areas[n_good] = area_f
                n_good += 1

        if n_good < eff_min_f:
            continue

        if n_good <= top_n_frags:
            tot_area = 0.0
            for g in range(n_good):
                tot_area += frag_areas[g]
            out_areas[p] = tot_area
        else:
            sorted_areas = np.sort(frag_areas[:n_good])
            tot_area = 0.0
            for g in range(n_good - top_n_frags, n_good):
                tot_area += sorted_areas[g]
            out_areas[p] = tot_area

    return out_areas


@numba.njit(cache=True)
def _quantify_ms1_batch_numba(
    ms1_indices: np.ndarray,
    ms1_rts: np.ndarray,
    peak_offsets: np.ndarray,
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    ion_mono_mz: np.ndarray,
    ion_charge: np.ndarray,
    target_rts: np.ndarray,
    half_wins: np.ndarray,
    ms1_ppm: float,
    max_peak_half_s: float,
) -> np.ndarray:
    """Integrate MS1 M0 + M+1 + M+2 isotope XIC areas with Averagine verification."""
    n_ions = ion_mono_mz.shape[0]
    out_areas = np.zeros(n_ions, dtype=np.float64)
    n_ms1 = ms1_indices.shape[0]
    if n_ms1 < 2 or n_ions == 0:
        return out_areas

    for p in range(n_ions):
        m0 = ion_mono_mz[p]
        z = int(ion_charge[p])
        step = C13_C12_DELTA / float(z)
        m1 = m0 + step
        m2 = m0 + 2.0 * step
        neutral_m = float(z) * (m0 - PROTON_MASS)
        r0, r1, r2, _ = _averagine_ratios(neutral_m)
        theo_norm = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)

        rt_c = target_rts[p]
        hw = half_wins[p]
        idx_lo = int(np.searchsorted(ms1_rts, rt_c - hw, side="left"))
        idx_hi = int(np.searchsorted(ms1_rts, rt_c + hw, side="right"))
        n_t = idx_hi - idx_lo
        if n_t < 2:
            continue

        rts_t = ms1_rts[idx_lo:idx_hi]
        xic = np.zeros((n_t, 3), dtype=np.float64)
        for t in range(n_t):
            sc = ms1_indices[idx_lo + t]
            ps = peak_offsets[sc]
            pe = peak_offsets[sc + 1]
            if pe > ps:
                smz = peak_mz[ps:pe]
                sint = peak_intensity[ps:pe]
                xic[t, 0] = _sum_peak_intensity_in_ppm(smz, sint, m0, ms1_ppm)
                xic[t, 1] = _sum_peak_intensity_in_ppm(smz, sint, m1, ms1_ppm)
                xic[t, 2] = _sum_peak_intensity_in_ppm(smz, sint, m2, ms1_ppm)

        tot_sm = np.empty(n_t, dtype=np.float64)
        raw_tot = xic[:, 0] + xic[:, 1] + xic[:, 2]
        if n_t == 2:
            tot_sm[0] = 0.75 * raw_tot[0] + 0.25 * raw_tot[1]
            tot_sm[1] = 0.25 * raw_tot[0] + 0.75 * raw_tot[1]
        else:
            tot_sm[0] = 0.75 * raw_tot[0] + 0.25 * raw_tot[1]
            for t in range(1, n_t - 1):
                tot_sm[t] = (
                    0.25 * raw_tot[t - 1] + 0.50 * raw_tot[t] + 0.25 * raw_tot[t + 1]
                )
            tot_sm[n_t - 1] = 0.25 * raw_tot[n_t - 2] + 0.75 * raw_tot[n_t - 1]

        best_t = -1
        best_score = 0.0
        sigma_rt = max(3.0, 0.65 * hw)
        for t in range(n_t):
            i0 = xic[t, 0]
            i1 = xic[t, 1]
            i2 = min(xic[t, 2], i0 * r2 * 1.5)
            if i0 <= 0.0 or i1 <= 0.0:
                continue
            i1_cap = min(i1, i0 * r1 * 1.5)
            obs_norm = math.sqrt(i0 * i0 + i1_cap * i1_cap + i2 * i2)
            cos_v = (i0 * r0 + i1_cap * r1 + i2 * r2) / (obs_norm * theo_norm)
            if cos_v < 0.80:
                continue
            dt_norm = (rts_t[t] - rt_c) / sigma_rt
            sc_t = tot_sm[t] * cos_v * math.exp(-0.5 * dt_norm * dt_norm)
            if sc_t > best_score:
                best_score = sc_t
                best_t = t

        if best_t < 0:
            continue

        apex_rt = rts_t[best_t]
        cut_tot = tot_sm[best_t] * 0.10
        t_left = best_t
        while t_left > 0:
            if (apex_rt - rts_t[t_left - 1]) > max_peak_half_s:
                break
            if tot_sm[t_left - 1] <= cut_tot:
                t_left -= 1
                break
            if t_left < best_t and tot_sm[t_left - 1] > tot_sm[t_left] * 1.25:
                break
            t_left -= 1

        t_right = best_t
        while t_right + 1 < n_t:
            if (rts_t[t_right + 1] - apex_rt) > max_peak_half_s:
                break
            if tot_sm[t_right + 1] <= cut_tot:
                t_right += 1
                break
            if t_right > best_t and tot_sm[t_right + 1] > tot_sm[t_right] * 1.25:
                break
            t_right += 1

        if t_right <= t_left:
            if best_t > 0:
                t_left = best_t - 1
            elif best_t + 1 < n_t:
                t_right = best_t + 1
            else:
                continue

        if (t_right - t_left + 1) >= 3:
            if (
                _pearson_corr(
                    xic[t_left : t_right + 1, 0], xic[t_left : t_right + 1, 1]
                )
                < 0.60
            ):
                continue

        area = 0.0
        for t in range(t_left, t_right):
            dt = max(0.0, rts_t[t + 1] - rts_t[t])
            # Cap M+1/M+2 excess to avoid integrating co-eluting heavy contaminants.
            y_a = (
                xic[t, 0]
                + min(xic[t, 1], xic[t, 0] * r1 * 1.4)
                + min(xic[t, 2], xic[t, 0] * r2 * 1.5)
            )
            y_b = (
                xic[t + 1, 0]
                + min(xic[t + 1, 1], xic[t + 1, 0] * r1 * 1.4)
                + min(xic[t + 1, 2], xic[t + 1, 0] * r2 * 1.5)
            )
            area += 0.5 * (y_a + y_b) * dt
        out_areas[p] = area

    return out_areas


def quantify_run_precursor_ions(
    run: MSRun,
    ions: list[PrecursorIonEntry],
    config: QuantificationConfig,
) -> np.ndarray:
    """Quantify every `PrecursorIonEntry` in `ions` against a single `MSRun`."""
    n_ions = len(ions)
    if n_ions == 0 or run.n_scans == 0:
        return np.zeros(n_ions, dtype=np.float64)

    min_rt = float(np.min(run.rt_seconds))
    max_rt = float(np.max(run.rt_seconds))
    target_rts, half_wins = align_expected_rts_for_run(
        ions=ions,
        run_name=run.source_name,
        run_min_rt_s=min_rt,
        run_max_rt_s=max_rt,
        direct_window_s=config.direct_rt_window_s,
        aligned_window_s=config.aligned_rt_window_s,
    )

    mono_mzs = np.array([ion.mono_mz for ion in ions], dtype=np.float64)

    match config.signal:
        case "ms2":
            frag_counts = np.array(
                [ion.fragment_mzs.shape[0] for ion in ions], dtype=np.int64
            )
            frag_offsets = np.empty(n_ions + 1, dtype=np.int64)
            frag_offsets[0] = 0
            np.cumsum(frag_counts, out=frag_offsets[1:])
            all_frags = (
                np.concatenate([ion.fragment_mzs for ion in ions])
                if frag_offsets[-1] > 0
                else np.empty(0, dtype=np.float64)
            )
            return _quantify_ms2_batch_numba(
                ms_levels=run.ms_levels,
                rt_seconds=run.rt_seconds,
                iso_lower=run.isolation_lower_mz,
                iso_upper=run.isolation_upper_mz,
                peak_offsets=run.peak_offsets,
                peak_mz=run.peak_mz,
                peak_intensity=run.peak_intensity,
                ion_mono_mz=mono_mzs,
                frag_offsets=frag_offsets,
                frag_mzs=all_frags,
                target_rts=target_rts,
                half_wins=half_wins,
                ms2_ppm=config.ms2_ppm,
                top_n_frags=config.top_n_fragments,
                min_coeluting_frags=config.min_coeluting_fragments,
                min_frag_corr=config.min_fragment_correlation,
                max_peak_half_s=config.max_peak_half_width_s,
            )

        case "ms1":
            ms1_indices = np.flatnonzero(run.ms_levels == 1).astype(np.int64)
            ms1_rts = (
                run.rt_seconds[ms1_indices]
                if ms1_indices.size > 0
                else np.empty(0, dtype=np.float64)
            )
            charges = np.array([ion.charge for ion in ions], dtype=np.int8)
            return _quantify_ms1_batch_numba(
                ms1_indices=ms1_indices,
                ms1_rts=ms1_rts,
                peak_offsets=run.peak_offsets,
                peak_mz=run.peak_mz,
                peak_intensity=run.peak_intensity,
                ion_mono_mz=mono_mzs,
                ion_charge=charges,
                target_rts=target_rts,
                half_wins=half_wins,
                ms1_ppm=config.ms1_ppm,
                max_peak_half_s=config.max_peak_half_width_s,
            )
