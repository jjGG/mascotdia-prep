"""Physics-grounded unit tests for two-stage Orbitrap / Astral DIA deconvolution."""

from __future__ import annotations

import numpy as np

from mascotdia_prep.deconvolution import (
    C13_C12_DELTA,
    PROTON_MASS,
    SOURCE_MS1,
    SOURCE_MS2_COMP,
    SOURCE_MS2_UNFRAG,
    _averagine_ratios,
    clean_and_deisotope_ms2,
    deisotope_ms1_scan,
    process_dia_run,
)
from mascotdia_prep.models import ConversionConfig, MSRun


def _make_averagine_cluster(
    mono_mz: float,
    charge: int,
    base_intensity: float,
    n_isotopes: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a theoretical Averagine isotope cluster `(mzs, intensities)`."""
    neutral_mass = charge * (mono_mz - PROTON_MASS)
    ratios = _averagine_ratios(neutral_mass)
    step = C13_C12_DELTA / charge
    mzs = np.array([mono_mz + k * step for k in range(n_isotopes)], dtype=np.float64)
    ints = np.array(
        [base_intensity * ratios[k] for k in range(n_isotopes)], dtype=np.float32
    )
    return mzs, ints


def _combine_peaks(
    clusters: list[tuple[np.ndarray, np.ndarray]],
    merge_tol_da: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge synthetic peak clusters into a sorted centroided spectrum."""
    all_mz = np.concatenate([c[0] for c in clusters])
    all_int = np.concatenate([c[1] for c in clusters]).astype(np.float64)
    order = np.argsort(all_mz)
    all_mz = all_mz[order]
    all_int = all_int[order]

    out_mz: list[float] = []
    out_int: list[float] = []
    for mz_val, int_val in zip(all_mz, all_int, strict=True):
        if out_mz and abs(mz_val - out_mz[-1]) <= merge_tol_da:
            tot = out_int[-1] + int_val
            out_mz[-1] = (out_mz[-1] * out_int[-1] + mz_val * int_val) / tot
            out_int[-1] = tot
        else:
            out_mz.append(float(mz_val))
            out_int.append(float(int_val))
    return np.array(out_mz, dtype=np.float64), np.array(out_int, dtype=np.float32)


def test_ms1_averagine_and_charge_discrimination() -> None:
    """Verify 2+, 3+, and 4+ clusters are distinguished without half-charge aliasing."""
    c2 = _make_averagine_cluster(480.2450, 2, 2.0e5)
    c3 = _make_averagine_cluster(612.3140, 3, 3.5e5)
    c4 = _make_averagine_cluster(715.8620, 4, 1.8e5)
    mzs, ints = _combine_peaks([c2, c3, c4])

    emz, _, ez, ecos = deisotope_ms1_scan(
        mzs=mzs,
        intensities=ints,
        ppm_tol=8.0,
        min_charge=2,
        max_charge=5,
        min_cosine=0.85,
        min_peaks_in_env=2,
    )

    assert emz.shape[0] == 3
    np.testing.assert_allclose(emz, [480.2450, 612.3140, 715.8620], atol=1e-5)
    np.testing.assert_array_equal(ez, [2, 3, 4])
    assert np.all(ecos > 0.99)


def test_overlapping_interleaved_ms1_envelopes() -> None:
    """Verify upper-capped Averagine subtraction resolves overlapping M+1 envelopes."""
    # Peptide A (2+) at 500.0000; Peptide B (2+) sits directly on A's M+1 peak
    # (500.5017) at 10x higher intensity.
    pep_a = _make_averagine_cluster(500.0000, 2, 1.0e5)
    pep_b = _make_averagine_cluster(500.0000 + C13_C12_DELTA / 2.0, 2, 1.0e6)
    mzs, ints = _combine_peaks([pep_a, pep_b], merge_tol_da=1e-3)

    emz, _, ez, _ = deisotope_ms1_scan(
        mzs=mzs,
        intensities=ints,
        ppm_tol=8.0,
        min_charge=2,
        max_charge=5,
        min_cosine=0.85,
        min_peaks_in_env=2,
    )

    assert emz.shape[0] == 2
    np.testing.assert_allclose(
        emz,
        [500.0000, 500.0000 + C13_C12_DELTA / 2.0],
        atol=1e-3,
    )
    np.testing.assert_array_equal(ez, [2, 2])


def test_astral_2th_upper_window_boundary_precursor() -> None:
    """Precursors near upper edge of a 2 Th Astral window must not lose M+1/M+2."""
    # M0 = 471.88 (2+) inside [470.0, 472.0], while M+1 = 472.38 & M+2 = 472.88 lie
    # outside the 2 Th MS2 isolation window!
    ms1_mz, ms1_int = _make_averagine_cluster(471.8800, 2, 5.0e5)
    ms2_mz = np.linspace(150.1, 850.4, 12, dtype=np.float64)
    ms2_int = np.full(12, 1.0e4, dtype=np.float32)

    run = MSRun(
        source_name="astral_edge_test",
        scan_numbers=np.array([1, 2], dtype=np.int32),
        ms_levels=np.array([1, 2], dtype=np.int8),
        rt_seconds=np.array([100.0, 100.01], dtype=np.float64),
        isolation_lower_mz=np.array([-1.0, 470.0], dtype=np.float64),
        isolation_upper_mz=np.array([-1.0, 472.0], dtype=np.float64),
        analyzers=("Astral", "FTMS"),
        peak_offsets=np.array(
            [0, ms1_mz.size, ms1_mz.size + ms2_mz.size], dtype=np.int64
        ),
        peak_mz=np.concatenate([ms1_mz, ms2_mz]),
        peak_intensity=np.concatenate([ms1_int, ms2_int]),
    )

    batch = process_dia_run(run, ConversionConfig.from_preset("astral"))
    assert batch.ms2_scan_indices.shape[0] == 1
    assert batch.prec_mz.shape[0] == 1
    np.testing.assert_allclose(batch.prec_mz[0], 471.8800, atol=1e-5)
    assert int(batch.prec_charge[0]) == 2
    assert batch.prec_source[0] == SOURCE_MS1


def test_stage2a_ms2_unfragmented_rescue_and_window_stripping() -> None:
    """Rescue low-abundance precursor from residual unfragmented MS2 envelope."""
    # Empty MS1 scan, rich MS2 scan in [520.0, 522.0] with unfragmented 3+ precursor.
    unfrag_mz, unfrag_int = _make_averagine_cluster(520.9210, 3, 2.5e4)
    frag_mz = np.array(
        [
            175.1190,
            246.1560,
            333.1880,
            412.2300,
            621.3100,
            710.3600,
            812.4100,
            915.4700,
        ],
        dtype=np.float64,
    )
    frag_int = np.full(frag_mz.size, 8.0e3, dtype=np.float32)
    ms2_mz, ms2_int = _combine_peaks([(unfrag_mz, unfrag_int), (frag_mz, frag_int)])

    run = MSRun(
        source_name="stage2a_test",
        scan_numbers=np.array([1, 2], dtype=np.int32),
        ms_levels=np.array([1, 2], dtype=np.int8),
        rt_seconds=np.array([250.0, 250.01], dtype=np.float64),
        isolation_lower_mz=np.array([-1.0, 520.0], dtype=np.float64),
        isolation_upper_mz=np.array([-1.0, 522.0], dtype=np.float64),
        analyzers=("Astral", "FTMS"),
        peak_offsets=np.array([0, 0, ms2_mz.size], dtype=np.int64),
        peak_mz=ms2_mz,
        peak_intensity=ms2_int,
    )

    cfg = ConversionConfig.from_preset("astral").model_copy(
        update={"enable_ms2_complementary": False}
    )
    batch = process_dia_run(run, cfg)

    assert batch.prec_mz.shape[0] == 1
    np.testing.assert_allclose(batch.prec_mz[0], 520.9210, atol=1e-4)
    assert int(batch.prec_charge[0]) == 3
    assert batch.prec_source[0] == SOURCE_MS2_UNFRAG
    # Unfragmented peaks inside [520.0, 522.0] must be stripped from output fragments.
    assert not np.any((batch.frag_mz >= 519.9) & (batch.frag_mz <= 523.2))


def test_stage2b_complementary_by_ladder_rescue() -> None:
    """Infer missing 2+ precursor from disjoint complementary b+/y+ fragment pairs."""
    # True peptide: charge 2+, mono m/z = 471.2473 -> MH+ = 2*471.2473 - H+ = 941.48732
    true_mz = 471.2473
    true_mh = 2.0 * true_mz - PROTON_MASS

    b_ions = np.array([186.1237, 283.1765, 396.2605, 425.2183], dtype=np.float64)
    y_ions = (true_mh + PROTON_MASS) - b_ions
    noise = np.array([147.1128, 311.1500, 615.3200], dtype=np.float64)

    ms2_mz = np.sort(np.concatenate([b_ions, y_ions, noise]))
    ms2_int = np.full(ms2_mz.size, 1.5e4, dtype=np.float32)

    run = MSRun(
        source_name="stage2b_test",
        scan_numbers=np.array([1, 2], dtype=np.int32),
        ms_levels=np.array([1, 2], dtype=np.int8),
        rt_seconds=np.array([300.0, 300.01], dtype=np.float64),
        isolation_lower_mz=np.array([-1.0, 470.0], dtype=np.float64),
        isolation_upper_mz=np.array([-1.0, 472.0], dtype=np.float64),
        analyzers=("Astral", "FTMS"),
        peak_offsets=np.array([0, 0, ms2_mz.size], dtype=np.int64),
        peak_mz=ms2_mz,
        peak_intensity=ms2_int,
    )

    batch = process_dia_run(run, ConversionConfig.from_preset("astral"))
    assert batch.prec_mz.shape[0] >= 1
    ppm_errors = np.abs(batch.prec_mz - true_mz) / true_mz * 1e6
    best = int(np.argmin(ppm_errors))
    assert ppm_errors[best] < 5.0
    assert int(batch.prec_charge[best]) == 2
    assert batch.prec_source[best] == SOURCE_MS2_COMP


def test_ms2_deisotope_modes() -> None:
    """Verify keep_mz strips 13C peaks and decharge_mh converts 2+ fragments to MH+."""
    f1 = _make_averagine_cluster(350.1800, 1, 1.0e4, n_isotopes=3)
    f2 = _make_averagine_cluster(420.2200, 2, 2.0e4, n_isotopes=3)
    f3 = _make_averagine_cluster(510.2600, 3, 3.0e4, n_isotopes=3)
    mzs, ints = _combine_peaks([f1, f2, f3])

    kmz, kint, kz = clean_and_deisotope_ms2(
        mzs=mzs,
        intensities=ints,
        low_iso_mz=470.0,
        high_iso_mz=472.0,
        strip_window=True,
        deisotope_mode=1,  # keep_mz
        ms2_ppm=15.0,
        max_frag_charge=4,
        top_n_per_100da=20,
        max_peaks=100,
    )
    assert kmz.shape[0] == 3
    np.testing.assert_allclose(kmz, [350.1800, 420.2200, 510.2600], atol=1e-5)
    np.testing.assert_array_equal(kz, [1, 2, 3])
    assert kint[1] > 2.0e4  # Summed M0 + M+1 + M+2 intensity

    dmz, _, dz = clean_and_deisotope_ms2(
        mzs=mzs,
        intensities=ints,
        low_iso_mz=470.0,
        high_iso_mz=472.0,
        strip_window=True,
        deisotope_mode=2,  # decharge_mh
        ms2_ppm=15.0,
        max_frag_charge=4,
        top_n_per_100da=20,
        max_peaks=100,
    )
    expected_mh2 = 2.0 * 420.2200 - PROTON_MASS
    expected_mh3 = 3.0 * 510.2600 - 2.0 * PROTON_MASS
    np.testing.assert_allclose(
        dmz,
        sorted([350.1800, expected_mh2, expected_mh3]),
        atol=1e-4,
    )
    np.testing.assert_array_equal(dz, [1, 1, 1])


def test_ftms_sideband_and_monster_preblip_rejection() -> None:
    """Reject Orbitrap FTMS sinc-ringing shoulders and 200x monster-peak pre-blips."""
    # Real peak at 414.71460 (2+, 5.79e6) with +/-5 mDa FT ringing lobes (<10% height)
    # plus an unrelated 26k baseline blip at 414.21011 (-0.5045 Da, +6.8 ppm off).
    main_mz, main_int = _make_averagine_cluster(414.71460, 2, 5.79e6, n_isotopes=3)
    lobe_l_mz, lobe_l_int = _make_averagine_cluster(414.70910, 2, 3.5e5, n_isotopes=3)
    lobe_r_mz, lobe_r_int = _make_averagine_cluster(414.72010, 2, 2.8e5, n_isotopes=3)
    blip_mz = np.array([414.21011], dtype=np.float64)
    blip_int = np.array([26205.4], dtype=np.float32)

    mzs, ints = _combine_peaks(
        [
            (main_mz, main_int),
            (lobe_l_mz, lobe_l_int),
            (lobe_r_mz, lobe_r_int),
            (blip_mz, blip_int),
        ],
        merge_tol_da=1e-4,
    )

    emz, _, ez, _ = deisotope_ms1_scan(
        mzs=mzs,
        intensities=ints,
        ppm_tol=8.0,
        min_charge=2,
        max_charge=5,
        min_cosine=0.85,
        min_peaks_in_env=2,
    )

    assert emz.shape[0] == 1
    np.testing.assert_allclose(emz[0], 414.71460, atol=1e-5)
    assert int(ez[0]) == 2


def test_chromatographic_apex_gating_prunes_lc_tails() -> None:
    """Verify apex_max_cycles=1 emits only the apex of a 9-cycle LC elution peak."""
    # Simulate 9 DIA cycles (every 2.0 s from t=100..116 s) with a Gaussian MS1 peak
    # centered at t=108.0 s.
    rts_cycle = np.arange(100.0, 118.0, 2.0, dtype=np.float64)
    frag_mz = np.linspace(180.1, 820.4, 10, dtype=np.float64)
    frag_int = np.full(10, 1.5e4, dtype=np.float32)

    ms_levels: list[int] = []
    rts: list[float] = []
    iso_lo: list[float] = []
    iso_hi: list[float] = []
    counts: list[int] = []
    mz_blocks: list[np.ndarray] = []
    int_blocks: list[np.ndarray] = []

    for rt_c in rts_cycle:
        height = float(1.0e6 * np.exp(-0.5 * ((rt_c - 108.0) / 3.0) ** 2))
        m1_mz, m1_int = _make_averagine_cluster(500.2500, 2, height)
        ms_levels.extend([1, 2])
        rts.extend([float(rt_c), float(rt_c + 0.2)])
        iso_lo.extend([-1.0, 499.0])
        iso_hi.extend([-1.0, 501.0])
        counts.extend([m1_mz.size, frag_mz.size])
        mz_blocks.extend([m1_mz, frag_mz])
        int_blocks.extend([m1_int, frag_int])

    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.array(counts, dtype=np.int64), out=offsets[1:])

    run = MSRun(
        source_name="apex_gate_test",
        scan_numbers=np.arange(1, len(counts) + 1, dtype=np.int32),
        ms_levels=np.array(ms_levels, dtype=np.int8),
        rt_seconds=np.array(rts, dtype=np.float64),
        isolation_lower_mz=np.array(iso_lo, dtype=np.float64),
        isolation_upper_mz=np.array(iso_hi, dtype=np.float64),
        analyzers=("Astral", "FTMS"),
        peak_offsets=offsets,
        peak_mz=np.concatenate(mz_blocks),
        peak_intensity=np.concatenate(int_blocks),
    )

    cfg_unfiltered = ConversionConfig.from_preset("astral").model_copy(
        update={"apex_max_cycles": 0, "enable_ms2_complementary": False}
    )
    batch_all = process_dia_run(run, cfg_unfiltered)
    assert batch_all.ms2_scan_indices.shape[0] == 9

    cfg_apex = ConversionConfig.from_preset("astral").model_copy(
        update={"apex_max_cycles": 1, "enable_ms2_complementary": False}
    )
    batch_apex = process_dia_run(run, cfg_apex)
    assert 1 <= batch_apex.ms2_scan_indices.shape[0] <= 2
    written_rts = run.rt_seconds[batch_apex.ms2_scan_indices]
    assert np.all(np.abs(written_rts - 108.2) <= 2.2)

    cfg_apex2 = ConversionConfig.from_preset("astral").model_copy(
        update={"apex_max_cycles": 2, "enable_ms2_complementary": False}
    )
    batch_apex2 = process_dia_run(run, cfg_apex2)
    assert 2 <= batch_apex2.ms2_scan_indices.shape[0] <= 3
