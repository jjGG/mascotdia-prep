"""End-to-end tests for Astral DIA .mzML/.mzML.gz -> Mascot Server 3.2 DIA .mgf."""

from __future__ import annotations

import base64
import gzip
import time
import zlib
from pathlib import Path

import numpy as np

from mascotdia_prep.cli import app
from mascotdia_prep.deconvolution import (
    C13_C12_DELTA,
    _averagine_ratios,
    process_dia_run,
)
from mascotdia_prep.models import ConversionConfig, MSRun
from mascotdia_prep.readers import load_mzml


def _encode_zlib_f64(arr: np.ndarray) -> str:
    compressed = zlib.compress(np.asarray(arr, dtype="<f8").tobytes())
    return base64.b64encode(compressed).decode("ascii")


def _encode_zlib_f32(arr: np.ndarray) -> str:
    compressed = zlib.compress(np.asarray(arr, dtype="<f4").tobytes())
    return base64.b64encode(compressed).decode("ascii")


def _cluster(
    mono_mz: float, charge: int, intensity: float
) -> tuple[np.ndarray, np.ndarray]:
    neutral_mass = charge * (mono_mz - 1.00727646688)
    ratios = _averagine_ratios(neutral_mass)
    step = C13_C12_DELTA / charge
    mzs = np.array([mono_mz + k * step for k in range(3)], dtype=np.float64)
    ints = np.array([intensity * ratios[k] for k in range(3)], dtype=np.float32)
    return mzs, ints


def _write_synthetic_astral_mzml(dest: Path, compress_gz: bool = False) -> None:
    """Create a realistic synthetic Orbitrap Astral DIA mzML file (RT in minutes)."""
    # MS1 scan 100 at RT = 12.50 min (750.0 s) containing 3 co-eluting precursors in
    # 470-472 m/z (2+, 3+, and upper-edge 2+ at 471.90 whose M+1/M+2 exceed 472.0).
    p1_mz, p1_int = _cluster(470.24120, 2, 8.5e5)
    p2_mz, p2_int = _cluster(471.24890, 3, 1.2e6)
    p3_mz, p3_int = _cluster(471.90150, 2, 4.4e5)
    ms1_mz = np.concatenate([p1_mz, p2_mz, p3_mz])
    ms1_int = np.concatenate([p1_int, p2_int, p3_int])
    order = np.argsort(ms1_mz)
    ms1_mz = ms1_mz[order]
    ms1_int = ms1_int[order]

    # MS2 scan 101 (window 471.0 +/- 1.0 Th, RT = 12.505 min = 750.3 s): chimeric scan
    # with 10 de-isotoped fragment peaks + 1 residual unfragmented peak at 471.2489.
    frag_mz_base = np.array(
        [
            175.1190,
            244.1656,
            315.2027,
            402.2347,
            471.2489,  # Residual unfragmented precursor inside window -> stripped
            529.2980,
            612.3464,
            701.3941,
            788.4261,
            875.4581,
            962.4901,
        ],
        dtype=np.float64,
    )
    frag_int_base = np.full(frag_mz_base.size, 2.5e4, dtype=np.float32)

    # MS2 scan 102 (window 473.0 +/- 1.0 Th, RT = 12.510 min): nearly empty noise scan
    # (only 2 peaks -> should be skipped cleanly).
    empty_mz = np.array([155.08, 212.11], dtype=np.float64)
    empty_int = np.array([120.0, 95.0], dtype=np.float32)

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <instrumentConfigurationList count="2">
    <instrumentConfiguration id="IC1">
      <cvParam accession="MS:1000484" name="orbitrap" value=""/>
    </instrumentConfiguration>
    <instrumentConfiguration id="IC2">
      <cvParam accession="MS:1003379" name="Orbitrap Astral" value=""/>
    </instrumentConfiguration>
  </instrumentConfigurationList>
  <run id="AstralTestRun">
    <spectrumList count="3">
      <spectrum index="0"
                id="controllerType=0 controllerNumber=1 scan=100"
                defaultArrayLength="{ms1_mz.size}">
        <cvParam accession="MS:1000511" name="ms level" value="1"/>
        <cvParam accession="MS:1000127" name="centroid spectrum" value=""/>
        <scanList count="1">
          <scan>
            <cvParam accession="MS:1000016" name="scan start time"
                     value="12.5" unitAccession="UO:0000031" unitName="minute"/>
            <cvParam accession="MS:1000512" name="filter string"
                     value="FTMS + c NSI Full ms [380.0000-980.0000]"/>
          </scan>
        </scanList>
        <binaryDataArrayList count="2">
          <binaryDataArray>
            <cvParam accession="MS:1000523" name="64-bit float"/>
            <cvParam accession="MS:1000574" name="zlib compression"/>
            <cvParam accession="MS:1000514" name="m/z array"/>
            <binary>{_encode_zlib_f64(ms1_mz)}</binary>
          </binaryDataArray>
          <binaryDataArray>
            <cvParam accession="MS:1000521" name="32-bit float"/>
            <cvParam accession="MS:1000574" name="zlib compression"/>
            <cvParam accession="MS:1000515" name="intensity array"/>
            <binary>{_encode_zlib_f32(ms1_int)}</binary>
          </binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
      <spectrum index="1"
                id="controllerType=0 controllerNumber=1 scan=101"
                defaultArrayLength="{frag_mz_base.size}">
        <cvParam accession="MS:1000511" name="ms level" value="2"/>
        <cvParam accession="MS:1000127" name="centroid spectrum" value=""/>
        <scanList count="1">
          <scan>
            <cvParam accession="MS:1000016" name="scan start time"
                     value="12.505" unitAccession="UO:0000031" unitName="minute"/>
            <cvParam accession="MS:1000512" name="filter string"
                     value="ASTMS + c NSI Full ms2 471.0000@hcd25.00"/>
          </scan>
        </scanList>
        <precursorList count="1">
          <precursor>
            <isolationWindow>
              <cvParam accession="MS:1000827"
                       name="isolation window target m/z" value="471.0"/>
              <cvParam accession="MS:1000828"
                       name="isolation window lower offset" value="1.0"/>
              <cvParam accession="MS:1000829"
                       name="isolation window upper offset" value="1.0"/>
            </isolationWindow>
          </precursor>
        </precursorList>
        <binaryDataArrayList count="2">
          <binaryDataArray>
            <cvParam accession="MS:1000523" name="64-bit float"/>
            <cvParam accession="MS:1000574" name="zlib compression"/>
            <cvParam accession="MS:1000514" name="m/z array"/>
            <binary>{_encode_zlib_f64(frag_mz_base)}</binary>
          </binaryDataArray>
          <binaryDataArray>
            <cvParam accession="MS:1000521" name="32-bit float"/>
            <cvParam accession="MS:1000574" name="zlib compression"/>
            <cvParam accession="MS:1000515" name="intensity array"/>
            <binary>{_encode_zlib_f32(frag_int_base)}</binary>
          </binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
      <spectrum index="2"
                id="controllerType=0 controllerNumber=1 scan=102"
                defaultArrayLength="2">
        <cvParam accession="MS:1000511" name="ms level" value="2"/>
        <cvParam accession="MS:1000127" name="centroid spectrum" value=""/>
        <scanList count="1">
          <scan>
            <cvParam accession="MS:1000016" name="scan start time"
                     value="12.510" unitAccession="UO:0000031" unitName="minute"/>
            <cvParam accession="MS:1000512" name="filter string"
                     value="ASTMS + c NSI Full ms2 473.0000@hcd25.00"/>
          </scan>
        </scanList>
        <precursorList count="1">
          <precursor>
            <isolationWindow>
              <cvParam accession="MS:1000827"
                       name="isolation window target m/z" value="473.0"/>
              <cvParam accession="MS:1000828"
                       name="isolation window lower offset" value="1.0"/>
              <cvParam accession="MS:1000829"
                       name="isolation window upper offset" value="1.0"/>
            </isolationWindow>
          </precursor>
        </precursorList>
        <binaryDataArrayList count="2">
          <binaryDataArray>
            <cvParam accession="MS:1000523" name="64-bit float"/>
            <cvParam accession="MS:1000574" name="zlib compression"/>
            <cvParam accession="MS:1000514" name="m/z array"/>
            <binary>{_encode_zlib_f64(empty_mz)}</binary>
          </binaryDataArray>
          <binaryDataArray>
            <cvParam accession="MS:1000521" name="32-bit float"/>
            <cvParam accession="MS:1000574" name="zlib compression"/>
            <cvParam accession="MS:1000515" name="intensity array"/>
            <binary>{_encode_zlib_f32(empty_int)}</binary>
          </binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
    </spectrumList>
  </run>
</mzML>
"""
    if compress_gz:
        with gzip.open(dest, "wt", encoding="utf-8") as fh:
            fh.write(xml)
    else:
        dest.write_text(xml, encoding="utf-8")


def test_end_to_end_cli_astral_mzml_to_mascot_mgf(tmp_path: Path) -> None:
    """Verify CLI converts Astral .mzML.gz into Mascot 3.2 multi-PEPMASS MGF."""
    mzml_gz = tmp_path / "AstralHeLa_2Th.mzML.gz"
    out_mgf = tmp_path / "AstralHeLa_2Th_mascotdia.mgf"
    _write_synthetic_astral_mzml(mzml_gz, compress_gz=True)

    run = load_mzml(mzml_gz)
    assert run.is_astral
    assert run.n_ms1 == 1
    assert run.n_ms2 == 2
    np.testing.assert_allclose(run.rt_seconds, [750.0, 750.3, 750.6], atol=1e-4)

    # Execute CLI `inspect` and `convert` commands directly.
    app(["inspect", str(mzml_gz)], result_action="return_value")
    app(
        ["convert", str(mzml_gz), "-o", str(out_mgf), "--preset", "auto"],
        result_action="return_value",
    )

    assert out_mgf.exists()
    content = out_mgf.read_text(encoding="utf-8")
    assert "DATA_INDEPENDENT_ACQUISITION=1" in content
    assert content.count("BEGIN IONS") == 1  # Empty scan 102 skipped
    assert "SCANS=101" in content
    assert "RTINSECONDS=750.3000" in content

    pepmass_lines = [
        line for line in content.splitlines() if line.startswith("PEPMASS=")
    ]
    assert len(pepmass_lines) == 3
    assert any("470.24120" in line and line.endswith(" 2+") for line in pepmass_lines)
    assert any("471.24890" in line and line.endswith(" 3+") for line in pepmass_lines)
    assert any("471.90150" in line and line.endswith(" 2+") for line in pepmass_lines)

    # Unfragmented precursor peak at 471.2489 inside [470, 472] stripped from fragments.
    frag_lines = [line for line in content.splitlines() if line and line[0].isdigit()]
    assert len(frag_lines) == 10
    assert not any(line.startswith("471.2489") for line in frag_lines)


def test_astral_scale_throughput_10k_scans() -> None:
    """Benchmark Numba pipeline throughput on 10,000 synthetic Astral DIA MS2 scans."""
    n_cycles = 50
    n_win_per_cycle = 200  # 50 * 200 = 10,000 MS2 scans + 50 MS1 scans
    n_scans = n_cycles * (1 + n_win_per_cycle)

    # Build reusable MS1 (60 precursors across 400-800 m/z) and 15-peak MS2 scans.
    ms1_clusters = [
        _cluster(401.25 + 6.0 * k, 2 if k % 2 == 0 else 3, 2.0e5) for k in range(60)
    ]
    ms1_mz = np.concatenate([c[0] for c in ms1_clusters])
    ms1_int = np.concatenate([c[1] for c in ms1_clusters])
    order = np.argsort(ms1_mz)
    ms1_mz = ms1_mz[order]
    ms1_int = ms1_int[order]

    ms2_mz = np.linspace(160.12, 920.48, 15, dtype=np.float64)
    ms2_int = np.full(15, 1.5e4, dtype=np.float32)

    scan_numbers = np.arange(1, n_scans + 1, dtype=np.int32)
    ms_levels = np.empty(n_scans, dtype=np.int8)
    rt_seconds = np.linspace(0.0, 900.0, n_scans, dtype=np.float64)
    iso_lo = np.full(n_scans, -1.0, dtype=np.float64)
    iso_hi = np.full(n_scans, -1.0, dtype=np.float64)
    counts = np.empty(n_scans, dtype=np.int64)
    mz_blocks: list[np.ndarray] = []
    int_blocks: list[np.ndarray] = []

    idx = 0
    for _ in range(n_cycles):
        ms_levels[idx] = 1
        counts[idx] = ms1_mz.size
        mz_blocks.append(ms1_mz)
        int_blocks.append(ms1_int)
        idx += 1
        for w in range(n_win_per_cycle):
            ms_levels[idx] = 2
            lo = 400.0 + 2.0 * w
            iso_lo[idx] = lo
            iso_hi[idx] = lo + 2.0
            counts[idx] = ms2_mz.size
            mz_blocks.append(ms2_mz)
            int_blocks.append(ms2_int)
            idx += 1

    offsets = np.empty(n_scans + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    run = MSRun(
        source_name="astral_10k_bench",
        scan_numbers=scan_numbers,
        ms_levels=ms_levels,
        rt_seconds=rt_seconds,
        isolation_lower_mz=iso_lo,
        isolation_upper_mz=iso_hi,
        analyzers=("Astral", "FTMS"),
        peak_offsets=offsets,
        peak_mz=np.concatenate(mz_blocks),
        peak_intensity=np.concatenate(int_blocks),
    )

    cfg = ConversionConfig.from_preset("astral")
    t0 = time.perf_counter()
    batch = process_dia_run(run, cfg)
    dt = time.perf_counter() - t0

    assert batch.prec_mz.shape[0] >= 2500
    assert dt < 5.0  # 10,000 Astral MS2 scans should complete in well under 1-2s


def test_profile_centroiding_and_multipart_mgf_splitting(tmp_path: Path) -> None:
    """Verify parabolic profile centroiding and --split-queries multipart MGF export."""
    # Sample continuous Gaussian profile peaks around a 2+ cluster (500.2500, 500.7517).
    grid = np.linspace(500.0, 501.5, 1501, dtype=np.float64)
    sigma = 0.004
    prof_int = (
        2.0e5 * np.exp(-0.5 * ((grid - 500.2500) / sigma) ** 2)
        + 1.08e5 * np.exp(-0.5 * ((grid - 500.7517) / sigma) ** 2)
        + 3.6e4 * np.exp(-0.5 * ((grid - 501.2534) / sigma) ** 2)
    ).astype(np.float32)
    prof_int[prof_int < 10.0] = 0.0

    frag_mz = np.linspace(180.1, 820.4, 10, dtype=np.float64)
    frag_int = np.full(10, 1.2e4, dtype=np.float32)

    mzml_path = tmp_path / "ProfileOrbitrap.mzML"
    mzml_path.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <run id="ProfileTest">
    <spectrumList count="3">
      <spectrum index="0" id="scan=1" defaultArrayLength="{grid.size}">
        <cvParam accession="MS:1000511" name="ms level" value="1"/>
        <cvParam accession="MS:1000128" name="profile spectrum" value=""/>
        <scanList count="1">
          <scan>
            <cvParam accession="MS:1000016" name="scan start time"
                     value="100.0" unitAccession="UO:0000010" unitName="second"/>
          </scan>
        </scanList>
        <binaryDataArrayList count="2">
          <binaryDataArray>
            <cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/>
            <cvParam accession="MS:1000514"/>
            <binary>{_encode_zlib_f64(grid)}</binary>
          </binaryDataArray>
          <binaryDataArray>
            <cvParam accession="MS:1000521"/><cvParam accession="MS:1000574"/>
            <cvParam accession="MS:1000515"/>
            <binary>{_encode_zlib_f32(prof_int)}</binary>
          </binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
      <spectrum index="1" id="scan=2" defaultArrayLength="10">
        <cvParam accession="MS:1000511" name="ms level" value="2"/>
        <cvParam accession="MS:1000127" name="centroid spectrum" value=""/>
        <scanList count="1">
          <scan>
            <cvParam accession="MS:1000016" name="scan start time"
                     value="100.2" unitAccession="UO:0000010" unitName="second"/>
          </scan>
        </scanList>
        <precursorList count="1"><precursor><isolationWindow>
          <cvParam accession="MS:1000827" value="500.0"/>
          <cvParam accession="MS:1000828" value="4.0"/>
          <cvParam accession="MS:1000829" value="4.0"/>
        </isolationWindow></precursor></precursorList>
        <binaryDataArrayList count="2">
          <binaryDataArray>
            <cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/>
            <cvParam accession="MS:1000514"/>
            <binary>{_encode_zlib_f64(frag_mz)}</binary>
          </binaryDataArray>
          <binaryDataArray>
            <cvParam accession="MS:1000521"/><cvParam accession="MS:1000574"/>
            <cvParam accession="MS:1000515"/>
            <binary>{_encode_zlib_f32(frag_int)}</binary>
          </binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
      <spectrum index="2" id="scan=3" defaultArrayLength="10">
        <cvParam accession="MS:1000511" name="ms level" value="2"/>
        <cvParam accession="MS:1000127" name="centroid spectrum" value=""/>
        <scanList count="1">
          <scan>
            <cvParam accession="MS:1000016" name="scan start time"
                     value="100.4" unitAccession="UO:0000010" unitName="second"/>
          </scan>
        </scanList>
        <precursorList count="1"><precursor><isolationWindow>
          <cvParam accession="MS:1000827" value="500.0"/>
          <cvParam accession="MS:1000828" value="4.0"/>
          <cvParam accession="MS:1000829" value="4.0"/>
        </isolationWindow></precursor></precursorList>
        <binaryDataArrayList count="2">
          <binaryDataArray>
            <cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/>
            <cvParam accession="MS:1000514"/>
            <binary>{_encode_zlib_f64(frag_mz)}</binary>
          </binaryDataArray>
          <binaryDataArray>
            <cvParam accession="MS:1000521"/><cvParam accession="MS:1000574"/>
            <cvParam accession="MS:1000515"/>
            <binary>{_encode_zlib_f32(frag_int)}</binary>
          </binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
    </spectrumList>
  </run>
</mzML>
""",
        encoding="utf-8",
    )

    out_base = tmp_path / "split_out.mgf"
    app(
        [
            "convert",
            str(mzml_path),
            "-o",
            str(out_base),
            "--split-queries",
            "1",
            "--no-complementary",
        ],
        result_action="return_value",
    )

    part1 = tmp_path / "split_out_part01.mgf"
    part2 = tmp_path / "split_out_part02.mgf"
    assert part1.exists() and part2.exists()
    p1_text = part1.read_text(encoding="utf-8")
    assert "DATA_INDEPENDENT_ACQUISITION=1" in p1_text
    assert "PEPMASS=500.2500" in p1_text
