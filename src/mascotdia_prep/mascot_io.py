"""Parsers for Mascot Server 3.2 CSV, mzIdentML (.mzid/.mzid.gz), and .dat results."""

from __future__ import annotations

import csv
import gzip
import math
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from loguru import logger
from lxml import etree

_TITLE_OUR_RE = re.compile(
    r"^(?P<run>.+?)\.(?P<scan>\d+)\.\d+\.\s*\(rt=(?P<rt>[0-9.]+)s",
)
_TITLE_RT_RE = re.compile(r"rt[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*(s|sec|min)?", re.I)
_TITLE_SCAN_RE = re.compile(r"(?:scan[=\s]+|\.(\d+)\.\1)(?P<sc>\d+)?", re.I)
_MOD_CLEAN_RE = re.compile(r"\s*\([^)]*\)\s*$")
_DECOY_PREFIXES = ("DECOY_", "REV_", "rev_", "XXX_", "###REV###", "RANDOM_")

# Common mass-delta to Unimod/ProForma standard modification name fallbacks.
_MASS_TO_UNIMOD: tuple[tuple[float, str, set[str]], ...] = (
    (57.021464, "Carbamidomethyl", {"C", "N-term"}),
    (15.994915, "Oxidation", {"M", "W", "P", "H", "F", "Y"}),
    (42.010565, "Acetyl", {"N-term", "K", "S", "T"}),
    (79.966331, "Phospho", {"S", "T", "Y", "H", "D"}),
    (0.984016, "Deamidated", {"N", "Q", "R"}),
    (-17.026549, "Gln->pyro-Glu", {"Q", "N-term"}),
    (-18.010565, "Glu->pyro-Glu", {"E", "N-term"}),
    (14.015650, "Methyl", {"K", "R", "N-term", "C-term", "D", "E"}),
    (28.031300, "Dimethyl", {"K", "R", "N-term"}),
    (42.046950, "Trimethyl", {"K", "R"}),
    (114.042927, "GG", {"K", "S", "T", "C", "N-term"}),
    (43.005814, "Carbamyl", {"K", "N-term", "R", "C"}),
    (27.994915, "Formyl", {"N-term", "K", "S", "T"}),
    (229.162932, "TMT6plex", {"K", "N-term"}),
    (304.207146, "TMTpro", {"K", "N-term"}),
)

# Digit encoding used in Mascot's variable modification position string (1..9, A..W).
_MASCOT_POS_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(slots=True, frozen=True)
class FixedModRule:
    """Fixed modification rule extracted from Mascot search parameters."""

    unimod_name: str
    targets: frozenset[str]  # Residue letters e.g. {"C"}, or {"N-term"} / {"C-term"}


@dataclass(slots=True, frozen=True)
class MascotPSM:
    """Validated Peptide-Spectrum Match standardized to ProForma precursor-ion format.

    Attributes:
        run_name: Source MS run stem (without `.raw`/`.mzML`/`.mgf` extension).
        scan_number: Instrument scan number (`0` if unrecorded).
        rt_seconds: Spectrum retention time in seconds (`0.0` if unrecorded).
        stripped_sequence: Bare amino-acid sequence without modifications.
        modified_sequence: ProForma 2.0 modified sequence (e.g. `AC[Carbamidomethyl]K`).
        charge: Positive integer precursor charge state.
        exp_mz: Experimental precursor m/z (`0.0` if unrecorded).
        score: Mascot ions score or rescoring discriminant score.
        q_value: Estimated FDR q-value (`<= fdr_threshold`).
        proteins: Sorted tuple of clean target protein accessions.
    """

    run_name: str
    scan_number: int
    rt_seconds: float
    stripped_sequence: str
    modified_sequence: str
    charge: int
    exp_mz: float
    score: float
    q_value: float
    proteins: tuple[str, ...]


def is_decoy_accession(accession: str) -> bool:
    """Return True if a protein accession carries a standard decoy/reverse prefix."""
    acc = accession.strip()
    return any(acc.startswith(pref) for pref in _DECOY_PREFIXES)


def load_fasta_accession_map(fasta_path: Path) -> dict[str, str]:
    """Build a lookup from bare accession / entry IDs to full `sp|ACC|ID_SPECIES` token.

    Ensures that even if Mascot Database Manager parsed only `P02994` instead of
    `sp|P02994|EF1A_YEAST`, the full ProteoBench species-tagged identifier is restored.
    """
    mapping: dict[str, str] = {}
    with fasta_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            token = line[1:].strip().split(None, 1)[0]
            if not token:
                continue
            mapping[token] = token
            if "|" in token:
                parts = token.split("|")
                for part in parts[1:]:
                    if part and part not in mapping:
                        mapping[part] = token
    return mapping


def remap_psm_accessions(
    psms: list[MascotPSM],
    acc_map: dict[str, str],
) -> list[MascotPSM]:
    """Enrich PSM protein accessions using `acc_map` from a ProteoBench FASTA."""
    if not acc_map:
        return psms
    remapped: list[MascotPSM] = []
    n_enriched = 0
    for psm in psms:
        new_prots = tuple(sorted({acc_map.get(p, p) for p in psm.proteins}))
        if new_prots != psm.proteins:
            n_enriched += 1
        remapped.append(
            MascotPSM(
                run_name=psm.run_name,
                scan_number=psm.scan_number,
                rt_seconds=psm.rt_seconds,
                stripped_sequence=psm.stripped_sequence,
                modified_sequence=psm.modified_sequence,
                charge=psm.charge,
                exp_mz=psm.exp_mz,
                score=psm.score,
                q_value=psm.q_value,
                proteins=new_prots,
            )
        )
    if n_enriched > 0:
        logger.info(
            "Restored full species-tagged FASTA identifiers on {} PSMs.", n_enriched
        )
    return remapped


def normalize_mod_name(
    raw_name: str | None,
    mass_delta: float | None = None,
    residue: str = "",
) -> str:
    """Normalize a Mascot/Unimod modification string or mass delta to ProForma tag.

    Examples:
        `normalize_mod_name("Oxidation (M)")` -> `"Oxidation"`
        `normalize_mod_name("Carbamidomethyl (C)")` -> `"Carbamidomethyl"`
        `normalize_mod_name(None, 57.0215, "C")` -> `"Carbamidomethyl"`
    """
    if raw_name:
        cleaned = _MOD_CLEAN_RE.sub("", raw_name.strip())
        if cleaned and cleaned.lower() != "unknown":
            return cleaned

    if mass_delta is not None and math.isfinite(mass_delta):
        for ref_mass, name, allowed in _MASS_TO_UNIMOD:
            if abs(mass_delta - ref_mass) <= 0.015 and (
                not residue or residue in allowed or "N-term" in allowed
            ):
                return name
        sign = "+" if mass_delta >= 0.0 else ""
        return f"{sign}{mass_delta:.4f}"

    return "Unknown"


def parse_fixed_mod_rule(spec: str) -> FixedModRule | None:
    """Parse a Mascot fixed-modification specification like `'Carbamidomethyl (C)'`."""
    spec = spec.strip()
    if not spec:
        return None
    m = re.match(r"^(.+?)\s*\(([^)]+)\)\s*$", spec)
    if not m:
        return None
    mod_name = m.group(1).strip()
    target_raw = m.group(2).strip()
    lower_t = target_raw.lower()
    if "n-term" in lower_t:
        targets = frozenset({"N-term"})
    elif "c-term" in lower_t:
        targets = frozenset({"C-term"})
    else:
        letters = {ch for ch in target_raw.upper() if "A" <= ch <= "Z"}
        if not letters:
            return None
        targets = frozenset(letters)
    return FixedModRule(unimod_name=mod_name, targets=targets)


def build_proforma_sequence(
    stripped_seq: str,
    localized_mods: dict[int, list[str]],
    fixed_rules: list[FixedModRule] | None = None,
) -> str:
    """Construct a ProForma 2.0 modified peptide string.

    Args:
        stripped_seq: Clean uppercase amino-acid sequence (length `L`).
        localized_mods: Mapping from 0-based/1-based ProForma position (`0` = N-term,
            `1..L` = residue index, `L + 1` = C-term) to list of Unimod names.
        fixed_rules: Optional fixed modification rules (applied when a residue or
            terminus does not already carry that modification).

    Returns:
        ProForma string such as `AC[Carbamidomethyl]DM[Oxidation]K` or
        `[Acetyl]-MPEPTIDER`.
    """
    seq = stripped_seq.strip().upper()
    length = len(seq)
    mods_by_pos: dict[int, list[str]] = {
        pos: list(names) for pos, names in localized_mods.items() if names
    }

    if fixed_rules:
        for rule in fixed_rules:
            if "N-term" in rule.targets:
                cur = mods_by_pos.setdefault(0, [])
                if rule.unimod_name not in cur:
                    cur.insert(0, rule.unimod_name)
            if "C-term" in rule.targets:
                cur = mods_by_pos.setdefault(length + 1, [])
                if rule.unimod_name not in cur:
                    cur.append(rule.unimod_name)
            for idx, aa in enumerate(seq, start=1):
                if aa in rule.targets:
                    cur = mods_by_pos.setdefault(idx, [])
                    if rule.unimod_name not in cur:
                        cur.insert(0, rule.unimod_name)

    parts: list[str] = []
    if 0 in mods_by_pos:
        nterm_tags = "".join(f"[{m}]" for m in mods_by_pos[0])
        parts.append(f"{nterm_tags}-")

    for idx, aa in enumerate(seq, start=1):
        parts.append(aa)
        if idx in mods_by_pos:
            for m in mods_by_pos[idx]:
                parts.append(f"[{m}]")

    if (length + 1) in mods_by_pos:
        cterm_tags = "".join(f"[{m}]" for m in mods_by_pos[length + 1])
        parts.append(f"-{cterm_tags}")

    return "".join(parts)


def _strip_run_suffix(name: str) -> str:
    """Normalize run name by stripping common raw/mzML/mascotdia suffixes."""
    out = Path(name.strip()).name
    for suf in (
        ".mzML.gz",
        ".mzml.gz",
        ".mgf.gz",
        ".MGF.gz",
        ".mzML",
        ".mzml",
        ".mgf",
        ".MGF",
        ".raw",
        ".RAW",
        "_mascotdia",
    ):
        if out.endswith(suf):
            out = out[: -len(suf)]
    # Strip `_part01` suffix from split MGFs so part files map back to the parent RAW.
    out = re.sub(r"_part\d+$", "", out)
    return out


def parse_spectrum_title(
    title: str,
    fallback_run: str,
) -> tuple[str, int, float]:
    """Extract `(run_name, scan_number, rt_seconds)` from a spectrum title."""
    decoded = urllib.parse.unquote(title).strip()
    m_our = _TITLE_OUR_RE.match(decoded)
    if m_our:
        return (
            _strip_run_suffix(m_our.group("run")),
            int(m_our.group("scan")),
            float(m_our.group("rt")),
        )

    run_name = _strip_run_suffix(fallback_run)
    if "." in decoded:
        prefix = decoded.split(".", 1)[0]
        if prefix and " " not in prefix and "=" not in prefix:
            run_name = _strip_run_suffix(prefix)

    scan_no = 0
    m_scan = re.search(r"scan[=\s]+(\d+)", decoded, re.I)
    if m_scan:
        scan_no = int(m_scan.group(1))
    else:
        m_dta = re.match(r"^[^.]+\.(\d+)\.\d+\.", decoded)
        if m_dta:
            scan_no = int(m_dta.group(1))

    rt_sec = 0.0
    m_rt = _TITLE_RT_RE.search(decoded)
    if m_rt:
        val = float(m_rt.group(1))
        unit = (m_rt.group(2) or "s").lower()
        rt_sec = val * 60.0 if unit.startswith("m") else val

    return run_name, scan_no, rt_sec


def _decode_mascot_pos_string(
    pos_str: str,
    seq_len: int,
    var_mod_table: dict[int, str],
    var_mods_summary: str = "",
) -> dict[int, list[str]]:
    """Decode Mascot's `0.000100.0` variable modification digit string."""
    clean = pos_str.strip()
    localized: dict[int, list[str]] = {}
    if not clean:
        return localized

    # Standard Mascot format: `<nterm>.<residues>.<cterm>` (e.g. `0.001020.0`).
    if "." in clean:
        segs = clean.split(".")
        if len(segs) == 3:
            nterm_ch, body, cterm_ch = segs[0], segs[1], segs[2]
        else:
            nterm_ch, body, cterm_ch = "0", clean.replace(".", ""), "0"
    elif len(clean) == seq_len + 2:
        nterm_ch, body, cterm_ch = clean[0], clean[1:-1], clean[-1]
    else:
        nterm_ch, body, cterm_ch = "0", clean, "0"

    # Fallback if var_mod_table wasn't listed in header: infer single mod name from
    # CSV `pep_var_mod` summary (e.g. `"Oxidation (M)"` or `"2 Oxidation (M)"`).
    fallback_single: str | None = None
    if not var_mod_table and var_mods_summary and ";" not in var_mods_summary:
        stripped = re.sub(r"^\d+\s+", "", var_mods_summary.strip())
        if stripped:
            fallback_single = normalize_mod_name(stripped)

    def _lookup(ch: str) -> str | None:
        if ch == "0":
            return None
        idx = _MASCOT_POS_CHARS.find(ch.upper())
        if idx <= 0:
            return None
        if idx in var_mod_table:
            return var_mod_table[idx]
        return fallback_single

    nm = _lookup(nterm_ch[-1] if nterm_ch else "0")
    if nm:
        localized.setdefault(0, []).append(nm)

    for pos, ch in enumerate(body[:seq_len], start=1):
        rm = _lookup(ch)
        if rm:
            localized.setdefault(pos, []).append(rm)

    cm = _lookup(cterm_ch[0] if cterm_ch else "0")
    if cm:
        localized.setdefault(seq_len + 1, []).append(cm)

    return localized


def _compute_tdc_qvalues(
    scores: list[float],
    is_decoy: list[bool],
) -> np.ndarray:
    """Compute monotone target-decoy competition q-values from descending scores."""
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    arr_s = np.asarray(scores, dtype=np.float64)
    arr_d = np.asarray(is_decoy, dtype=np.bool_)
    order = np.argsort(-arr_s, kind="mergesort")

    q_sorted = np.empty(n, dtype=np.float64)
    n_t = 0
    n_d = 0
    for idx in range(n):
        if arr_d[order[idx]]:
            n_d += 1
        else:
            n_t += 1
        q_sorted[idx] = float(n_d + 1) / float(max(1, n_t))

    # Enforce monotonicity from bottom to top.
    running_min = 1.0
    for idx in range(n - 1, -1, -1):
        if q_sorted[idx] < running_min:
            running_min = q_sorted[idx]
        else:
            q_sorted[idx] = running_min

    out = np.empty(n, dtype=np.float64)
    out[order] = q_sorted
    return out


def parse_mascot_results(
    path: Path,
    fdr_threshold: float = 0.01,
    run_name_override: str | None = None,
) -> list[MascotPSM]:
    """Parse validated target PSMs from a Mascot `.mzid`, `.csv`, or `.dat` file.

    Args:
        path: Path to Mascot `.mzid`, `.mzid.gz`, `.csv`, or `.dat`.
        fdr_threshold: Maximum FDR q-value (or expectation fallback) retained.
        run_name_override: Optional explicit run stem override.

    Returns:
        List of target `MascotPSM` records passing `fdr_threshold`.
    """
    if not path.exists():
        raise FileNotFoundError(f"Mascot result file does not exist: {path}")

    lname = path.name.lower()
    if lname.endswith(".mzid") or lname.endswith(".mzid.gz"):
        return parse_mascot_mzid(path, fdr_threshold, run_name_override)
    if lname.endswith(".csv"):
        return parse_mascot_csv(path, fdr_threshold, run_name_override)
    if lname.endswith(".dat"):
        return parse_mascot_dat(path, fdr_threshold, run_name_override)

    raise ValueError(
        f"Unsupported Mascot result format '{path.name}'. Expected .mzid, .mzid.gz, "
        ".csv, or .dat."
    )


def parse_mascot_mzid(
    path: Path,
    fdr_threshold: float = 0.01,
    run_name_override: str | None = None,
) -> list[MascotPSM]:
    """Parse Mascot `mzIdentML` (`.mzid` / `.mzid.gz`) including Percolator q-values."""
    fallback_run = run_name_override or _strip_run_suffix(path.stem)
    fh: BinaryIO
    if path.name.lower().endswith(".gz"):
        fh = gzip.open(path, "rb")  # type: ignore[assignment]
    else:
        fh = path.open("rb")

    db_seq_acc: dict[str, str] = {}
    peptides: dict[str, tuple[str, str]] = {}
    pep_ev: dict[str, tuple[str, bool]] = {}

    raw_records: list[
        tuple[
            str,
            int,
            float,
            str,
            str,
            int,
            float,
            float,
            float | None,
            bool,
            bool,
            tuple[str, ...],
        ]
    ] = []
    saw_explicit_qval = False
    saw_pass_false = False

    with fh:
        context = etree.iterparse(
            fh,
            events=("end",),
            tag=(
                "{*}DBSequence",
                "{*}Peptide",
                "{*}PeptideEvidence",
                "{*}SpectrumIdentificationResult",
            ),
        )
        for _, elem in context:
            lname = etree.QName(elem).localname
            if lname == "DBSequence":
                seq_id = elem.get("id", "")
                acc = elem.get("accession", "")
                if seq_id and acc:
                    db_seq_acc[seq_id] = acc
                elem.clear()

            elif lname == "Peptide":
                pep_id = elem.get("id", "")
                seq_el = elem.find("{*}PeptideSequence")
                raw_seq = (
                    (seq_el.text or "").strip().upper() if seq_el is not None else ""
                )
                loc_mods: dict[int, list[str]] = {}
                for mod_el in elem.findall("{*}Modification"):
                    loc = int(mod_el.get("location", "0"))
                    delta_str = mod_el.get("monoisotopicMassDelta")
                    delta_val = float(delta_str) if delta_str is not None else None
                    res_attr = mod_el.get("residues", "")
                    if not res_attr and 1 <= loc <= len(raw_seq):
                        res_attr = raw_seq[loc - 1]
                    cv_name: str | None = None
                    for cv in mod_el.findall("{*}cvParam"):
                        n_attr = cv.get("name", "")
                        if n_attr and n_attr.lower() != "unknown modification":
                            cv_name = n_attr
                            break
                    mod_tag = normalize_mod_name(cv_name, delta_val, res_attr)
                    loc_mods.setdefault(loc, []).append(mod_tag)
                proforma = build_proforma_sequence(raw_seq, loc_mods)
                if pep_id and raw_seq:
                    peptides[pep_id] = (raw_seq, proforma)
                elem.clear()

            elif lname == "PeptideEvidence":
                ev_id = elem.get("id", "")
                db_ref = elem.get("dBSequence_ref", "")
                acc = db_seq_acc.get(db_ref, db_ref)
                is_dec = elem.get(
                    "isDecoy", "false"
                ).lower() == "true" or is_decoy_accession(acc)
                if ev_id:
                    pep_ev[ev_id] = (acc, is_dec)
                elem.clear()

            elif lname == "SpectrumIdentificationResult":
                spec_id = elem.get("spectrumID", "")
                title_str = ""
                sir_rt_s: float | None = None
                sir_scan: int | None = None

                for cv in elem.findall("{*}cvParam"):
                    acc_cv = cv.get("accession", "")
                    val_cv = cv.get("value", "")
                    if acc_cv == "MS:1000796":
                        title_str = val_cv
                    elif (
                        acc_cv in {"MS:1000894", "MS:1000016", "MS:1001114"} and val_cv
                    ):
                        try:
                            rt_v = float(val_cv)
                            u_acc = cv.get("unitAccession", "")
                            u_nm = cv.get("unitName", "").lower()
                            sir_rt_s = (
                                rt_v * 60.0
                                if (u_acc == "UO:0000031" or "min" in u_nm)
                                else rt_v
                            )
                        except ValueError:
                            pass
                    elif acc_cv == "MS:1001115" and val_cv.isdigit():
                        sir_scan = int(val_cv)

                run_nm, sc_from_title, rt_from_title = parse_spectrum_title(
                    title_str or spec_id,
                    fallback_run,
                )
                if run_name_override:
                    run_nm = _strip_run_suffix(run_name_override)
                final_scan = sir_scan if sir_scan is not None else sc_from_title
                final_rt = sir_rt_s if sir_rt_s is not None else rt_from_title

                for sii in elem.findall("{*}SpectrumIdentificationItem"):
                    rank = int(sii.get("rank", "1"))
                    if rank > 1:
                        continue
                    pep_ref = sii.get("peptide_ref", "")
                    if pep_ref not in peptides:
                        continue
                    stripped_seq, proforma_seq = peptides[pep_ref]
                    charge = int(sii.get("chargeState", "0"))
                    exp_mz = float(sii.get("experimentalMassToCharge", "0.0"))
                    pass_thresh = sii.get("passThreshold", "true").lower() == "true"
                    if not pass_thresh:
                        saw_pass_false = True

                    ev_refs = [
                        pe_ref.get("peptideEvidence_ref", "")
                        for pe_ref in sii.findall("{*}PeptideEvidenceRef")
                    ]
                    target_accs: set[str] = set()
                    any_target = False
                    any_ev = False
                    for er in ev_refs:
                        if er in pep_ev:
                            any_ev = True
                            acc_str, dec_flag = pep_ev[er]
                            if not dec_flag and acc_str:
                                any_target = True
                                target_accs.add(acc_str)
                    is_decoy_psm = any_ev and not any_target

                    q_val: float | None = None
                    expect_val: float | None = None
                    score_val = 0.0
                    for cv in list(sii.findall("{*}cvParam")) + list(
                        sii.findall("{*}userParam")
                    ):
                        c_acc = cv.get("accession", "")
                        c_nm = cv.get("name", "").lower()
                        c_val = cv.get("value", "")
                        if not c_val:
                            continue
                        try:
                            fval = float(c_val)
                        except ValueError:
                            continue
                        if (
                            c_acc in {"MS:1001491", "MS:1002054", "MS:1002354"}
                            or "q-value" in c_nm
                            or "q value" in c_nm
                            or c_nm == "qvalue"
                        ):
                            q_val = fval
                            saw_explicit_qval = True
                        elif c_acc == "MS:1001172" or "expectation" in c_nm:
                            expect_val = fval
                        elif c_acc == "MS:1001171" or "mascot:score" in c_nm:
                            score_val = fval
                        elif "percolator:score" in c_nm and score_val == 0.0:
                            score_val = fval

                    if q_val is None and expect_val is not None and not any_ev:
                        q_val = expect_val

                    raw_records.append(
                        (
                            run_nm,
                            final_scan,
                            final_rt,
                            stripped_seq,
                            proforma_seq,
                            charge,
                            exp_mz,
                            score_val,
                            q_val if q_val is not None else expect_val,
                            is_decoy_psm,
                            pass_thresh,
                            tuple(sorted(target_accs)),
                        )
                    )
                elem.clear()

    if not raw_records:
        return []

    has_decoys = any(r[9] for r in raw_records)
    if not saw_explicit_qval and has_decoys and not saw_pass_false:
        tdc_q = _compute_tdc_qvalues(
            [r[7] for r in raw_records],
            [r[9] for r in raw_records],
        )
    else:
        tdc_q = np.empty(0, dtype=np.float64)

    out: list[MascotPSM] = []
    for idx, rec in enumerate(raw_records):
        (
            run_nm,
            sc_no,
            rt_s,
            s_seq,
            p_seq,
            chg,
            emz,
            scr,
            qv_or_exp,
            is_dec,
            pass_th,
            prots,
        ) = rec
        if is_dec or not prots or chg <= 0:
            continue
        if saw_explicit_qval:
            eff_q = qv_or_exp if qv_or_exp is not None else 1.0
            keep = eff_q <= fdr_threshold
        elif saw_pass_false:
            # Mascot mzIdentML encodes the server's 1% Percolator FDR cut directly
            # in `passThreshold="true"`, while `Mascot:expectation value` holds PEP.
            eff_q = qv_or_exp if qv_or_exp is not None else 0.0
            keep = pass_th
        elif tdc_q.size > 0:
            eff_q = float(tdc_q[idx])
            keep = eff_q <= fdr_threshold
        else:
            eff_q = qv_or_exp if qv_or_exp is not None else 1.0
            keep = (eff_q <= fdr_threshold) if pass_th else False

        if keep:
            out.append(
                MascotPSM(
                    run_name=run_nm,
                    scan_number=sc_no,
                    rt_seconds=rt_s,
                    stripped_sequence=s_seq,
                    modified_sequence=p_seq,
                    charge=chg,
                    exp_mz=emz,
                    score=scr,
                    q_value=eff_q,
                    proteins=prots,
                )
            )
    logger.info("Loaded {} validated target PSMs from '{}'.", len(out), path.name)
    return out


def parse_mascot_csv(
    path: Path,
    fdr_threshold: float = 0.01,
    run_name_override: str | None = None,
) -> list[MascotPSM]:
    """Parse Mascot `export_dat_2.pl` CSV exports into `MascotPSM` records."""
    fallback_run = run_name_override or _strip_run_suffix(path.stem)
    fixed_rules: list[FixedModRule] = []
    var_mod_table: dict[int, str] = {}

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    table_start = -1
    in_var_mods = False
    csv_fdr_filtered = False

    for idx, line in enumerate(lines):
        if "prot_acc" in line and "pep_seq" in line:
            table_start = idx
            break
        if not line.strip():
            in_var_mods = False
            continue
        try:
            row = next(csv.reader([line]))
        except StopIteration:
            continue
        if not row:
            continue
        head = row[0].strip().lower()
        if (
            "false discovery rate" in head
            or "target fdr" in head
            or "percolator" in head
        ):
            csv_fdr_filtered = True
        if "fixed modifications" in head:
            for cell in row[1:]:
                for part in cell.split(","):
                    rule = parse_fixed_mod_rule(part)
                    if rule:
                        fixed_rules.append(rule)
        elif "variable modifications" in head:
            in_var_mods = True
            for cell in row[1:]:
                m_inline = re.match(r"^(\d+)\s*[:=]?\s*(.+)$", cell.strip())
                if m_inline:
                    var_mod_table[int(m_inline.group(1))] = normalize_mod_name(
                        m_inline.group(2)
                    )
        elif in_var_mods and row[0].strip().isdigit() and len(row) >= 2:
            var_mod_table[int(row[0].strip())] = normalize_mod_name(row[1])

    if table_start < 0:
        raise ValueError(
            f"Could not find Mascot CSV table header ('prot_acc', 'pep_seq') in {path}"
        )

    reader = csv.DictReader(lines[table_start:])
    # Group protein accessions across rows sharing `(query, seq, mod_pos)`.
    grouped_psms: dict[tuple[str, str, int, str], MascotPSM] = {}
    grouped_prots: dict[tuple[str, str, int, str], set[str]] = {}

    for row in reader:
        raw_seq = (row.get("pep_seq") or "").strip().upper()
        prot_acc = (row.get("prot_acc") or "").strip()
        if not raw_seq or not prot_acc or is_decoy_accession(prot_acc):
            continue

        rank_str = (row.get("pep_rank") or "1").strip()
        if rank_str.isdigit() and int(rank_str) > 1:
            continue

        q_raw: float | None = None
        for q_col in ("pep_qvalue", "percolator_qvalue", "q-value", "q_value"):
            val_s = (row.get(q_col) or "").strip()
            if val_s:
                try:
                    q_raw = float(val_s)
                    break
                except ValueError:
                    pass

        has_explicit_qcol = q_raw is not None
        if q_raw is None:
            exp_s = (row.get("pep_expect") or "").strip()
            if exp_s:
                try:
                    q_raw = float(exp_s)
                except ValueError:
                    pass

        eff_q = q_raw if q_raw is not None else 0.0
        # When Mascot CSV was exported at a Percolator target FDR (e.g. 1%),
        # `pep_expect` holds Percolator PEP (typically <= 0.10 at 1% global FDR).
        max_allowed = (
            fdr_threshold
            if (has_explicit_qcol or not csv_fdr_filtered)
            else max(fdr_threshold, 0.15)
        )
        if q_raw is not None and eff_q > max_allowed:
            continue

        charge = int(float((row.get("pep_exp_z") or "0").strip() or "0"))
        if charge <= 0:
            continue
        exp_mz = float((row.get("pep_exp_mz") or "0.0").strip() or "0.0")
        score = float((row.get("pep_score") or "0.0").strip() or "0.0")

        title = row.get("pep_scan_title") or ""
        run_nm, sc_no, rt_s = parse_spectrum_title(title, fallback_run)
        if run_name_override:
            run_nm = _strip_run_suffix(run_name_override)

        rt_col = (row.get("pep_rt_seconds") or row.get("RTINSECONDS") or "").strip()
        if rt_col:
            try:
                rt_s = float(rt_col)
            except ValueError:
                pass

        pos_str = row.get("pep_var_mod_pos") or row.get("pep_local_mod_pos") or ""
        var_summary = row.get("pep_var_mod") or ""
        loc_mods = _decode_mascot_pos_string(
            pos_str=pos_str,
            seq_len=len(raw_seq),
            var_mod_table=var_mod_table,
            var_mods_summary=var_summary,
        )
        proforma = build_proforma_sequence(raw_seq, loc_mods, fixed_rules)

        query_id = (row.get("pep_query") or str(sc_no)).strip()
        key = (run_nm, query_id, charge, proforma)
        grouped_prots.setdefault(key, set()).add(prot_acc)
        if key not in grouped_psms:
            grouped_psms[key] = MascotPSM(
                run_name=run_nm,
                scan_number=sc_no,
                rt_seconds=rt_s,
                stripped_sequence=raw_seq,
                modified_sequence=proforma,
                charge=charge,
                exp_mz=exp_mz,
                score=score,
                q_value=eff_q,
                proteins=(prot_acc,),
            )

    out: list[MascotPSM] = []
    for key, psm in grouped_psms.items():
        prots = tuple(sorted(grouped_prots[key]))
        out.append(
            MascotPSM(
                run_name=psm.run_name,
                scan_number=psm.scan_number,
                rt_seconds=psm.rt_seconds,
                stripped_sequence=psm.stripped_sequence,
                modified_sequence=psm.modified_sequence,
                charge=psm.charge,
                exp_mz=psm.exp_mz,
                score=psm.score,
                q_value=psm.q_value,
                proteins=prots,
            )
        )
    logger.info("Loaded {} validated target PSMs from '{}'.", len(out), path.name)
    return out


def parse_mascot_dat(
    path: Path,
    fdr_threshold: float = 0.01,
    run_name_override: str | None = None,
) -> list[MascotPSM]:
    """Parse legacy/exported Mascot `.dat` (`dat28` MIME multipart) result files."""
    fallback_run = run_name_override or _strip_run_suffix(path.stem)
    fixed_rules: list[FixedModRule] = []
    var_mod_table: dict[int, str] = {}
    query_exp_mz: dict[int, tuple[float, int]] = {}
    query_meta: dict[int, tuple[str, int, float]] = {}
    target_hits: dict[int, tuple[str, str, float, tuple[str, ...]]] = {}
    decoy_scores: dict[int, float] = {}

    section = ""
    current_query_idx = 0
    q_title = ""
    q_rt: float | None = None
    q_scan: int | None = None

    def _flush_query() -> None:
        nonlocal current_query_idx, q_title, q_rt, q_scan
        if current_query_idx > 0:
            rn, sc_t, rt_t = parse_spectrum_title(q_title, fallback_run)
            if run_name_override:
                rn = _strip_run_suffix(run_name_override)
            query_meta[current_query_idx] = (
                rn,
                q_scan if q_scan is not None else sc_t,
                q_rt if q_rt is not None else rt_t,
            )
        current_query_idx = 0
        q_title = ""
        q_rt = None
        q_scan = None

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if line.startswith("Content-Type:") and 'name="' in line:
                _flush_query()
                section = line.split('name="', 1)[1].split('"', 1)[0]
                if section.startswith("query") and section[5:].isdigit():
                    current_query_idx = int(section[5:])
                continue
            if not line or line.startswith("--"):
                continue

            if section == "parameters":
                if line.startswith("MODS="):
                    for part in line[5:].split(","):
                        rule = parse_fixed_mod_rule(part)
                        if rule:
                            fixed_rules.append(rule)
                elif line.startswith("IT_MODS="):
                    for idx_m, part in enumerate(line[8:].split(","), start=1):
                        if part.strip():
                            var_mod_table[idx_m] = normalize_mod_name(part)
                elif line.startswith("FILE=") and not run_name_override:
                    fallback_run = _strip_run_suffix(line[5:])

            elif section == "masses":
                m_delta = re.match(r"^delta(\d+)=(-?[0-9.]+),\s*(.+)$", line)
                if m_delta:
                    var_mod_table[int(m_delta.group(1))] = normalize_mod_name(
                        m_delta.group(3)
                    )
                elif (
                    line.startswith("FixedMod")
                    and "=" in line
                    and "Residues" not in line
                ):
                    _, val = line.split("=", 1)
                    parts = val.split(",")
                    if len(parts) >= 2:
                        rule = parse_fixed_mod_rule(parts[1])
                        if rule and rule not in fixed_rules:
                            fixed_rules.append(rule)

            elif section == "summary":
                m_qexp = re.match(r"^qexp(\d+)=([0-9.]+),([+-]?\d+|\d+[+-])$", line)
                if m_qexp:
                    q_no = int(m_qexp.group(1))
                    emz = float(m_qexp.group(2))
                    z_s = m_qexp.group(3).replace("+", "").replace("-", "")
                    query_exp_mz[q_no] = (emz, int(z_s) if z_s.isdigit() else 0)

            elif current_query_idx > 0:
                if line.startswith("title="):
                    q_title = line[6:]
                elif line.startswith("rtinseconds="):
                    try:
                        q_rt = float(line[12:])
                    except ValueError:
                        pass
                elif line.startswith("scans="):
                    sc_part = line[6:].split(",")[0].strip()
                    if sc_part.isdigit():
                        q_scan = int(sc_part)

            elif section in {"peptides", "decoy_peptides"}:
                m_p = re.match(r"^q(\d+)_p1=(.+)$", line)
                if not m_p:
                    continue
                q_no = int(m_p.group(1))
                rhs = m_p.group(2)
                if rhs == "-1":
                    continue
                pep_part, *prot_part = rhs.split(";", 1)
                fields = pep_part.split(",")
                if len(fields) < 8:
                    continue
                raw_seq = fields[4].strip().upper()
                pos_str = fields[6].strip()
                try:
                    score = float(fields[7])
                except ValueError:
                    continue

                if section == "decoy_peptides":
                    decoy_scores[q_no] = score
                else:
                    accs: list[str] = []
                    if prot_part:
                        for pm in re.finditer(r'"([^"]+)"', prot_part[0]):
                            acc_c = pm.group(1).strip()
                            if acc_c and not is_decoy_accession(acc_c):
                                accs.append(acc_c)
                    if accs and raw_seq:
                        target_hits[q_no] = (
                            raw_seq,
                            pos_str,
                            score,
                            tuple(sorted(set(accs))),
                        )

        _flush_query()

    if not target_hits:
        return []

    if decoy_scores:
        all_scores: list[float] = []
        all_is_dec: list[bool] = []
        all_qnos: list[int] = []
        for q_no, (_, _, t_scr, _) in target_hits.items():
            d_scr = decoy_scores.get(q_no, -1.0)
            if d_scr > t_scr:
                all_scores.append(d_scr)
                all_is_dec.append(True)
                all_qnos.append(q_no)
            else:
                all_scores.append(t_scr)
                all_is_dec.append(False)
                all_qnos.append(q_no)
        for q_no, d_scr in decoy_scores.items():
            if q_no not in target_hits:
                all_scores.append(d_scr)
                all_is_dec.append(True)
                all_qnos.append(q_no)

        qvals = _compute_tdc_qvalues(all_scores, all_is_dec)
        qno_to_qval = {
            q_no: float(qv)
            for q_no, is_d, qv in zip(all_qnos, all_is_dec, qvals, strict=True)
            if not is_d
        }
    else:
        # Fallback if search ran without decoy section: approximate expectation from
        # Mascot score >= 30 (~0.01 at typical homology threshold 20).
        qno_to_qval = {
            q_no: 0.05 * math.pow(10.0, (20.0 - scr) / 10.0)
            for q_no, (_, _, scr, _) in target_hits.items()
        }

    out: list[MascotPSM] = []
    for q_no, (raw_seq, pos_str, scr, prots) in sorted(target_hits.items()):
        qv = qno_to_qval.get(q_no, 1.0)
        if qv > fdr_threshold:
            continue
        emz, chg = query_exp_mz.get(q_no, (0.0, 0))
        if chg <= 0:
            continue
        rn, sc_no, rt_s = query_meta.get(q_no, (fallback_run, 0, 0.0))
        loc_mods = _decode_mascot_pos_string(pos_str, len(raw_seq), var_mod_table)
        proforma = build_proforma_sequence(raw_seq, loc_mods, fixed_rules)
        out.append(
            MascotPSM(
                run_name=rn,
                scan_number=sc_no,
                rt_seconds=rt_s,
                stripped_sequence=raw_seq,
                modified_sequence=proforma,
                charge=chg,
                exp_mz=emz,
                score=scr,
                q_value=qv,
                proteins=prots,
            )
        )
    logger.info("Loaded {} validated target PSMs from '{}'.", len(out), path.name)
    return out
