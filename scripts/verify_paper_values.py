#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Check every value printed in the paper against the result file it comes from.

Run::

    PYTHONPATH=src:scripts python scripts/verify_paper_values.py --results results

Each row below names the printed value, the file, the path inside it, and how the printed value
is derived from the stored one. Derivations are recomputed here rather than read from a field,
because a derived number -- a chance correction, a ratio, a percentage -- is what goes stale when
its inputs are regenerated and the prose is not.

Comparison is at the precision the paper prints. A printed 0.88 passes on any stored value that
rounds to 0.88, since that is the whole of the claim.

Exit status is 0 when every value agrees and 1 otherwise, so this runs as a release gate.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from dataclasses import dataclass
from math import comb
from pathlib import Path

import numpy as np
import yaml

from representation_analysis.encoders import registry

CHANCE = {"plane": 6, "machine": 3, "operator": 4, "operator_within_one_machine": 3}

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
"""The shipped configs, so a row can check the prose against the config a reader gets."""


def generator_stamp(n_rows: int, pending: list, bad: list) -> dict:
    """Which script wrote `verification.json`, so a stale copy cannot pass as a current one.

    The shipped `verification.json` once held 64 rows, every one `agrees`, while this script was
    at 87 rows with a 12-row pending set: the artefact was the output of an older version and was
    never regenerated. `results/README.md` quoted the script's counts and the JSON beside it
    quoted its own, and nothing compared the two. `check_release.py` reads this block and fails
    when `script_sha256` is not the digest of the file that is actually in `scripts/`.

    The digest is over this source file, so editing any row invalidates every recorded output
    until the gate is re-run. That is the intended behaviour: a row list and its results are one
    artefact, not two.
    """
    source = Path(__file__).resolve().read_bytes()
    return {
        "script": Path(__file__).name,
        "script_sha256": hashlib.sha256(source).hexdigest(),
        "n_checked": n_rows,
        "n_agreeing": n_rows - len(bad) - len(pending),
        "n_pending": len(pending),
        "n_disagreeing": len(bad),
    }


# The published resamples and seed for the interval on the recovered share. Kept here as well as
# in summarise_phase2.py because this gate recomputes the interval rather than reading the field
# the summary stores, for the reason in the docstring above.
RECOVERY_BOOTSTRAP = 20000
RECOVERY_SEED = 0

# Rows the paper prints as "x.xx", reported as `pending` and excluded from the failure count so
# that a placeholder does not fail the build while its derivation stays under test. Under the
# round-40 swap order the summary and the prose change in ONE commit, and the set empties then.
# It is now empty: the swap happened on 12 October.
PENDING = frozenset(
    {
        # EMPTY. It held the twelve fine-tuning rows while the draft printed them as "x.xx" and
        # the SAM-family cells had not run. All nine of those cells completed on 12 October, the
        # summary now covers the fifteen models Section 3 describes, and every one of the twelve
        # rows is measured and gated below.
        #
        # The tex still prints \tbd for them. These rows therefore gate the values Tiago has to
        # paste in, and if what goes into the paper differs from what the summary says, the gate
        # reports it rather than the reader finding it.
        #
        # The family-level p row was never in here. It was, while its input did not exist; once
        # that input was produced the row had to report DISAGREES rather than hide as pending. The
        # disagreement IS the result: the draft printed 0.11 and the measurement is 0.039.
    }
)


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="directory holding the paper's result JSONs",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="optional JSON report of every check"
    )
    return parser.parse_args()


def corrected(value: float, classes: int) -> float:
    """Chance-corrected balanced accuracy, (a - 1/k) / (1 - 1/k), as Section 3 defines it."""
    chance = 1.0 / classes
    return (value - chance) / (1 - chance)


@dataclass(frozen=True)
class Below:
    """A bound, for a row that checks a measurement stays under a limit rather than matching it.

    Most rows here compare a stored value against a value the paper prints. A few check something
    the paper does not print at all -- an internal consistency bound, like the largest disagreement
    permitted between two runs of the same control. Writing those as a printed value forces a
    rounding comparison to express an inequality, and the precision then comes from the literal: a
    bound written ``0.0`` was compared at one decimal, so anything under 0.05 passed while the
    comment beside it said the limit was 0.005.
    """

    bound: float

    def __str__(self) -> str:
        return "< %g" % self.bound


@dataclass(frozen=True)
class Internal:
    """A value checked for consistency that the paper does not print.

    Distinct from :class:`Below`, which is a bound, and from a plain printed value. The comparison
    is the same equality a printed value gets, but the row is reported as ``internal`` and is NOT
    counted in the printed-value total, because counting it would overstate how much of the paper
    the gate covers. A row that tracks no prose must not be able to pass as one that does.
    """

    value: float | str

    def __str__(self) -> str:
        # A string value is how a printed row pins trailing zeros, and an internal row is allowed
        # the same form: "%g" on "0.137" raises, which turned a reclassification into a crash.
        shown = self.value if isinstance(self.value, str) else "%g" % self.value
        return "%s (internal)" % shown


@dataclass(frozen=True)
class Asserts:
    """A boolean that pins a definition or an identity, rather than a value the paper prints.

    Sixteen rows were encoded as a printed value of ``1`` so the equality machinery could carry
    them: "and they are exactly the three the sentence names", "the printed 0.88 is the plain plane
    retention, not the corrected one", "the caption's p<0.001 holds for 16 of 16". Each is a real
    check -- five exist because a printed number was once sourced from the wrong field -- but none
    is a number the paper sets, and counting them as printed values overstated the gate's coverage
    by the same mechanism that :class:`Internal` exists to prevent.

    Three kinds of row, therefore, not two: a printed value, a value the paper does not print, and
    a claim about a value it does.
    """

    holds: bool = True
    covers: str | None = None
    """A printed literal this assertion accounts for, when the prose sets one.

    The caption prints "p<0.001". The row that checks the sign test clears it is an assertion, not
    a printed value, so demoting it would have opened a fresh hole in the reverse check -- 0.001
    printed and covered by nothing. Naming the literal here keeps the reverse check honest without
    inflating the printed total.
    """

    def __str__(self) -> str:
        return "asserted" if self.covers is None else "asserted (covers %s)" % self.covers


def printed_text(printed) -> str:
    """The printed value exactly as the paper sets it, trailing zeros and all.

    Recorded in the report beside the number, because the number alone cannot show it: a row gated
    at three decimals against a printed ``0.010`` appears in ``verification.json`` as ``0.01``,
    which misstates the precision the row was checked at.
    """
    if isinstance(printed, (Below, Internal, Asserts)):
        return str(printed)
    return printed if isinstance(printed, str) else repr(printed)


def bare_printed(printed):
    """The value inside a :class:`Below` or :class:`Internal`, or the value itself.

    ``printed_text`` deliberately returns a decorated string for the report -- "0.137 (internal)".
    Counting decimals on that string gave 14 places, so an internal row was compared at a precision
    that does not exist. The decoration belongs in the report and nowhere else.
    """
    if isinstance(printed, Below):
        return printed.bound
    if isinstance(printed, Internal):
        return printed.value
    if isinstance(printed, Asserts):
        return 1
    return printed


def kind_of(printed) -> str:
    """Which of the three kinds of row this is, from its DECLARATION rather than its outcome.

    The headline counts used to be derived from ``status``, and ``status`` is "DISAGREES" the moment
    a row fails -- so a failing internal row left the internal count and was added to the printed
    count instead. Replacing eleven stored results with rebuilt ones moved the headline from
    81 printed / 7 internal / 17 asserts to 86 / 3 / 16 with the same 105 rows, which reads as five
    new printed values and is nothing of the kind: four internal rows and one assertion failed.

    A count that changes shape when a value fails cannot compare two sets of files, which is what
    the reproduce-or-not table needs it for.
    """
    if isinstance(printed, Internal):
        return "internal"
    if isinstance(printed, Asserts):
        return "asserts"
    return "printed"


def printed_places(printed) -> int:
    """Decimals in the printed value **as printed**, trailing zeros included.

    This has to read a string, not a float. A row written as ``0.010`` is a float the moment the
    module is parsed, and ``str(0.010)`` is ``"0.01"`` -- the trailing zero is gone before anything
    can count it. That made the gate compare a three-decimal printed value at two decimals, so a
    stored 0.0106, which the paper would have to print as 0.011, passed against a printed 0.010.

    So a row whose printed form carries a trailing zero is written as a **string**: ``"0.010"``.
    Floats are still accepted, and are still correct for every value whose printed form has no
    trailing zero, which is most of them.
    """
    value = bare_printed(printed)
    text = value if isinstance(value, str) else repr(value)
    return len(text.split(".")[1]) if "." in text else 0


def printed_number(printed):
    """The printed value as a number, for the report. ``json.dumps`` writes 0.870 as 0.87 anyway."""
    if isinstance(printed, Below):
        return printed.bound
    if isinstance(printed, Internal):
        return printed.value
    if isinstance(printed, Asserts):
        return 1
    return float(printed) if isinstance(printed, str) else printed


def agrees_at_printed_precision(printed, actual) -> bool:
    """Does the stored value round to the printed one, at the decimals the paper prints?

    A :class:`Below` row is an inequality instead: it passes while the measurement is under the
    bound, with no rounding involved.
    """
    if isinstance(printed, Below):
        return float(actual) < printed.bound
    if isinstance(printed, Asserts):
        return bool(actual) is bool(printed.holds)
    # Internal rows used to be compared by exact float equality, which the class docstring already
    # said they were not. The three that existed happened to hold exact values, so the difference
    # never showed; the first rounded value reclassified as internal failed against itself.
    value = bare_printed(printed)
    return round(float(actual), printed_places(printed)) == float(value)


def dig(loaded, path: str):
    node = loaded
    for key in path.split("/"):
        if key:
            node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def _table1_row(loaded, what: str) -> dict:
    """One row of ``table1_intervals.json``, found by the opening of its description.

    Matched on a prefix rather than an index, because the file's row ORDER follows Table 1 and the
    table has been reordered twice. An index would have kept agreeing while reading a different
    quantity.
    """
    matches = [row for row in dig(loaded, "rows") if str(row["what"]).startswith(what)]
    if len(matches) != 1:
        raise KeyError("%d rows in table1_intervals.json start with %r" % (len(matches), what))
    return matches[0]


def mean_over_models(loaded, field: str) -> float:
    rows = dig(loaded, "arm/per_model")
    return sum(row[field] for row in rows.values()) / len(rows)


def count_negative(loaded, field: str) -> int:
    rows = dig(loaded, "arm/per_model")
    return sum(1 for row in rows.values() if row[field] < 0)


# (printed value, file, what it is, how it is derived)
CHECKS = [
    # --- Table 1, block 1: convergence across models ------------------------------------------ #
    (
        0.26,
        "cknna_endpoint_nulls.json",
        "CKA between two models",
        lambda d: dig(d, "means/linear_cka"),
    ),
    (
        0.08,
        "cknna_endpoint_nulls.json",
        "CKA within-category null",
        lambda d: dig(d, "means/linear_cka_within_cell"),
    ),
    (
        0.34,
        "stitch_geometry.json",
        "CKA after a linear map",
        lambda d: dig(d, "summary/S1b_cka/mean_after_map"),
    ),
    (
        0.88,
        "rsa_split.json",
        "RSA of the 17 categories with at least 40 images",
        lambda d: dig(d, "gate_which_categories/paper, min 40/rsa_all"),
    ),
    # Table 1 prints this beside the 0.88 as "(downsampled images / ceiling)". The reverse check
    # against the submitted tex found it printed and covered by no row: the gate was green on 98
    # values while the paper's RSA ceiling went unchecked.
    (
        0.97,
        "rsa_split.json",
        "the RSA ceiling over the same categories",
        lambda d: dig(d, "summary/ceiling/all"),
    ),
    (
        120,
        "agreement_and_rsa_nulls.json",
        "pairs above their own expected agreement",
        lambda d: dig(d, "item3_error_agreement/pairs_above_their_own_expected"),
    ),
    # The family row is GONE because the paper no longer prints it: the submitted tex has zero
    # occurrences of "famil", so the (p=0.11) in Section 4.2 and the "x of x families" in 4.3 were
    # both cut. That retires the gate's only disagreement. The family-level measurement was kept as
    # rebuttal material outside this release, and it supports the paper rather than qualifying it:
    # every printed count stays significant when models are grouped by shared initial weights.
    (
        0.72,
        "agreement_and_rsa_nulls.json",
        "RSA between a model and the downsampled images",
        lambda d: dig(d, "item4_rsa_floor/rsa_against_downsampled_images_mean"),
    ),
    # The per-property retention rows are the MEAN OVER THE 240 ORDERED PAIRS of the per-pair
    # retention, which property_stitch stores directly. Note this is not mean_stitched/mean_own,
    # a ratio of means, which gives 0.956 and 0.951 and matches nothing the paper prints.
    (
        0.95,
        "property_stitch_notext.json",
        "scanner retention, corrected for chance",
        lambda d: dig(d, "summary/scanner/corrected_retention/mean"),
    ),
    (
        0.85,
        "property_stitch_notext.json",
        "plane retention, corrected for chance",
        lambda d: dig(d, "summary/plane/corrected_retention/mean"),
    ),
    # Round 53 switched this source. The printed 0.88 and its printed interval 0.87-0.89 now come
    # from ONE estimate, property_stitch_notext.json, which is the only one of the two files that
    # carries the interval. stitch_matrix.json gives 0.8821 for the same quantity against 0.8803
    # here; both round to 0.88, so nothing printed changes, but sourcing the point estimate from
    # the file without the interval meant the printed interval was not the interval of the printed
    # number. stitch_matrix.json stays as the source of the 0.94 / 0.83 asymmetry below.
    (
        0.88,
        "property_stitch_notext.json",
        "a linear map retains this share of the plane accuracy",
        lambda d: dig(d, "summary/plane/retention/mean"),
    ),
    # The other computation of the same quantity, kept as a cross-check rather than a source: if
    # the two ever stop agreeing to two decimals, that is worth knowing.
    (
        0.88,
        "stitch_matrix.json",
        "the same retention, computed independently in the other file",
        lambda d: dig(d, "summary/mean_retention"),
    ),
    # The printed interval on this mean is a DELETE-ONE-MODEL JACKKNIFE, not a bootstrap over
    # pairs, and the two are far apart: 0.85 to 0.91 against 0.87 to 0.89. Section 3 states the
    # reason -- "intervals are 95% bootstraps over models, or delete-one-model jackknife intervals
    # for means over pairs of models" -- and the reason is real: each model appears in 15 of the
    # 120 pairs, so resampling pairs treats 120 dependent observations as independent and reports
    # a spread that is too narrow by a third.
    #
    # These two rows used to read 0.87 and 0.89 off `property_stitch_notext.json`'s bootstrap. That
    # is no longer the printed interval, so they would have gated a number the paper does not
    # contain. The bootstrap arm is kept below as an internal row, because the comparison between
    # the two estimators is worth being able to make.
    #
    # WHICH SERIES the jackknife is taken on matters, and the first version of these rows got it
    # wrong. `lineage.json` carries two retention series: `plane retention, raw` from
    # property_stitch_notext (mean 0.880319) and `retention (stitch matrix)` from stitch_matrix
    # (mean 0.882101). They are two computations of the same quantity and their jackknives differ,
    # [0.8524, 0.9083] against [0.8533, 0.9109]. Both print 0.85 to 0.91, so neither would have
    # failed -- and only one of them is the interval OF THE PRINTED NUMBER. The printed 0.88 is
    # sourced from property_stitch_notext (round 53 switched it there for exactly this reason: so
    # that the printed interval belonged to the printed point estimate), so these rows read that
    # series. Reading the stitch-matrix one would have reinstated the defect round 53 fixed.
    (
        0.85,
        "lineage.json",
        "plane retention, lower end of the delete-one-model jackknife interval",
        lambda d: dig(d, "per_statistic/plane retention, raw/jackknife_all_pairs/low"),
    ),
    (
        0.91,
        "lineage.json",
        "plane retention, upper end of the delete-one-model jackknife interval",
        lambda d: dig(d, "per_statistic/plane retention, raw/jackknife_all_pairs/high"),
    ),
    (
        Internal(0.8688),
        "property_stitch_notext.json",
        "the bootstrap-over-pairs lower end, kept to compare the two estimators",
        lambda d: dig(d, "summary/plane/retention/low"),
    ),
    (
        Internal(0.8913),
        "property_stitch_notext.json",
        "the bootstrap-over-pairs upper end, which is narrower than the jackknife",
        lambda d: dig(d, "summary/plane/retention/high"),
    ),
    # Section 4.4: "increases by 0.012 (95% interval 0.007 to 0.017)". A bootstrap over MODELS,
    # paired across the two arms, which is what `table1_intervals.json` block D holds. Shipped for
    # this reason: it is the only file carrying either endpoint.
    (
        0.007,
        "table1_intervals.json",
        "LEACE, lower end of the 95% interval on the unseen-scanner change",
        lambda d: _table1_row(d, "LEACE erasure")["ci95_low"],
    ),
    (
        0.017,
        "table1_intervals.json",
        "LEACE, upper end of the 95% interval on the unseen-scanner change",
        lambda d: _table1_row(d, "LEACE erasure")["ci95_high"],
    ),
    # Section 4.1 splits the family claim in two, so it is gated in two.
    #
    # "Retention differs by at most 0.02 between pairs of models that share an architecture or a
    # pretraining objective and pairs that do not." A BOUND, not a value: the measured maximum is
    # 0.0030 and 0.0030 does not round to 0.02, so an equality row would fail on a true sentence.
    # Asserted, with the bound it covers recorded. It holds under either reading of which pairs to
    # use -- 0.0030 over all 240 directed pairs, 0.0130 over the 113 that remain once the related
    # pairs are dropped -- and the tight outward-rounded figure would be 0.01.
    (
        Asserts(covers="0.02"),
        "stitch_matrix.json",
        "architecture and objective: the share-minus-differ retention difference is within 0.02",
        lambda d: int(
            max(
                abs(dig(d, "groupings/%s/difference_within_minus_across" % field))
                for field in ("architecture", "objective")
            )
            <= 0.02
        ),
    ),
    (
        Internal(0.0030),
        "stitch_matrix.json",
        "the larger of those two differences, which the paper bounds rather than prints",
        lambda d: max(
            abs(dig(d, "groupings/%s/difference_within_minus_across" % field))
            for field in ("architecture", "objective")
        ),
    ),
    # "Pairs that share a pretraining domain retain 0.03 more than pairs that do not." A VALUE,
    # with a sign, so this one is an equality: +0.0258 rounds to 0.03. Signed deliberately -- the
    # sentence says "more", and the two smaller differences above are negative, so a row on the
    # absolute value would agree with a sentence claiming the opposite direction.
    (
        0.03,
        "stitch_matrix.json",
        "pairs sharing a pretraining domain retain this much more than pairs that do not",
        lambda d: dig(d, "groupings/domain/difference_within_minus_across"),
    ),
    # Both 4.1 statements again WITHOUT the seven related pairs, because the pairs that share a
    # family are also the pairs most likely to share weights -- all three SAM models share an
    # architecture, an objective and a domain -- so the family comparison is the one the lineage
    # exclusion could most plausibly overturn. It does not, but the objective difference moves by
    # far the most of the three: -0.0006 over all pairs against -0.0130 without them, twenty times
    # larger and still well inside the bound.
    (
        Asserts(covers="0.02, without the seven related pairs"),
        "lineage.json",
        "architecture and objective stay within 0.02 once the related pairs are dropped",
        lambda d: int(
            max(
                abs(
                    dig(
                        d,
                        "groupings_without_lineage_directed/%s/without_lineage/"
                        "share_minus_differ" % field,
                    )
                )
                for field in ("architecture", "objective")
            )
            <= 0.02
        ),
    ),
    (
        Internal(0.0130),
        "lineage.json",
        "the larger of those two differences without the related pairs",
        lambda d: max(
            abs(
                dig(
                    d,
                    "groupings_without_lineage_directed/%s/without_lineage/share_minus_differ"
                    % field,
                )
            )
            for field in ("architecture", "objective")
        ),
    ),
    (
        Asserts(covers="0.03, without the seven related pairs"),
        "lineage.json",
        "the domain difference still prints as 0.03 once the related pairs are dropped",
        lambda d: int(
            round(
                dig(
                    d,
                    "groupings_without_lineage_directed/domain/without_lineage/share_minus_differ",
                ),
                2,
            )
            == 0.03
        ),
    ),
    (
        Internal(0.0266),
        "lineage.json",
        "the domain difference without the related pairs",
        lambda d: dig(
            d, "groupings_without_lineage_directed/domain/without_lineage/share_minus_differ"
        ),
    ),
    (
        0.94,
        "stitch_matrix.json",
        "retention, more accurate source",
        lambda d: dig(d, "summary/more_into_less_accurate"),
    ),
    (
        0.83,
        "stitch_matrix.json",
        "retention, less accurate source",
        lambda d: dig(d, "summary/less_into_more_accurate"),
    ),
    # Re-sourced off the agreement-ladder result, which this release does not ship: this row was
    # the only thing holding that file in scope. `cknna_endpoint_nulls.json` counts the same 120
    # unordered pairs, in the file the CKA rows already read.
    (
        120,
        "cknna_endpoint_nulls.json",
        "unordered model pairs",
        lambda d: dig(d, "n_pairs"),
    ),
    # Table 1's caption now distinguishes the two counts -- "over the 120 pairs of models for CKA
    # and RSA, or over the 240 directed pairs for linear maps" -- so both are printed values. The
    # 240 is the off-diagonal of a 16x16 matrix, which is where the asymmetry rows live: folding it
    # to 120 would average away the 0.94-against-0.83 the same caption covers.
    (
        240,
        "stitch_matrix.json",
        "directed model pairs, which is what the linear-map rows average over",
        lambda d: dig(d, "summary/n_offdiagonal_pairs"),
    ),
    # "Removing the seven pairs that share initial weights or a training recipe changes no mean
    # over all pairs by more than 0.004." A bound again, and the same reason: the measured maximum
    # is 0.0034, which does not round to 0.004 at the precision the sentence prints.
    #
    # The bound was 0.003 in the previous draft and is 0.004 here, because this sweep is what moved
    # it: round 107 reported four of the eighteen pair means and the largest change among those is
    # CKA's 0.0019, while RSA -- which it did not report -- moves by 0.0034. Six of the seven
    # related pairs have RSA far above the 0.8799 mean (DINOv2/DINOv2-B at 0.9733, MedSAM/UltraSAM
    # at 0.9577), which is the expected direction: category geometry is what two models from the
    # same weights share most.
    (
        Asserts(covers="0.004"),
        "lineage.json",
        "dropping the seven related pairs moves no mean over pairs by more than 0.004",
        lambda d: int(dig(d, "largest_absolute_change") <= 0.004),
    ),
    (
        Internal(0.0034),
        "lineage.json",
        "the largest of those changes, which the paper bounds rather than prints",
        lambda d: dig(d, "largest_absolute_change"),
    ),
    (
        Asserts(covers="seven pairs"),
        "lineage.json",
        "the sweep removed exactly seven pairs, from every one of its statistics",
        lambda d: int(
            dig(d, "n_lineage_pairs") == 7
            and all(entry["n_pairs_removed"] == 7 for entry in dig(d, "per_statistic").values())
        ),
    ),
    # Table 1B's two baseline parentheticals: five ranges over the SIX untrained networks
    # (ResNet-50 and ViT-B/16 at seeds 0, 1 and 2), each chance-corrected, each the min and max.
    # Rounded to NEAREST at two decimals, which is this paper's rule for every printed range and
    # interval. Four of these ten endpoints would differ under outward rounding -- 0.7758 prints as
    # 0.78 and 0.7758 < 0.78 -- and that is recorded in the producer rather than gated, because the
    # printed figures are what the gate checks.
    (
        0.78,
        "random_networks.json",
        "scanner probe accuracy, randomly initialised networks, lower end",
        lambda d: dig(d, "ranges_over_random_networks/probe_scanner/min"),
    ),
    (
        0.87,
        "random_networks.json",
        "scanner probe accuracy, randomly initialised networks, upper end",
        lambda d: dig(d, "ranges_over_random_networks/probe_scanner/max"),
    ),
    (
        0.67,
        "random_networks.json",
        "operator probe accuracy, randomly initialised networks, lower end",
        lambda d: dig(d, "ranges_over_random_networks/probe_operator/min"),
    ),
    (
        0.75,
        "random_networks.json",
        "operator probe accuracy, randomly initialised networks, upper end",
        lambda d: dig(d, "ranges_over_random_networks/probe_operator/max"),
    ),
    (
        0.55,
        "random_networks.json",
        "plane probe accuracy, randomly initialised networks, lower end",
        lambda d: dig(d, "ranges_over_random_networks/probe_plane/min"),
    ),
    (
        0.72,
        "random_networks.json",
        "plane probe accuracy, randomly initialised networks, upper end",
        lambda d: dig(d, "ranges_over_random_networks/probe_plane/max"),
    ),
    (
        # a STRING, because 0.40 parses as the float 0.4 and the gate would then check one decimal
        # instead of the two Table 1B prints; `printed_places` reads the literal, not the value
        "0.40",
        "random_networks.json",
        "scanner neighbourhood purity, randomly initialised networks, lower end",
        lambda d: dig(d, "ranges_over_random_networks/purity_scanner/min"),
    ),
    (
        0.57,
        "random_networks.json",
        "scanner neighbourhood purity, randomly initialised networks, upper end",
        lambda d: dig(d, "ranges_over_random_networks/purity_scanner/max"),
    ),
    (
        0.19,
        "random_networks.json",
        "plane neighbourhood purity, randomly initialised networks, lower end",
        lambda d: dig(d, "ranges_over_random_networks/purity_plane/min"),
    ),
    (
        0.47,
        "random_networks.json",
        "plane neighbourhood purity, randomly initialised networks, upper end",
        lambda d: dig(d, "ranges_over_random_networks/purity_plane/max"),
    ),
    # Table 1B: "Scanner from a tissue patch (random networks 0.37 / 0.29)". A PAIR, not a range:
    # the two randomly initialised architectures, ResNet50 first. The NATIVE arm, which is the one
    # the row is about -- the canvas arm reads 0.31 and 0.23 on the same networks, because padding a
    # patch back onto a full-size canvas reintroduces the frame geometry the patch exists to
    # exclude. Taking the canvas pair would agree with a sentence about the opposite control.
    (
        0.37,
        "patch64.json",
        "scanner from a tissue patch, randomly initialised ResNet50",
        lambda d: dig(d, "arms/native/per_model/ResNet50-random"),
    ),
    (
        0.29,
        "patch64.json",
        "scanner from a tissue patch, randomly initialised ViT-B",
        lambda d: dig(d, "arms/native/per_model/ViT-B-random"),
    ),
    (
        0.52,
        "pixel_convergence.json",
        "a map from 32x32 greyscale pixels retains this",
        lambda d: dig(d, "arms/32x32/summary/pixels_into_model_retention"),
    ),
    # The cropped arm, which is the one the paper prints. The stretched arm of the same file is
    # 0.504 and would print as 0.50.
    (
        0.47,
        "crop_retention.json",
        "a map from randomly initialised networks retains this",
        lambda d: dig(d, "summary/random_into_trained_crop"),
    ),
    # --- Table 1, block 2: organisation ------------------------------------------------------- #
    # Table 1B prints two decimals now, where Section 3.1 still prints 0.843 and 0.844 at three.
    # The plane row below keeps three because that is where the paper prints it; this one drops
    # to two because 0.941 appears nowhere any more.
    (
        0.94,
        "decodability_notext.json",
        "scanner decodability, chance-corrected",
        lambda d: corrected(dig(d, "summary/machine/balanced"), CHANCE["machine"]),
    ),
    (
        0.844,
        "decodability_notext.json",
        "plane decodability, chance-corrected",
        lambda d: corrected(dig(d, "summary/plane/balanced"), CHANCE["plane"]),
    ),
    # The same quantity in the 150 components the model comparisons and neighbourhoods use,
    # which Section 3 prints beside the full-embedding value to justify that width. It is the
    # "none" arm of the erasure diagnostic -- before any erasure -- at width 150 under the same
    # logreg(C=0.1) and the same patient-grouped folds, so the two are comparable by construction.
    # Gated against leace_diagnostic.json rather than copied into a new results file: that file is
    # already shipped and already backs the 0.646 row, and a second copy of one number is the
    # kind of duplicate that goes stale on a re-run.
    (
        0.843,
        "leace_diagnostic.json",
        "plane decodability in 150 components, chance-corrected",
        lambda d: corrected(
            dig(d, "summary/transfer/transfer_as_erased/none/plane_pooled_balanced"),
            CHANCE["plane"],
        ),
    ),
    (
        15,
        "decodability_notext.json",
        "models decoding the scanner above the plane",
        lambda d: dig(d, "summary/machine_exceeds_plane"),
    ),
    (
        0.87,
        "decodability_notext.json",
        "operator decodability, chance-corrected",
        lambda d: corrected(dig(d, "summary/operator/balanced"), CHANCE["operator"]),
    ),
    (
        "0.870",
        "balanced_probe.json",
        "pooled plane accuracy",
        lambda d: dig(d, "summary/unweighted/plane_pooled"),
    ),
    (
        0.718,
        "balanced_probe.json",
        "unseen-scanner plane accuracy",
        lambda d: dig(d, "summary/unweighted/plane_unseen_scanner"),
    ),
    (
        0.152,
        "balanced_probe.json",
        "the unseen-scanner decrease",
        lambda d: dig(d, "summary/unweighted/decrease"),
    ),
    (
        16,
        "balanced_probe.json",
        "models with a decrease",
        lambda d: dig(d, "summary/unweighted/models_with_a_decrease"),
    ),
    (
        0.007,
        "robustness_row.json",
        "what a size-matched random patient split costs",
        lambda d: dig(d, "all_frames_summary/no-text/decrease_from_a_random_split"),
    ),
    # The tissue-patch rows moved to cross_checks(): the paper now prints the SIXTEEN-model mean,
    # and the sixteen live in two files, patch64_all16_light.json at 224 pixels and
    # patch64_all16_heavy.json at 1024. A single-file row cannot see both, and the earlier
    # four-model run those rows read is no longer what any printed value describes.
    (
        0.74,
        "robustness_row.json",
        "scanner neighbourhood purity, chance-corrected",
        lambda d: dig(d, "all_frames_summary/no-text/scanner_purity"),
    ),
    (
        0.64,
        "robustness_row.json",
        "plane neighbourhood purity, chance-corrected",
        lambda d: dig(d, "all_frames_summary/no-text/plane_purity"),
    ),
    (
        14,
        "robustness_row.json",
        "models whose neighbours share the scanner above the plane",
        lambda d: dig(d, "all_frames_summary/no-text/scanner_purity_exceeds_plane"),
    ),
    (
        0.068,
        "operator_shift_notext.json",
        "the operator decrease beyond a patient split",
        lambda d: dig(d, "summary/operator_specific_excess"),
    ),
    (
        16,
        "operator_shift_notext.json",
        "models where the operator costs more than a split",
        lambda d: dig(d, "summary/encoders_where_operator_costs_more_than_random"),
    ),
    (
        0.964,
        "aline_ucl_notext_full.json",
        "pooled accuracy on the planes UCL shares",
        lambda d: mean_over_models(d, "id_balanced"),
    ),
    (
        0.867,
        "aline_ucl_notext_full.json",
        "the same probe at the external site",
        lambda d: mean_over_models(d, "ood_balanced"),
    ),
    (
        -0.097,
        "aline_ucl_notext_full.json",
        "the site decrease",
        lambda d: mean_over_models(d, "balanced_change"),
    ),
    # Section 4.3 and Fig. 1(c): two models decrease by less than 0.005 at UCL and are not drawn.
    # Gated as the count and as the identity of the two, because the figure omits those markers
    # and a change of which models qualify would silently change the figure.
    (
        2,
        "aline_ucl_notext_full.json",
        "models whose UCL decrease is below 0.005",
        lambda d: sum(
            1 for m in dig(d, "arm/per_model").values() if abs(m["balanced_change"]) < 0.005
        ),
    ),
    (
        Asserts(),
        "aline_ucl_notext_full.json",
        "those two are FetalCLIP and MOFO",
        lambda d: int(
            {m for m, v in dig(d, "arm/per_model").items() if abs(v["balanced_change"]) < 0.005}
            == {"FetalCLIP", "MOFO"}
        ),
    ),
    (
        16,
        "aline_ucl_notext_full.json",
        "models with a site decrease",
        lambda d: count_negative(d, "balanced_change"),
    ),
    (
        0.936,
        "aline_african_notext_full.json",
        "pooled accuracy on the planes the African cohort shares",
        lambda d: mean_over_models(d, "id_balanced"),
    ),
    (
        "0.690",
        "aline_african_notext_full.json",
        "the same probe on the African cohort",
        lambda d: mean_over_models(d, "ood_balanced"),
    ),
    (
        -0.246,
        "aline_african_notext_full.json",
        "the population decrease",
        lambda d: mean_over_models(d, "balanced_change"),
    ),
    (
        16,
        "aline_african_notext_full.json",
        "models with a population decrease",
        lambda d: count_negative(d, "balanced_change"),
    ),
    # The four erasure cells of Table 1 block 3, all from the same 150-component diagnostic:
    # what LEACE does to unseen-scanner and pooled accuracy, each against a rank-matched random
    # erasure. The random control is what makes either reading mean anything.
    (
        0.012,
        "leace_diagnostic.json",
        "LEACE, change in unseen-scanner accuracy",
        lambda d: dig(d, "summary/transfer/transfer_as_erased/leace/unseen_minus_none"),
    ),
    # INTERNAL. "at a cost of 0.020 in plane accuracy" was cut from Section 4.3, so this is no
    # longer a printed value. Kept because the cost is the counterweight to the +0.012 the paper
    # does print: erasure buys almost nothing on the unseen scanner and is not free on the pooled
    # set, and a reader of the results files should still be able to see both halves.
    (
        Internal(-0.019932),
        "leace_diagnostic.json",
        "LEACE, change in pooled plane accuracy (cut from 4.3; not printed)",
        lambda d: dig(d, "summary/transfer/transfer_as_erased/leace/pooled_minus_none"),
    ),
    (
        -0.004,
        "leace_diagnostic.json",
        "random erasure, change in unseen-scanner accuracy",
        lambda d: dig(
            d, "summary/transfer/transfer_as_erased/random_rank_matched/unseen_minus_none"
        ),
    ),
    # INTERNAL CONSISTENCY, not printed values. These two counted the models the scanner
    # organises before and after erasure, for a Section 4.2 sentence that was CUT for space:
    # "13 of 16 models are scanner-first before erasure and 14 of 16 after it." The cut was
    # deliberate. "13 of 16" appears nowhere in the tex, and the 14 coincides with the
    # neighbourhood-purity count in Table 1B and 4.2 -- a reader could easily take this row to be
    # gating that sentence, which it is not. Kept because the measurement is real and erasure not
    # reducing the count is the point the cut sentence made; relabelled so neither row claims to
    # track prose, and excluded from the printed-value total.
    (
        Internal(13),
        "leace_notext_full.json",
        "models scanner-first before erasure (cut from 4.2; not printed)",
        lambda d: dig(d, "summary/none/models_organised_by_machine"),
    ),
    (
        Internal(14),
        "leace_notext_full.json",
        "models still scanner-first after erasure (cut from 4.2; not printed)",
        lambda d: dig(d, "summary/leace/models_organised_by_machine"),
    ),
    # Section 4.2 prints "After LEACE, the scanner probe does no better than always predicting the
    # most frequent scanner in 16 of 16 models", and NO row covered it. The reverse check against
    # the tex found the printed numbers in that paragraph; this sentence sets a count of 16 and a
    # comparison rather than a value, so it read as prose and was skipped.
    #
    # The quantity is the one `run_leace_diagnostic.py`'s own docstring names: scanner top-1 in the
    # `all_rows|as_erased` cell against that cell's training majority, which is 0.4862 here. Both
    # are stored per model, so the comparison is made per model and the count asserted -- a mean
    # would let one model above the majority hide under fifteen below it, which is exactly the
    # claim the sentence makes about all sixteen.
    (
        Asserts(covers="16 of 16"),
        "leace_diagnostic.json",
        "after LEACE the scanner probe beats the majority in no model, 16 of 16",
        lambda d: int(
            sum(
                1
                for block in d["per_model"].values()
                if block["all_rows|as_erased"]["held_out"]["top_one"]
                < block["all_rows|as_erased"]["training_majority"]
            )
            == len(d["per_model"])
        ),
    ),
    # LEACE removes one direction fewer than there are scanners. The rank is stored per model
    # rather than once, and is 2 for every one of the sixteen; a disagreement would mean the
    # erasure was not the same operation across models, so this asserts rather than samples.
    (
        Internal("0.137"),
        "a1_notext_summary.json",
        "fine-tuning raises unseen-scanner accuracy by",
        lambda d: dig(d, "item1_finetuned_minus_frozen/mean"),
    ),
    (
        Internal(0.056),
        "a1_notext_summary.json",
        "the pooled-minus-unseen gap after fine-tuning",
        lambda d: dig(d, "item3_gap_after_finetune/mean"),
    ),
    (15, "a1_notext_summary.json", "models in the fine-tuning arm", lambda d: dig(d, "n_models")),
    # Section 4.3, last sentence of Fine-tuning. Every part of it is a checked quantity,
    # including the chance level: the sentence once read "(two scanners, chance 0.50)", which is
    # neither the number of classes this is measured over nor their chance level, and no gate
    # would have caught it.
    #
    #   "After fine-tuning, a probe still decodes the scanner at 0.95, against 0.97 when frozen
    #    (three classes, chance 0.33)."
    #
    # Section 4.3 now prints the CHANCE-CORRECTED pair, "0.92, against 0.96 when frozen", and the
    # "(chance 0.33)" clause is gone with it. So the rows read the chance_corrected fields and the
    # two rows that gated the clause -- the 0.33 and the three classes -- are removed rather than
    # left checking a sentence the paper no longer contains.
    (
        0.92,
        "a1_notext_summary.json",
        "scanner decodability after fine-tuning, chance-corrected",
        lambda d: dig(
            d, "item4_machine_decodability_after_finetune/chance_corrected/after_finetune"
        ),
    ),
    # Section 3.3: "fine-tuning 15 models, all except SD-DIFT, whose features depend on a chosen
    # denoising timestep ... with a batch size of 16 for MOFO and 1 for the three SAM models."
    # Every number in that sentence is now a row, including the batch sizes, which the paper did
    # not print until this version and which are the reason the fifteen are not one recipe.
    (
        Asserts(),
        "a1_notext_summary.json",
        "SD-DIFT is the only model the fine-tuning arm excludes, as Section 3.3 states",
        lambda d: int(set(d["models"]) == set(registry.PAPER_AUDIT) - {"SD-DIFT"}),
    ),
    (
        16,
        "a1_notext_summary.json",
        "MOFO's fine-tuning batch size",
        lambda d: dig(d, "finetune_batch_per_model/MOFO"),
    ),
    (
        1,
        "a1_notext_summary.json",
        "the batch size shared by the three SAM models",
        lambda d: sorted(
            {dig(d, "finetune_batch_per_model/%s" % name) for name in ("SAM", "MedSAM", "UltraSAM")}
        )[0],
    ),
    (
        Asserts(),
        "a1_notext_summary.json",
        "and all three of them use it, so 'the three SAM models' is one batch size",
        lambda d: int(
            len({dig(d, "finetune_batch_per_model/%s" % n) for n in ("SAM", "MedSAM", "UltraSAM")})
            == 1
        ),
    ),
    (
        14,
        "a1_notext_summary.json",
        "models where the scanner probe falls after fine-tuning",
        lambda d: dig(d, "item4_machine_decodability_after_finetune/models_where_it_falls"),
    ),
]

# Values the paper derives from two files, checked after both are loaded.
RANDOM_NETS = ("ResNet50-random", "ViT-B-random")
"""The two untrained references in the patch arms. Named, not inferred from a suffix: a model
whose name happened to end in "-random" would otherwise be silently counted as a baseline."""


def patch_native_arm(load) -> tuple[dict, dict, float]:
    """The sixteen tissue-patch values at each model's own input convention, and the references.

    Twelve models embed at 224 pixels and four at 1024, and they were run as two jobs, so the
    sixteen-model mean the paper prints lives in no single file. Both files carry the two random
    networks and the patch-statistics probe, and those shared controls are CHECKED rather than
    taken from one file, because if the two runs disagree on a shared control then they are not
    comparable and a mean over their union means nothing.

    The controls are not bitwise identical across the two runs: the random networks come out at
    0.3716 and 0.3734, a spread of 0.0018, because each job draws its own seeded initialisation.
    So the check is against the criterion that matters here rather than an arbitrary epsilon --
    the two runs must agree **at the precision the paper prints**, which is two decimals. Both
    round to 0.37, so the printed value does not depend on which run supplied it. The observed
    spread is returned and reported, because a control that is not reproducible to more than two
    decimals is worth a reader knowing even when it changes nothing.
    """
    arms = [
        dig(load(name), "arms/native")
        for name in ("patch64_all16_light.json", "patch64_all16_heavy.json")
    ]
    trained, nets, spreads = {}, {}, {}
    for arm in arms:
        for model, value in dig(arm, "per_model").items():
            (nets if model in RANDOM_NETS else trained)[model] = value
    for net in RANDOM_NETS:
        seen = [dig(a, "per_model")[net] for a in arms if net in dig(a, "per_model")]
        spreads[net] = max(seen) - min(seen)
        if len({round(v, 2) for v in seen}) > 1:
            raise KeyError(
                "the two patch runs disagree on %s at printed precision: %s" % (net, seen)
            )
    stats = [dig(a, "patch_statistics_only") for a in arms]
    spreads["patch_statistics_only"] = max(stats) - min(stats)
    if len({round(v, 2) for v in stats}) > 1:
        raise KeyError(
            "the two patch runs disagree on the patch-statistics probe at printed "
            "precision: %s" % stats
        )
    return trained, nets, stats[0], spreads


CURRENT_SOURCES: tuple[str, ...] = ()
"""The files the row about to be yielded reads. Set by :func:`sources`, read by :func:`main`.

A derived row used to record ``file: "(derived)"``, which named nothing. That is not a cosmetic
gap: `paper_results_jsons.zip` is built from this column, so the 41 derived rows contributed no
sources and the archive shipped without `brain_subplane.json`, both `patch64_all16_*.json`, the
three `robustness_row_k*.json` and 19 other files -- 24 in all. Eight printed values had no source
in the bundle a reviewer was given.

Why a module-level variable rather than a fourth element on every yield. A generator is suspended
*at* its yield when the consumer runs, so whatever ``sources()`` set before that yield is still
current when ``main`` reads it. That makes one ``with`` block cover a group of related rows instead
of annotating 41 of them by hand, and a group is the natural unit: eight brain rows read one file.
"""


@contextlib.contextmanager
def sources(*names: str):
    """Declare the files the rows inside this block read."""
    global CURRENT_SOURCES
    previous = CURRENT_SOURCES
    CURRENT_SOURCES = names
    try:
        yield
    finally:
        CURRENT_SOURCES = previous


ARITHMETIC = "none (arithmetic)"
"""For a row with no input file: a closed form, not a measurement. Carries its formula."""


class NotRecomputed(LookupError):
    """Raised when a row needs a result this tree has not produced yet.

    The whole point of the ported gate: a row counts only when the NEW code recomputed its input
    into ``results_refactor/``. Falling back to the original tree's output would make the gate
    measure the old code while appearing to measure the new, which is the one failure mode that
    cannot be detected after the fact. There is deliberately no fallback path.
    """

    def __init__(self, name: str, looked_in: Path):
        super().__init__("%s has not been recomputed into %s" % (name, looked_in))
        self.name = name
        self.looked_in = looked_in


def recording_loader(results: Path, cache: dict, loaded: set, missing: set | None = None):
    """A loader that remembers every file it was asked for, so declarations can be checked.

    ``results`` is ``results_refactor/``. The loader searches it recursively, since each worker
    writes under its own module directory, and raises :class:`NotRecomputed` when the file is not
    there. It never looks anywhere else.
    """

    def load(name: str) -> dict:
        loaded.add(name)
        if name not in cache:
            direct = results / name
            found = direct if direct.exists() else next(iter(sorted(results.rglob(name))), None)
            if found is None:
                if missing is not None:
                    missing.add(name)
                raise NotRecomputed(name, results)
            cache[name] = json.loads(found.read_text())
        return cache[name]

    return load


def cross_checks(load):
    # The operator share, 47%, is no longer printed: the paper now states the operator decrease as
    # 0.068 beyond a patient split against 0.145 for an unseen scanner, and both are gated above
    # as stored values. The ratio row is therefore removed rather than left computing a number
    # that appears nowhere.

    # --- the tissue patch, over all sixteen models -------------------------------------------- #
    # Every row below reads the two patch files. Declared here rather than per row: the
    # consumer reads CURRENT_SOURCES while the generator is suspended inside this block.
    with sources("patch64_all16_light.json", "patch64_all16_heavy.json"):
        trained, nets, stats, spreads = patch_native_arm(load)
        yield (16, "models in the tissue-patch probe", len(trained))
        yield (
            0.65,
            "scanner from a tissue patch, mean over the sixteen models",
            sum(trained.values()) / len(trained),
        )
        yield (0.37, "the same for a randomly initialised ResNet-50", nets["ResNet50-random"])
        yield (0.29, "the same for a randomly initialised ViT-B", nets["ViT-B-random"])
        yield (0.08, "a probe on the patch intensity statistics alone", stats)
        # "It exceeds both randomly initialised networks in 15 of 16 models, all except MOFO (0.22)."
        # A count, not a bound: the paper said "at most 0.37" while only four models were in, and the
        # full set falsifies that phrasing because MOFO sits below both.
        ceiling = max(nets.values())
        yield (
            15,
            "models whose tissue patch beats both random networks",
            sum(1 for v in trained.values() if v > ceiling),
        )
        yield (0.22, "the tissue patch for MOFO, the one model below both", trained["MOFO"])
        # Not a printed value: the largest disagreement between the two runs on a control they share.
        # A BOUND, not a comparison. Written 0.0 it was compared at one decimal, so any spread below
        # 0.05 agreed while the bound this check exists to enforce is 0.005 -- ten times tighter than
        # what was actually being checked.
        yield (
            Below(0.005),
            "largest spread between the two patch runs on a shared control",
            round(max(spreads.values()), 4),
        )

    # --- the sign-test p-values the Table 1 caption prints ------------------------------------ #
    # "with p<0.001 for 16/16 and 15/16 and p=0.004 for 14/16". Recomputed here rather than
    # trusted, because a caption that states a p for a count is making a claim about the test,
    # and the exact two-sided sign test on 16 models is a closed form with no run behind it.
    def sign_test(n: int, favourable: int) -> float:
        k = max(favourable, n - favourable)
        return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n)

    # Closed form, no input file: the exact two-sided sign test on 16 models is arithmetic.
    with sources(ARITHMETIC + ": exact two-sided sign test, 2 * sum(C(16,i)) / 2**16"):
        yield (
            Asserts(covers="0.001"),
            "the caption's p<0.001 holds for 16 of 16",
            int(sign_test(16, 16) < 0.001),
        )
        yield (
            Asserts(covers="0.001"),
            "the caption's p<0.001 holds for 15 of 16",
            int(sign_test(16, 15) < 0.001),
        )
        yield (0.004, "the caption's p for 14 of 16", sign_test(16, 14))

    # --- the fine-tuning recipe grid, which Section 3.3 now prints ----------------------------- #
    # "The learning rate ($10^{-5}$, $10^{-4}$ or $10^{-3}$) and the number of epochs (8 or 20) are
    # selected by plane balanced accuracy on a third of the remaining patients, after fine-tuning
    # on the other two thirds."
    #
    # Five printed values with no result file behind them: the grid is a constant in
    # `experiments/adaptation.py`, and what the runs record is the recipe each model SELECTED, not
    # the set it chose from. So these read the module. That is the right source -- the claim is
    # about what was searched, and the code is what searched it -- and the module imports numpy
    # only, so reading it costs the gate nothing.
    from representation_analysis.experiments.transfer import adaptation as _adaptation

    with sources(ARITHMETIC + ": the grid declared in experiments/adaptation.py"):
        for index, rate in enumerate(("1e-05", "0.0001", "0.001")):
            yield (
                Asserts(covers=rate),
                "the learning-rate grid includes %s, at position %d" % (rate, index + 1),
                int(
                    len(_adaptation.LEARNING_RATES) == 3
                    and float(rate) == _adaptation.LEARNING_RATES[index]
                ),
            )
        yield (
            Asserts(covers="8 or 20"),
            "the epoch grid is exactly 8 and 20",
            int(tuple(_adaptation.EPOCHS) == (8, 20)),
        )
        # The selection split, which the same sentence prints: a third scored, two thirds fitted.
        yield (
            Asserts(covers="a third / the other two thirds"),
            "the recipe is selected on a third of the eligible patients, fitted on two thirds",
            int(_adaptation.INNER_FOLDS == 3),
        )

    # --- retention is a plain ratio, except the one row that says otherwise -------------------- #
    # Section 3.2 defines retention as the plain ratio and says the chance correction is applied
    # only to compare the scanner with the plane. Table 1A follows that: 0.88, 0.52 and 0.47 are
    # plain, and only the 0.95 / 0.85 row is labelled chance-corrected. These rows check the
    # DISTINCTION, not the values: each asserts that the printed number comes from the plain field
    # and not the corrected one, or the reverse. Both fields round to something plausible, so a
    # row sourced from the wrong one would otherwise pass.
    # The three files the retention-distinction rows read.
    with sources("property_stitch_notext.json", "pixel_convergence.json", "crop_retention.json"):
        stitch = load("property_stitch_notext.json")
        plane_plain = dig(stitch, "summary/plane/retention/mean")
        plane_corrected = dig(stitch, "summary/plane/corrected_retention/mean")
        scanner_plain = dig(stitch, "summary/scanner/retention/mean")
        scanner_corrected = dig(stitch, "summary/scanner/corrected_retention/mean")
        # The CORRECTION's subtrahend, pinned because the alternative moves a printed digit.
        # Section 3.2 defines R = (a_map - c) / (a_own - c) with c the chance level 1/k, per pair
        # and then averaged. The same file stores a `permuted_floor` per pair -- the target's own
        # probe on a map fitted from the source onto row-shuffled target embeddings -- and
        # subtracting THAT instead gives 0.9439 for the scanner, which prints as 0.94 and not the
        # 0.95 in Table 1A. The two agree to two decimals for the plane, the operator and the
        # sub-plane, so only the scanner row would have moved: a definition swap that fails on one
        # cell out of four is exactly the kind that survives a spot check.
        #
        # Asserted over all 240 rows rather than on the mean, because a mean can match while
        # individual rows do not.
        rows = dig(stitch, "rows")
        yield (
            Asserts(covers="c = 1/k, not the permuted floor"),
            "every corrected retention is (stitched - chance) / (own - chance)",
            int(
                all(
                    abs(
                        row["corrected_retention"]
                        - (row["stitched"] - row["chance"]) / (row["own"] - row["chance"])
                    )
                    < 1e-9
                    for row in rows
                    if row["own"] - row["chance"] > 1e-9
                )
            ),
        )

        def permutation_corrected(prop: str) -> float:
            """What R would be if the permuted floor were subtracted instead of the chance level."""
            usable = [
                row
                for row in rows
                if row["property"] == prop and row["own"] - row["permuted_floor"] > 1e-9
            ]
            ratios = [
                (row["stitched"] - row["permuted_floor"]) / (row["own"] - row["permuted_floor"])
                for row in usable
            ]
            return sum(ratios) / len(ratios) if ratios else float("nan")

        yield (
            Asserts(covers="the permuted floor is a null, not the subtrahend"),
            "the scanner's corrected retention is NOT the permutation-corrected one",
            int(
                round(scanner_corrected, 2) == 0.95
                and round(permutation_corrected("scanner"), 2) == 0.94
            ),
        )
        yield (
            Asserts(),
            "the printed 0.88 is the plain plane retention, not the corrected one",
            int(round(plane_plain, 2) == 0.88 and round(plane_corrected, 2) != 0.88),
        )
        yield (
            Asserts(),
            "the printed 0.85 is the corrected plane retention, not the plain one",
            int(round(plane_corrected, 2) == 0.85 and round(plane_plain, 2) != 0.85),
        )
        yield (
            Asserts(),
            "the printed 0.95 is the corrected scanner retention, not the plain one",
            int(round(scanner_corrected, 2) == 0.95 and round(scanner_plain, 2) != 0.95),
        )
        yield (
            Asserts(),
            "the 0.52 pixel reference is a plain ratio",
            int(
                round(
                    dig(
                        load("pixel_convergence.json"),
                        "arms/32x32/summary/pixels_into_model_retention",
                    ),
                    2,
                )
                == 0.52
            ),
        )
        yield (
            Asserts(),
            "the 0.47 random-network reference is a plain ratio",
            int(
                round(dig(load("crop_retention.json"), "summary/random_into_trained_crop"), 2)
                == 0.47
            ),
        )

    # --- the transform each encoder was embedded with ----------------------------------------- #
    # Round 58: pin the preprocessing so a later loader change cannot alter it silently. The audit
    # applies ONE transform across the sixteen models, which is deliberate for a comparison of
    # relative structure, and three models' own published statistics differ from it. If someone
    # later "fixes" build_transform to honour each model's config, every embedding changes and
    # every number in the paper moves. This row makes that a failure rather than a surprise.
    # Not result files: these rows read the registry and the loader's constants.
    with sources(
        "configs/models.yaml (via representation_analysis.encoders.registry)",
        "src/representation_analysis/encoders/loading.py (IMAGENET_MEAN, IMAGENET_STD)",
    ):
        from representation_analysis.encoders import loading
        from representation_analysis.encoders import registry as reg

        expected = {"imagenet": 0, "raw": 0, "own": 0}
        for name in reg.PAPER_AUDIT:
            encoder = reg.get(name)
            if encoder.family.name == "OPEN_CLIP" or name == "FetalCLIP":
                expected["own"] += 1  # open_clip supplies its own preprocess
            elif encoder.options.get("normalise", True):
                expected["imagenet"] += 1
            else:
                expected["raw"] += 1
        # Section 3.1 now names the three models whose published preprocessing differs: "this
        # normalisation differs from the published one for ViT-B, RAD-DINO and MedSAM". That
        # sentence is checked against configs/models.yaml's own normalisation_mismatch field
        # rather than against a list typed here, so the prose and the shipped config cannot drift
        # apart. The registry calls the supervised ViT Sup-ViT-B; the paper calls it ViT-B.
        # Parsed, not pattern-matched. The shipped models.yaml could not be loaded at all until
        # today -- two licence values began with a quoted "Other" followed by unquoted text, so
        # yaml.safe_load stopped at the first of them. Reading it through the parser here means the
        # gate fails if the config a reader is given is not valid YAML.
        catalogue = yaml.safe_load((CONFIGS / "models.yaml").read_text())
        mismatch = sorted(
            entry["name"] for entry in catalogue["models"] if "normalisation_mismatch" in entry
        )
        yield (
            3,
            "models whose published normalisation differs from the one applied",
            len(mismatch),
        )
        yield (
            Asserts(),
            "and they are exactly the three the sentence names",
            int(mismatch == ["MedSAM", "RAD-DINO", "Sup-ViT-B"]),
        )
        yield (12, "encoders embedded with the shared ImageNet transform", expected["imagenet"])
        yield (3, "encoders embedded with open_clip's own transform", expected["own"])
        yield (Asserts(), "encoders embedded with no normalisation at all (MOFO)", expected["raw"])
        yield (
            Asserts(),
            "the shared transform is still ImageNet statistics",
            int(
                loading.IMAGENET_MEAN == (0.485, 0.456, 0.406)
                and loading.IMAGENET_STD == (0.229, 0.224, 0.225)
            ),
        )

    # --- the two files behind the unseen-scanner shift must not drift apart --------------------- #
    # Figure 1(c) reads pooled and unseen-scanner accuracy from robustness_row.json, and Table 1C
    # prints them from balanced_probe.json. Round 55 decided to keep it that way, because the
    # release script then regenerates the paper's figure byte for byte, which is worth more than
    # one file per quantity. The price is two estimates of one number, so the gap is gated rather
    # than left to be discovered: the largest per-model difference is 0.0011 today, 0.0009 on the
    # regenerated results, and must stay below 0.005. Above that the two could round differently
    # and the figure would contradict the table.
    # The figure arm against the table arm; both files, because the row compares them.
    with sources("robustness_row.json", "balanced_probe.json"):
        figure_arm = dig(load("robustness_row.json"), "all_frames/no-text")
        table_arm = dig(load("balanced_probe.json"), "per_model")
        gaps = [
            abs(figure_arm[m][field] - table_arm[m]["unweighted"][field])
            for m in figure_arm
            if m in table_arm
            for field in ("plane_pooled", "plane_unseen_scanner")
        ]
        yield (
            Asserts(),
            "figure and table agree on the unseen-scanner shift to better than 0.005",
            int(max(gaps) < 0.005),
        )
        yield (
            # Applied with the replacement, in the same commit as the files this row reads.
            #
            # The value approved beforehand was 0.0009, measured while the two files came from two
            # different environments. It is 0.0000 now, and that is the point of the replacement
            # rather than a surprise: `robustness_row.json` and `balanced_probe.json` are the
            # figure's source and the table's source for the same quantity, and once both are
            # regenerated in `envs/analysis.yml` they agree exactly. The history is
            # 0.0011 (mixed environments, scikit-learn 1.4.0 against 1.7.2) -> 0.0009 (measured
            # mid-investigation) -> 0.0000 (one environment).
            #
            # The row is kept rather than deleted because a zero here is a statement: the figure
            # and the table are now the same measurement, and the assertion above -- that they
            # agree to better than 0.005 -- has its whole slack back.
            Internal(0.0),
            "the largest of those per-model differences",
            round(max(gaps), 4),
        )

    # --- which markers Figure 1(c) omits, and why ---------------------------------------------- #
    # The caption states that "UCL markers are omitted for FetalCLIP and MOFO, whose decrease is
    # below 0.005". The reverse check against the submitted tex found that threshold printed and
    # covered by no row. A bound alone is not enough here: if a third model fell under it the
    # figure would omit a marker the caption does not mention, and a row asserting only "those two
    # are below" would still pass. So this checks the IDENTITY of the set.
    #
    # The threshold is read from configs/analysis.yaml, which fig_one.py reads for the same
    # decision, so the figure and the row auditing the figure cannot drift apart. The decrease is
    # computed from the same file and the same two fields the figure plots.
    with sources(
        "aline_ucl_notext_full.json",
        "configs/analysis.yaml (figure_one.omit_decrease_below)",
    ):
        settings = yaml.safe_load((CONFIGS / "analysis.yaml").read_text())["figure_one"]
        threshold = settings["omit_decrease_below"]
        arm = dig(load("aline_ucl_notext_full.json"), "arm/per_model")
        under = sorted(
            name
            for name, block in arm.items()
            if block["id_balanced"] - block["ood_balanced"] < threshold
        )
        yield (
            2,
            "models whose UCL decrease is below the figure's omission threshold",
            len(under),
        )
        yield (
            Asserts(),
            "and they are exactly the two the caption names",
            int(under == sorted(settings["omitted_from_the_ucl_arm"])),
        )

    # --- the stretch arm now lives in a config, so the config and the result must not drift ---- #
    # `run_crop_retention.py` used to read its stretch arm from the output of a script the release
    # does not ship, which made the printed 0.47 the one value a reader could not regenerate. The
    # six numbers are constants, so they moved into configs/analysis.yaml, which records where they
    # came from -- and a constant in a config is a constant someone can edit. Nothing
    # would then fail: the stored result keeps the old value, the gate reads the stored result, and
    # a reader regenerating the file would get a different stretch arm from the one the paper
    # compares against.
    #
    # So this asserts the identity, float for float, of the config block against the block the
    # shipped result recorded. They are compared as repr strings because that is the comparison
    # byte identity on the result file makes: 0.4487015051111666 and 0.4487015051111665 are both
    # "the same number" to two decimals and are not the same bytes.
    with sources("crop_retention.json", "configs/analysis.yaml (crop_retention.stretch)"):
        configured = yaml.safe_load((CONFIGS / "analysis.yaml").read_text())["crop_retention"]
        recorded = dig(load("crop_retention.json"), "architectures")
        same = {
            arch: all(
                repr(float(configured["stretch"][arch][measure])) == repr(block["stretch"][measure])
                for measure in block["stretch"]
            )
            for arch, block in recorded.items()
        }
        yield (
            Asserts(),
            "the stretch constants in analysis.yaml are the stretch arm the shipped result records",
            int(len(same) == 2 and all(same.values())),
        )

    # --- scanner against operator, new in the round-53 tex ------------------------------------ #
    # Section 4.2 prints "more accurately than the operator in 15 of 16 models (0.94 against
    # 0.87)". Both the count and the operator DEFINITION are gated: 0.87 is the four-class
    # operator pooled over all three scanners, not the three-class within-one-scanner variant,
    # which gives 0.72. The two differ by 0.15, so a row sourced from the wrong field would be
    # visibly wrong -- but the field names differ by one word, which is how it would happen.
    # The scanner-against-operator rows.
    with sources("decodability_notext.json"):
        dec = dig(load("decodability_notext.json"), "per_encoder")

        def adjusted(entry: dict, prop: str, classes: int) -> float:
            return corrected(entry[prop]["balanced"], classes)

        yield (
            15,
            "models decoding the scanner above the operator",
            sum(
                1
                for v in dec.values()
                if adjusted(v, "machine", 3) > adjusted(v, "operator", CHANCE["operator"])
            ),
        )
        yield (
            Asserts(),
            "the 0.87 operator is the four-class one, not the within-scanner variant",
            int(
                round(
                    sum(adjusted(v, "operator", CHANCE["operator"]) for v in dec.values())
                    / len(dec),
                    2,
                )
                == 0.87
                and round(
                    sum(
                        adjusted(
                            v, "operator_within_one_machine", CHANCE["operator_within_one_machine"]
                        )
                        for v in dec.values()
                    )
                    / len(dec),
                    2,
                )
                != 0.87
            ),
        )

    # --- the brain sub-plane paragraph, new in the round-53 tex ------------------------------- #
    # Table 1B gained "Scanner / sub-plane in brain images, probe accuracy 0.96 / 0.47  16/16"
    # and Section 4.2 gained a paragraph quoting 2,828 images, both 16-of-16 counts and the
    # 0.088-against-0.010 held-out comparison. All of it comes from brain_subplane.json, which the
    # gate did not read until now: the values went into the paper in the same round they were
    # measured, which is exactly when a row is easiest to forget.
    # The eight Section 4.2 brain rows, all from one file.
    with sources("brain_subplane.json"):
        brain = load("brain_subplane.json")
        yield (
            2828,
            "brain images after the catch-all scanner and the 40-image floor",
            dig(brain, "n_kept"),
        )
        yield (
            0.96,
            "scanner decoded from brain images, chance-corrected",
            dig(brain, "item2_decodability/mean_scanner_corrected"),
        )
        yield (
            0.47,
            "sub-plane decoded from the same images, chance-corrected",
            dig(brain, "item2_decodability/mean_subplane_corrected"),
        )
        yield (
            16,
            "models decoding the scanner above the sub-plane",
            int(dig(brain, "item2_decodability/models_scanner_above_subplane").split("/")[0]),
        )
        yield (
            16,
            "models whose brain neighbours share the scanner above the sub-plane",
            int(dig(brain, "item4_purity/models_scanner_above_subplane").split("/")[0]),
        )
        yield (
            0.088,
            "the unseen-scanner decrease of the sub-plane probe",
            dig(brain, "item3_unseen_scanner/mean_decrease_unseen"),
        )
        yield (
            "0.010",
            "the patient split it is measured against",
            dig(brain, "item3_unseen_scanner/mean_decrease_patient_split"),
        )
        yield (
            16,
            "models where that decrease exceeds the split",
            int(dig(brain, "item3_unseen_scanner/models_decrease_exceeds_the_split").split("/")[0]),
        )

    # --- the purity ordering at other neighbourhood sizes -------------------------------------- #
    # "The ordering holds at k=5 and 20, and in 12 of 16 models at k=50."
    #
    # all_frames_summary, NOT ok_frames_summary. The k=10 row above reads the all-frames arm, so
    # these have to as well or the sensitivity analysis is not measured on the same set as the
    # value it varies. It matters at exactly one point: k=5, 10 and 20 give 14 on both arms, while
    # k=50 gives 12 on all frames and 14 on the ok-frames subset. Reading the wrong arm therefore
    # reproduces three of the four counts and silently contradicts the fourth, which is the one
    # the sentence exists to report.
    #
    # Worth carrying into the prose: the single place the ordering weakens is also the single
    # place the two frame sets disagree, so the 12 is a property of k=50 on all frames rather
    # than of k=50 as such.
    # The purity ordering at k = 5, 20 and 50, one file each.
    with sources("robustness_row_k5.json", "robustness_row_k20.json", "robustness_row_k50.json"):
        for k, printed in ((5, 14), (20, 14), (50, 12)):
            arm = dig(load("robustness_row_k%d.json" % k), "all_frames_summary/no-text")
            yield (
                printed,
                "models whose neighbours share the scanner above the plane at k=%d" % k,
                arm["scanner_purity_exceeds_plane"],
            )
            if k == 50:
                yield (
                    14,
                    "the same at k=50 on the ok-frames subset, where it does not weaken",
                    dig(
                        load("robustness_row_k50.json"),
                        "ok_frames_summary/no-text/scanner_purity_exceeds_plane",
                    ),
                )

    # The five derived fine-tuning rows, including the recomputed interval.
    with sources("a1_notext_summary.json"):
        summary = load("a1_notext_summary.json")
        yield (
            0.96,
            "scanner decodability with the model frozen, on the same cells",
            dig(summary, "item4_machine_decodability_after_finetune/chance_corrected/frozen"),
        )
        yield (
            Internal(0.115),
            "the pooled-minus-unseen gap with the model frozen",
            dig(summary, "item3b_gap_frozen/mean"),
        )
        yield (
            51,
            "the share of that gap fine-tuning recovers",
            round(100 * dig(summary, "item3b_gap_frozen/share_recovered")),
        )

        # The interval on that share, recomputed from per_model rather than read from
        # item3_recovery_ci95_over_models: a stored interval is exactly the kind of derived number that
        # goes stale when the cells are regenerated. summarise_phase2.py writes that field with the
        # same statistic, so the two agree by construction unless one of them has been edited by hand.
        #
        # The resample is PAIRED -- one set of model indices draws both arms, because the statistic is
        # a ratio of two means over the same FIFTEEN models. Resampling them independently widens it
        # and answers a question nobody asked. The seed and resample count are the published ones.
        #
        # The statistic is the RATIO OF MEANS, 1 - mean(after)/mean(before), which is what the paper
        # prints. The mean of the per-model ratios is a different number -- 0.497 against 0.513 -- and
        # summarise_phase2.py reports it separately as item3_recovery_mean_per_model_ci95.
        #
        # One sensitivity worth knowing: the interval depends on the ORDER of the models, because the
        # RNG draws indices into whatever order per_model happens to carry. The same fifteen models in
        # registry order give [0.368, 0.630] and in another order [0.371, 0.629]. Both print as 0.37
        # to 0.63, so these two rows gate the estimate and not the draw, but the dependence is real.
        per_model = dig(summary, "per_model")
        frozen_gap = np.array([m["pooled_minus_unseen_frozen"] for m in per_model.values()])
        finetuned_gap = np.array(
            [m["pooled_minus_unseen_after_finetune"] for m in per_model.values()]
        )
        index = np.random.default_rng(RECOVERY_SEED).integers(
            0, frozen_gap.size, size=(RECOVERY_BOOTSTRAP, frozen_gap.size)
        )
        recovered = 1 - finetuned_gap[index].mean(axis=1) / frozen_gap[index].mean(axis=1)
        yield (
            0.37,
            "the lower bound of the 95% interval on the share recovered, over models",
            float(np.percentile(recovered, 2.5)),
        )
        yield (
            0.63,
            "the upper bound of the 95% interval on the share recovered, over models",
            float(np.percentile(recovered, 97.5)),
        )


def main() -> None:
    args = parse()
    cache: dict[str, dict] = {}
    loaded: set[str] = set()
    missing: set[str] = set()
    load = recording_loader(args.results, cache, loaded, missing)

    rows = []
    for printed, name, what, derive in CHECKS:
        try:
            actual = derive(load(name))
        except NotRecomputed as error:
            rows.append(
                {
                    "printed": printed_number(printed),
                    "printed_as": printed_text(printed),
                    "file": name,
                    "sources": [name],
                    "what": what,
                    "kind": kind_of(printed),
                    "status": "NOT_RECOMPUTED",
                    "why": str(error),
                }
            )
            continue
        except (KeyError, IndexError, FileNotFoundError) as error:
            # A row the paper prints as a placeholder, whose file has not been produced yet, is
            # pending and not broken. Before this, naming such a row in PENDING was not enough:
            # the status was decided here, where PENDING was never consulted, so the row failed
            # the build for the crime of not existing yet and the only way to get a green gate
            # was to delete it.
            rows.append(
                {
                    "printed": printed,
                    "file": name,
                    "sources": [name],
                    "what": what,
                    "kind": kind_of(printed),
                    "status": "pending" if what in PENDING else "UNRESOLVED",
                    "why": "%s: %s" % (type(error).__name__, error),
                }
            )
            continue
        agrees = agrees_at_printed_precision(printed, actual)
        rows.append(
            {
                "printed": printed_number(printed),
                "printed_as": printed_text(printed),
                "file": name,
                "sources": [name],
                "what": what,
                "value": float(actual),
                "kind": kind_of(printed),
                # Order matters. This once read `("internal" if Internal else None) or (...)`,
                # which returned "internal" for every internal row and threw `agrees` away, so a
                # table row tracking an internal value could not fail. Disagreement comes first.
                "status": (
                    "pending"
                    if what in PENDING
                    else (
                        "DISAGREES"
                        if not agrees
                        else (
                            "internal"
                            if isinstance(printed, Internal)
                            else "asserts" if isinstance(printed, Asserts) else "agrees"
                        )
                    )
                ),
            }
        )

    # A missing field must be reported, not raised: this runs as a release gate and a crash tells
    # a reader less than a named unresolved row.
    try:
        # CURRENT_SOURCES is read while the generator is suspended at each yield, inside the
        # `with sources(...)` block that row belongs to, so the attribution is exact rather than
        # inferred from which files happened to be loaded between two rows.
        derived = [
            (printed, what, actual, CURRENT_SOURCES) for printed, what, actual in cross_checks(load)
        ]
    except (KeyError, IndexError, FileNotFoundError) as error:
        derived = []
        rows.append(
            {
                "printed": "-",
                "file": "none (the cross-file checks did not run)",
                "sources": [],
                "what": "the cross-file checks could not be computed",
                "status": "UNRESOLVED",
                "why": "%s: %s" % (type(error).__name__, error),
            }
        )
    for printed, what, actual, declared in derived:
        holds = agrees_at_printed_precision(printed, actual)
        if what in PENDING:
            status = "pending"
        elif not holds:
            status = "DISAGREES"
        elif isinstance(printed, Internal):
            status = "internal"
        elif isinstance(printed, Asserts):
            status = "asserts"
        else:
            status = "agrees"
        rows.append(
            {
                "printed": printed_number(printed),
                "printed_as": printed_text(printed),
                "file": ", ".join(declared) if declared else ARITHMETIC,
                "sources": list(declared),
                "what": what,
                "value": float(actual),
                "kind": kind_of(printed),
                "status": status,
            }
        )

    width = max(len(r["what"]) for r in rows)
    print("%-9s %-*s %10s %10s  %s" % ("status", width, "quantity", "printed", "file", "source"))
    print("-" * (width + 46))
    for row in rows:
        shown = "-" if "value" not in row else "%10.4f" % row["value"]
        print(
            "%-9s %-*s %10s %s  %s"
            % (row["status"], width, row["what"], row["printed"], shown, row["file"])
        )

    # Every file read must be declared by some row, and every declared result file must have been
    # read. This is what makes the `sources` column trustworthy rather than decorative: the first
    # direction catches a file whose rows forgot to name it -- which is how 24 result files came to
    # be missing from the shipped bundle -- and the second catches a name that is merely wrong.
    declared_files = {name for r in rows for name in r.get("sources", [])}
    undeclared = sorted(loaded - declared_files)
    if undeclared:
        rows.append(
            {
                "printed": "-",
                "file": ", ".join(undeclared),
                "sources": undeclared,
                "what": "files read by the gate that no row declares",
                "kind": "printed",
                "status": "UNSOURCED",
                "why": "declare these in a sources() block, or the release bundle will omit them",
            }
        )
    phantom = sorted(
        name
        for name in declared_files - loaded
        if name.endswith(".json") and "/" not in name and not name.startswith("none")
    )
    if phantom:
        rows.append(
            {
                "printed": "-",
                "file": ", ".join(phantom),
                "sources": phantom,
                "what": "result files a row declares but the gate never read",
                "kind": "printed",
                "status": "UNSOURCED",
                "why": "the declaration names a file this run did not open",
            }
        )

    pending = [r for r in rows if r["status"] == "pending"]
    # By DECLARED kind, so the three counts are a property of the gate and not of the data. See
    # kind_of.
    internal = [r for r in rows if r.get("kind") == "internal"]
    asserts = [r for r in rows if r.get("kind") == "asserts"]
    bad = [r for r in rows if r["status"] not in ("agrees", "pending", "internal", "asserts")]
    bad_printed = [r for r in bad if r.get("kind") == "printed"]
    bad_internal = [r for r in bad if r.get("kind") == "internal"]
    bad_asserts = [r for r in bad if r.get("kind") == "asserts"]
    # The headline counts PRINTED values. Internal-consistency rows are reported on their own line
    # rather than folded in: a total that includes rows tracking no prose overstates how much of
    # the paper this gate covers.
    printed_rows = len(rows) - len(internal) - len(asserts)
    print(
        "\n%d printed values checked, %d agree, %d pending, %d to look at"
        % (
            printed_rows,
            printed_rows - len(bad_printed) - len(pending),
            len(pending),
            len(bad_printed),
        )
    )
    print(
        "%d internal-consistency rows, which the paper does not print%s"
        % (len(internal), ", %d to look at" % len(bad_internal) if bad_internal else "")
    )
    print(
        "%d assertion rows, which pin a definition rather than check a printed value%s"
        % (len(asserts), ", %d to look at" % len(bad_asserts) if bad_asserts else "")
    )
    for row in bad:
        print("   %-9s %s (%s)" % (row["status"], row["what"], row.get("why", "")))

    # What each file it read was computed in. Reported, never failed: the shipped results predate
    # the block, and failing them would say the environment was wrong when the truth is that nobody
    # recorded it. The thread count is included because it is the one that bit -- two shipped files
    # reproduce only at a thread count other than one.
    environments: dict[str, int] = {}
    for name in sorted(loaded):
        try:
            block = (load(name).get("provenance") or {}).get("environment")
        except Exception:
            continue
        if not block:
            key = "no environment recorded"
        else:
            packages = block.get("packages") or {}
            key = "python %s, scikit-learn %s, numpy %s, BLAS %s at %s thread(s)" % (
                block.get("python"),
                packages.get("scikit-learn"),
                packages.get("numpy"),
                (block.get("blas") or {}).get("name"),
                (block.get("blas") or {}).get("threads"),
            )
        environments[key] = environments.get(key, 0) + 1
    if environments:
        print("\nthe environments these results record:")
        for key, count in sorted(environments.items(), key=lambda pair: -pair[1]):
            print("   %3d file(s)  %s" % (count, key))
    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "generator": generator_stamp(printed_rows, pending, bad),
                    "checks": rows,
                    "n_disagreeing": len(bad),
                    "n_internal_consistency_rows": len(internal),
                    "n_assertion_rows": len(asserts),
                },
                indent=1,
            )
        )
        print("\nwrote %s" % args.out)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
