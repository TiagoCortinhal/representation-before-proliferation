# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The two frozen cohort tables retired from ``config.py``, kept verbatim with their values.

Retired because they were wrong, and wrong in a way nothing could see: every caller that resolved
a path through them got a directory that does not exist, and a caller that passed a path
explicitly bypassed them, so the two routes disagreed without either failing.

Measured against the cohort classes and ``data/MANIFEST.json``:

    COHORT_DIRECTORIES["FETAL_PLANES"] = "FETAL_PLANES"      class says FETAL_PLANES_ZENODO
    COHORT_DIRECTORIES["AFRICAN"]      = "AFRICAN"           released name is AFRICAN_PLANES
    COHORT_DIRECTORIES["UCL"]          = "UCL"               class says MULTICENTRE_FETAL_BIOMETRY/
                                                             FetalBiometry-Multicentre-Landmarks-2026
    COHORT_CACHES["AFRICAN"]                                 keyed AFRICAN, released AFRICAN_PLANES

Both tables also keyed the five-country set ``AFRICAN`` while every other source in the tree uses
``AFRICAN_PLANES``, so ``cohort_cache("AFRICAN_PLANES")`` raised ``KeyError`` and
``cohort_cache("AFRICAN")`` was the only spelling that worked.

The one value here that was RIGHT and the cohort class had wrong is UCL's cache: these tables and
the manifest both say ``ucl_emb_notext_v2`` where ``cohorts.ucl.UCL.cache`` said
``ucl_emb_notext``. That direction is why the fix reads the manifest rather than trusting either.

Replaced by: the cohort classes for directories, ``data/MANIFEST.json`` for cache names, and
``checks/check_cohort_metadata.py`` which asserts the two agree. Kept here, not deleted, so the
five wrong values stay auditable.
"""

COHORT_DIRECTORIES = {"FETAL_PLANES": "FETAL_PLANES", "AFRICAN": "AFRICAN", "UCL": "UCL"}

COHORT_CACHES = {"FETAL_PLANES": "fp_emb_notext", "AFRICAN": "afr_emb_notext",
                 "UCL": "ucl_emb_notext_v2"}
