# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The experiments, grouped by what they take as their subject.

Twenty modules sat flat here, from a 163-line mask reader to a 1,180-line stitching module, with
no way to tell from the listing which ones belonged together or where a new one should go. They
are now in five subpackages, each of which states in its own ``__init__`` what belongs in it AND
what does not -- the second half being the part that keeps a group from becoming a bucket:

    frames/     the image is the subject: masks, OCR text, crops, row sets, power spectra
    agreement/  a PAIR of encoders is the subject: stitching, RSA, retention, the floors
    maps/       a position inside the frame is the subject: dense maps, radial readouts
    transfer/   training and evaluation are different cohorts: ALine, fine-tuning
    concepts/   what the features encode and what erasing it costs

**Nothing is re-exported here, deliberately.** ``from ...experiments import stitching`` no longer
resolves; the import names its group. Re-exporting the twenty names would have kept every existing
caller working and would also have made this file a central list to edit whenever a module is
added -- which is the thing the cohort, encoder and analysis registries were changed to stop
needing. Adding an experiment is dropping a file into the right subpackage and nothing else.

The grouping is by subject rather than by paper section, because a section is renamed between
rounds and a subject is not. Where a module could sit in two groups the question to ask is what its
first argument is: a frame, a pair, a position, a cohort, or a concept.

Importing a subpackage here triggers the side-effect registrations in its modules.
"""

# Import subpackages so their Analysis subclasses register with the single registry.
from . import frames
from . import agreement
from . import maps
from . import transfer
from . import concepts
from . import capacity
from . import clinical
from . import patches
from . import segmentation
