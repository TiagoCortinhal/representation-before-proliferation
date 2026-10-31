from .fetal_planes import FetalPlanesCohort
from .african_planes import AfricanPlanesCohort
from .ucl import UCLCohort
from ..registries import CohortRegistry

# Register cohorts
CohortRegistry.register("FETAL_PLANES", FetalPlanesCohort)
CohortRegistry.register("AFRICAN_PLANES", AfricanPlanesCohort)
CohortRegistry.register("UCL", UCLCohort)

__all__ = ["FetalPlanesCohort", "AfricanPlanesCohort", "UCLCohort", "CohortRegistry"]
