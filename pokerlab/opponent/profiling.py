"""Player types from a Gaussian mixture over VPIP, PFR and aggression.

scikit-learn fits the mixture. Its components are named by matching the standardised
component means one-to-one to four prototypes (tight or loose by VPIP, aggressive or
passive by PFR and aggression) with an assignment problem. Memberships are the posterior
component probabilities.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture

FloatArray = npt.NDArray[np.float64]
FEATURES: Final[tuple[str, ...]] = ("vpip", "pfr", "aggression")
TYPES: Final[tuple[str, ...]] = (
    "tight-aggressive",
    "loose-aggressive",
    "tight-passive",
    "loose-passive",
)
_PROTOTYPES: Final = np.array(
    [[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0]]
)


@dataclass(frozen=True, eq=False)
class TypeModel:
    """A Gaussian mixture over standardised (VPIP, PFR, aggression), with its components matched to
    the named player types."""

    mixture: GaussianMixture
    centre: FloatArray
    scale: FloatArray
    order: npt.NDArray[np.int64]  # component index of each of TYPES

    def memberships(self, features: npt.ArrayLike) -> FloatArray:
        """Probability of each of :data:`TYPES` for each row of (vpip, pfr, aggression)."""
        x = np.atleast_2d(np.asarray(features, dtype=np.float64))
        standard = (x - self.centre) / self.scale
        result: FloatArray = self.mixture.predict_proba(standard)[:, self.order]
        return result

    def means(self) -> FloatArray:
        """Component means in feature units, in the order of :data:`TYPES`."""
        result: FloatArray = self.mixture.means_[self.order] * self.scale + self.centre
        return result


def fit_types(features: npt.ArrayLike, *, seed: int) -> TypeModel:
    """Fit four components to rows of posterior-mean (vpip, pfr, aggression)."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or x.shape[0] < 2 * len(TYPES):
        raise ValueError("need at least eight rows of (vpip, pfr, aggression)")
    centre = x.mean(axis=0)
    scale = np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
    mixture = GaussianMixture(
        n_components=len(TYPES), covariance_type="diag", n_init=10, random_state=seed
    ).fit((x - centre) / scale)
    distance = ((_PROTOTYPES[:, None, :] - mixture.means_[None, :, :]) ** 2).sum(axis=2)
    _, columns = linear_sum_assignment(distance)
    return TypeModel(mixture, centre, scale, columns.astype(np.int64))
