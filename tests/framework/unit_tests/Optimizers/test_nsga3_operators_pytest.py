# Copyright 2017 Battelle Energy Alliance, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
  Unit tests for the NSGA-III reference-point operator families: reference directions, objective
  normalization, association, and niching. The assertions check fidelity to Das & Dennis (1998) and
  Deb & Jain (2014), not merely that the code runs.
"""
from math import comb

import numpy as np

from ravenframework.Optimizers.referenceDirectionHandlers.referenceDirectionHandlers import (
    dasDennis, returnInstance as referenceDirectionReturnInstance)
from ravenframework.Optimizers.normalizationHandlers.normalizationHandlers import (
    hyperplane, simplexSum, none as noNormalization, returnInstance as normalizationReturnInstance)
from ravenframework.Optimizers.associationHandlers.associationHandlers import (
    perpendicular, returnInstance as associationReturnInstance)
from ravenframework.Optimizers.nichingHandlers.nichingHandlers import (
    returnInstance as nichingReturnInstance)


class _Caller:
  """Minimal stand-in for the optimizer: supplies the raiseAnError hook the handlers use."""
  def raiseAnError(self, etype, msg):
    """
      Raise the given error type, mimicking the RAVEN BaseType hook.
      @ In, etype, type, exception class
      @ In, msg, str, message
      @ Out, None
    """
    raise etype(msg)


CALLER = _Caller()


def test_das_dennis_counts_and_simplex():
  """dasDennis points lie on the unit simplex and the boundary-layer count obeys Das & Dennis."""
  for numObjectives, populationSize in [(2, 50), (3, 50), (5, 100)]:
    directions = dasDennis(CALLER, numObjectives, populationSize)
    assert directions.shape[1] == numObjectives
    # every reference point lies on the unit simplex (coordinates sum to 1, nonnegative)
    assert np.allclose(directions.sum(axis=1), 1.0)
    assert np.all(directions >= -1e-12)
    # the boundary layer alone must be a valid Das & Dennis lattice not exceeding the population
    divisions = 1
    while comb(divisions + numObjectives, numObjectives - 1) <= populationSize:
      divisions += 1
    boundaryCount = comb(divisions - 1 + numObjectives - 1, numObjectives - 1)
    assert len(directions) >= boundaryCount


def test_das_dennis_two_layer_adds_interior_points():
  """For M > 2 the Deb & Jain inside layer adds points strictly interior to the simplex."""
  directions = dasDennis(CALLER, 3, 100)
  # interior (inside-layer) points have all coordinates strictly positive; boundary points have a zero
  interior = np.all(directions > 1e-9, axis=1)
  assert interior.any(), 'expected an interior (inside-layer) reference point for M=3'


def test_normalization_handlers_nonnegative_and_finite():
  """All normalization handlers return finite, nonnegative, correctly shaped arrays."""
  rng = np.random.default_rng(0)
  objectives = np.abs(rng.random((12, 3))) + 0.1
  for handler in (hyperplane, simplexSum, noNormalization):
    normalized = handler(CALLER, objectives)
    assert normalized.shape == objectives.shape
    assert np.isfinite(normalized).all()
    assert np.all(normalized >= -1e-12)
  # simplexSum projects onto the unit simplex: nonzero rows sum to 1
  projected = simplexSum(CALLER, objectives)
  assert np.allclose(projected.sum(axis=1), 1.0)


def test_perpendicular_association_is_order_invariant():
  """Association assigns the same reference direction regardless of the point ordering."""
  refs = dasDennis(CALLER, 3, 50)
  rng = np.random.default_rng(1)
  points = hyperplane(CALLER, np.abs(rng.random((20, 3))) + 0.05)
  idx, dist = perpendicular(CALLER, points, refs)
  assert np.all(dist >= -1e-12) and np.isfinite(dist).all()
  # permuting the points permutes the association identically (no order dependence)
  perm = rng.permutation(len(points))
  idxPerm, _ = perpendicular(CALLER, points[perm], refs)
  assert np.array_equal(idxPerm, idx[perm])


def test_niching_fills_requested_slots_and_balances():
  """referencePointDeterministic selects exactly the requested number and spreads across niches."""
  nicher = nichingReturnInstance(CALLER, 'referencePointDeterministic')
  refs = dasDennis(CALLER, 3, 20)
  rng = np.random.default_rng(2)
  normalized = hyperplane(CALLER, np.abs(rng.random((30, 3))) + 0.05)
  front = list(range(30))
  slots = 10
  selected, distanceCache, countsUpdate = nicher(
      CALLER, front=front, slots=slots, normalized=normalized, selectedIndices=[],
      nicheCounts=np.zeros(len(refs), dtype=int), referenceDirections=refs, associate=perpendicular)
  assert len(selected) == slots
  assert len(set(selected)) == slots           # no duplicate survivors
  assert set(selected).issubset(set(front))    # survivors come from the front
  assert int(countsUpdate.sum()) == slots       # niche counts account for every selection
  assert all(idx in distanceCache for idx in selected)


def test_niching_does_not_recount_earlier_front_survivors():
  """
    Deb & Jain (2014) Algorithm 4: rho starts from the earlier-front niche counts as passed in. The
    handler must not re-associate selectedIndices on top of nicheCounts (that counted each earlier
    survivor twice). Here one earlier survivor sits on direction 0 and two slots remain: the correct
    rho = [1, 0, 0] picks the direction-1 candidate first, then (rho tie at 1 between directions 0 and
    1, lowest index wins) the closest direction-0 candidate, index 4. The doubled rho = [2, 0, 0]
    would instead take a second direction-1 candidate, index 2.
  """
  nicher = nichingReturnInstance(CALLER, 'referencePointDeterministic')
  refs = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
  normalized = np.array([[1.0, 0.01], [0.5, 0.49], [0.52, 0.5], [0.97, 0.05], [0.95, 0.02]])
  earlier = [0]
  assocEarlier, _ = perpendicular(CALLER, normalized[earlier], refs)
  nicheCounts = np.bincount(assocEarlier, minlength=len(refs))
  assert nicheCounts.tolist() == [1, 0, 0]
  selected, _, countsUpdate = nicher(
      CALLER, front=[1, 2, 3, 4], slots=2, normalized=normalized, selectedIndices=earlier,
      nicheCounts=nicheCounts, referenceDirections=refs, associate=perpendicular)
  assert selected == [1, 4]
  assert countsUpdate.tolist() == [1, 1, 0]
  assert nicheCounts.tolist() == [1, 0, 0]  # the caller's counts are not mutated


def test_reference_point_survival_uses_minimization_space():
  """
    NSGA-III survival must see minimization-space objectives ("max" negated). For min f1 / max f2
    the Pareto front f1 = f2 normalizes onto the simplex from (0, 1) to (1, 0) only in minimization
    space; in user sign the ideal point lands on the worst f2 and the front collapses onto the
    diagonal (0, 0)-(1, 1), so association no longer spreads it across the reference directions.
  """
  f = np.linspace(0.0, 1.0, 5)
  minSpace = np.c_[f, -f]
  userSign = np.c_[f, f]
  normalizedMin = noNormalization(CALLER, minSpace)
  normalizedUser = noNormalization(CALLER, userSign)
  assert np.allclose(normalizedMin.sum(axis=1), 1.0)         # on the simplex
  assert np.allclose(normalizedUser[:, 0], normalizedUser[:, 1])  # reflected onto the diagonal
  refs = dasDennis(CALLER, 2, 5)
  assocMin, _ = perpendicular(CALLER, normalizedMin, refs)
  assert len(set(assocMin.tolist())) == len(f)                # one niche per front point
  # NSGAIII._processGeneration must hand survival the minimization-space values, not the
  # objMult-flipped user-sign ones used for ranking.
  import inspect
  from ravenframework.Optimizers import NSGAIII
  source = inspect.getsource(NSGAIII.NSGAIII._processGeneration)
  assert '_referencePointSurvival(combinedMinSpaceObjVals' in source


def test_unknown_type_raises_for_each_family():
  """Each family's returnInstance raises a clear IOError on an unknown operator name."""
  for returnInstance in (referenceDirectionReturnInstance, normalizationReturnInstance,
                         associationReturnInstance, nichingReturnInstance):
    try:
      returnInstance(CALLER, 'definitelyNotAHandler')
    except IOError:
      continue
    raise AssertionError('expected IOError for an unknown operator name')
