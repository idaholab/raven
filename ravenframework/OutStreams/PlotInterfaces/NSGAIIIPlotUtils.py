# Copyright 2017 Battelle Energy Alliance, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
  Shared helpers for the NSGA-III diagnostic plots.

  The plots must show the reference directions, normalization and association the optimizer
  actually used, so these helpers call the optimizer's own operator handlers instead of carrying a
  second copy of the math (an earlier copy built a different reference set: 48 directions where the
  optimizer used 45 for 3 objectives and a population of 50).
"""

import numpy as np

from ...Optimizers.referenceDirectionHandlers import referenceDirectionHandlers
from ...Optimizers.normalizationHandlers import normalizationHandlers
from ...Optimizers.associationHandlers import associationHandlers


class _PlotCaller:
  """Minimal stand-in for the optimizer, so the handlers can run outside an optimization."""
  def raiseAnError(self, etype, msg):
    """
      Raise the given error type, as the optimizer's raiseAnError would.
      @ In, etype, type, exception class
      @ In, msg, str, message
      @ Out, None
    """
    raise etype(msg)


_CALLER = _PlotCaller()


def uniqueGenerationRows(subset, columns):
  """
    Keep one row per individual of a generation. The optimizer exports the last generation twice
    (once as "accepted", once as "final"), so counting every row would double each niche.
    @ In, subset, pandas.DataFrame, rows of one generation
    @ In, columns, list, columns that identify an individual (objectives, plus genes when present)
    @ Out, unique, pandas.DataFrame, the rows with duplicates on `columns` removed (first kept)
  """
  present = [c for c in columns if c in subset.columns]
  return subset.drop_duplicates(subset=present) if present else subset


def generateReferenceDirections(numObjectives, populationSize, kind='dasDennis'):
  """
    The optimizer's reference directions for this objective count and population size.
    @ In, numObjectives, int, number of objectives
    @ In, populationSize, int, the optimizer's population size
    @ In, kind, str, optional, the <referenceDirections type="..."> the run used
    @ Out, directions, np.ndarray, (nRef, numObjectives) reference points on the unit simplex
  """
  handler = referenceDirectionHandlers.returnInstance(_CALLER, kind)
  return handler(_CALLER, numObjectives, populationSize)


def normalizeObjectives(values, kind='hyperplane'):
  """
    The optimizer's objective normalization applied to one generation's survivors.
    @ In, values, np.ndarray, (nPoints, nObjectives) minimization-space objective values
    @ In, kind, str, optional, the <objectiveNormalization type="..."> the run used
    @ Out, normalized, np.ndarray, (nPoints, nObjectives) normalized objectives
  """
  if values.size == 0:
    return values
  handler = normalizationHandlers.returnInstance(_CALLER, kind)
  return handler(_CALLER, np.asarray(values, dtype=float))


def associatePoints(normalizedPoints, referenceDirs, kind='perpendicular'):
  """
    The optimizer's association of normalized points with reference directions.
    @ In, normalizedPoints, np.ndarray, (nPoints, nObjectives) normalized objectives
    @ In, referenceDirs, np.ndarray, (nRef, nObjectives) reference directions
    @ In, kind, str, optional, the <association type="..."> the run used
    @ Out, assocIndices, np.ndarray, (nPoints,) associated direction index per point
    @ Out, distances, np.ndarray, (nPoints,) perpendicular distance to the associated line
  """
  handler = associationHandlers.returnInstance(_CALLER, kind)
  return handler(_CALLER, normalizedPoints, referenceDirs)


def minimizationSpace(values, objectives, maximize):
  """
    Put plotted objective values into the minimization space the optimizer niches in: the export
    holds "max" objectives in the user's sign, so negate those (the optimizer multiplies them by -1).
    @ In, values, np.ndarray, (nPoints, nObjectives) exported objective values, columns in `objectives` order
    @ In, objectives, list, objective names, in column order
    @ In, maximize, list, names of the objectives the run maximized (may be empty)
    @ Out, minSpace, np.ndarray, (nPoints, nObjectives) minimization-space values
  """
  values = np.array(values, dtype=float, copy=True)
  for j, name in enumerate(objectives):
    if name in maximize:
      values[:, j] = -values[:, j]
  return values
