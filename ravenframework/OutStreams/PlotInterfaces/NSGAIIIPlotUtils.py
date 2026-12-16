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

  The plots call the optimizer's own operator handlers instead of carrying a second copy of the math
  (an earlier copy built a different reference set: 48 directions where the optimizer used 45 for 3
  objectives and a population of 50). Each plot takes the same <referenceDirections>,
  <objectiveNormalization> and <association> types as the optimizer; set them to the run's values.

  What the plots can and cannot reproduce: the reference directions are exactly the optimizer's. The
  niche assignment is recomputed from the exported survivors, replaying the hyperplane memory (ideal
  and extreme points) generation by generation. The optimizer normalized the 2N combined population
  (parents and offspring) before survival, and the export holds only the N survivors, so after the
  first generation the plotted niches approximate the optimizer's rather than repeat them exactly.
"""

import numpy as np

from ...Optimizers.referenceDirectionHandlers import referenceDirectionHandlers
from ...Optimizers.normalizationHandlers import normalizationHandlers
from ...Optimizers.associationHandlers import associationHandlers
from ...utils import InputData, InputTypes

# operator types the plots accept, as (default, choices); they mirror the NSGA-III optimizer's
# <referenceDirections>, <objectiveNormalization> and <association> enums (a unit test checks it)
OPERATOR_TYPES = {
  'referenceDirections': ('dasDennis', ['dasDennis']),
  'objectiveNormalization': ('hyperplane', ['hyperplane', 'simplexSum', 'none']),
  'association': ('perpendicular', ['perpendicular']),
}


def addOperatorTypeNodes(spec, plotName):
  """
    Add the <referenceDirections>, <objectiveNormalization> and <association> nodes to a plot spec,
    each with a `type` attribute that takes the optimizer's values.
    @ In, spec, InputData.ParameterInput, the plot's input specification
    @ In, plotName, str, the plot class name, to keep the enum type names unique in the XSD
    @ Out, None
  """
  for node, (default, choices) in OPERATOR_TYPES.items():
    sub = InputData.parameterInputFactory(node, strictMode=True, contentType=InputTypes.StringType,
        descr=rf"""the \xmlNode{{{node}}} type of the NSGA-III run being plotted; set it to the run's
                   value (default \xmlString{{{default}}}).""")
    sub.addParam('type', InputTypes.makeEnumType(f'{plotName}{node}', f'{plotName}{node}Type', choices),
                 False, descr=rf"""one of the optimizer's \xmlNode{{{node}}} types (default \xmlString{{{default}}}).""")
    spec.addSub(sub)


def readOperatorTypes(spec):
  """
    The operator types given to a plot, with the optimizer's defaults for the ones left out.
    @ In, spec, InputData.ParameterInput, the parsed plot input
    @ Out, types, dict, node name -> type
  """
  types = {}
  for node, (default, _) in OPERATOR_TYPES.items():
    sub = spec.findFirst(node)
    types[node] = sub.parameterValues.get('type', default) if sub is not None else default
  return types


def defaultOperatorTypes():
  """
    @ In, None
    @ Out, types, dict, node name -> the optimizer's default type
  """
  return {node: default for node, (default, _) in OPERATOR_TYPES.items()}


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


def normalizeObjectives(values, kind='hyperplane', state=None, firstFront=None):
  """
    The optimizer's objective normalization applied to one generation's survivors.
    @ In, values, np.ndarray, (nPoints, nObjectives) minimization-space objective values
    @ In, kind, str, optional, the <objectiveNormalization type="..."> the run used
    @ In, state, dict, optional, run memory carried across generations (see replayNormalization)
    @ In, firstFront, np.ndarray of int, optional, rows of the first nondominated front (for state)
    @ Out, normalized, np.ndarray, (nPoints, nObjectives) normalized objectives
  """
  if values.size == 0:
    return values
  handler = normalizationHandlers.returnInstance(_CALLER, kind)
  return handler(_CALLER, np.asarray(values, dtype=float), state=state, firstFront=firstFront)


def replayNormalization(generations, kind='hyperplane'):
  """
    Normalize a run's generations in order, carrying the run memory from one to the next the way
    NSGA-III does (for hyperplane: the best ideal point and the extreme points seen so far).
    @ In, generations, list, (values, firstFront) per generation in run order: (nPoints, nObjectives)
      minimization-space values and the rows of the first front (None: every row)
    @ In, kind, str, optional, the <objectiveNormalization type="..."> the run used
    @ Out, normalized, list, (nPoints, nObjectives) normalized objectives per generation
  """
  state = {}
  return [normalizeObjectives(values, kind, state=state, firstFront=firstFront)
          for values, firstFront in generations]


def firstFrontRows(subset):
  """
    Rows of a generation's first nondominated front, from the export's rank column.
    @ In, subset, pandas.DataFrame, one generation's unique rows
    @ Out, rows, np.ndarray of int or None, positions of the rank-1 rows (None when there is no rank column)
  """
  if 'rank' not in subset.columns:
    return None
  return np.flatnonzero(subset['rank'].to_numpy() == 1)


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
