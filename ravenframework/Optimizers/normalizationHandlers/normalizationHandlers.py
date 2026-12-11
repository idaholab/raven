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
  Objective-normalization handlers for the NSGA-III many-objective genetic algorithm.

  A normalization handler maps the combined population's minimization-space objective values onto a
  common adaptive scale before association with reference directions, so that objectives with
  different magnitudes contribute comparably. It is the mix-and-match operator selected via
  <objectiveNormalization type="..."> under <MultiObjectiveGeneticAlgorithm type="NSGA-III">.

  Implemented handlers (with their literature source):
    1. hyperplane -- Deb & Jain (2014) adaptive normalization: translate by the ideal point, find per-
       objective extreme points via an Achievement Scalarizing Function, build the linear hyperplane
       through them, and divide by its intercepts (default). The optimizer passes a run memory so the
       ideal point and the extreme points carry over between generations, as in pymoo and DEAP.
    2. simplexSum  -- translate by the ideal point and divide each point by the sum of its translated
       objectives, projecting onto the unit simplex. Cheap, robust when the hyperplane is ill-posed.
    3. none        -- translate by the ideal point only (no scaling).

  Handler contract:
    def handler(caller, objectives, referenceMask=None, **kwargs) -> np.ndarray
      @ In, caller, object, the optimizer instance (for logging / attribute access)
      @ In, objectives, np.ndarray, (nPoints, nObjectives) minimization-space objective values
      @ In, referenceMask, np.ndarray of bool, optional, (nPoints,) the rows the scale is built from.
        NSGA-III passes S_t (every front up to and including the splitting one), as in Deb & Jain
        (2014); every row is then normalized on that scale. None means all rows.
      @ Out, normalized, np.ndarray, (nPoints, nObjectives) translated/scaled objectives

  @authors: Mohammad Abdo (@Jimmy-INL)
"""
# External Modules----------------------------------------------------------------------------------
import numpy as np
# External Modules End------------------------------------------------------------------------------


def _findExtremePoints(translated):
  """
    Identify the per-objective extreme points of a translated point set using an Achievement
    Scalarizing Function (ASF): for objective j the extreme point minimizes max_i(f_i / w_i) with
    a weight vector that is 1 on axis j and a tiny epsilon elsewhere (Deb & Jain 2014).
    @ In, translated, np.ndarray, (nPoints, nObjectives) ideal-translated objective values (>= 0)
    @ Out, extremePoints, np.ndarray, (nObjectives, nObjectives) one extreme point per objective
  """
  numObjectives = translated.shape[1]
  weights = np.full((numObjectives, numObjectives), 1e-6)
  np.fill_diagonal(weights, 1.0)
  extremePoints = []
  for weight in weights:
    denom = np.where(weight == 0.0, 1e-12, weight)
    asf = np.max(translated / denom, axis=1)
    extremePoints.append(translated[int(np.argmin(asf))])
  return np.array(extremePoints)


def _computeIntercepts(extremePoints, translated, caller=None):
  """
    Compute the intercepts of the linear hyperplane through the extreme points (solve
    extremePoints @ a = 1, intercepts = 1/a). When the hyperplane is degenerate (singular, or a
    non-positive intercept), fall back to the per-objective worst value of the points given, which
    is the nadir of S_t when the caller passes S_t. An objective that is constant over those points
    keeps scale 1. Each fallback is reported through caller.raiseAWarning.
    @ In, extremePoints, np.ndarray, (nObjectives, nObjectives) extreme points
    @ In, translated, np.ndarray, (nPoints, nObjectives) ideal-translated objective values the scale is built from
    @ In, caller, object, optional, the optimizer instance (for the warning)
    @ Out, intercepts, np.ndarray, (nObjectives,) per-objective intercepts (> 0)
  """
  numObjectives = translated.shape[1]
  intercepts = None
  if extremePoints.shape[0] == numObjectives and np.linalg.matrix_rank(extremePoints) == numObjectives:
    try:
      solution = np.linalg.solve(extremePoints, np.ones(numObjectives))
      with np.errstate(divide='ignore', invalid='ignore'):
        intercepts = 1.0 / solution
    except np.linalg.LinAlgError:
      intercepts = None
  if intercepts is None or not np.all(np.isfinite(intercepts)) or np.any(intercepts <= 1e-12):
    if caller is not None and hasattr(caller, 'raiseAWarning'):
      caller.raiseAWarning('NSGA-III normalization: the extreme points do not define a hyperplane; '
                           'scaling each objective by its worst value on the current fronts instead.')
    intercepts = np.max(translated, axis=0)
  constant = intercepts <= 1e-12
  if np.any(constant) and caller is not None and hasattr(caller, 'raiseAWarning'):
    caller.raiseAWarning(f'NSGA-III normalization: {int(np.sum(constant))} objective(s) take a single value '
                         'on the current fronts; they are left unscaled.')
  return np.where(constant, 1.0, intercepts)


def _scaleRows(objectives, referenceMask):
  """
    Pick the rows the normalization scale is built from.
    @ In, objectives, np.ndarray, (nPoints, nObjectives) minimization-space objective values
    @ In, referenceMask, np.ndarray of bool or None, rows to use (None: all)
    @ Out, rows, np.ndarray, (nReference, nObjectives) the reference rows
  """
  if referenceMask is None:
    return objectives
  mask = np.asarray(referenceMask, dtype=bool)
  return objectives[mask] if mask.any() else objectives


def hyperplane(caller, objectives, referenceMask=None, state=None, firstFront=None, **kwargs):
  """
    Deb & Jain (2014) adaptive hyperplane normalization, with the memory that makes it stable.

    Without `state` it is the one-generation form: the ideal point, the extreme points and the
    intercepts come from the reference rows (S_t) of this call.

    With `state` (a dict kept by the optimizer for the whole run) it follows the reference
    implementations (pymoo's HyperplaneNormalization, DEAP's selNSGA3WithMemory):
      - the ideal point is the best value of each objective seen in any generation;
      - the extreme points are chosen from the previous extreme points plus this generation's first
        front, with the achievement scalarizing function, so a good extreme point is never lost;
      - the nadir is the hyperplane's intercepts, capped by the worst value seen so far; when the
        hyperplane is degenerate, the worst point of the first front; when an objective's range is
        below 1e-6, the worst point of the population.
    Recomputing all of this from each generation alone lets the scale jump between generations,
    which slows convergence and can collapse a biased-density front (DTLZ4).
    @ In, caller, object, the optimizer instance (for logging)
    @ In, objectives, np.ndarray, (nPoints, nObjectives) minimization-space objective values
    @ In, referenceMask, np.ndarray of bool, optional, rows the one-generation scale is built from
    @ In, state, dict, optional, run memory (keys ideal, worst, extremes), updated in place
    @ In, firstFront, np.ndarray of int, optional, rows of the first nondominated front (for state)
    @ Out, normalized, np.ndarray, (nPoints, nObjectives) normalized objectives
  """
  if state is None:
    reference = _scaleRows(objectives, referenceMask)
    ideal = np.min(reference, axis=0)
    translatedReference = reference - ideal
    intercepts = _computeIntercepts(_findExtremePoints(translatedReference), translatedReference, caller)
    normalized = (objectives - ideal) / intercepts
    normalized = np.where(np.isfinite(normalized), normalized, 0.0)
    if referenceMask is None:
      normalized = np.clip(normalized, 0.0, None)
    return normalized

  objectives = np.asarray(objectives, dtype=float)
  numObjectives = objectives.shape[1]
  front = objectives if firstFront is None or len(firstFront) == 0 else objectives[np.asarray(firstFront, dtype=int)]
  previousIdeal = state.get('ideal')
  previousWorst = state.get('worst')
  ideal = objectives.min(axis=0) if previousIdeal is None else np.minimum(previousIdeal, objectives.min(axis=0))
  worst = objectives.max(axis=0) if previousWorst is None else np.maximum(previousWorst, objectives.max(axis=0))
  candidates = front if state.get('extremes') is None else np.vstack([state['extremes'], front])
  shifted = candidates - ideal
  shifted[shifted < 1e-3] = 0.0           # pymoo: treat near-ideal coordinates as on the axis
  weights = np.full((numObjectives, numObjectives), 1e6)
  np.fill_diagonal(weights, 1.0)
  asf = np.max(shifted[None, :, :] * weights[:, None, :], axis=2)
  extremes = candidates[np.argmin(asf, axis=1)]
  try:
    offsets = extremes - ideal
    plane = np.linalg.solve(offsets, np.ones(numObjectives))
    with np.errstate(divide='ignore', invalid='ignore'):
      intercepts = 1.0 / plane
    if not np.allclose(offsets @ plane, np.ones(numObjectives)) or np.any(~np.isfinite(intercepts)) \
       or np.any(intercepts <= 1e-6):
      raise np.linalg.LinAlgError
    nadir = ideal + intercepts
    nadir = np.minimum(nadir, worst)
  except np.linalg.LinAlgError:
    if caller is not None and hasattr(caller, 'raiseAWarning'):
      caller.raiseAWarning('NSGA-III normalization: the extreme points do not define a hyperplane; '
                           'scaling each objective by its worst value on the current fronts instead.')
    nadir = front.max(axis=0)
  small = nadir - ideal <= 1e-6
  if np.any(small):
    nadir[small] = objectives.max(axis=0)[small]
  span = nadir - ideal
  span[span <= 1e-12] = 1.0
  state['ideal'], state['worst'], state['extremes'] = ideal, worst, extremes
  return (objectives - ideal) / span


def simplexSum(caller, objectives, referenceMask=None, **kwargs):
  """
    Translate by the ideal point (of the reference rows) and scale each point by the sum of its
    translated objectives, projecting onto the unit simplex (degenerate zero-sum points map to the origin).
    @ In, caller, object, the optimizer instance (for logging)
    @ In, objectives, np.ndarray, (nPoints, nObjectives) minimization-space objective values
    @ In, referenceMask, np.ndarray of bool, optional, rows the ideal point is taken from (None: all)
    @ Out, normalized, np.ndarray, (nPoints, nObjectives) simplex-projected objectives (>= 0)
  """
  translated = objectives - np.min(_scaleRows(objectives, referenceMask), axis=0)
  rowSums = np.sum(translated, axis=1, keepdims=True)
  rowSums = np.where(rowSums <= 1e-12, 1.0, rowSums)
  return np.clip(translated / rowSums, 0.0, None)


def none(caller, objectives, referenceMask=None, **kwargs):
  """
    Translate by the ideal point (of the reference rows) only, with no scaling.
    @ In, caller, object, the optimizer instance (for logging)
    @ In, objectives, np.ndarray, (nPoints, nObjectives) minimization-space objective values
    @ In, referenceMask, np.ndarray of bool, optional, rows the ideal point is taken from (None: all)
    @ Out, normalized, np.ndarray, (nPoints, nObjectives) ideal-translated objectives (>= 0)
  """
  return np.clip(objectives - np.min(_scaleRows(objectives, referenceMask), axis=0), 0.0, None)


__normalizationHandlers = {}
__normalizationHandlers['hyperplane'] = hyperplane
__normalizationHandlers['simplexSum'] = simplexSum
__normalizationHandlers['none'] = none


def returnInstance(cls, name):
  """
    Return the normalization handler registered under `name`.
    @ In, cls, class type, the caller (for raiseAnError on an unknown name)
    @ In, name, str, the <objectiveNormalization type="..."> value
    @ Out, __normalizationHandlers[name], function, the normalization handler
  """
  if name not in __normalizationHandlers:
    cls.raiseAnError(IOError, "{} is not a valid option for <objectiveNormalization>. Valid options are: {}. "
                     "Please review the spelling of the normalization handler.".format(
                       name, list(__normalizationHandlers.keys())))
  return __normalizationHandlers[name]
