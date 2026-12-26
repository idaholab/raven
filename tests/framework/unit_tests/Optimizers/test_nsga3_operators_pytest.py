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


def _nsga3Stub(minMax, popMinObjVals):
  """
    An NSGAIII object with only the attributes _processGeneration reads, for a merge generation.
    @ In, minMax, list, 'min'/'max' per objective
    @ In, popMinObjVals, list, current population's minimization-space objective values per objective
    @ Out, opt, NSGAIII, the stub
  """
  import xarray as xr
  from ravenframework.Optimizers.NSGAIII import NSGAIII
  opt = NSGAIII.__new__(NSGAIII)
  names = [f'f{j + 1}' for j in range(len(minMax))]
  nPop = len(popMinObjVals[0])
  opt._activeTraj = [0]
  opt.counter = 2
  opt._objectiveVar = names
  opt._minMax = list(minMax)
  opt._objMult = {name: (-1 if kind == 'max' else 1) for name, kind in zip(names, minMax)}
  opt._constraintEpsilon = 0.0
  opt.toBeSampled = {'x1': None}
  opt.population = xr.DataArray(np.arange(nPop, dtype=float).reshape(-1, 1), dims=['chromosome', 'Gene'],
                                coords={'chromosome': np.arange(nPop), 'Gene': ['x1']})
  opt.popMinObjVals = [list(v) for v in popMinObjVals]
  opt.popAges = [0] * nPop
  opt.popFitVals = xr.Dataset({name: xr.DataArray(np.zeros(nPop), dims=['chromosome']) for name in names})
  opt.popConstraintVals = xr.DataArray(np.zeros((nPop, 0)), dims=['chromosome', 'Constraint'])
  opt._rankingConstraintVals = lambda values: values
  opt._rankingAlgorithmInstance = lambda caller, objVals, **kw: [1] * len(objVals)
  opt._spawnNextGeneration = lambda traj, info, rlz: None
  return opt


def test_process_generation_passes_minimization_space_to_survival():
  """
    Behavioural guard for the sign fix: with one "max" objective, _processGeneration must hand
    _referencePointSurvival the minimization-space values (max objective still negated), while
    ranking gets the user-sign values. Reverting NSGAIII.py to pass the objMult-flipped values fails
    the first assertion whatever the variable is called.
  """
  import xarray as xr
  popMin = [[0.0, 0.5, 1.0], [-1.0, -0.5, 0.0]]          # f2 is maximized: stored negated
  offMin = [[0.25, 0.75], [-0.75, -0.25]]
  opt = _nsga3Stub(['min', 'max'], popMin)
  seen = {}
  def survival(values, ranks):
    seen['survival'] = np.array(values, dtype=float)
    return np.arange(3), np.zeros(3)
  def ranking(caller, objVals, **kw):
    seen['ranking'] = np.array(objVals, dtype=float)
    return [1] * len(objVals)
  opt._referencePointSurvival = survival
  opt._rankingAlgorithmInstance = ranking
  offspring = xr.DataArray(np.array([[10.0], [11.0]]), dims=['chromosome', 'Gene'],
                           coords={'chromosome': [0, 1], 'Gene': ['x1']})
  offFit = xr.Dataset({name: xr.DataArray(np.zeros(2), dims=['chromosome']) for name in ['f1', 'f2']})
  offCons = xr.DataArray(np.zeros((2, 0)), dims=['chromosome', 'Constraint'])
  opt._processGeneration({'traj': 0}, None, offspring, offMin, offFit, offCons)
  combinedMin = np.array(list(zip(*[popMin[j] + offMin[j] for j in range(2)])))
  assert np.allclose(seen['survival'], combinedMin)            # minimization space
  assert np.allclose(seen['ranking'][:, 1], -combinedMin[:, 1])  # ranking: user sign, with minMask


def test_dasdennis_reproduces_deb_jain_table_one():
  """
    Deb & Jain (2014) Table I: the reference-point counts H for the populations they used. Two
    layers only when the boundary divisions p are fewer than M (Section V).
  """
  for numObjectives, populationSize, expected in [(3, 92, 91), (5, 212, 210), (8, 156, 156),
                                                  (10, 276, 275), (15, 136, 135)]:
    directions = dasDennis(CALLER, numObjectives, populationSize)
    assert len(directions) == expected, (numObjectives, populationSize, len(directions))
    assert np.allclose(directions.sum(axis=1), 1.0)
    assert len(np.unique(directions.round(12), axis=0)) == len(directions)
  # one layer for M = 3 at every population: no jump in the count when the population grows
  assert len(dasDennis(CALLER, 3, 92)) == len(dasDennis(CALLER, 3, 100)) == 91


def test_random_mating_is_uniform_and_seeded():
  """
    NSGA-III mates at random (Deb & Jain 2014, footnote 3): randomMating draws every parent
    uniformly from the population, and the same seed gives the same parents.
  """
  import xarray as xr
  from ravenframework.utils import randomUtils
  from ravenframework.Optimizers.parentSelectors.parentSelectors import returnInstance as parentReturnInstance
  mate = parentReturnInstance(CALLER, 'randomMating')
  pop = xr.DataArray(np.arange(10, dtype=float).reshape(-1, 1), dims=['chromosome', 'Gene'],
                     coords={'chromosome': np.arange(10), 'Gene': ['x']})
  randomUtils.randomSeed(7)
  first = mate(pop, nParents=4000, variables=['x']).values.ravel()
  randomUtils.randomSeed(7)
  second = mate(pop, nParents=4000, variables=['x']).values.ravel()
  assert np.array_equal(first, second)
  counts = np.bincount(first.astype(int), minlength=10)
  assert counts.min() > 0.8 * 400 and counts.max() < 1.2 * 400   # each member about 1/10 of the draws


def test_nsga3_always_mates_at_random(monkeypatch):
  """
    The NSGA-II tournament breaks rank ties by the largest value in the crowding slot, which for
    NSGA-III holds a perpendicular distance (smaller is better). NSGA-III must therefore never use
    it: whatever <parentSelection> says, NSGAIII.handleInput installs randomMating and warns.
  """
  from ravenframework.Optimizers import NSGAIII as nsga3Module
  from ravenframework.Optimizers.MultiObjectiveGeneticAlgorithm import MultiObjectiveGeneticAlgorithm
  from ravenframework.Optimizers.parentSelectors.parentSelectors import randomMating, tournamentSelection
  class Input:
    """A parsed input with none of the NSGA-III operator nodes (all defaults)."""
    def findFirst(self, name):
      """
        No subnode is present.
        @ In, name, str, node name
        @ Out, None
      """
      return None
  def baseHandleInput(self, paramInput):
    """
      Stand-in for the GA/MOGA parsing: the deck asked for the NSGA-II tournament.
      @ In, paramInput, Input, ignored
      @ Out, None
    """
    self._isMultiObjective = True
    self._parentSelectionType = 'tournamentSelection'
    self._parentSelectionInstance = tournamentSelection
    self._survivorSelectionType = 'rankNcrowdingBased'
  monkeypatch.setattr(MultiObjectiveGeneticAlgorithm, 'handleInput', baseHandleInput)
  warnings = []
  opt = nsga3Module.NSGAIII.__new__(nsga3Module.NSGAIII)
  opt.raiseAWarning = warnings.append
  opt.raiseAnError = CALLER.raiseAnError
  opt._referenceDirectionType, opt._normalizationType = 'dasDennis', 'hyperplane'
  opt._associationType, opt._nichingType = 'perpendicular', 'referencePoint'
  nsga3Module.NSGAIII.handleInput(opt, Input())
  assert opt._parentSelectionInstance is randomMating
  assert opt._parentSelectionType == 'randomMating'
  assert any('mates at random' in w for w in warnings)


def test_normalization_scale_comes_from_the_reference_rows():
  """
    Deb & Jain (2014) normalize with S_t: a far dominated point outside the reference rows must not
    change the scale (ideal point, intercepts) of the front.
  """
  front = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
  # a point beyond the splitting front with the smallest f1: it would move the ideal point
  outlier = np.array([[-0.5, 3.0]])
  points = np.vstack([front, outlier])
  inSt = np.array([True, True, True, False])
  withMask = hyperplane(CALLER, points, referenceMask=inSt)
  frontOnly = hyperplane(CALLER, front)
  assert np.allclose(withMask[:3], frontOnly)                  # S_t alone sets the scale
  assert not np.allclose(hyperplane(CALLER, points)[:3], frontOnly)  # without the mask it would not
  assert withMask[3, 0] < 0                                    # the outlier sits below the S_t ideal point


def test_normalization_fallback_warns():
  """A degenerate hyperplane falls back to the worst value per objective and says so."""
  class Warner(_Caller):
    """Caller that records warnings."""
    def __init__(self):
      """
        Start with no warnings.
        @ In, None
        @ Out, None
      """
      self.warnings = []
    def raiseAWarning(self, msg):
      """
        Record a warning.
        @ In, msg, str, message
        @ Out, None
      """
      self.warnings.append(msg)
  caller = Warner()
  # two coincident extreme points: the hyperplane through them is singular
  singular = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
  out = hyperplane(caller, singular)
  assert np.all(np.isfinite(out))
  assert any('do not define a hyperplane' in w for w in caller.warnings)
  # an objective with one value: left unscaled, and reported separately
  caller.warnings.clear()
  hyperplane(caller, np.array([[1.0, 2.0, 3.0]] * 4))
  assert any('take a single value' in w for w in caller.warnings)


def test_nsga3_mates_in_independent_pairs():
  """
    Deb & Jain (2014) cross N/2 independent random pairs, one pair per two children. RAVEN's default
    crosses every pairing of ceil((1 + sqrt(1 + 4N)) / 2) parents (11 for N = 92); NSGA-III must not.
    With an identity crossover each child is a copy of a parent, so the children show which parents
    were used.
  """
  import xarray as xr
  from ravenframework.utils import randomUtils
  from ravenframework.Optimizers.NSGAIII import NSGAIII
  from ravenframework.Optimizers.parentSelectors.parentSelectors import randomMating
  calls = []
  def identityCrossover(parents, **kwargs):
    """
      Return the parents unchanged and record how many came in.
      @ In, parents, xr.DataArray, the pair
      @ In, kwargs, dict, ignored
      @ Out, parents, xr.DataArray, the pair
    """
    calls.append(parents.sizes['chromosome'])
    return parents
  opt = NSGAIII.__new__(NSGAIII)
  opt._populationSize = 92
  opt.toBeSampled = {'x': None}
  opt.population = xr.DataArray(np.arange(92, dtype=float).reshape(-1, 1), dims=['chromosome', 'Gene'],
                                coords={'chromosome': np.arange(92), 'Gene': ['x']})
  opt._parentSelectionInstance = randomMating
  opt._crossoverInstance = identityCrossover
  opt._crossoverProb, opt._crossoverPoints, opt._crossoverOptions = 1.0, None, {}
  opt.distDict, opt.assemblerDict = {}, {'Files': []}
  randomUtils.randomSeed(3)
  children = opt._recombine()
  assert children.sizes['chromosome'] == 92
  assert calls == [2] * 46                                     # 46 pairs, crossed one at a time
  assert len(np.unique(children.values)) > 50                  # far more than 11 distinct parents


def test_sbx_per_gene_probability():
  """
    sbxCrossover with probVar < 1 recombines each gene with that probability (Deb's reference SBX
    uses 0.5); without it every gene is recombined and the random stream is the one earlier RAVEN
    versions used, so existing gold files do not move.
  """
  import xarray as xr
  from ravenframework.utils import randomUtils
  from ravenframework.Optimizers.crossOverOperators.crossovers import sbxCrossover
  genes = [f'x{i}' for i in range(40)]
  parents = xr.DataArray(np.vstack([np.full(40, 0.2), np.full(40, 0.8)]), dims=['chromosome', 'Gene'],
                         coords={'chromosome': [0, 1], 'Gene': genes})
  randomUtils.randomSeed(11)
  every = sbxCrossover(parents, crossoverProb=1.0, eta=30.0).values
  randomUtils.randomSeed(11)
  default = sbxCrossover(parents, crossoverProb=1.0, eta=30.0, probVar=1.0).values
  assert np.array_equal(every, default)                       # probVar=1 draws nothing extra
  assert not np.any(np.isclose(every, 0.2) | np.isclose(every, 0.8))   # every gene recombined
  unchanged = []
  for seed in range(20):
    randomUtils.randomSeed(seed)
    half = sbxCrossover(parents, crossoverProb=1.0, eta=30.0, probVar=0.5).values
    unchanged.append(np.mean(np.isclose(half[0], 0.2) | np.isclose(half[0], 0.8)))
  assert 0.4 < np.mean(unchanged) < 0.6                       # about half the genes pass unchanged


def test_reference_direction_plot_matches_the_optimizer(monkeypatch, tmp_path):
  """
    The NSGA-III reference-direction plot (review point 1 and the plot findings): it has a legend, it
    counts the final generation once although the optimizer exports it twice ("accepted" and
    "final"), and it draws the optimizer's own reference directions.
  """
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  import pandas as pd
  from ravenframework.OutStreams.PlotInterfaces import NSGAIIIReferenceDirectionPlot as plotModule
  from ravenframework.OutStreams.PlotInterfaces import NSGAIIIPlotUtils as plotUtils
  rng = np.random.default_rng(0)
  points = rng.random((50, 3))
  points /= np.linalg.norm(points, axis=1, keepdims=True)     # on the DTLZ2 front
  rows = pd.DataFrame({'x1': np.arange(50.0), 'f1': points[:, 0], 'f2': points[:, 1], 'f3': points[:, 2],
                       'batchId': 15.0, 'rank': 1.0})
  data = pd.concat([rows.assign(accepted='accepted'), rows.assign(accepted='final')], ignore_index=True)
  class Source:
    """A SolutionExport stand-in."""
    name = 'opt_export'
    def asDataset(self):
      """
        The export as an object with to_dataframe().
        @ In, None
        @ Out, frame, object, wraps the DataFrame
      """
      class Frame:
        """to_dataframe() wrapper."""
        def to_dataframe(_self):
          """
            The rows.
            @ In, None
            @ Out, data, pd.DataFrame, export rows
          """
          return data
      return Frame()
  figures = []
  monkeypatch.setattr(plt, 'close', lambda fig=None: figures.append(fig))
  plot = plotModule.NSGAIIIReferenceDirectionPlot.__new__(plotModule.NSGAIIIReferenceDirectionPlot)
  plot.source, plot.index, plot.objectives, plot.maximize = Source(), 'batchId', ['f1', 'f2', 'f3'], []
  plot.generation, plot.rank, plot.population, plot.topDirections = None, None, 50, 15
  plot.operatorTypes = plotUtils.defaultOperatorTypes()
  plot.name = 'reference_directions'
  plot.raiseAWarning = lambda msg: None
  plot._createFilename = lambda defaultName: str(tmp_path / defaultName)
  plot.run()
  fig = figures[-1]
  simplex = fig.axes[0]
  assert simplex.get_legend() is not None
  labels = [t.get_text() for t in simplex.get_legend().get_texts()]
  assert any('Reference direction' in l for l in labels) and any('Sample' in l for l in labels)
  colors = np.asarray(simplex.collections[0].get_array())       # each sample's niche count
  assert len(colors) == 50                                      # each individual once, not 100
  # the counts are the optimizer's: association of the 50 normalized points with its 45 directions
  refs = dasDennis(CALLER, 3, 50)
  # one generation: the optimizer's hyperplane memory starts empty, its first front is every row
  assoc, _ = perpendicular(CALLER, hyperplane(CALLER, points, state={}, firstFront=np.arange(50)), refs)
  expected = np.bincount(assoc, minlength=len(refs))[assoc]
  assert np.array_equal(colors.astype(int), expected)
  assert np.any(colors % 2 == 1)                                # doubling made every count even
  nRef = len(dasDennis(CALLER, 3, 50))
  assert any(f'/{nRef}' in t.get_text() for t in simplex.texts)  # "Active directions: k/45"


def test_hyperplane_memory_keeps_the_ideal_and_extreme_points():
  """
    With a run memory (as NSGA-III passes it), the hyperplane normalization keeps the best ideal
    point and extreme points seen so far: a generation that has lost its extreme points must still be
    scaled by the earlier, wider front (pymoo HyperplaneNormalization, DEAP selNSGA3WithMemory).
  """
  state = {}
  wide = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
  hyperplane(CALLER, wide, state=state, firstFront=np.arange(3))
  assert np.allclose(state['ideal'], [0.0, 0.0])
  narrow = np.array([[0.4, 0.6], [0.5, 0.5], [0.6, 0.4]])         # the extremes are gone
  remembered = hyperplane(CALLER, narrow, state=state, firstFront=np.arange(3))
  forgetful = hyperplane(CALLER, narrow)
  assert np.allclose(remembered, narrow)                           # still the [0, 1] scale of the wide front
  assert not np.allclose(forgetful, remembered)                    # one-generation form rescales to [0, 1]
  assert np.allclose(state['ideal'], [0.0, 0.0])                   # the ideal point is not lost


def test_reference_point_survival_keeps_normalization_memory():
  """
    NSGA-III must hand its run memory to the normalization: after one survival call the optimizer's
    _normalizationState holds the ideal point, and a later call with a narrower front keeps it.
  """
  from ravenframework.Optimizers.NSGAIII import NSGAIII
  from ravenframework.Optimizers.normalizationHandlers.normalizationHandlers import returnInstance as normReturn
  from ravenframework.Optimizers.associationHandlers.associationHandlers import returnInstance as assocReturn
  from ravenframework.Optimizers.referenceDirectionHandlers.referenceDirectionHandlers import returnInstance as refReturn
  opt = NSGAIII.__new__(NSGAIII)
  opt.raiseAWarning = lambda msg: None
  opt._populationSize = 3
  opt._referenceDirections, opt._referenceDirectionsKey = None, None
  opt._referenceDirectionInstance = refReturn(CALLER, 'dasDennis')
  opt._normalizationInstance = normReturn(CALLER, 'hyperplane')
  opt._associationInstance = assocReturn(CALLER, 'perpendicular')
  opt._nichingInstance = nichingReturnInstance(CALLER, 'referencePointDeterministic')
  opt._normalizationState = {}
  wide = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [2.0, 2.0]])
  opt._referencePointSurvival(wide, [1, 1, 1, 2])
  assert np.allclose(opt._normalizationState['ideal'], [0.0, 0.0])
  narrow = np.array([[0.4, 0.6], [0.5, 0.5], [0.6, 0.4], [2.0, 2.0]])
  opt._referencePointSurvival(narrow, [1, 1, 1, 2])
  assert np.allclose(opt._normalizationState['ideal'], [0.0, 0.0])   # remembered, not reset to 0.4


def test_balanced_random_mating_uses_every_member():
  """
    randomMating with balanced=True draws parents from random permutations: in one generation of N
    pairs' worth of parents every member is used, while independent uniform draws miss about 1/e of
    the population (13% for 2N draws).
  """
  import xarray as xr
  from ravenframework.utils import randomUtils
  from ravenframework.Optimizers.parentSelectors.parentSelectors import randomMating
  pop = xr.DataArray(np.arange(92, dtype=float).reshape(-1, 1), dims=['chromosome', 'Gene'],
                     coords={'chromosome': np.arange(92), 'Gene': ['x']})
  randomUtils.randomSeed(5)
  balanced = randomMating(pop, nParents=92, variables=['x'], balanced=True).values.ravel()
  assert sorted(balanced.astype(int).tolist()) == list(range(92))   # each member exactly once
  randomUtils.randomSeed(5)
  uniform = randomMating(pop, nParents=92, variables=['x']).values.ravel()
  assert len(np.unique(uniform)) < 80                              # uniform draws leave members out


def test_niching_breaks_ties_between_least_filled_directions_at_random():
  """
    Deb & Jain (2014) Algorithm 4 picks a random direction among those with the fewest members. With
    three empty directions and one slot, referencePoint must pick each about a third of the time;
    referencePointDeterministic always takes the lowest index.
  """
  from ravenframework.utils import randomUtils
  refs = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
  normalized = np.array([[0.95, 0.05], [0.5, 0.5], [0.05, 0.95]])
  picks = []
  random = nichingReturnInstance(CALLER, 'referencePoint')
  for seed in range(300):
    randomUtils.randomSeed(seed)
    chosen, _, _ = random(CALLER, front=[0, 1, 2], slots=1, normalized=normalized, selectedIndices=[],
                          nicheCounts=np.zeros(3, dtype=int), referenceDirections=refs, associate=perpendicular)
    picks.append(chosen[0])
  counts = np.bincount(picks, minlength=3)
  assert counts.min() > 60, counts                                 # each of the three about 100 times
  deterministic = nichingReturnInstance(CALLER, 'referencePointDeterministic')
  chosen, _, _ = deterministic(CALLER, front=[0, 1, 2], slots=1, normalized=normalized, selectedIndices=[],
                               nicheCounts=np.zeros(3, dtype=int), referenceDirections=refs, associate=perpendicular)
  assert chosen == [0]


def test_unknown_type_raises_for_each_family():
  """Each family's returnInstance raises a clear IOError on an unknown operator name."""
  for returnInstance in (referenceDirectionReturnInstance, normalizationReturnInstance,
                         associationReturnInstance, nichingReturnInstance):
    try:
      returnInstance(CALLER, 'definitelyNotAHandler')
    except IOError:
      continue
    raise AssertionError('expected IOError for an unknown operator name')


# ---- NSGA-III diagnostic plots: operator types, normalization memory, heatmap layout -----------------
class _ExportSource:
  """A SolutionExport stand-in around a DataFrame."""
  name = 'opt_export'
  def __init__(self, data):
    """
      @ In, data, pd.DataFrame, export rows
      @ Out, None
    """
    self.data = data
  def asDataset(self):
    """
      @ In, None
      @ Out, frame, object, has to_dataframe() returning the rows
    """
    data = self.data
    class Frame:
      """to_dataframe() wrapper."""
      def to_dataframe(_self):
        """
          @ In, None
          @ Out, data, pd.DataFrame, export rows
        """
        return data
    return Frame()


def _dtlz2Export(generations, perGeneration=30, seed=3):
  """
    A synthetic NSGA-III export: points on the DTLZ2 front that drift between generations.
    @ In, generations, int, number of generations
    @ In, perGeneration, int, optional, individuals per generation
    @ In, seed, int, optional, random seed
    @ Out, data, pd.DataFrame, export rows (f1, f2, f3, batchId, rank)
  """
  import pandas as pd
  rng = np.random.default_rng(seed)
  frames = []
  for g in range(generations):
    points = rng.random((perGeneration, 3)) * (1.0 + 0.3 * g)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points *= 1.0 + 0.5 / (g + 1)                                  # converging toward the front
    frames.append(pd.DataFrame({'f1': points[:, 0], 'f2': points[:, 1], 'f3': points[:, 2],
                                'batchId': float(g + 1), 'rank': 1.0}))
  return pd.concat(frames, ignore_index=True)


def _findSpec(spec, name):
  """
    @ In, spec, InputData.ParameterInput class, a spec to search
    @ In, name, str, node name
    @ Out, sub, InputData.ParameterInput class or None, the first node with that name (depth first)
  """
  if spec.getName() == name:
    return spec
  for sub in spec.subs:
    found = _findSpec(sub, name)
    if found is not None:
      return found
  return None


def test_plot_operator_types_mirror_the_optimizer():
  """
    The plots' <referenceDirections>, <objectiveNormalization> and <association> types are the
    optimizer's: same choices, same defaults.
  """
  from ravenframework.Optimizers import NSGAIII as nsga3Module
  from ravenframework.OutStreams.PlotInterfaces import NSGAIIIPlotUtils as plotUtils
  optimizerSpec = nsga3Module.NSGAIII.getInputSpecification()
  for node, (default, choices) in plotUtils.OPERATOR_TYPES.items():
    sub = _findSpec(optimizerSpec, node)
    assert sub is not None, node
    assert list(sub.parameters['type']['type'].enumList) == choices, node
  opt = nsga3Module.NSGAIII.__new__(nsga3Module.NSGAIII)
  nsga3Module.NSGAIII.__init__(opt)
  assert (opt._referenceDirectionType, opt._normalizationType, opt._associationType) == \
         tuple(default for default, _ in plotUtils.OPERATOR_TYPES.values())


def test_replay_normalization_carries_the_optimizer_memory():
  """
    replayNormalization feeds one run memory through the generations in order, as NSGA-III does, so
    generation k is normalized with the ideal and extreme points of generations 1..k.
  """
  from ravenframework.OutStreams.PlotInterfaces import NSGAIIIPlotUtils as plotUtils
  wide = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
  narrow = np.array([[0.4, 0.6], [0.5, 0.5], [0.6, 0.4]])
  replayed = plotUtils.replayNormalization([(wide, None), (narrow, None)])
  state = {}
  hyperplane(CALLER, wide, state=state, firstFront=np.arange(3))
  assert np.allclose(replayed[1], hyperplane(CALLER, narrow, state=state, firstFront=np.arange(3)))
  assert not np.allclose(replayed[1], hyperplane(CALLER, narrow))   # the one-generation form differs


def test_plots_use_the_configured_normalization(monkeypatch, tmp_path):
  """
    With <objectiveNormalization type="simplexSum">, both plots niche with simplexSum (review: the
    plots used the defaults whatever the run was configured with).
  """
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from ravenframework.OutStreams.PlotInterfaces import NSGAIIIPlotUtils as plotUtils
  from ravenframework.OutStreams.PlotInterfaces import NSGAIIIReferenceDirectionPlot as refModule
  data = _dtlz2Export(1, perGeneration=40)
  points = data[['f1', 'f2', 'f3']].to_numpy()
  figures = []
  monkeypatch.setattr(plt, 'close', lambda fig=None: figures.append(fig))
  colorsByType = {}
  for kind in ('hyperplane', 'simplexSum'):
    plot = refModule.NSGAIIIReferenceDirectionPlot.__new__(refModule.NSGAIIIReferenceDirectionPlot)
    plot.source, plot.index, plot.objectives, plot.maximize = _ExportSource(data), 'batchId', ['f1', 'f2', 'f3'], []
    plot.generation, plot.rank, plot.population, plot.topDirections = None, None, 40, 15
    plot.operatorTypes = dict(plotUtils.defaultOperatorTypes(), objectiveNormalization=kind)
    plot.name, plot.raiseAWarning = f'reference_{kind}', (lambda msg: None)
    plot._createFilename = lambda defaultName: str(tmp_path / defaultName)
    plot.run()
    colorsByType[kind] = np.asarray(figures[-1].axes[0].collections[0].get_array()).astype(int)
  refs = dasDennis(CALLER, 3, 40)
  assoc, _ = perpendicular(CALLER, simplexSum(CALLER, points), refs)
  assert np.array_equal(colorsByType['simplexSum'], np.bincount(assoc, minlength=len(refs))[assoc])
  assert not np.array_equal(colorsByType['simplexSum'], colorsByType['hyperplane'])


def test_heatmap_coverage_panel_shares_the_generation_axis(monkeypatch, tmp_path):
  """
    Review: the active-directions trace was drawn on a twinx() of the heatmap, whose x axis is the
    reference-direction index, so 15 generations covered only 15 of 45 columns. It now sits in its
    own panel that shares the heatmap's generation (y) axis: one point per plotted row.
  """
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from ravenframework.OutStreams.PlotInterfaces import NSGAIIIPlotUtils as plotUtils
  from ravenframework.OutStreams.PlotInterfaces import NSGAIIINichingHeatmapPlot as heatModule
  nGen, population = 15, 50
  data = _dtlz2Export(nGen, perGeneration=population)
  figures = []
  monkeypatch.setattr(plt, 'close', lambda fig=None: figures.append(fig))
  plot = heatModule.NSGAIIINichingHeatmapPlot.__new__(heatModule.NSGAIIINichingHeatmapPlot)
  plot.source, plot.index, plot.objectives, plot.maximize = _ExportSource(data), 'batchId', ['f1', 'f2', 'f3'], []
  plot.rank, plot.population, plot.maxGenerations, plot.normalizeRows = None, population, None, False
  plot.operatorTypes = plotUtils.defaultOperatorTypes()
  plot.name, plot.raiseAWarning = 'niching_heatmap', (lambda msg: None)
  plot._createFilename = lambda defaultName: str(tmp_path / defaultName)
  plot.run()
  fig = figures[-1]
  heat, coverage = fig.axes[0], fig.axes[1]
  nRef = len(dasDennis(CALLER, 3, population))
  assert heat.images[0].get_array().shape == (nGen, nRef)
  assert coverage.get_shared_y_axes().joined(heat, coverage)
  x, y = coverage.lines[0].get_data()
  assert np.array_equal(y, np.arange(nGen))                      # one point per heatmap row
  assert np.all((0 < x) & (x <= nRef)) and coverage.get_xlim() == (0, nRef)
  # each row counts the generation's individuals, niched with the replayed memory
  counts = heat.images[0].get_array()
  assert np.all(counts.sum(axis=1) == population)
  rows = [data[data['batchId'] == g + 1][['f1', 'f2', 'f3']].to_numpy() for g in range(nGen)]
  replayed = plotUtils.replayNormalization([(r, np.arange(len(r))) for r in rows])
  refs = dasDennis(CALLER, 3, population)
  last, _ = perpendicular(CALLER, replayed[-1], refs)
  assert np.array_equal(counts[-1], np.bincount(last, minlength=nRef))


def test_crossover_options_warn_when_the_type_ignores_them():
  """
    Review: <eta>/<probVar> only shape sbxCrossover; with another crossover type they are ignored,
    which now raises a warning instead of passing silently.
  """
  from ravenframework.Optimizers.GeneticAlgorithm import GeneticAlgorithm
  def warningsFor(crossoverType, options):
    """
      @ In, crossoverType, str, the <crossover type>
      @ In, options, dict, the crossover options read from the input
      @ Out, seen, list, warnings raised
    """
    ga = GeneticAlgorithm.__new__(GeneticAlgorithm)
    ga._crossoverType, ga._crossoverOptions = crossoverType, options
    seen = []
    ga.raiseAWarning = seen.append
    ga._warnIgnoredCrossoverOptions()
    return seen
  assert warningsFor('sbxCrossover', {'eta': 30.0, 'probVar': 0.5}) == []
  assert warningsFor('onePointCrossover', {}) == []
  [message] = warningsFor('onePointCrossover', {'eta': 30.0})
  assert 'onePointCrossover' in message and '<eta>' in message and 'sbxCrossover' in message
  [message] = warningsFor('uniformCrossover', {'eta': 30.0, 'probVar': 0.5})
  assert '<eta>, <probVar>' in message
