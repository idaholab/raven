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
  Regression test for a solution-export column-misalignment defect in
  GeneticAlgorithm._resolveNewGeneration: survivor selection re-sorts the population relative
  to the raw offspring batch (rlz), so output columns read from rlz at row i used to come from
  an unrelated individual. The fix has the survivor selector (e.g. fitnessBased) report, for
  each survivor, the exact rlz row it came from (self.popOffspringRowIdx), since the selector
  already knows this from its index-based P(t)/Q(t) merge -- no gene-vector matching needed.
"""
import numpy as np
import xarray as xr

from ravenframework.Optimizers.GeneticAlgorithm import GeneticAlgorithm
from ravenframework.Optimizers.survivorSelection import survivorSelection
from ravenframework.Optimizers.survivorSelectors.survivorSelectors import returnInstance as survivorSelectionReturnInstance


def _makeGA():
  """
    Bare single-objective GA with only the attributes _resolveNewGeneration reads.
    @ In, None
    @ Out, ga, GeneticAlgorithm, minimal instance
  """
  ga = GeneticAlgorithm()
  ga.toBeSampled = {'x': 'dist', 'y': 'dist'}
  ga._objectiveVar = ['obj']
  ga._writeSteps = 'every'
  ga.batchId = 7
  ga.counter = 2
  ga._stepTracker = {0: {}}
  ga._optPointHistory = {0: []}
  ga.multiBestMinObjVals = [0.0]
  ga.bestFitVal = 0.0
  ga.bestPoint = {}
  # Stub out convergence/closure machinery: this test exercises only the solution-export
  # column alignment, not convergence detection.
  ga._updateConvergence = lambda traj, new, old, acceptable: False
  ga._closeTrajectory = lambda *args, **kwargs: None
  exported = []
  ga._updateSolutionExport = lambda traj, rlzDict, acceptable, rejectReason: exported.append(dict(rlzDict))
  class _FakeSolutionExport:
    """Minimal stand-in exposing just the getVars('input'/'output') interface _resolveNewGeneration calls."""
    def getVars(self, kind=None):
      """
        @ In, kind, str, optional, 'input' or 'output'
        @ Out, names, list, variable names of that kind
      """
      return ['response'] if kind == 'output' else []
  ga._solutionExport = _FakeSolutionExport()
  return ga, exported


def test_output_columns_follow_the_matched_individual_not_the_row_index():
  """
    Two offspring, [x=1.0, y=1.0] (response=100.0) and [x=2.0, y=2.0] (response=200.0).
    Survivor selection reverses their order in self.population relative to rlz, exactly as
    fitnessBased's merge-and-resort does. Each exported row's 'response' must match its OWN
    (x, y), not whichever offspring happens to share its row index.
  """
  ga, exported = _makeGA()

  # Raw offspring batch, in original (unsorted) order.
  rlz = xr.Dataset({
    'x': xr.DataArray([1.0, 2.0], dims=['RAVEN_sample_ID']),
    'y': xr.DataArray([1.0, 2.0], dims=['RAVEN_sample_ID']),
    'obj': xr.DataArray([-1.0, -2.0], dims=['RAVEN_sample_ID']),
    'response': xr.DataArray([100.0, 200.0], dims=['RAVEN_sample_ID']),
  })

  # Survivor population: same two individuals, REVERSED order (as a fitness-based re-sort would do).
  ga.population = xr.DataArray(
    np.array([[2.0, 2.0], [1.0, 1.0]], dtype=float),
    dims=['chromosome', 'Gene'],
    coords={'chromosome': [0, 1], 'Gene': ['x', 'y']},
  )
  ga.popMinObjVals = [-2.0, -1.0]
  ga.popFitVals = xr.Dataset({'obj': xr.DataArray([0.2, 0.1], dims=['chromosome'])})
  ga.popAges = [0, 0]
  # survivor 0 (x=2.0) came from rlz row 1; survivor 1 (x=1.0) came from rlz row 0, exactly as
  # fitnessBased sets it from its index-based merge
  ga.popOffspringRowIdx = [1, 0]

  ga._resolveNewGeneration(0, rlz, {'step': 1}, None, None, None, None)

  assert len(exported) == 2
  byX = {round(row['x']): row for row in exported}
  # The individual recorded with x=2.0 must carry ITS OWN response (200.0), not row 0's (100.0).
  assert byX[2]['response'] == 200.0
  assert byX[2]['obj'] == -2.0
  # The individual recorded with x=1.0 must carry ITS OWN response (100.0), not row 1's (200.0).
  assert byX[1]['response'] == 100.0
  assert byX[1]['obj'] == -1.0


def test_carried_over_parent_gets_nan_response_not_a_borrowed_row():
  """
    A survivor with no rlz row this generation (a parent carried over unchanged from an earlier
    generation, reported by the survivor selector as None in popOffspringRowIdx) has no
    individual to source non-overridden columns from. Borrowing row i of this generation's rlz
    (as an earlier version of this fix did) would read an unrelated offspring's output, since
    rlz rows belong to the new offspring batch, not to carried-over elites -- so those columns
    must be NaN instead.
  """
  ga, exported = _makeGA()

  rlz = xr.Dataset({
    'x': xr.DataArray([9.0], dims=['RAVEN_sample_ID']),
    'y': xr.DataArray([9.0], dims=['RAVEN_sample_ID']),
    'obj': xr.DataArray([-9.0], dims=['RAVEN_sample_ID']),
    'response': xr.DataArray([900.0], dims=['RAVEN_sample_ID']),
  })

  # Survivor is a carried-over parent: no matching rlz row this generation.
  ga.population = xr.DataArray(
    np.array([[5.0, 5.0]], dtype=float),
    dims=['chromosome', 'Gene'],
    coords={'chromosome': [0], 'Gene': ['x', 'y']},
  )
  ga.popMinObjVals = [-5.0]
  ga.popFitVals = xr.Dataset({'obj': xr.DataArray([0.5], dims=['chromosome'])})
  ga.popAges = [3]
  ga.popOffspringRowIdx = [None]

  ga._resolveNewGeneration(0, rlz, {'step': 1}, None, None, None, None)

  assert len(exported) == 1
  assert exported[0]['x'] == 5.0
  assert exported[0]['obj'] == -5.0
  # 'response' isn't overridden by chromosome/objective/fitness/age handling, so an elite with
  # no rlz row of its own must get NaN there, not rlz row 0's unrelated response (900.0).
  assert np.isnan(exported[0]['response'])


def test_multiple_carried_over_elites_each_get_nan_not_an_unrelated_offspring_row():
  """
    Regression for GA-1: with more than one carried-over elite (popOffspringRowIdx has several
    None entries, as ageBased/fitnessBased report with <elitism> > 1), elites occupy the front
    of the survivor array while the low-index rlz rows belong to the new offspring batch. A
    plain `sourceIdx = i` fallback would read elite index 2's response from rlz row 2 -- an
    unrelated offspring's output -- whenever elite count and offspring-row layout don't happen
    to coincide. Every carried-over elite's non-overridden columns must be NaN instead. rlz and
    the survivor population are both sized to populationSize (5), as they are in a real run
    (every generation samples populationSize offspring, regardless of how many survive via
    elitism), with the offspring's own realizations at rlz rows 3 and 4.
  """
  ga, exported = _makeGA()

  rlz = xr.Dataset({
    'x': xr.DataArray([91.0, 92.0, 93.0, 10.0, 20.0], dims=['RAVEN_sample_ID']),
    'y': xr.DataArray([91.0, 92.0, 93.0, 10.0, 20.0], dims=['RAVEN_sample_ID']),
    'obj': xr.DataArray([-91.0, -92.0, -93.0, -10.0, -20.0], dims=['RAVEN_sample_ID']),
    'response': xr.DataArray([9100.0, 9200.0, 9300.0, 1000.0, 2000.0], dims=['RAVEN_sample_ID']),
  })

  # Survivor population: 3 carried-over elites (front slots), then the 2 offspring that actually
  # produced rlz rows 3 and 4.
  ga.population = xr.DataArray(
    np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [10.0, 10.0], [20.0, 20.0]], dtype=float),
    dims=['chromosome', 'Gene'],
    coords={'chromosome': [0, 1, 2, 3, 4], 'Gene': ['x', 'y']},
  )
  ga.popMinObjVals = [-1.0, -2.0, -3.0, -10.0, -20.0]
  ga.popFitVals = xr.Dataset({'obj': xr.DataArray([0.1, 0.2, 0.3, 1.0, 2.0], dims=['chromosome'])})
  ga.popAges = [5, 6, 7, 0, 0]
  ga.popOffspringRowIdx = [None, None, None, 3, 4]

  ga._resolveNewGeneration(0, rlz, {'step': 1}, None, None, None, None)

  assert len(exported) == 5
  elites = [row for row in exported if round(row['x']) in (1, 2, 3)]
  assert len(elites) == 3
  for row in elites:
    assert np.isnan(row['response']), (
        f"carried-over elite (x={row['x']}) must get NaN response, not a borrowed offspring row, got {row['response']}")
  offspring = {round(row['x']): row for row in exported if round(row['x']) in (10, 20)}
  assert offspring[10]['response'] == 1000.0
  assert offspring[20]['response'] == 2000.0


def test_duplicate_chromosome_survivors_each_get_their_own_rlz_row():
  """
    Two survivors share an identical chromosome (x=1.0, y=1.0), matching two distinct rows in
    rlz with that same gene vector but different responses. The survivor selector (fitnessBased)
    reports each survivor's actual source row directly, by index, so each survivor is paired with
    its own rlz row regardless of duplicate chromosomes -- no gene-vector matching/ambiguity.
  """
  ga, exported = _makeGA()

  rlz = xr.Dataset({
    'x': xr.DataArray([1.0, 1.0, 3.0], dims=['RAVEN_sample_ID']),
    'y': xr.DataArray([1.0, 1.0, 3.0], dims=['RAVEN_sample_ID']),
    'obj': xr.DataArray([-1.0, -1.5, -3.0], dims=['RAVEN_sample_ID']),
    'response': xr.DataArray([100.0, 150.0, 300.0], dims=['RAVEN_sample_ID']),
  })

  ga.population = xr.DataArray(
    np.array([[1.0, 1.0], [1.0, 1.0], [3.0, 3.0]], dtype=float),
    dims=['chromosome', 'Gene'],
    coords={'chromosome': [0, 1, 2], 'Gene': ['x', 'y']},
  )
  ga.popMinObjVals = [-1.0, -1.5, -3.0]
  ga.popFitVals = xr.Dataset({'obj': xr.DataArray([0.1, 0.15, 0.3], dims=['chromosome'])})
  ga.popAges = [0, 0, 0]
  ga.popOffspringRowIdx = [0, 1, 2]

  ga._resolveNewGeneration(0, rlz, {'step': 1}, None, None, None, None)

  assert len(exported) == 3
  duplicateResponses = {row['response'] for row in exported if round(row['x']) == 1}
  assert duplicateResponses == {100.0, 150.0}, (
      f'duplicate-chromosome survivors should claim distinct rlz rows, got {duplicateResponses}')
  uniqueRow = next(row for row in exported if round(row['x']) == 3)
  assert uniqueRow['response'] == 300.0


def test_fitnessbased_survivor_select_sets_offspring_row_idx_end_to_end():
  """
    Exercises the real plumbing (singleObjSurvivorSelect -> fitnessBased) instead of
    hand-setting popOffspringRowIdx, to confirm the survivor selector itself reports the
    correct source row for each survivor given a merge-and-resort that reverses offspring
    order relative to rlz.
  """
  ga = GeneticAlgorithm()
  ga.toBeSampled = {'x': 'dist'}
  ga._objectiveVar = ['obj']
  ga.counter = 2
  ga._survivorSelectionInstance = survivorSelectionReturnInstance(ga, name='fitnessBased')

  # Two parents (x=-1.0, -2.0, fitness -1.0, -2.0, the lowest) and two offspring (x=1.0 fitness
  # 1.0, x=2.0 fitness 2.0). fitnessBased keeps the top popSize=2 by fitness: both offspring
  # survive, both parents are dropped.
  ga.population = xr.DataArray(np.array([[-1.0], [-2.0]]), dims=['chromosome', 'Gene'],
                                coords={'chromosome': [0, 1], 'Gene': ['x']})
  ga.popFitVals = xr.Dataset({'obj': xr.DataArray([-1.0, -2.0], dims=['chromosome'])})
  ga.popMinObjVals = [-1.0, -2.0]
  ga.popAges = [5, 5]
  ga.popConstraintVals = None

  rlz = xr.Dataset({
    'x': xr.DataArray([1.0, 2.0], dims=['RAVEN_sample_ID']),
    'obj': xr.DataArray([1.0, 2.0], dims=['RAVEN_sample_ID']),
  })
  offspringFitVals = xr.Dataset({'obj': xr.DataArray([1.0, 2.0], dims=['chromosome'])})

  survivorSelection.singleObjSurvivorSelect(ga, {}, rlz, 0, None, offspringFitVals, [1.0, 2.0], None)

  # fitnessBased sorts by fitness descending: x=2.0 (rlz row 1) first, x=1.0 (rlz row 0) second.
  np.testing.assert_allclose(ga.population.values[:, 0], [2.0, 1.0])
  assert ga.popOffspringRowIdx == [1, 0]


if __name__ == '__main__':
  from pytest_runner import run_module
  run_module(__file__)
