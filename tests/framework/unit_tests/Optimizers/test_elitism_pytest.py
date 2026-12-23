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
  Unit tests for the optional elitism correction in
  survivorSelection.singleObjSurvivorSelect/applyElitism: the top self._elitism individuals
  (by fitness) from the combined parent+offspring pool are guaranteed a slot in the next
  generation, on top of whatever self._survivorSelectionInstance (fitnessBased, ageBased,
  rankNcrowdingBased) already selected.
"""
import numpy as np
import xarray as xr

from ravenframework.Optimizers.GeneticAlgorithm import GeneticAlgorithm
from ravenframework.Optimizers.survivorSelection.survivorSelection import singleObjSurvivorSelect
from ravenframework.Optimizers.survivorSelectors.survivorSelectors import returnInstance as survivorSelectionReturnInstance


def _rlz_offspring_from(geneValues, objVals, variables):
  """
    Build both arguments singleObjSurvivorSelect needs for this generation's offspring:
    rlz (xr.Dataset, as GeneticAlgorithm.py passes it: one DataArray per decision variable plus
    the 'obj' minimization-space objective, all indexed by chromosome -- consumed directly by
    ageBased/fitnessBased) and offspring (xr.DataArray, gene columns only, shape nOffspring x
    nGenes -- what GeneticAlgorithm.py actually passes as the 'offspring' kwarg, via
    datasetToDataArray(rlz, variables), and what applyElitism indexes with .data/.sizes).
    @ In, geneValues, list of list, one row of gene values per offspring individual
    @ In, objVals, list, minimization-space objective value per offspring individual
    @ In, variables, list of str, decision variable names, matching the columns of geneValues
    @ Out, rlz, xr.Dataset, offspring realization dataset
    @ Out, offspring, xr.DataArray, offspring gene matrix
  """
  nOffspring = len(objVals)
  rlz = xr.Dataset({
    name: xr.DataArray([row[i] for row in geneValues], dims=['chromosome'],
                        coords={'chromosome': np.arange(nOffspring)})
    for i, name in enumerate(variables)
  })
  rlz['obj'] = xr.DataArray(np.array(objVals, dtype=float), dims=['chromosome'],
                             coords={'chromosome': np.arange(nOffspring)})
  offspring = xr.DataArray(np.array(geneValues, dtype=float), dims=['chromosome', 'Gene'],
                            coords={'chromosome': np.arange(nOffspring), 'Gene': variables})
  return rlz, offspring


def _dataset_from(values, variable):
  """
    Build a single-variable xr.Dataset indexed by chromosome, matching popFitVals'/
    offspringFitVals' expected shape.
    @ In, values, list, fitness values, one per chromosome
    @ In, variable, str, objective/fitness variable name
    @ Out, data, xr.Dataset, dataset with one DataArray named 'variable'
  """
  data = xr.Dataset()
  data[variable] = xr.DataArray(
    np.array(values, dtype=float),
    dims=['chromosome'],
    coords={'chromosome': np.arange(len(values))},
  )
  return data


def _makeGA(survivorSelectionType, elitism, variables=('x1', 'x2')):
  """
    Bare single-objective GA with only the attributes singleObjSurvivorSelect/applyElitism read.
    @ In, survivorSelectionType, str, 'ageBased' or 'fitnessBased'
    @ In, elitism, int, number of top-fitness individuals elitism should guarantee survive
    @ In, variables, iterable of str, decision variable names sampled by the GA
    @ Out, ga, GeneticAlgorithm, minimal instance
  """
  ga = GeneticAlgorithm()
  ga.toBeSampled = {name: 'dist' for name in variables}
  ga._objectiveVar = ['obj']
  ga.counter = 2
  ga._elitism = elitism
  ga._survivorSelectionInstance = survivorSelectionReturnInstance(ga, name=survivorSelectionType)
  return ga


def test_elitism_disabled_by_default():
  """With self._elitism left at its default (0), survivor selection is unaffected."""
  ga = _makeGA('ageBased', elitism=0)
  variables = ['x1', 'x2']
  ga.population = xr.DataArray(
    np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
    dims=['chromosome', 'Gene'], coords={'chromosome': np.arange(3), 'Gene': variables})
  ga.popFitVals = _dataset_from([5.0, 3.0, 4.0], 'obj')
  ga.popAges = [0, 2, 1]
  ga.popMinObjVals = [11.0, 21.0, 31.0]
  ga.popConstraintVals = None
  rlz, offspring = _rlz_offspring_from([[9.0, 8.0]], [0.5], variables)
  offspringFitVals = _dataset_from([6.0], 'obj')
  singleObjSurvivorSelect(ga, info={}, rlz=rlz, traj=0, offspring=offspring,
                          offspringFitVals=offspringFitVals, minObjVals=[0.5], constraintVals=None)
  # ageBased alone replaces the oldest parent (age 2, [2,2]) with the offspring; nothing else changes
  np.testing.assert_allclose(sorted(ga.population.values.tolist()),
                             sorted([[1.0, 1.0], [3.0, 3.0], [9.0, 8.0]]))


def test_elitism_rescues_best_point_from_age_based_replacement():
  """
    ageBased alone gives no fitness guarantee: an elite can be the oldest individual and get
    replaced purely by age. elitism=1 must put it back even though ageBased already evicted it.
  """
  ga = _makeGA('ageBased', elitism=1, variables=['x1'])
  variables = ['x1']
  # parent0 is both the fittest (fitness 100) AND the oldest (age 5) -- ageBased would evict it
  ga.population = xr.DataArray(np.array([[1.0], [2.0]]), dims=['chromosome', 'Gene'],
                               coords={'chromosome': np.arange(2), 'Gene': variables})
  ga.popFitVals = _dataset_from([100.0, 1.0], 'obj')
  ga.popAges = [5, 0]
  ga.popMinObjVals = [-100.0, -1.0]
  ga.popConstraintVals = None
  rlz, offspring = _rlz_offspring_from([[9.0]], [-2.0], variables)
  offspringFitVals = _dataset_from([2.0], 'obj')
  singleObjSurvivorSelect(ga, info={}, rlz=rlz, traj=0, offspring=offspring,
                          offspringFitVals=offspringFitVals, minObjVals=[-2.0], constraintVals=None)
  # without elitism, ageBased would keep [2.0] (younger parent) and the new offspring [9.0],
  # losing [1.0] (fitness 100) entirely; elitism must restore it by overwriting the weakest slot
  assert 1.0 in ga.population.values[:, 0].tolist()
  assert 100.0 in ga.popFitVals['obj'].values.tolist()


def test_elitism_is_a_no_op_when_the_elite_already_survived():
  """When survivorSelection already kept the fittest individual, elitism must not duplicate it."""
  ga = _makeGA('fitnessBased', elitism=1, variables=['x1'])
  variables = ['x1']
  ga.population = xr.DataArray(np.array([[1.0], [2.0]]), dims=['chromosome', 'Gene'],
                               coords={'chromosome': np.arange(2), 'Gene': variables})
  ga.popFitVals = _dataset_from([1.0, 2.0], 'obj')
  ga.popAges = [0, 0]
  ga.popMinObjVals = [-1.0, -2.0]
  ga.popConstraintVals = None
  rlz, offspring = _rlz_offspring_from([[0.5]], [-0.5], variables)
  offspringFitVals = _dataset_from([0.5], 'obj')
  singleObjSurvivorSelect(ga, info={}, rlz=rlz, traj=0, offspring=offspring,
                          offspringFitVals=offspringFitVals, minObjVals=[-0.5], constraintVals=None)
  # fitnessBased already kept the fittest (2.0, gene 2.0) and the next-fittest (1.0, gene 1.0);
  # with only 2 slots and 1 elite to place, the population must stay exactly these two, no duplicate
  assert ga.population.sizes['chromosome'] == 2
  np.testing.assert_allclose(sorted(ga.population.values[:, 0].tolist()), [1.0, 2.0])
  np.testing.assert_allclose(sorted(ga.popFitVals['obj'].values.tolist()), [1.0, 2.0])


def test_elitism_carries_constraint_rows_with_the_rescued_elite():
  """A rescued elite's constraint row must travel with it, not get left behind or zeroed out."""
  ga = _makeGA('ageBased', elitism=1, variables=['x1'])
  variables = ['x1']
  ga.population = xr.DataArray(np.array([[1.0], [2.0]]), dims=['chromosome', 'Gene'],
                               coords={'chromosome': np.arange(2), 'Gene': variables})
  ga.popFitVals = _dataset_from([100.0, 1.0], 'obj')
  ga.popAges = [5, 0]
  ga.popMinObjVals = [-100.0, -1.0]
  ga.popConstraintVals = xr.DataArray(np.array([[0.9], [0.1]]), dims=['chromosome', 'Constraint'],
                                      coords={'chromosome': np.arange(2), 'Constraint': ['c1']})
  rlz, offspring = _rlz_offspring_from([[9.0]], [-2.0], variables)
  offspringFitVals = _dataset_from([2.0], 'obj')
  offspringConstraintVals = xr.DataArray(np.array([[0.2]]), dims=['chromosome', 'Constraint'],
                                         coords={'chromosome': [0], 'Constraint': ['c1']})
  singleObjSurvivorSelect(ga, info={}, rlz=rlz, traj=0, offspring=offspring,
                          offspringFitVals=offspringFitVals, minObjVals=[-2.0],
                          constraintVals=offspringConstraintVals)
  # the rescued elite (gene 1.0, fitness 100.0) must keep its own constraint row (0.9), not
  # pick up some other individual's row or an uninitialized value
  rescuedIdx = ga.population.values[:, 0].tolist().index(1.0)
  np.testing.assert_allclose(ga.popConstraintVals.values[rescuedIdx], [0.9])


def test_elitism_count_is_capped_by_population_size():
  """Requesting more elites than the population can hold must not crash or overflow slots."""
  ga = _makeGA('ageBased', elitism=10, variables=['x1'])
  variables = ['x1']
  ga.population = xr.DataArray(np.array([[1.0], [2.0]]), dims=['chromosome', 'Gene'],
                               coords={'chromosome': np.arange(2), 'Gene': variables})
  ga.popFitVals = _dataset_from([1.0, 2.0], 'obj')
  ga.popAges = [1, 0]
  ga.popMinObjVals = [-1.0, -2.0]
  ga.popConstraintVals = None
  rlz, offspring = _rlz_offspring_from([[9.0]], [-3.0], variables)
  offspringFitVals = _dataset_from([3.0], 'obj')
  singleObjSurvivorSelect(ga, info={}, rlz=rlz, traj=0, offspring=offspring,
                          offspringFitVals=offspringFitVals, minObjVals=[-3.0], constraintVals=None)
  assert ga.population.sizes['chromosome'] == 2


def test_elitism_clears_offspring_row_idx_for_a_rescued_parent_pool_elite():
  """
    _resolveNewGeneration sources any solution-export output column that isn't a decision variable,
    the objective, fitness, age, or batchId directly from this generation's rlz, keyed by
    popOffspringRowIdx[slot]. A rescued elite that came from the pre-selection parent pool (not this
    generation's offspring) was never sampled this generation, so its slot must report None (no rlz
    row) -- not a stale index left over from whichever individual ageBased/fitnessBased originally
    put there, which would silently misattribute that other individual's extra output columns to the
    rescued elite.
  """
  ga = _makeGA('ageBased', elitism=1, variables=['x1'])
  variables = ['x1']
  # parent0 is both the fittest (fitness 100) AND the oldest (age 5) -- ageBased would evict it
  ga.population = xr.DataArray(np.array([[1.0], [2.0]]), dims=['chromosome', 'Gene'],
                               coords={'chromosome': np.arange(2), 'Gene': variables})
  ga.popFitVals = _dataset_from([100.0, 1.0], 'obj')
  ga.popAges = [5, 0]
  ga.popMinObjVals = [-100.0, -1.0]
  ga.popConstraintVals = None
  rlz, offspring = _rlz_offspring_from([[9.0]], [-2.0], variables)
  offspringFitVals = _dataset_from([2.0], 'obj')
  singleObjSurvivorSelect(ga, info={}, rlz=rlz, traj=0, offspring=offspring,
                          offspringFitVals=offspringFitVals, minObjVals=[-2.0], constraintVals=None)
  rescuedSlot = ga.population.values[:, 0].tolist().index(1.0)
  offspringSlot = 1 - rescuedSlot
  # the rescued elite has no rlz row this generation -- it was not sampled this generation
  assert ga.popOffspringRowIdx[rescuedSlot] is None
  # the actual offspring keeps its own correct rlz row index, unaffected by the elitism correction
  assert ga.popOffspringRowIdx[offspringSlot] == 0
  # the rescued elite ages by one generation like any other carried-over survivor
  assert ga.popAges[rescuedSlot] == 6


if __name__ == "__main__":
  from pytest_runner import run_module
  run_module(__file__)
