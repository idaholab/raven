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
  Implementation of parentSelctors for selection process of Genetic Algorithm
  currently the implemented parent selection algorithms are:
  1.  rouletteWheel
  2.  tournamentSelection
  3.  rankSelection

  Created June,16,2020
  @authors: Mohammad Abdo, Diego Mandelli, Andrea Alfonsi
"""
# External Modules----------------------------------------------------------------------------------
import numpy as np
import xarray as xr
from ...utils import randomUtils
# External Modules----------------------------------------------------------------------------------

# Internal Modules----------------------------------------------------------------------------------
from ...utils.gaUtils import datasetToDataArray
from ... import MessageHandler # makes sure getMessageHandler is defined
# Internal Modules End------------------------------------------------------------------------------
mh = getMessageHandler()

def _rouletteProbabilities(fitVals):
  """
    Selection probabilities for fitness-proportionate (roulette-wheel) selection, which needs
    non-negative weights. If any fitness is negative, the fitness is shifted by its minimum
    (f - min f, the shift earlier versions applied only to mixed-sign fitness), so the best
    individual always gets the largest share and the worst gets none. If every weight is zero
    (e.g. every fitness equal), selection is uniform.
    @ In, fitVals, np.array, fitness of each remaining individual (larger is better)
    @ Out, selectionProb, np.array, selection probability of each individual (sums to 1)
  """
  weights = np.asarray(fitVals, dtype=np.float64)
  if weights.min() < 0:
    weights = weights - weights.min()
  total = weights.sum()
  if not np.isfinite(total) or total <= 0:
    return np.full(len(weights), 1.0 / len(weights))
  return weights / total

# @profile
def rouletteWheel(population,**kwargs):
  """
    Roulette Selection mechanism for parent selection
    @ In, population, xr.DataArray, populations containing all chromosomes (individuals) candidate to be parents, i.e. population.values.shape = populationSize x nGenes.
    @ In, kwargs, dict, dictionary of parameters for this parent selection method:
          fitness, xr.DataArray, fitness of each chromosome (individual) in the population, i.e., np.shape(fitness) = 1 x populationSize
                    (single-objective only)
          rank, xr.DataArray, non-dominated rank of each chromosome (multi-objective only)
          crowdDistance, xr.DataArray, crowding distance of each chromosome (multi-objective only)
          variables, list, variable names.
          nParents, int, number of required parents.
    @ Out, selectedParents, xr.DataArray, selected parents, i.e. np.shape(selectedParents) = nParents x nGenes.
  """
  # Arguments
  pop = population
  fitValsInput = kwargs.get('popFitVals', kwargs.get('fitness'))
  fitVals = np.array([item for sublist in datasetToDataArray(fitValsInput, list(fitValsInput.keys())).data for item in sublist], dtype=np.float64)
  nParents= kwargs['nParents']
  # if nparents = population size then do nothing (whole population are parents)
  if nParents == pop.shape[0]:
    return population
  elif nParents > pop.shape[0]:
    mh.error('parentSelectors', IOError, 'Number of parents is greater than population size')
  # begin the roulette selection algorithm
  selectedParent = xr.DataArray(
        np.zeros((nParents,np.shape(pop)[1])),
        dims=['chromosome','Gene'],
        coords={'chromosome':np.arange(nParents),
                'Gene': kwargs['variables']})
  # imagine a wheel that is partitioned according to the selection probabilities

  for i in range(nParents):
    # set a random pointer
    roulettePointer = randomUtils.random(dim=1, samples=1)
    selectionProb = _rouletteProbabilities(fitVals)
    # walk the wheel; the last slot absorbs any floating-point shortfall of the cumulative sum
    counter = 0
    sumProb = selectionProb[counter]
    while sumProb <= roulettePointer and counter < len(selectionProb) - 1:
      counter += 1
      sumProb += selectionProb[counter]
    selectedParent[i,:] = pop.values[counter,:]
    pop = np.delete(pop, counter, axis=0)
    fitVals = np.delete(fitVals, counter, axis=0)
  return selectedParent

def countConstViolation(const):
  """
    Counts the number of constraints that are violated
    @ In, const, list, list of constraints
    @ Out, count, int, number of constraints that are violated
  """
  count = sum(1 for i in const if i < 0)
  return count

def tournamentSelection(population, **kwargs):
  """
    Tournament Selection mechanism for parent selection
    @ In, population, xr.DataArray, populations containing all chromosomes (individuals) candidate to be parents, i.e. population.values.shape = populationSize x nGenes.
    @ In, kwargs, dict, dictionary of parameters for this parent selection method:
          fitness, xr.DataArray, fitness of each chromosome (individual) in the population, i.e., np.shape(fitness) = 1 x populationSize
          variables, list, variable names.
          nParents, int, number of required parents.
    @ Out, selectedParents, xr.DataArray, selected parents, i.e. np.shape(selectedParents) = nParents x nGenes.
    @ Note, tournaments sample candidates without replacement within each tournament, while parent slots are selected
      with replacement across tournaments.
  """
  nParents = kwargs['nParents']
  fitVals = kwargs.get('popFitVals', kwargs.get('fitness'))
  fitnessProvided = fitVals is not None
  selectedParent = xr.DataArray(np.zeros((nParents, np.shape(population.values)[1])),
                                dims=['chromosome', 'Gene'],
                                coords={'chromosome': np.arange(nParents),
                                        'Gene': kwargs['variables']})
  popSize = population.sizes['chromosome']
  if kwargs['kSelection'] > popSize:
    mh.error('parentSelectors', ValueError, 'Tournament size cannot be greater than population size')
  candidatePositions = list(range(popSize))
  if not kwargs['isMultiObjective']:
    # Single-objective case
    if not fitnessProvided and nParents > 0:
      mh.error('parentSelectors', ValueError, "Fitness must be provided for single-objective selection")
    else:
      fitness = fitVals

    for i in range(nParents):
      selectedChromo = np.asarray(randomUtils.randomChoice(candidatePositions.copy(),
                                                           size=kwargs['kSelection'],
                                                           replace=False,
                                                           engine=None), dtype=int)
      # Extract relevant information
      if fitnessProvided:
        tournamentFitness = np.asarray(fitness[kwargs['objVar'][0]].data, dtype=float)[selectedChromo]

      tournamentWinnerIndex = int(selectedChromo[np.argmax(tournamentFitness)])
      selectedParent[i, :] = population.values[tournamentWinnerIndex, :]
  else: # Multi-objective case: NSGA-II binary tournament on (rank, crowding distance)
    rank = kwargs.get('rank')
    crowdDistance = kwargs.get('crowdDistance')
    if rank is None or crowdDistance is None:
      mh.error('parentSelectors', ValueError, 'Multi-objective tournament selection requires both "rank" '
               'and "crowdDistance" (NSGA-II crowded-comparison operator).')
    rankValues = np.asarray(getattr(rank, 'data', rank))
    crowdingValues = np.asarray(getattr(crowdDistance, 'data', crowdDistance))
    for i in range(nParents):
      selectedChromo = np.asarray(randomUtils.randomChoice(candidatePositions.copy(),
                                                           size=kwargs['kSelection'],
                                                           replace=False,
                                                           engine=None), dtype=int)
      tournamentRank = rankValues[selectedChromo]
      tournamentCrowding = crowdingValues[selectedChromo]
      # Stage 1: lowest (best) non-dominated rank wins
      minRankIndex = np.where(tournamentRank == tournamentRank.min())[0]
      # Stage 2: among equal ranks, the largest crowding distance (least crowded) wins
      tournamentWinnerIndex = int(selectedChromo[minRankIndex[np.argmax(tournamentCrowding[minRankIndex])]])
      selectedParent[i, :] = population.values[tournamentWinnerIndex, :]
  return selectedParent

def rankSelection(population,**kwargs):
  """
    Rank Selection mechanism for parent selection
    @ In, population, xr.DataArray, populations containing all chromosomes (individuals) candidate to be parents,
                                    i.e. population.values.shape = populationSize x nGenes.
    @ In, kwargs, dict, dictionary of parameters for this parent selection method:
          fitness, np.array, fitness of each chromosome (individual) in the population, i.e., np.shape(fitness) = 1 x populationSize
          nParents, int, number of required parents.
    @ Out, newPopulation, xr.DataArray, selected parents,
  """
  fitnessInput = kwargs.get('popFitVals', kwargs.get('fitness'))
  # the fitness of the (single) objective, whatever it is named
  fitVals = np.array([item for sublist in datasetToDataArray(fitnessInput, list(fitnessInput.keys())).data
                      for item in sublist], dtype=np.float64)
  n = len(fitVals)
  # linear ranking: the worst individual gets weight 1 and the best gets weight n, so selection depends
  # only on the order of the fitness values, not their scale; ties share the average of their ranks
  order = np.argsort(fitVals, kind='stable')
  weights = np.empty(n, dtype=np.float64)
  weights[order] = np.arange(1, n + 1, dtype=np.float64)
  for value in np.unique(fitVals):
    tied = fitVals == value
    weights[tied] = weights[tied].mean()
  rank = xr.DataArray(weights, dims=['chromosome'], coords={'chromosome': np.arange(n)}).to_dataset(name='rank')
  selectedParent = rouletteWheel(population, fitness=rank, nParents=kwargs['nParents'], variables=kwargs['variables'])

  return selectedParent

def randomMating(population, **kwargs):
  """
    Random mating: every parent slot is filled by a member drawn uniformly at random (with
    replacement) from the population. NSGA-III uses it because diversity is maintained by the
    reference-point survival step, so mating needs no selection pressure (Deb & Jain 2014,
    footnote 3: "no tournament selection is used in NSGA-III"). Draws go through randomUtils so the
    run's seed controls them.
    @ In, population, xr.DataArray, candidate parents, population.values.shape = populationSize x nGenes
    @ In, kwargs, dict, parameters; uses nParents (int), variables (list) and balanced (bool, optional:
      draw parents from random permutations of the population, so each member is a parent equally
      often); the rest is ignored
    @ Out, selectedParents, xr.DataArray, selected parents, shape nParents x nGenes
  """
  nParents = kwargs['nParents']
  popSize = population.sizes['chromosome']
  if popSize < 1 and nParents > 0:
    mh.error('parentSelectors', ValueError, 'Random mating needs a non-empty population')
  selectedParent = xr.DataArray(np.zeros((nParents, np.shape(population.values)[1])),
                                dims=['chromosome', 'Gene'],
                                coords={'chromosome': np.arange(nParents),
                                        'Gene': kwargs['variables']})
  if kwargs.get('balanced', False):
    # every member is a parent once per pass over a random permutation (as pymoo and Deb's code do),
    # so no member is left out of a generation's mating by chance
    order = []
    while len(order) < nParents:
      order.extend(_randomPermutation(popSize))
    picks = order[:nParents]
  else:
    picks = [int(randomUtils.randomIntegers(0, popSize - 1, None)) for _ in range(nParents)]
  for i, idx in enumerate(picks):
    selectedParent[i, :] = population.values[idx, :]
  return selectedParent


def _randomPermutation(n):
  """
    A random permutation of range(n) drawn through randomUtils (Fisher-Yates), so the run's seed
    controls it.
    @ In, n, int, length
    @ Out, perm, list, the permutation
  """
  perm = list(range(n))
  for i in range(n - 1, 0, -1):
    j = int(randomUtils.randomIntegers(0, i, None))
    perm[i], perm[j] = perm[j], perm[i]
  return perm

__parentSelectors = {}
__parentSelectors['rouletteWheel'] = rouletteWheel
__parentSelectors['rankSelection'] = rankSelection
__parentSelectors['tournamentSelection'] = tournamentSelection
__parentSelectors['randomMating'] = randomMating

def returnInstance(cls, name):
  """
    Method designed to return class instance
    @ In, cls, class type
    @ In, name, string, name of class
    @ Out, __parentSelectors[name], the registered parent selection operator
  """
  if name not in __parentSelectors:
    cls.raiseAnError (IOError, "{} MECHANISM NOT IMPLEMENTED!!!!!".format(name))
  return __parentSelectors[name]
