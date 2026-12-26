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
  Implementation of survivorSelection step for new generation
  selection process in Genetic Algorithm.

  Created Apr 3, 2024
  @authors: Mohammad Abdo, Junyung Kim
"""
# External Modules----------------------------------------------------------------------------------
import numpy as np
import xarray as xr
# External Modules End------------------------------------------------------------------------------

# Internal Modules------------------------------------------------------------------------------
from ..survivorSelectors.survivorSelectors import _constraintRows, _constraintArray
# Internal Modules End---------------------------------------------------------------------------

def singleObjSurvivorSelect(self, info, rlz, traj, offspring, offspringFitVals, minObjVals, constraintVals):
  """
    Process of selecting survivors for single objective problems.
    @ In, self, Instance of GeneticAlgorithm
    @ In, info, dict, dictionary of information
    @ In, rlz, xr.Dataset, dictionary of realizations
    @ In, traj, int, trajectory identifier
    @ In, offspring, xr.DataArray, offspring individuals
    @ In, offspringFitVals, xr.Dataset, fitness of offspring
    @ In, minObjVals, list, minimization-space objective values of offspring
    @ In, constraintVals, xr.DataArray, constraint values of the offspring
    @ Out, None (updates self.population, self.pop* variables, and self.popOffspringRowIdx)
  """
  if self.counter > 1:
    # Elitism (if enabled) needs the pre-selection parent pool to find the best individual
    # across parents+offspring; capture it before survivorSelection overwrites self.population.
    preSelectPop, preSelectFitVals, preSelectAges, preSelectMinObjVals, preSelectConstraintVals = \
      self.population, self.popFitVals, self.popAges, self.popMinObjVals, self.popConstraintVals
    # constraint rows travel with their individuals, so popConstraintVals stays aligned with population
    self.population, self.popFitVals, \
    self.popAges, self.popMinObjVals, self.popConstraintVals, \
    self.popOffspringRowIdx = self._survivorSelectionInstance(
        age=self.popAges,
        variables=list(self.toBeSampled),
        population=self.population,
        popFitVals=self.popFitVals,
        objVar=self._objectiveVar[0],
        newRlz=rlz,
        offspringFitVals=offspringFitVals,
        popMinObjVals=self.popMinObjVals,
        popConstraintVals=self.popConstraintVals,
        offspringConstraintVals=constraintVals
    )
    if self._elitism:
      applyElitism(self, preSelectPop, preSelectFitVals, preSelectAges, preSelectMinObjVals, preSelectConstraintVals,
                    offspring, offspringFitVals, minObjVals, constraintVals)
  else:
    # First generation: offspring becomes the current population, row i of rlz for every survivor
    self.population = offspring
    self.popFitVals = offspringFitVals
    baseObj = minObjVals[0] if isinstance(minObjVals, list) and len(minObjVals) > 0 else rlz[self._objectiveVar[0]].data
    self.popMinObjVals = list(np.atleast_1d(baseObj))
    self.popAges = [0] * len(offspring)
    self.popConstraintVals = constraintVals
    self.popOffspringRowIdx = list(range(len(offspring)))


def applyElitism(self, preSelectPop, preSelectFitVals, preSelectAges, preSelectMinObjVals, preSelectConstraintVals,
                  offspring, offspringFitVals, offspringMinObjVals, offspringConstraintVals):
  """
    Guarantees that the top self._elitism individuals (by fitness) from the combined parent+
    offspring pool survive into the new generation, regardless of what self._survivorSelectionInstance
    (fitnessBased, ageBased, or rankNcrowdingBased) already decided. Applied as a correction on top
    of self.population/self.popFitVals/self.popAges/self.popMinObjVals/self.popConstraintVals, which
    singleObjSurvivorSelect has already set by the time this runs. This keeps elitism available as an
    independent, opt-in option for any survivorSelection choice, rather than being specific to one
    of them (in particular, ageBased alone gives no guarantee that the best point found so far
    survives age-based replacement).
    @ In, self, Instance of GeneticAlgorithm
    @ In, preSelectPop, xr.DataArray, the parent population before this generation's survivorSelection ran
    @ In, preSelectFitVals, xr.Dataset, fitness of preSelectPop
    @ In, preSelectAges, list, ages of preSelectPop
    @ In, preSelectMinObjVals, list, minimization-space objective values of preSelectPop
    @ In, preSelectConstraintVals, xr.DataArray or None, constraint values of preSelectPop
    @ In, offspring, xr.DataArray, this generation's offspring individuals
    @ In, offspringFitVals, xr.Dataset, fitness of offspring
    @ In, offspringMinObjVals, list, minimization-space objective values of offspring
    @ In, offspringConstraintVals, xr.DataArray or None, constraint values of offspring
    @ Out, None (updates self.population, self.pop* variables, and self.popOffspringRowIdx in place)
  """
  objVar = self._objectiveVar[0]
  variables = list(self.toBeSampled)
  popSize = preSelectPop.sizes['chromosome']
  nOffspring = offspring.sizes['chromosome']

  combinedPop = np.concatenate([preSelectPop.data, offspring.data])
  combinedFit = np.concatenate([np.asarray(preSelectFitVals[objVar].data, dtype=float).reshape(-1),
                                 np.asarray(offspringFitVals[objVar].data, dtype=float).reshape(-1)])
  # Parent-pool individuals (idx < popSize) are carried over into the new generation, so they age by
  # one generation just like any other carried-over survivor in ageBased/fitnessBased; offspring
  # (idx >= popSize) are newly born this generation and start at age 0.
  combinedAge = [age + 1 for age in preSelectAges] + [0] * nOffspring
  combinedObj = np.concatenate([np.asarray(preSelectMinObjVals, dtype=float).reshape(-1),
                                 np.asarray(offspringMinObjVals, dtype=float).reshape(-1)])
  preCons = _constraintRows(preSelectConstraintVals, popSize)
  offCons = _constraintRows(offspringConstraintVals, nOffspring)
  combinedCons = np.concatenate([preCons, offCons]) if preCons is not None and offCons is not None else None

  newPopSize = self.population.sizes['chromosome']
  eliteCount = min(self._elitism, combinedPop.shape[0], newPopSize)
  eliteOrder = np.argsort(-combinedFit, kind='stable')[:eliteCount]  # fittest first

  newPop = self.population.data.copy()
  newFitVals = np.asarray(self.popFitVals[objVar].data, dtype=float).reshape(-1).copy()
  newAge = list(self.popAges)
  newMinObjVals = np.asarray(self.popMinObjVals, dtype=float).reshape(-1).copy()
  newCons = _constraintRows(self.popConstraintVals, newPopSize)
  newCons = newCons.copy() if newCons is not None else None
  # _resolveNewGeneration sources any solution-export output column that isn't a decision variable,
  # the objective, fitness, age, or batchId straight from this generation's rlz, keyed by
  # popOffspringRowIdx[slot]; a rescued elite that overwrites a slot must get this re-pointed too,
  # or that lookup silently keeps attributing some other individual's rlz row to the elite's slot.
  newOffspringRowIdx = list(self.popOffspringRowIdx) if self.popOffspringRowIdx is not None else [None] * newPopSize

  claimedSlots = set()
  for eliteIdx in eliteOrder:
    eliteGenes = combinedPop[eliteIdx]
    # Already present in the post-selection population? Claim the first unclaimed matching slot
    # so a later, lower-fitness elite cannot steal the same slot out from under an earlier one.
    # Genes-only matching can't distinguish two distinct individuals with identical chromosomes
    # (duplicate genes in a small/discrete search space); also requiring the fitness to match
    # narrows, but does not eliminate, that false-positive window.
    geneMatches = np.all(np.isclose(newPop, eliteGenes[np.newaxis, :], rtol=1e-9, atol=1e-12), axis=1)
    fitMatches = np.isclose(newFitVals, combinedFit[eliteIdx], rtol=1e-9, atol=1e-12)
    matches = np.where(geneMatches & fitMatches)[0]
    matched = next((idx for idx in matches if idx not in claimedSlots), None)
    if matched is not None:
      claimedSlots.add(matched)
      continue
    # Not present: overwrite the weakest unclaimed slot in the new population with this elite.
    candidateSlots = [idx for idx in range(newPopSize) if idx not in claimedSlots]
    worstSlot = candidateSlots[int(np.argmin(newFitVals[candidateSlots]))]
    newPop[worstSlot] = eliteGenes
    newFitVals[worstSlot] = combinedFit[eliteIdx]
    newAge[worstSlot] = combinedAge[eliteIdx]
    newMinObjVals[worstSlot] = combinedObj[eliteIdx]
    if newCons is not None and combinedCons is not None:
      newCons[worstSlot] = combinedCons[eliteIdx]
    # eliteIdx < popSize came from the pre-selection parent pool: it wasn't sampled this generation,
    # so there is no rlz row for it (None, same convention as any other carried-over parent).
    # eliteIdx >= popSize is this generation's offspring row (eliteIdx - popSize), which aligns 1:1
    # with rlz by construction (offspring is built from rlz in row order; see singleObjSurvivorSelect).
    newOffspringRowIdx[worstSlot] = (eliteIdx - popSize) if eliteIdx >= popSize else None
    claimedSlots.add(worstSlot)

  self.population = xr.DataArray(newPop, dims=['chromosome', 'Gene'],
                                  coords={'chromosome': np.arange(newPopSize), 'Gene': variables})
  newFitValsDS = xr.Dataset()
  newFitValsDS[objVar] = xr.DataArray(newFitVals, dims=['chromosome'], coords={'chromosome': np.arange(newPopSize)})
  self.popFitVals = newFitValsDS
  self.popAges = newAge
  self.popMinObjVals = list(newMinObjVals)
  if newCons is not None:
    self.popConstraintVals = _constraintArray(newCons, self.popConstraintVals)
  self.popOffspringRowIdx = newOffspringRowIdx
