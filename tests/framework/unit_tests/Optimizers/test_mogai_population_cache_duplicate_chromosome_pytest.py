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
Reproduction/regression test for a solution-export corruption bug in
MultiObjectiveGeneticAlgorithm._populationCache: when multiple individuals in the same
offspring batch happen to share an identical chromosome (decision-variable vector), each is
still a genuinely distinct evaluation with its own stochastic model outputs (e.g. independent
Monte Carlo noise from a stochastic transport solver). The cache used to key each chromosome
to a single overwritten dict entry, so every individual sharing a chromosome but the last one
evaluated silently received someone else's non-chromosome, non-objective output columns in the
solution export. Confirmed against real production data (a `drum_opt`-style multi-objective GA
case): 61% of `accepted` rows sharing a duplicate chromosome had a `shutdown_margin_deficit`
inconsistent with that row's own `keff_inserted`.
"""
import sys
from pathlib import Path

RAVEN_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(RAVEN_ROOT))

import numpy as np
import xarray as xr

from ravenframework.Optimizers.MultiObjectiveGeneticAlgorithm import MultiObjectiveGeneticAlgorithm


class _FakeMOGA(MultiObjectiveGeneticAlgorithm):
  """
    Bypasses the real constructor's heavy RAVEN entity init; only the chromosome-keyed
    population cache (_cacheEvaluations/_retrieveCachedOutputs/_prunePopulationCache) and its
    direct dependencies (_buildChromosomeKey, _sampleToEntry, _chromosomeDictFromPopulation) are
    exercised here.
  """
  def __init__(self):
    self._populationCache = {}
    self.toBeSampled = {'x': None, 'y': None}


def _makeRlz(xs, ys, deficits):
  """
    Build a minimal offspring realization dataset with a chromosome (x, y) and one stochastic
    model-output response column.
    @ In, xs, list, x-gene values per individual
    @ In, ys, list, y-gene values per individual
    @ In, deficits, list, per-individual stochastic model output values
    @ Out, rlz, xr.Dataset, the realization dataset
  """
  n = len(xs)
  return xr.Dataset(
      {
          'x': ('RAVEN_sample_ID', np.array(xs, dtype=float)),
          'y': ('RAVEN_sample_ID', np.array(ys, dtype=float)),
          'shutdown_margin_deficit': ('RAVEN_sample_ID', np.array(deficits, dtype=float)),
      },
      coords={'RAVEN_sample_ID': np.arange(n)},
  )


def _makePopulation(xs, ys):
  """
    Build a minimal population DataArray (chromosome x Gene) matching _makeRlz's gene values.
    @ In, xs, list, x-gene values per individual
    @ In, ys, list, y-gene values per individual
    @ Out, population, xr.DataArray, the population array
  """
  data = np.column_stack([xs, ys])
  return xr.DataArray(data, dims=['chromosome', 'Gene'],
                       coords={'chromosome': np.arange(len(xs)), 'Gene': ['x', 'y']})


def test_duplicate_chromosome_individuals_each_keep_their_own_outputs():
  """
    Two individuals sharing an identical chromosome, with distinct stochastic outputs, must each
    retrieve their OWN cached output -- not both collapse onto whichever was cached last.
  """
  opt = _FakeMOGA()
  # Individuals 0 and 1 share chromosome (1.0, 2.0) but have independently-evaluated outputs;
  # individual 2 has a distinct chromosome.
  rlz = _makeRlz(xs=[1.0, 1.0, 3.0], ys=[2.0, 2.0, 4.0], deficits=[0.111, 0.222, 0.333])
  opt.population = _makePopulation(xs=[1.0, 1.0, 3.0], ys=[2.0, 2.0, 4.0])
  opt._cacheEvaluations(rlz)

  retrieved = []
  for i in range(3):
    chromo = opt._chromosomeDictFromPopulation(opt.population, i)
    cached = opt._retrieveCachedOutputs(chromo, dataset=rlz)
    retrieved.append(cached.get('shutdown_margin_deficit'))

  assert set(retrieved[:2]) == {0.111, 0.222}, (
      f'duplicate-chromosome individuals should each retrieve a distinct cached output, got {retrieved[:2]}')
  assert retrieved[2] == 0.333, f'unique-chromosome individual got the wrong cached output: {retrieved[2]}'


def test_carried_over_parent_chromosome_survives_repeated_lookups():
  """
    A single-entry chromosome (e.g. a parent carried over unchanged across generations) is
    looked up repeatedly without being re-cached, and must keep returning its own entry each
    time rather than being exhausted after the first lookup.
  """
  opt = _FakeMOGA()
  rlz = _makeRlz(xs=[5.0], ys=[6.0], deficits=[0.555])
  opt.population = _makePopulation(xs=[5.0], ys=[6.0])
  opt._cacheEvaluations(rlz)
  chromo = opt._chromosomeDictFromPopulation(opt.population, 0)

  first = opt._retrieveCachedOutputs(chromo, dataset=rlz)
  second = opt._retrieveCachedOutputs(chromo, dataset=rlz)

  assert first.get('shutdown_margin_deficit') == 0.555
  assert second.get('shutdown_margin_deficit') == 0.555, 'single-entry chromosome was exhausted after one lookup'


def test_prune_population_cache_keeps_per_key_counts():
  """
    _prunePopulationCache must keep up to as many queued entries per chromosome key as the
    current population actually needs, not collapse duplicates down to a single entry.
  """
  opt = _FakeMOGA()
  rlz = _makeRlz(xs=[1.0, 1.0, 1.0], ys=[2.0, 2.0, 2.0], deficits=[0.1, 0.2, 0.3])
  opt._cacheEvaluations(rlz)
  # Only two of the three cached duplicates remain in the current population.
  opt.population = _makePopulation(xs=[1.0, 1.0], ys=[2.0, 2.0])
  opt._prunePopulationCache()

  key = opt._buildChromosomeKey({'x': 1.0, 'y': 2.0})
  assert len(opt._populationCache[key]) == 2, 'pruning should keep exactly as many entries as the population needs'
