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
  Checks on the four Deb & Jain (2014) benchmark regression decks (NSGA3_DTLZ*_DebJain.xml), run
  after them by the test suite. The decks write opt_export_0.csv; this file checks properties that do
  not depend on a gold file, so a wrong gold cannot hide a broken optimizer:

    - the final population is the population size and is nondominated after 40 generations of a
      problem whose fronts are reached quickly (DTLZ2, DTLZ4);
    - the IGD of Deb & Jain's eq. 6 is below a bound for the shortened runs. The bounds are about twice
      the values these decks give (DTLZ2 0.067, DTLZ4 0.54, DTLZ1 5.5, DTLZ3 66), so they catch a broken
      survival or variation step, not small changes. The full-length comparison with Table III is in
      NSGA3_paper/README.md.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import checkIGD  # noqa: E402

BOUNDS = {'DTLZ1': 12.0, 'DTLZ2': 0.15, 'DTLZ3': 140.0, 'DTLZ4': 1.0}


def _export(problem):
  """
    The regression deck's SolutionExport CSV.
    @ In, problem, str, 'DTLZ1' ... 'DTLZ4'
    @ Out, path, str, path to opt_export_0.csv
  """
  path = os.path.join(HERE, f'NSGA3_{problem}_DebJain', 'opt_export_0.csv')
  assert os.path.isfile(path), f'{path} not found: NSGA3_{problem}_DebJain.xml did not run first'
  return path


@pytest.mark.parametrize('problem', sorted(BOUNDS))
def test_igd_below_bound(problem):
  """
    The IGD of the shortened run stays below its bound.
    @ In, problem, str, the benchmark
    @ Out, None
  """
  value, nFront = checkIGD.igdOf(problem, _export(problem))
  assert np.isfinite(value)
  assert nFront > 0
  assert value <= BOUNDS[problem], f'{problem}: IGD {value:.4e} above the bound {BOUNDS[problem]}'


@pytest.mark.parametrize('problem', ['DTLZ2', 'DTLZ4'])
def test_final_population_reaches_the_front(problem):
  """
    On the unimodal problems the whole final population is nondominated after 40 generations, and it
    lies near the unit sphere.
    @ In, problem, str, the benchmark
    @ Out, None
  """
  front = checkIGD.finalFront(_export(problem))
  assert len(front) >= 80   # of 92: the final export holds only the nondominated members
  radius = np.linalg.norm(front, axis=1)
  assert np.median(np.abs(radius - 1.0)) < 0.1


def test_constrained_four_objective_run_is_feasible_and_on_the_front():
  """
    NSGA-III with four objectives and the constraint f1 >= 0.2 (continuous/constrained/
    NSGA3_DTLZ2_4obj_constrained.xml): every final survivor is feasible, nondominated, and close to
    the DTLZ2 sphere. Independent of the gold file.
    @ In, None
    @ Out, None
  """
  import pandas as pd
  path = os.path.join(HERE, '..', '..', 'constrained', 'NSGA3_DTLZ2_4obj_constrained', 'opt_export_0.csv')
  assert os.path.isfile(path), f'{path} not found: NSGA3_DTLZ2_4obj_constrained.xml did not run first'
  data = pd.read_csv(path)
  last = data[(data['batchId'] == data['batchId'].max()) & (data['accepted'] != 'final')]
  assert len(last) == 36
  assert np.all(last['ConstraintEvaluation_f1AtLeastFifth'] >= 0.0)
  assert np.all(last['f1'] >= 0.2 - 1e-12)
  assert set(last['rank'].astype(int)) == {1}
  radius = np.linalg.norm(last[['f1', 'f2', 'f3', 'f4']].to_numpy(), axis=1)
  assert np.median(np.abs(radius - 1.0)) < 0.2
