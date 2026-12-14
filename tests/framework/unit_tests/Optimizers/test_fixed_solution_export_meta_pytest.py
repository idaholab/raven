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
  Regression test for STYLE-1: RavenSampled.initialize's checkpoint-restart-safe metadata
  pre-registration (solutionExport.addExpectedMeta(self._getFixedSolutionExportMeta())) only
  protects a subclass that overrides _getFixedSolutionExportMeta with every key its
  _addToSolutionExport always contributes. GradientDescent, SimulatedAnnealing, and
  BayesianOptimizer each unconditionally add their own extra keys but previously had no
  override, silently relying on the base class's ['modelRuns', 'rejectReason'] only -- leaving
  them exposed to the same checkpoint-restart-narrow-collector bug class GeneticAlgorithm's
  override (PR #2667) fixes.
"""
from collections import defaultdict
from ravenframework.utils import mathUtils
from ravenframework.Optimizers.GradientDescent import GradientDescent
from ravenframework.Optimizers.SimulatedAnnealing import SimulatedAnnealing
from ravenframework.Optimizers.BayesianOptimizer import BayesianOptimizer
from ravenframework.Optimizers.gradients.Factory import factory as gradFactory
from ravenframework.Optimizers.stepManipulators.Factory import factory as stepFactory
from ravenframework.Optimizers.acquisitionFunctions.ExpectedImprovement import ExpectedImprovement


def test_gradient_descent_fixed_meta_covers_addToSolutionExport_keys():
  """
    GradientDescent._addToSolutionExport always emits 'stepSize' and one 'conv_{criterion}' per
    active convergence criterion. _getFixedSolutionExportMeta must list both, so a checkpoint
    restored before any live row is ever added still gets a correctly-sized collector.
  """
  gd = GradientDescent()
  gd.toBeSampled = {'x': 'dist'}
  gd._convergenceCriteria = defaultdict(mathUtils.giveZero)
  gd._convergenceCriteria['gradient'] = 1e-6
  gd._gradientInstance = gradFactory.returnInstance('CentralDifference')
  gd._stepInstance = stepFactory.returnInstance('GradientHistory')

  keys = gd._getFixedSolutionExportMeta()

  assert 'stepSize' in keys
  assert 'conv_gradient' in keys
  assert 'modelRuns' in keys  # inherited from RavenSampled's base list


def test_simulated_annealing_fixed_meta_covers_addToSolutionExport_keys():
  """
    SimulatedAnnealing._addToSolutionExport always emits 'Temp', 'fraction', 'amp_{var}' and
    'delta_{var}' per sampled variable, and every constant. _getFixedSolutionExportMeta must
    list all of these.
  """
  sa = SimulatedAnnealing()
  sa.toBeSampled = {'x': 'dist', 'y': 'dist'}
  sa.constants = {'z': 1.0}
  sa._convergenceCriteria = defaultdict(mathUtils.giveZero)
  sa._convergenceCriteria['objective'] = 1e-6

  keys = sa._getFixedSolutionExportMeta()

  assert {'Temp', 'fraction', 'amp_x', 'delta_x', 'amp_y', 'delta_y', 'z'}.issubset(set(keys))
  assert 'conv_objective' in keys


def test_bayesian_optimizer_fixed_meta_covers_addToSolutionExport_keys():
  """
    BayesianOptimizer._addToSolutionExport always emits radiusFromBest/radiusFromLast/
    solutionValue/solutionDeviation plus the active acquisition function's own keys.
    _getFixedSolutionExportMeta must list all of these.
  """
  bo = BayesianOptimizer()
  bo._acquFunction = ExpectedImprovement()

  keys = bo._getFixedSolutionExportMeta()

  assert {'radiusFromBest', 'radiusFromLast', 'solutionValue', 'solutionDeviation'}.issubset(set(keys))
  assert 'acquisition' in keys


if __name__ == '__main__':
  from pytest_runner import run_module
  run_module(__file__)
