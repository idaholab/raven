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
  Constraints for the constrained NSGA-III benchmark decks (RAVEN convention: g >= 0 is feasible).
"""


def implicitConstraint(Input):
  """
    RAVEN's entry point for an implicit constraint (the deck names this file's function by its
    <External name>); this file has one constraint, f1 >= 0.2.
    @ In, Input, object, RAVEN container with the objective f1
    @ Out, g, float, f1 - 0.2 (feasible when >= 0)
  """
  return f1AtLeastFifth(Input)


def f1AtLeastFifth(Input):
  """
    Implicit constraint f1 >= 0.2. On the DTLZ2 front (the unit sphere) this keeps the part of the
    front with f1 in [0.2, 1], a known feasible Pareto set.
    @ In, Input, object, RAVEN container with the objective f1
    @ Out, g, float, f1 - 0.2 (feasible when >= 0)
  """
  return Input.f1 - 0.2
