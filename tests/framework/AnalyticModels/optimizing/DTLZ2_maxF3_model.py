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
  DTLZ2 with the third objective negated: g3 = -f3. Minimizing (f1, f2, f3) and the mixed problem
  min f1, min f2, max g3 have the same Pareto set, so a correct optimizer converges to the same
  unit-sphere front (f1^2 + f2^2 + g3^2 = 1, with g3 <= 0). Used to exercise "max" objectives in
  NSGA-III, whose reference-point survival must work in minimization space.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
  sys.path.insert(0, _HERE)
import dtlzShared  # noqa: E402


def run(self, inputs):
  """
    Evaluate three-objective DTLZ2 and publish f1, f2 and g3 = -f3.
    @ In, self, object, RAVEN external-model container
    @ In, inputs, dict, decision variables x1 ... xN
    @ Out, None
  """
  data = inputs or {key: value for key, value in self.__dict__.items() if key.startswith('x')}
  x = [float(data[name]) for name in dtlzShared._ordered(data, dtlzShared._X)]
  f1, f2, f3 = dtlzShared.objectives('DTLZ2', x, 3)
  self.f1, self.f2, self.f3, self.g3 = f1, f2, f3, -f3
