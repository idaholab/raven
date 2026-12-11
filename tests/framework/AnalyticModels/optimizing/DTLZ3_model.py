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
  DTLZ3 (Deb et al. 2005): the spherical front of DTLZ2 with the multimodal g of DTLZ1 (3^k - 1 local fronts).
  Any number of objectives: the deck's f-outputs set M and its x-inputs set n = M + k - 1.
  The formula and the Pareto targets live in dtlzShared.py.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
  sys.path.insert(0, _HERE)
import dtlzShared  # noqa: E402


def run(self, inputs):
  """
    RAVEN ExternalModel hook: write f1 ... fM for the sampled x1 ... xn.
    @ In, self, object, RAVEN external-model container
    @ In, inputs, dict, sampled decision variables
    @ Out, None
  """
  dtlzShared.run(self, inputs, 'DTLZ3')
