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
  Three-variable ZDT1-like model with two outputs that are not objectives, used by the checkpoint
  regression tests (a SolutionExport that lists model outputs other than the objectives).
  obj1 = x1, g = 1 + 4.5 (x2 + x3), obj2 = g (1 - sqrt(x1 / g)); extraOut = g, peak = x1 + x2 + x3
"""
import math

def run(self, Inputs):
  """
    RAVEN ExternalModel API
    @ In, self, object, RAVEN container
    @ In, Inputs, dict, sampled inputs
    @ Out, None
  """
  x1 = float(self.x1)
  x2 = float(self.x2)
  x3 = float(self.x3)
  g = 1.0 + 4.5 * (x2 + x3)
  self.obj1 = x1
  self.obj2 = g * (1.0 - math.sqrt(x1 / g))
  self.extraOut = g
  self.peak = x1 + x2 + x3
