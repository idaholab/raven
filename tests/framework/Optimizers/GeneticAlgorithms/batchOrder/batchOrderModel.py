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
  ZDT1 objectives (three variables) with a run time that depends on the inputs.
  Runs submitted together in a batch therefore finish in an order that differs
  from the order they were submitted in, as with a physics code whose cost
  depends on the design. Used to check that a batched optimization gives the
  same result as the serial (batchSize 1) run of the same input.
"""
import math
import time

import numpy as np

# run time of a sample with x1 = 0; a sample with x1 = 1 returns at once
MAX_SLEEP = 0.1  # s

def evaluate(x1, x2, x3):
  """
    ZDT1 objectives, n = 3
    @ In, x1, float, first variable in [0, 1]
    @ In, x2, float, second variable in [0, 1]
    @ In, x3, float, third variable in [0, 1]
    @ Out, (obj1, obj2), (float, float), the two objectives
  """
  g = 1.0 + 4.5 * (x2 + x3)
  obj1 = x1
  obj2 = g * (1.0 - math.sqrt(obj1 / g))
  return obj1, obj2

def run(self, Inputs):
  """
    RAVEN API
    @ In, self, object, RAVEN container
    @ In, Inputs, dict, additional inputs
    @ Out, None
  """
  x1, x2, x3 = (float(np.atleast_1d(Inputs[var])[0]) for var in ('x1', 'x2', 'x3'))
  time.sleep(MAX_SLEEP * (1.0 - x1))
  self.obj1, self.obj2 = evaluate(x1, x2, x3)
