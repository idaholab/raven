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
  Three-variable ZDT1-like model that also logs every evaluation it makes, used by the checkpoint
  tests of interrupted batches to count which runs the model executed after a resume.
  obj1 = x1, g = 1 + 4.5 (x2 + x3), obj2 = g (1 - sqrt(x1 / g))
  Each evaluation appends the exact sampled values (float hex) to evaluations.txt in the working
  directory; the file is emptied when the model is initialized, so it lists the runs of one RAVEN run.
"""
import math
import threading

LOG = 'evaluations.txt'
_lock = threading.Lock()

def initialize(self, runInfo, inputs):
  """
    RAVEN ExternalModel API: empties the evaluation log of this run.
    @ In, self, object, RAVEN container
    @ In, runInfo, dict, run information
    @ In, inputs, list, inputs
    @ Out, None
  """
  with _lock:
    with open(LOG, 'w', encoding='utf-8'):
      pass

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
  with _lock:
    with open(LOG, 'a', encoding='utf-8') as handle:
      handle.write(f'{x1.hex()} {x2.hex()} {x3.hex()}\n')
