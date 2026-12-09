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
  A daily-cycle signal plus noise, sampled hourly for four days, as stand-in "historical" and "synthetic"
  histories for test_stats_metric (the kind of series an ARMA ROM is trained on and generates).
  The noise comes from its own generator seeded by the sampled 'seed', so each realization is reproducible.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import numpy as np

def run(self, Input):
  """
    Evaluates one history.
    @ In, self, object, holds the outputs
    @ In, Input, dict, sampled inputs: 'amplitude' (daily cycle) and 'seed' (noise)
    @ Out, None
  """
  hours = np.arange(96, dtype=float)
  rng = np.random.default_rng(int(Input['seed']))
  self.hour = hours
  self.signal = 10.0 + Input['amplitude'] * np.sin(2.0 * np.pi * hours / 24.0) + rng.normal(0.0, 1.0, hours.size)
