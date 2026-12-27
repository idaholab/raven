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
  Unit tests for the colour averaging of the SelfOrganizingMapPlot.
  Empty SOM nodes must be NaN, never leftover memory.
"""
import os
import sys
import numpy as np

ravenDir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *([os.pardir] * 4)))
sys.path.insert(0, ravenDir)
from ravenframework.OutStreams.PlotInterfaces.SelfOrganizingMapPlot import meanPerNode

results = {'pass': 0, 'fail': 0}

def check(comment, value):
  """
    Records one check.
    @ In, comment, str, what is checked
    @ In, value, bool, check outcome
    @ Out, None
  """
  if value:
    results['pass'] += 1
  else:
    print('FAILED:', comment)
    results['fail'] += 1

# 1. non-empty nodes get the exact mean, empty nodes get NaN
sums = np.array([6.0, 0.0, 9.0, 0.0])
counts = np.array([3, 0, 2, 0])
avg = meanPerNode(sums, counts)
check('mean of filled nodes', np.allclose(avg[[0, 2]], [2.0, 4.5]))
check('empty nodes are NaN', bool(np.all(np.isnan(avg[[1, 3]]))))
check('inputs not changed', np.array_equal(sums, [6.0, 0.0, 9.0, 0.0]))

# 2. repeat many times after filling freed memory with huge values; before the fix
#    np.divide(where=...) without out= returned that leftover memory for empty nodes
for _ in range(200):
  junk = np.full(144, 1e300)
  del junk
  sums = np.zeros(144)
  counts = np.zeros(144, dtype=int)
  sums[::7] = 1.0
  counts[::7] = 1
  avg = meanPerNode(sums, counts)
  empty = counts == 0
  if not (np.all(np.isnan(avg[empty])) and np.allclose(avg[~empty], 1.0)):
    check('empty nodes stay NaN under memory reuse', False)
    break
else:
  check('empty nodes stay NaN under memory reuse', True)

# 3. all nodes empty
avg = meanPerNode(np.zeros(5), np.zeros(5, dtype=int))
check('all-empty map is all NaN', bool(np.all(np.isnan(avg))))

print(results)
sys.exit(results['fail'])
"""
  <TestInfo>
    <name>framework.unit_tests.OutStreams.SelfOrganizingMapPlot</name>
    <author>Jimmy-INL</author>
    <created>2026-12-26</created>
    <classesTested>OutStreams.PlotInterfaces.SelfOrganizingMapPlot</classesTested>
    <description>
      Checks the per-node colour averages of the SelfOrganizingMapPlot: exact means on
      filled nodes and NaN on empty nodes, including when freed memory holds large values.
    </description>
  </TestInfo>
"""
