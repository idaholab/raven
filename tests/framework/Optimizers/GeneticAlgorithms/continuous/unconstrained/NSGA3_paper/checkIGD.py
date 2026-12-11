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
  IGD of an NSGA-III run, computed as in Deb and Jain (2014) eq. 6: the 91 targeted Pareto points Z
  (where the p = 12 Das-Dennis reference directions meet the true front) against the nondominated
  members of the final population. Compared with Table III of the paper.

    python checkIGD.py DTLZ2 path/to/opt_export_0.csv                # print the IGD
    python checkIGD.py DTLZ2 path/to/opt_export_0.csv --max 0.05     # exit 1 above the bound

  Used by the regression tests (tests: NSGA-III_*_DebJain_IGD) with a bound for the shortened runs,
  and by hand on the full-length runs written by makeDecks.py --paper.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', '..', 'AnalyticModels', 'optimizing'))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', '..', '..', '..'))
import dtlzShared  # noqa: E402
from ravenframework.Optimizers.referenceDirectionHandlers.referenceDirectionHandlers import dasDennis  # noqa: E402

# Table III of Deb and Jain (2014), NSGA-III, M = 3: (best, median, worst) IGD over 20 runs, and MaxGen
TABLE_III = {
  'DTLZ1': ((4.880e-4, 1.308e-3, 4.880e-3), 400),
  'DTLZ2': ((1.262e-3, 1.357e-3, 2.114e-3), 250),
  'DTLZ3': ((9.751e-4, 4.007e-3, 6.665e-3), 1000),
  'DTLZ4': ((2.915e-4, 5.970e-4, 4.286e-1), 600),
}


class _Caller:
  """Stand-in for the optimizer the reference-direction handler expects."""
  def raiseAnError(self, etype, msg):
    """
      Raise the given error type.
      @ In, etype, type, exception class
      @ In, msg, str, message
      @ Out, None
    """
    raise etype(msg)


def nondominated(points):
  """
    The nondominated rows of a minimization point set.
    @ In, points, np.ndarray, (n, M) objective values
    @ Out, front, np.ndarray, (m, M) the rows no other row dominates
  """
  keep = []
  for i, p in enumerate(points):
    dominated = np.any(np.all(points <= p, axis=1) & np.any(points < p, axis=1))
    if not dominated:
      keep.append(i)
  return points[keep]


def finalFront(csvPath):
  """
    The nondominated objective vectors of the last exported generation, one row per individual.
    @ In, csvPath, str, the optimizer's SolutionExport CSV (opt_export_0.csv)
    @ Out, front, np.ndarray, (m, 3) objective values
  """
  data = pd.read_csv(csvPath)
  last = data[data['batchId'] == data['batchId'].max()]
  values = last[['f1', 'f2', 'f3']].drop_duplicates().to_numpy(dtype=float)
  return nondominated(values)


def igdOf(problem, csvPath):
  """
    IGD of a run against the paper's targets.
    @ In, problem, str, 'DTLZ1' ... 'DTLZ4'
    @ In, csvPath, str, the run's opt_export_0.csv
    @ Out, igd, float, IGD(A, Z)
    @ Out, nFront, int, number of nondominated points A
  """
  targets = dtlzShared.paretoTargets(problem, dasDennis(_Caller(), 3, 92))
  front = finalFront(csvPath)
  return dtlzShared.igd(front, targets), len(front)


def main():
  """
    Print the IGD of one run, and fail if it is above --max.
    @ In, None
    @ Out, None
  """
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('problem', choices=sorted(TABLE_III))
  parser.add_argument('csv')
  parser.add_argument('--max', type=float, default=None, help='fail (exit 1) when the IGD exceeds this')
  args = parser.parse_args()
  value, nFront = igdOf(args.problem, args.csv)
  (best, median, worst), maxGen = TABLE_III[args.problem]
  print(f'{args.problem}: IGD = {value:.4e} over {nFront} nondominated points; '
        f'Deb & Jain (2014) Table III, {maxGen} generations: best {best:.3e}, median {median:.3e}, worst {worst:.3e}')
  if args.max is not None and not value <= args.max:
    print(f'FAIL: IGD {value:.4e} is above the bound {args.max:.4e}')
    sys.exit(1)


if __name__ == '__main__':
  main()
