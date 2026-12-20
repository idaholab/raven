# Copyright 2026 Battelle Energy Alliance, LLC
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
  Unit test for JobHandler batches (groups): a finished batch is returned in the order its
  runs were submitted, whatever order they finish in.
"""

from __future__ import division, print_function, unicode_literals, absolute_import

import os
import sys
import time

ravenDir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), os.pardir, os.pardir, os.pardir, os.pardir))
frameworkDir = os.path.join(ravenDir, 'framework')
sys.path.append(ravenDir)

from ravenframework import JobHandler
from ravenframework.Decorators.Parallelization import Parallel
from ravenframework.utils import utils

utils.find_crow(frameworkDir)

results = {"pass": 0, "fail": 0}


def checkEqual(comment, value, expected):
  """
    Check that two values are equal.
    @ In, comment, str, description of the check
    @ In, value, object, actual value
    @ In, expected, object, expected value
    @ Out, None
  """
  if value == expected:
    results["pass"] += 1
  else:
    print("checking answer", comment, value, "!=", expected)
    results["fail"] += 1


# identifiers of the runs, in the order they finished (appended by the runs themselves)
completion = []

@Parallel()
def sleepFor(identifier, seconds):
  """
    Sleeps, so that runs submitted together finish in an order set by their arguments.
    @ In, identifier, str, the run identifier
    @ In, seconds, float, time to sleep
    @ Out, seconds, float, the same value
  """
  time.sleep(seconds)
  completion.append(identifier)
  return seconds


def runBatch(handler, groupId, sleeps):
  """
    Submits one batch (group) of runs and collects it.
    @ In, handler, JobHandler, the job handler
    @ In, groupId, str, the group id
    @ In, sleeps, list(float), run time of each run, in submission order
    @ Out, (batch, completion), (list(str), list(str)), identifiers of the returned batch, in
      the order returned, and of its runs in the order they finished
  """
  for i, seconds in enumerate(sleeps):
    identifier = f'{groupId}_{i}'
    handler.addJob((identifier, seconds), sleepFor, identifier, groupInfo={'id': groupId, 'size': len(sleeps)})
  start = time.time()
  while time.time() - start < 30:
    handler.fillJobQueue()
    handler.cleanJobQueue()
    finished = handler.getFinished()
    if finished:
      return [run.identifier for run in finished[0]], list(completion)
    time.sleep(0.005)
  return [], list(completion)


runInfo = {
  "maxQueueSize": None,
  "batchSize": 4,
  "parallelMethod": None,
  "internalParallel": False,
  "Nodes": [],
}

handler = JobHandler.JobHandler()
handler.applyRunInfo(runInfo)
handler.initialize()

# the last submitted run finishes first, the first submitted last
sleeps = [0.4, 0.3, 0.2, 0.1]
submitted = [f'gen_1_{i}' for i in range(len(sleeps))]
batch, completion = runBatch(handler, 'gen_1', sleeps)
checkEqual("runs of the batch finished out of submission order", completion == submitted, False)
checkEqual("finished batch returned in submission order", batch, submitted)

print(results)
sys.exit(results["fail"])
