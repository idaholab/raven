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
  Checks which runs the model executed in a resumed run (model countedZdt.py logs each evaluation).
  usage:
    python checkEvaluations.py resume <interrupted checkpoint> <resumed checkpoint> <evaluation log>
      The interruption must have left 1 to 3 finished members of a batch that was not collected. The
      resumed checkpoint must start with the records of the interrupted one, and the model must have
      run exactly the members of the resumed run's batches that the interrupted checkpoint had not
      recorded as finished: none of the recorded members again, none of the others missing.
    python checkEvaluations.py replay <evaluation log>
      The model must not have run at all (every evaluation served from a complete checkpoint).
  Paths are relative to this folder.
"""
import os
import sys
import collections

here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(here, *([os.pardir] * 4)))
from ravenframework.utils import checkpointJournal as ckpt # pylint: disable=wrong-import-position

failures = []

def readLog(path):
  """
    Reads the evaluation log of the model.
    @ In, path, str, log path
    @ Out, points, Counter, evaluated points (x1, x2, x3 as float hex)
  """
  if not os.path.isfile(path):
    failures.append(f'the evaluation log "{path}" was not written (the model was not initialized)')
    return collections.Counter()
  with open(path, encoding='utf-8') as handle:
    return collections.Counter(tuple(line.split()) for line in handle if line.strip())

def point(member):
  """
    Sampled point of a recorded submission member, as the model logs it.
    @ In, member, dict, member of an S record payload
    @ Out, point, tuple(str), x1, x2, x3 as float hex
  """
  values = ckpt.decodeValue(member['vars'])
  return tuple(float(values[var]).hex() for var in ('x1', 'x2', 'x3'))

def checkResume(cutPath, completePath, logPath):
  """
    Checks the runs the model executed in a resumed run.
    @ In, cutPath, str, checkpoint of the interrupted run
    @ In, completePath, str, checkpoint written by the resumed run
    @ In, logPath, str, evaluation log of the resumed run
    @ Out, None
  """
  cut = ckpt.CheckpointReader(cutPath)
  complete = ckpt.CheckpointReader(completePath)
  if len(complete) < len(cut) or any(cut.raw(i) != complete.raw(i) for i in range(len(cut))):
    failures.append('the resumed checkpoint does not start with the records of the interrupted one')
  recorded = collections.defaultdict(set)   # batch id -> runs recorded as finished before the interruption
  collected = set()
  for index in range(len(cut)):
    kind, payload = cut.record(index)
    if kind == 'J':
      recorded[payload['group']].add(payload['run'])
    elif kind == 'C':
      if not payload['batch']:
        failures.append(f'record {index}: this check handles batches only')
      collected.add(payload.get('group'))
  open_ = [group for group in recorded if group not in collected]
  if len(open_) != 1 or not 1 <= len(recorded[open_[0]]) <= 3:
    failures.append(f'the interruption should leave 1 to 3 finished members of one batch not collected; '
                    f'found {dict((group, sorted(recorded[group])) for group in open_)}')
  expected = collections.Counter()
  for index in range(len(complete)):
    kind, payload = complete.record(index)
    if kind == 'S':
      for run, member in enumerate(payload['members']):
        if run not in recorded.get(str(ckpt.decodeValue(payload['batchId'])), set()):
          expected[point(member)] += 1
  executed = readLog(logPath)
  again = executed - expected
  missing = expected - executed
  if again:
    failures.append(f'{sum(again.values())} run(s) executed that the checkpoint had recorded (or that were never submitted)')
  if missing:
    failures.append(f'{sum(missing.values())} run(s) not recorded by the checkpoint were not executed')
  print(f'resumed run: {sum(executed.values())} model runs, {sum(expected.values())} expected; '
        f'{sum(len(runs) for runs in recorded.values())} recorded members reused or replayed')

if sys.argv[1] == 'resume':
  checkResume(*(os.path.join(here, path) for path in sys.argv[2:5]))
else:
  runs = sum(readLog(os.path.join(here, sys.argv[2])).values())
  print(f'replay: {runs} model runs')
  if runs:
    failures.append(f'the model ran {runs} time(s) while a complete checkpoint was replayed')
for failure in failures:
  print('FAILED:', failure)
sys.exit(1 if failures else 0)

"""
  <TestInfo>
    <name>framework/Optimizers/Checkpoint.checkEvaluations</name>
    <author>Jimmy-INL</author>
    <created>2026-12-26</created>
    <classesTested>Steps.MultiRun, utils.checkpointJournal, JobHandler</classesTested>
    <description>
      Helper of the checkpoint tests of interrupted batches: checks from the evaluation log of the model
      that a resumed run executed only the batch members the checkpoint had not recorded as finished,
      and that replaying a complete checkpoint executes nothing.
    </description>
  </TestInfo>
"""
