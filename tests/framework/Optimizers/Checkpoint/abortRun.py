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
  Runs a RAVEN input that records an optimizer checkpoint and stops the process right after a given
  checkpoint record (environment-only test hook RAVEN_CHECKPOINT_ABORT_AFTER, which exits without any
  further RAVEN output, like an interruption). Passes if RAVEN stopped there and the checkpoint exists.
  usage: python abortRun.py <input.xml> <record> <checkpoint path relative to this folder>
"""
import os
import sys
import subprocess

here = os.path.dirname(os.path.abspath(__file__))
inputFile, record, checkpoint = sys.argv[1], sys.argv[2], sys.argv[3]
raven = os.path.join(here, *([os.pardir] * 4), 'raven_framework.py')
env = dict(os.environ, RAVEN_CHECKPOINT_ABORT_AFTER=record)
returnCode = subprocess.run([sys.executable, raven, inputFile], cwd=here, env=env, check=False).returncode
failures = []
if returnCode != 75:
  failures.append(f'expected the test hook to stop RAVEN with exit code 75 after record {record}, got exit code {returnCode}')
if not os.path.isfile(os.path.join(here, checkpoint)):
  failures.append(f'checkpoint "{checkpoint}" was not written')
for failure in failures:
  print('FAILED:', failure)
sys.exit(1 if failures else 0)

"""
  <TestInfo>
    <name>framework/Optimizers/Checkpoint.abortRun</name>
    <author>Jimmy-INL</author>
    <created>2026-12-25</created>
    <classesTested>Steps.MultiRun, utils.checkpointJournal</classesTested>
    <description>
      Helper of the checkpoint regression tests: runs an input that records a checkpoint and stops RAVEN
      right after a given record, as an interruption would, then checks the exit code and the checkpoint.
    </description>
  </TestInfo>
"""
