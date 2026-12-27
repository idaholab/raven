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
  Module for the JournalRunner class, which serves a model evaluation recorded in an optimizer
  checkpoint while the MultiRun step replays the checkpoint.
"""
from .Runner import Runner

class JournalRunner(Runner):
  """
    A finished run whose evaluation comes from a checkpoint journal. Its evaluation is the object
    the model's runner returned when the run was recorded, so the models collect it exactly as they
    collected the original run.
  """
  def __init__(self, evaluation, returnCode, **kwargs):
    """
      Constructor.
      @ In, evaluation, object, the recorded evaluation (as returned by getEvaluation of the original runner)
      @ In, returnCode, int, the recorded return code
      @ In, kwargs, dict, arguments of the Runner base class (identifier, metadata, ...)
      @ Out, None
    """
    super().__init__(**kwargs)
    self._evaluation = evaluation
    self.returnCode = returnCode
    self.started = True

  def isDone(self):
    """
      Method to check if the calculation associated with this Runner is finished
      @ In, None
      @ Out, isDone, bool, is it finished?
    """
    return True

  def getReturnCode(self):
    """
      Returns the recorded return code.
      @ In, None
      @ Out, returnCode, int, the return code of this evaluation
    """
    return self.returnCode

  def getEvaluation(self):
    """
      Returns the recorded evaluation.
      @ In, None
      @ Out, evaluation, object, the evaluation
    """
    return self._evaluation

  def start(self):
    """
      Nothing to start: the run is already finished.
      @ In, None
      @ Out, None
    """

  def kill(self):
    """
      Nothing to kill: the run is already finished.
      @ In, None
      @ Out, None
    """
