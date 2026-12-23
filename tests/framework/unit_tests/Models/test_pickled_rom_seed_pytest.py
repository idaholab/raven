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
  Unit tests for the <seed> node of a pickledROM.
"""
import builtins
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

# Ensure the repository root is discoverable when pytest is executed outside the managed environment.
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))
if not hasattr(builtins, 'profile'):
  builtins.profile = lambda f: f

from ravenframework.Models.ROM import ROM as RomModel
from ravenframework.SupervisedLearning.SupervisedLearning import SupervisedLearning


class EngineStub:
  """
    Stand-in for the trained engine that records the seeds it receives.
  """
  setAdditionalParams = SupervisedLearning.setAdditionalParams

  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    self.seeds = []

  def reseed(self, seed):
    """
      Records the seed.
      @ In, seed, int, new seed
      @ Out, None
    """
    self.seeds.append(seed)


class ROM:
  """
    Stand-in for the unpickled ROM model. _copyModel recognizes it by the class name.
  """
  trainingSet = {}
  amITrained = True
  seed = None

  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    self.supervisedContainer = [EngineStub()]


@pytest.mark.parametrize('node, expected', [('<seed>42</seed>', [42]),
                                            ('<seed>0</seed>', [0]),
                                            ('', [])])
def testSeedReachesTheLoadedRom(node, expected):
  """
    The seed of the pickledROM input reseeds the loaded ROM. Without the node nothing is reseeded.
    @ In, node, str, seed node of the input
    @ In, expected, list, seeds that the loaded engine receives
    @ Out, None
  """
  model = RomModel()
  model.readXML(ET.fromstring(f'<ROM name="arma" subType="pickledROM">{node}</ROM>'))
  model._copyModel(ROM())
  assert model.supervisedContainer[0].seeds == expected
