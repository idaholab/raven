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
  Unit tests for the PostProcessor model input specification. getInputSpecification used to raise
  NameError because it used names that do not exist in a classmethod (interfaceFactory, self).
"""
import builtins
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

# Ensure the repository root is discoverable when pytest is executed outside the managed environment.
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))
if not hasattr(builtins, 'profile'):
  builtins.profile = lambda f: f

from ravenframework.Models.PostProcessor import PostProcessor


def testSpecWithoutXml():
  """
    Without XML the spec builds and subType lists the known PostProcessors.
    @ In, None
    @ Out, None
  """
  spec = PostProcessor.getInputSpecification()
  subType = spec.parameters['subType']
  assert subType['required']
  validTypes = subType['type'].enumList
  assert 'BasicStatistics' in validTypes
  assert set(PostProcessor.interfaceFactory.knownTypes()) == set(validTypes)


def testSpecWithSubTypeXml():
  """
    With a subType XML node the spec includes that PostProcessor's own nodes and can parse it.
    @ In, None
    @ Out, None
  """
  xml = ET.fromstring('<PostProcessor name="stats" subType="BasicStatistics">'
                      '<expectedValue prefix="mean">x</expectedValue></PostProcessor>')
  spec = PostProcessor.getInputSpecification(xml=xml)
  subNames = set(sub.getName() for sub in spec.subs)
  basicStats = PostProcessor.interfaceFactory.returnClass('BasicStatistics').getInputSpecification()
  assert set(sub.getName() for sub in basicStats.subs) <= subNames
  assert 'expectedValue' in subNames
  parsed = spec()
  parsed.parseNode(xml)
  assert parsed.parameterValues['subType'] == 'BasicStatistics'
  assert parsed.findFirst('expectedValue').value == ['x']
