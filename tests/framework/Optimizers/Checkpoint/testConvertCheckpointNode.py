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
  Checks scripts/conversionScripts/toCheckpointNode.py, which turns the removed
  <writeCheckpoint>/<restartFrom> nodes into the <checkpoint> node.
"""
import os
import sys
import xml.etree.ElementTree as ET

here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(here, *([os.pardir] * 4), 'scripts', 'conversionScripts'))
import toCheckpointNode

results = {'pass': 0, 'fail': 0}

def check(comment, value):
  """
    Records one check.
    @ In, comment, str, what is checked
    @ In, value, bool, result
    @ Out, None
  """
  results['pass' if value else 'fail'] += 1
  if not value:
    print('FAILED:', comment)

def converted(optimizerXml):
  """
    Converts one optimizer node given as text.
    @ In, optimizerXml, str, optimizer node
    @ Out, opt, xml.etree.ElementTree.Element, converted node
  """
  tree = ET.ElementTree(ET.fromstring(f'<Simulation><Optimizers>{optimizerXml}</Optimizers></Simulation>'))
  return toCheckpointNode.convert(tree).getroot().find('Optimizers')[0]

opt = converted('<MultiObjectiveGeneticAlgorithm name="GAopt"><samplerInit><limit>5</limit>'
                '<writeCheckpoint file="run.ravenrst" interval="2">True</writeCheckpoint>'
                '<restartFrom>run.ravenrst</restartFrom></samplerInit><GAparams/></MultiObjectiveGeneticAlgorithm>')
check('old nodes removed', opt.find('samplerInit/writeCheckpoint') is None and opt.find('samplerInit/restartFrom') is None)
check('write and restart: file renamed', opt.find('checkpoint/file').text == 'run.ravenckpt')
check('write and restart: resume auto', opt.find('checkpoint/resume').text == 'auto')
check('checkpoint placed after samplerInit', [child.tag for child in opt] == ['samplerInit', 'checkpoint', 'GAparams'])

opt = converted('<GradientDescent name="opt"><samplerInit><writeCheckpoint>True</writeCheckpoint></samplerInit></GradientDescent>')
check('write only: default file name', opt.find('checkpoint/file').text == 'opt.ravenckpt')
check('write only: resume no', opt.find('checkpoint/resume').text == 'no')

opt = converted('<SimulatedAnnealing name="sa"><samplerInit><restartFrom>old/sa.ravenrst</restartFrom></samplerInit></SimulatedAnnealing>')
check('restart only: file renamed, resume auto',
      opt.find('checkpoint/file').text == 'old/sa.ravenckpt' and opt.find('checkpoint/resume').text == 'auto')

opt = converted('<GeneticAlgorithm name="ga"><samplerInit><writeCheckpoint>False</writeCheckpoint></samplerInit></GeneticAlgorithm>')
check('disabled write: node removed, no checkpoint', opt.find('samplerInit/writeCheckpoint') is None and opt.find('checkpoint') is None)

opt = converted('<BayesianOptimizer name="bo"><samplerInit><limit>3</limit></samplerInit></BayesianOptimizer>')
check('nothing to convert: unchanged', opt.find('checkpoint') is None and opt.find('samplerInit/limit').text == '3')

print(results)
sys.exit(results['fail'])

"""
  <TestInfo>
    <name>framework/Optimizers/Checkpoint.convertCheckpointNode</name>
    <author>Jimmy-INL</author>
    <created>2026-12-25</created>
    <classesTested>scripts.conversionScripts.toCheckpointNode</classesTested>
    <description>
      Checks the conversion of the removed writeCheckpoint and restartFrom nodes to the checkpoint node.
    </description>
  </TestInfo>
"""
