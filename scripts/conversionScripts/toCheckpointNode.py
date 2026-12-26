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
  Converts optimizer inputs that use the removed <writeCheckpoint>/<restartFrom> nodes (inside
  <samplerInit>) to the <checkpoint> node of the optimizer:

    <samplerInit>
      <writeCheckpoint file="F.ravenrst" interval="N">True</writeCheckpoint>
      <restartFrom>F.ravenrst</restartFrom>
    </samplerInit>
  becomes
    <checkpoint>
      <file>F.ravenckpt</file>
      <resume>auto</resume>
    </checkpoint>

  <resume> is "auto" when the input resumed from a file (resume if the checkpoint exists, which is
  also what a batch-queue job that resubmits the same input needs) and "no" otherwise. There is no
  interval any more: every event is recorded as it happens. The new checkpoint is written and resumed
  from one file; if <restartFrom> named another file than <writeCheckpoint>, the written file is kept.
  A <writeCheckpoint> that is False and has no <restartFrom> is removed.

  Old .ravenrst files themselves cannot be converted (they lack the random-number state and the
  evaluation history), so the first run of a converted input starts a new run.

  Usage:
    python path/to/toCheckpointNode.py input1.xml input2.xml ...
    python path/to/toCheckpointNode.py --tests
"""
import os
import xml.etree.ElementTree as ET

_TRUE = ('true', 'yes', '1', 't', 'y')

def _newFileName(path):
  """
    Checkpoint file name for an old restart file name.
    @ In, path, str, old .ravenrst path
    @ Out, path, str, new .ravenckpt path
  """
  base, ext = os.path.splitext(path)
  return (base if ext == '.ravenrst' else path) + '.ravenckpt'

def convertOptimizer(opt):
  """
    Converts one optimizer node in place.
    @ In, opt, xml.etree.ElementTree.Element, optimizer node
    @ Out, changed, bool, True if the node was changed
  """
  init = opt.find('samplerInit')
  if init is None:
    return False
  write = init.find('writeCheckpoint')
  restart = init.find('restartFrom')
  if write is None and restart is None:
    return False
  enabled = write is not None and (write.text or '').strip().lower() in _TRUE
  restartFile = (restart.text or '').strip() if restart is not None else ''
  if write is not None:
    init.remove(write)
  if restart is not None:
    init.remove(restart)
  if not enabled and not restartFile:
    return True
  if enabled:
    oldFile = write.attrib.get('file', f'{opt.attrib.get("name", "optimizer")}.ravenrst')
  else:
    oldFile = restartFile
  if opt.find('checkpoint') is None:
    checkpoint = ET.Element('checkpoint')
    ET.SubElement(checkpoint, 'file').text = _newFileName(oldFile)
    ET.SubElement(checkpoint, 'resume').text = 'auto' if restartFile else 'no'
    checkpoint.tail = init.tail
    opt.insert(list(opt).index(init) + 1, checkpoint)
  return True

def convert(tree, fileName=None):
  """
    Converts <writeCheckpoint>/<restartFrom> in every optimizer to <checkpoint>.
    @ In, tree, xml.etree.ElementTree.ElementTree object, the contents of a RAVEN input file
    @ In, fileName, str, optional, the name of the RAVEN input file
    @ Out, tree, xml.etree.ElementTree.ElementTree object, the modified RAVEN input file
  """
  simulation = tree.getroot()
  if simulation.tag == 'Simulation':
    optimizers = simulation.find('Optimizers')
    nodes = list(optimizers) if optimizers is not None else []
  elif simulation.tag == 'Optimizers':
    nodes = list(simulation)
  else:
    nodes = [simulation]  # an external XML file holding one optimizer node
  for opt in nodes:
    convertOptimizer(opt)
  return tree

if __name__ == '__main__':
  import sys
  import convert_utils
  sys.exit(convert_utils.standardMain(sys.argv, convert))
