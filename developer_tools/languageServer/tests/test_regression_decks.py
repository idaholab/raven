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
  The language server against RAVEN's own regression decks and tests specs.

  RAVEN runs these decks, so the server must not report errors on them. The only decks allowed to show errors
  are listed below with the reason (expected-error tests, decks no test runs, and one test whose input file is
  misnamed). A new error anywhere else is a false positive (or a deck that stopped being valid) and fails.
"""
import glob
import os

import pytest

from ravenLanguageServer import crossRefs, schemaIndex, validation
from ravenLanguageServer.testsSpec import TestsSpec
from ravenLanguageServer.xmlPositions import Document, expandExternalXML

ROOT = schemaIndex.ravenRoot()

# deck (relative to tests/framework) -> why it legitimately has errors
EXPECTED_ERRORS = {
  'ErrorChecks/badInSimulation.xml': 'expected-error test',
  'ErrorChecks/test_noSteps.xml': 'expected-error test (Steps block commented out)',
  'ROM/MSR/test_MSR_failures.xml': 'expected-error test (invalid values on purpose)',
  'SingleRuns/withPP.xml': 'expected-error test (SingleRun with a non-Code model)',
  'SingleRuns/withExternalModel.xml': 'expected-error test (SingleRun with a non-Code model)',
  'SingleRuns/withDummy.xml': 'expected-error test (SingleRun with a non-Code model)',
  'SingleRuns/withROM.xml': 'expected-error test (SingleRun with a non-Code model)',
  'test_adaptive_det.xml': 'not run by any test; obsolete syntax',
  'test_dataObjects_conversion.xml': 'not run by any test; undefined model and missing module',
  'PostProcessors/Metrics/test_stats_metric.xml': 'not run by any test; references Metrics full/seg/sum_seg that it never defines',
  # RAVEN itself rejects these ("SupervisedLearning module does not recognize type SciKitLearn"); the tests only run
  # where a RAVEN-%METHOD% executable exists (required_executable), so CI never notices
  'Samplers/DynamicEventTrees/test_adaptive_det_simple.xml': 'ROM subType "SciKitLearn" no longer exists; test gated by required_executable',
  'Samplers/DynamicEventTrees/test_adaptive_hybrid_det.xml': 'ROM subType "SciKitLearn" no longer exists; test gated by required_executable',
  'CodeInterfaceTests/MAAP5/test_maap5_code_interface_adaptive_det.xml': 'ROM subType "SciKitLearn" no longer exists; MAAP5 executable required',
  'CodeInterfaceTests/MAAP5/test_maap5_code_interface_adaptive_hybrid_det.xml': 'ROM subType "SciKitLearn" no longer exists; MAAP5 executable required',
  'user_guide/ReducedOrderModeling/reducedOrderModeling.xml': 'heavy test; subType "GaussianProcess" is not a RAVEN ROM',
  'InputTemplates/UQTemplate/uq_template.xml': 'template with empty placeholders',
  'CodeInterfaceTests/RAVEN/ROM/test_rom_trainer.xml': 'inner deck of a RAVEN-runs-RAVEN test; resolved in the run folder',
  'CodeInterfaceTests/RAVEN/ReturnDatabase/sample/inner_sample.xml': 'inner deck of a RAVEN-runs-RAVEN test',
}

def _decks():
  out = []
  for path in sorted(glob.glob(os.path.join(ROOT, 'tests', 'framework', '**', '*.xml'), recursive=True)):
    if '/gold/' in path:
      continue
    with open(path, encoding='utf-8', errors='replace') as handle:
      text = handle.read()
    if '<Simulation' in text[:3000]:
      out.append((path, text))
  return out

@pytest.fixture(scope='module')
def index():
  return schemaIndex.SchemaIndex(schemaIndex.loadSchema())

def test_no_false_errors_on_regression_decks(index):
  schemaIndex.loadAllPlugins()
  unexpected = []
  for path, text in _decks():
    doc = Document(text)
    if doc.root is None or doc.root.tag != 'Simulation':
      continue
    folder = os.path.dirname(path)
    inner = crossRefs.outerDeckFor(path)
    problems = [validation.Problem(r, validation.WARNING if inner else validation.ERROR, m) for r, m in expandExternalXML(doc, folder)]
    problems += validation.validate(doc, index)
    links = crossRefs.Links(doc)
    problems += crossRefs.check(doc, links) + crossRefs.checkSteps(doc, links) + crossRefs.checkPaths(doc, links, folder, inner=inner)
    errors = [p for p in problems if p.severity == validation.ERROR]
    rel = os.path.relpath(path, os.path.join(ROOT, 'tests', 'framework'))
    if errors and rel not in EXPECTED_ERRORS:
      unexpected.append('%s:%d %s' % (rel, errors[0].range.start[0] + 1, errors[0].message[:150]))
  assert not unexpected, 'errors on decks RAVEN accepts:\n' + '\n'.join(unexpected)

def test_every_tests_spec_parses(index):
  problems = []
  count = 0
  for path in glob.glob(os.path.join(ROOT, 'tests', '**', 'tests'), recursive=True):
    if not os.path.isfile(path):
      continue
    with open(path, encoding='utf-8', errors='replace') as handle:
      spec = TestsSpec(handle.read(), path)
    count += len(spec.tests())
    for p in spec.problems():
      if p.severity == validation.ERROR and 'stackingRegressor_plotting.xml.xml' not in p.message:
        problems.append('%s:%d %s' % (os.path.relpath(path, ROOT), p.range.start[0] + 1, p.message[:150]))
  assert count > 500
  assert not problems, '\n'.join(problems)
