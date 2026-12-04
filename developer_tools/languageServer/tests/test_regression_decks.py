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
  'test_adaptive_det.xml': 'not run by any test; obsolete DET syntax (Distribution name, maxSimulationTime)',
  'test_dataObjects_conversion.xml': 'not run by any test; undefined model and missing module',
  'PostProcessors/Metrics/test_stats_metric.xml': 'not run by any test; references Metrics full/seg/sum_seg that it never defines',
  # RAVEN itself rejects these ("SupervisedLearning module does not recognize type SciKitLearn"); the tests only run
  # where a RAVEN-%METHOD% executable exists (required_executable), so CI never notices
  'Samplers/DynamicEventTrees/test_adaptive_det_simple.xml': 'obsolete DET syntax (and ROM subType "SciKitLearn" until #2651); test gated by required_executable',
  'Samplers/DynamicEventTrees/test_adaptive_hybrid_det.xml': 'obsolete DET syntax (and ROM subType "SciKitLearn" until #2651); test gated by required_executable',
  'CodeInterfaceTests/MAAP5/test_maap5_code_interface_adaptive_det.xml': 'ROM subType "SciKitLearn" no longer exists; MAAP5 executable required',
  'CodeInterfaceTests/MAAP5/test_maap5_code_interface_adaptive_hybrid_det.xml': 'ROM subType "SciKitLearn" no longer exists; MAAP5 executable required',
  'user_guide/ReducedOrderModeling/reducedOrderModeling.xml': 'heavy test; subType "GaussianProcess" is not a RAVEN ROM',
  'CodeInterfaceTests/RAVEN/ROM/test_rom_trainer.xml': 'inner deck of a RAVEN-runs-RAVEN test; resolved in the run folder',
}

# tests spec (relative to the RAVEN root) and a text in its expected error message
EXPECTED_SPEC_ERRORS = [
  ('tests/framework/ROM/SKLearn/tests', 'stackingRegressor_plotting.xml.xml'),   # input file misnamed (.xml.xml)
]

def _decks():
  """
    Every RAVEN deck under tests/framework (gold files excluded).
    @ In, None
    @ Out, decks, list((str, str)), (path, text) of each deck
  """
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
  """
    The schema index, built once for the module.
    @ In, None
    @ Out, index, SchemaIndex
  """
  return schemaIndex.SchemaIndex(schemaIndex.loadSchema())

def test_no_false_errors_on_regression_decks(index):
  """
    No deck RAVEN accepts shows an error, and every deck listed in EXPECTED_ERRORS still does (so a fixed
    deck leaves the list and is checked again).
    @ In, index, SchemaIndex, fixture
    @ Out, None
  """
  schemaIndex.loadAllPlugins()
  unexpected, fixed, seen = [], [], set()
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
    elif not errors and rel in EXPECTED_ERRORS:
      # the deck was fixed: drop it from the list, so the server checks it again from now on
      fixed.append(rel)
    seen.add(rel)
  fixed += [rel for rel in EXPECTED_ERRORS if rel not in seen]   # deleted decks
  assert not unexpected, 'errors on decks RAVEN accepts:\n' + '\n'.join(unexpected)
  assert not fixed, 'these decks now read without errors; remove them from EXPECTED_ERRORS:\n' + '\n'.join(fixed)

def test_every_tests_spec_parses(index):
  """
    Every rook tests spec parses without errors, except the listed ones, which must still have them.
    @ In, index, SchemaIndex, fixture
    @ Out, None
  """
  problems, matched = [], set()
  count = 0
  for path in glob.glob(os.path.join(ROOT, 'tests', '**', 'tests'), recursive=True):
    if not os.path.isfile(path):
      continue
    with open(path, encoding='utf-8', errors='replace') as handle:
      spec = TestsSpec(handle.read(), path)
    count += len(spec.tests())
    for p in spec.problems():
      if p.severity == validation.ERROR:
        rel = os.path.relpath(path, ROOT)
        if any(rel == r and needle in p.message for r, needle in EXPECTED_SPEC_ERRORS):
          matched.add((rel, next(n for r, n in EXPECTED_SPEC_ERRORS if r == rel and n in p.message)))
        else:
          problems.append('%s:%d %s' % (rel, p.range.start[0] + 1, p.message[:150]))
  assert count > 500
  assert not problems, '\n'.join(problems)
  stale = [r for r in EXPECTED_SPEC_ERRORS if r not in matched]
  assert not stale, 'these tests specs no longer have the expected error; remove them from EXPECTED_SPEC_ERRORS:\n' + \
    '\n'.join('%s (%s)' % r for r in stale)
