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
  Tests for scripts/conversionScripts/toMultiObjectiveGA.py, which upgrades genetic-algorithm inputs
  written before the GA refactor: multi-objective <GeneticAlgorithm> becomes
  <MultiObjectiveGeneticAlgorithm type="NSGA-II">, only the changed tags are edited (formatting and
  comments are kept byte for byte), and settings NSGA-II rejects or ignores are reported.

  The conversion code lives in ravenframework/utils/gaInputConversion.py; the script is a thin wrapper.
  Most tests go through the script (so it keeps working); the convertInputFile tests use the module
  directly, as RAVEN's convertOldInputs option does.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import sys
import xml.etree.ElementTree as ET

import pytest

RAVEN = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4))
sys.path.insert(0, os.path.join(RAVEN, 'scripts', 'conversionScripts'))
import toMultiObjectiveGA as converter
sys.path.insert(0, os.path.join(RAVEN, 'ravenframework', 'utils'))
import gaInputConversion

OLD_MULTI = """<?xml version="1.0" ?>
<Simulation verbosity="debug">
  <Optimizers>
    <!-- a comment with <angle> & ampersand characters -->
    <GeneticAlgorithm name='GAopt'>
      <objective>MaxEFPD, FuelCycleCost</objective>

      <ImplicitConstraint class='Functions' type='External'>impConstr1</ImplicitConstraint>
      <GAparams>
        <parentSelection>rouletteWheel</parentSelection>
        <fitness type="feasibleFirst">
          <b>0.0025</b>
        </fitness>
        <survivorSelection>fitnessBased</survivorSelection>
      </GAparams>
    </GeneticAlgorithm>
    <GeneticAlgorithm name="single">
      <objective>ans</objective>
      <GAparams>
        <fitness type="invLinear"/>
      </GAparams>
    </GeneticAlgorithm>
  </Optimizers>
  <Steps>
    <MultiRun name="opt">
      <Optimizer      class="Optimizers"  type="GeneticAlgorithm" >GAopt</Optimizer>
    </MultiRun>
    <MultiRun name="other">
      <Optimizer class="Optimizers" type="GeneticAlgorithm">single</Optimizer>
    </MultiRun>
  </Steps>
</Simulation>
"""


def _lineDiff(a, b):
  """
    Lines that differ between two texts.
    @ In, a, str, first text
    @ In, b, str, second text
    @ Out, diff, list, (old, new) line pairs
  """
  la, lb = a.splitlines(), b.splitlines()
  assert len(la) == len(lb), 'the conversion must not add or remove lines'
  return [(x, y) for x, y in zip(la, lb) if x != y]


def testMultiObjectiveConvertedAndStepReferenceUpdated():
  newText, names, _ = converter.convertText(OLD_MULTI)
  assert names == ['GAopt']
  root = ET.fromstring(newText)
  opt = root.find('Optimizers/MultiObjectiveGeneticAlgorithm')
  assert opt.attrib == {'name': 'GAopt', 'type': 'NSGA-II'}
  refs = {ref.text.strip(): ref.attrib['type'] for ref in root.iter('Optimizer')}
  assert refs == {'GAopt': 'MultiObjectiveGeneticAlgorithm', 'single': 'GeneticAlgorithm'}


def testOnlyChangedTagsAreEdited():
  """Comments, quote style, blank lines and indentation are preserved; exactly three lines change."""
  newText, _, _ = converter.convertText(OLD_MULTI)
  diff = _lineDiff(OLD_MULTI, newText)
  assert diff == [
    ("    <GeneticAlgorithm name='GAopt'>", "    <MultiObjectiveGeneticAlgorithm name='GAopt' type=\"NSGA-II\">"),
    ('    </GeneticAlgorithm>', '    </MultiObjectiveGeneticAlgorithm>'),
    ('      <Optimizer      class="Optimizers"  type="GeneticAlgorithm" >GAopt</Optimizer>',
     '      <Optimizer      class="Optimizers"  type="MultiObjectiveGeneticAlgorithm" >GAopt</Optimizer>'),
  ]


def testSingleObjectiveUntouched():
  text = OLD_MULTI.replace('MaxEFPD, FuelCycleCost', 'MaxEFPD')
  newText, names, _ = converter.convertText(text)
  assert names == [] and newText == text


def testReviewNotes():
  """Settings that NSGA-II rejects, and a fitness that no longer drives selection, are reported."""
  _, _, notes = converter.convertText(OLD_MULTI)
  joined = '\n'.join(notes)
  assert 'rouletteWheel' in joined and 'tournamentSelection' in joined
  assert 'fitnessBased' in joined and 'rankNcrowdingBased' in joined
  assert 'feasibleFirstPenalty' in joined


def testSingleObjectiveWithoutFitnessReported():
  text = OLD_MULTI.replace('        <fitness type="invLinear"/>\n', '')
  _, _, notes = converter.convertText(text)
  assert any('single' in note and 'no <fitness>' in note for note in notes)


def testExistingTypeAttributeKept():
  text = OLD_MULTI.replace("<GeneticAlgorithm name='GAopt'>", "<GeneticAlgorithm name='GAopt' type='NSGA-II'>")
  newText, _, _ = converter.convertText(text)
  assert newText.count('NSGA-II') == 1


# OLD_MULTI with settings NSGA-II accepts, so converting it leaves nothing to edit by hand
CLEAN_MULTI = (OLD_MULTI.replace('rouletteWheel', 'tournamentSelection')
                        .replace('fitnessBased', 'rankNcrowdingBased')
                        .replace('        <fitness type="feasibleFirst">\n          <b>0.0025</b>\n        </fitness>\n', ''))


def testCommandLineWritesBackupAndCheckWritesNothing(tmp_path):
  deck = tmp_path / 'deck.xml'
  deck.write_text(CLEAN_MULTI)
  assert converter.main(['toMultiObjectiveGA.py', '--check', str(deck)]) == 0
  assert deck.read_text() == CLEAN_MULTI and not (tmp_path / 'deck.xml.bak').exists()
  assert converter.main(['toMultiObjectiveGA.py', str(deck)]) == 0
  assert (tmp_path / 'deck.xml.bak').read_text() == CLEAN_MULTI
  assert '<MultiObjectiveGeneticAlgorithm' in deck.read_text()
  # running again is a no-op
  converted = deck.read_text()
  assert converter.main(['toMultiObjectiveGA.py', str(deck)]) == 0
  assert deck.read_text() == converted


def testFileNeedingReviewCountsAsFailure(tmp_path, capsys):
  """A deck that still needs a hand edit is not reported as 'ok', and the exit code says so."""
  deck = tmp_path / 'deck.xml'
  deck.write_text(OLD_MULTI.replace('MaxEFPD, FuelCycleCost', 'MaxEFPD').replace('        <fitness type="invLinear"/>\n', ''))
  assert converter.main(['toMultiObjectiveGA.py', str(deck)]) == 1
  out = capsys.readouterr().out
  assert 'needs manual edit' in out and 'ok     ' not in out and 'user manual' in out


def testCommentedTagIsIgnored():
  """A tag inside an XML comment is neither converted nor allowed to break the result."""
  comment = "    <!-- old: <GeneticAlgorithm name='GAopt'> </GeneticAlgorithm> -->"
  text = OLD_MULTI.replace("    <!-- a comment with <angle> & ampersand characters -->", comment)
  newText, names, _ = converter.convertText(text)
  assert names == ['GAopt']
  ET.fromstring(newText)
  assert comment in newText


def testDefaultPenaltyChangeReported():
  """A constrained penalty fitness without <b> is flagged, single- or multi-objective; with <b> it is not."""
  multi = OLD_MULTI.replace('          <b>0.0025</b>\n', '')
  _, _, notes = converter.convertText(multi)
  assert any('GAopt' in note and '<b>1.0</b>' in note for note in notes)
  _, _, notes = converter.convertText(OLD_MULTI)
  assert not any('<b>1.0</b>' in note for note in notes)
  single = OLD_MULTI.replace('MaxEFPD, FuelCycleCost', 'MaxEFPD').replace('          <b>0.0025</b>\n', '')
  _, _, notes = converter.convertText(single)
  assert any('GAopt' in note and '<b>1.0</b>' in note for note in notes)


def testLineEndingsAndUtf8Kept(tmp_path):
  """CRLF line endings and UTF-8 text survive the rewrite, and the .bak is a byte-for-byte copy."""
  original = CLEAN_MULTI.replace('a comment with', 'a comment (été) with').replace('\n', '\r\n').encode('utf-8')
  deck = tmp_path / 'deck.xml'
  deck.write_bytes(original)
  assert converter.main(['toMultiObjectiveGA.py', str(deck)]) == 0
  assert (tmp_path / 'deck.xml.bak').read_bytes() == original
  converted = deck.read_bytes()
  assert b'\r\n' in converted and b'\n' not in converted.replace(b'\r\n', b'')
  assert 'été'.encode('utf-8') in converted


def testUnparseableFileReportedNotRaised(tmp_path):
  deck = tmp_path / 'bad.xml'
  deck.write_text('<Simulation><Optimizers>')
  assert converter.main(['toMultiObjectiveGA.py', str(deck)]) == 1


def testRealMultiObjectiveDeckRoundTrip():
  """A real NSGA-II regression deck, written back in the pre-refactor form, converts to the deck itself."""
  deck = os.path.join(RAVEN, 'tests', 'framework', 'Optimizers', 'GeneticAlgorithms', 'continuous',
                      'unconstrained', 'MultiObjectiveBeale-Bealeflipped.xml')
  current = open(deck).read()
  assert '<MultiObjectiveGeneticAlgorithm' in current
  # rebuild the old form: plain <GeneticAlgorithm>, no type attribute, old <Steps> reference
  old = (current.replace('<MultiObjectiveGeneticAlgorithm', '<GeneticAlgorithm')
                .replace('</MultiObjectiveGeneticAlgorithm>', '</GeneticAlgorithm>')
                .replace('type="MultiObjectiveGeneticAlgorithm"', 'type="GeneticAlgorithm"'))
  old = old.replace(' type="NSGA-II"', '', 1)
  newText, names, _ = converter.convertText(old)
  assert names and newText == current


def testScriptUsesThePackageModule():
  """The script and RAVEN's convertOldInputs option run the same conversion code."""
  assert converter.convertText is gaInputConversion.convertText
  assert converter.main is gaInputConversion.main


def testConvertedFileName():
  assert gaInputConversion.convertedFileName('/a/b/deck.xml') == '/a/b/deck.converted.xml'
  assert gaInputConversion.convertedFileName('/a/b/deck.XML') == '/a/b/deck.converted.xml'
  assert gaInputConversion.convertedFileName('/a/b/deck') == '/a/b/deck.converted.xml'


def testConvertInputFileLeavesInputUnchangedAndWritesCopy(tmp_path):
  """convertOldInputs: the input file keeps its bytes; the converted copy sits next to it."""
  deck = tmp_path / 'deck.xml'
  deck.write_bytes(OLD_MULTI.encode('utf-8'))
  runName, converted, notes = gaInputConversion.convertInputFile(str(deck))
  assert deck.read_bytes() == OLD_MULTI.encode('utf-8')
  assert runName == str(tmp_path / 'deck.converted.xml')
  assert converted == ['GAopt']
  assert notes  # the same review notes as the script (rouletteWheel, fitnessBased, fitness)
  expected, _, _ = gaInputConversion.convertText(OLD_MULTI)
  assert open(runName, encoding='utf-8', newline='').read() == expected
  assert not (tmp_path / 'deck.xml.bak').exists()  # unlike the script, no in-place edit, so no .bak


def testConvertInputFileWithNothingToConvertRunsTheInput(tmp_path):
  """A current input is run as it is, and no copy is written."""
  deck = tmp_path / 'current.xml'
  current = OLD_MULTI.replace("<GeneticAlgorithm name='GAopt'>", "<MultiObjectiveGeneticAlgorithm name='GAopt' type=\"NSGA-II\">", 1) \
                     .replace('</GeneticAlgorithm>\n    <GeneticAlgorithm name="single">',
                              '</MultiObjectiveGeneticAlgorithm>\n    <GeneticAlgorithm name="single">', 1) \
                     .replace('type="GeneticAlgorithm" >GAopt', 'type="MultiObjectiveGeneticAlgorithm" >GAopt', 1)
  deck.write_text(current)
  runName, converted, _ = gaInputConversion.convertInputFile(str(deck))
  assert runName == str(deck) and converted == []
  assert not (tmp_path / 'current.converted.xml').exists()


if __name__ == '__main__':
  sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
