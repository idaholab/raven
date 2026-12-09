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
  StatsTestMetric and StatsTestsUtils: the comparisons against scipy on known data, and the metric's
  input handling.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import builtins
import os
import sys

import numpy as np
import pytest
from scipy import stats

builtins.profile = lambda f: f
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4)))
from ravenframework.Metrics.metrics import StatsTestsUtils as sU    # noqa: E402
from ravenframework.Metrics.metrics.Factory import factory          # noqa: E402

RNG = np.random.default_rng(7)
HIST = RNG.normal(10.0, 1.0, 96).clip(0)
SAME = HIST.copy()
SHIFTED = HIST + 3.0

def test_segmenting_uses_every_value():
  """
    buildSegments keeps every segment the same length and uses every value: when the length is not a
    multiple, a last segment covering the final values overlaps the one before it (it used to add an empty
    or short one). buildIntervalSegs keeps every value: offsets the incomplete last cycle reaches get one more.
    @ In, None
    @ Out, None
  """
  seg = sU.buildSegments(np.arange(10), 3)
  assert seg.tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [7, 8, 9]]
  assert sU.buildSegments(np.arange(9), 3).tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]   # exact fit: no overlap
  assert [s.tolist() for s in sU.buildIntervalSegs(np.arange(7), 3)] == [[0, 3, 6], [1, 4], [2, 5]]
  assert sorted(np.concatenate(sU.buildIntervalSegs(np.arange(7), 3)).tolist()) == list(range(7))
  assert sU.sumSegments(seg).tolist() == [3, 12, 21, 24]
  with pytest.raises(ValueError):
    sU.buildSegments(np.arange(2), 3)

@pytest.mark.parametrize('test, scipyTest', [('fTest', stats.f_oneway), ('ksTest', stats.ks_2samp)])
def test_full_comparison_matches_scipy(test, scipyTest):
  """
    The full comparison is scipy's test on the whole series.
    @ In, test, str, test name
    @ In, scipyTest, callable, the scipy test
    @ Out, None
  """
  assert sU.compareFull(HIST, SHIFTED, test)[0] == pytest.approx(scipyTest(HIST, SHIFTED).pvalue)

def test_segment_and_interval_give_one_p_value_each():
  """
    Segment comparisons return one p-value per segment, interval comparisons one per offset, and each
    equals scipy's test on that pair of segments (the original append(i, result) raised TypeError).
    @ In, None
    @ Out, None
  """
  p = sU.compareSegments(HIST, SHIFTED, 'ksTest', 24)
  assert p.shape == (4,)
  for i in range(4):
    assert p[i] == pytest.approx(stats.ks_2samp(HIST[24 * i:24 * (i + 1)], SHIFTED[24 * i:24 * (i + 1)]).pvalue)
  q = sU.compareIntervals(HIST, SHIFTED, 'fTest', 24)
  assert q.shape == (24,)
  assert q[5] == pytest.approx(stats.f_oneway(HIST[5::24], SHIFTED[5::24]).pvalue)
  s = sU.compareSegmentSums(HIST, SHIFTED, 'ksTest', 24)
  assert s[0] == pytest.approx(stats.ks_2samp(HIST.reshape(4, 24).sum(1), SHIFTED.reshape(4, 24).sum(1)).pvalue)

def test_tests_tell_identical_from_shifted_series():
  """
    Each test gives a large p-value for identical series and a tiny one for a series shifted by 3 sigma.
    @ In, None
    @ Out, None
  """
  for test in ('fTest', 'ksTest', 'chiSquare'):
    assert sU.compareFull(HIST, SAME, test)[0] > 0.9, test
    assert sU.compareFull(HIST, SHIFTED, test)[0] < 1e-3, test

def test_chi_square_is_a_homogeneity_test_on_shared_bins():
  """
    chiSquare bins both series on shared edges and tests the table of counts: identical samples give
    p = 1, a sample shifted by 3 sigma is rejected, negative values are fine, and the p-value equals
    scipy's chi2_contingency on the same table (the original chisquare call needed equal totals).
    @ In, None
    @ Out, None
  """
  assert sU.chiSquareTestPValue(HIST, SAME) == pytest.approx(1.0)
  assert sU.chiSquareTestPValue(HIST, SHIFTED) < 1e-3
  assert sU.chiSquareTestPValue(HIST - 20.0, SHIFTED - 20.0) == pytest.approx(sU.chiSquareTestPValue(HIST, SHIFTED))
  edges = np.histogram_bin_edges(np.concatenate([HIST, SHIFTED]), bins=10)
  table = np.vstack([np.histogram(HIST, edges)[0], np.histogram(SHIFTED, edges)[0]])
  table = table[:, table.sum(axis=0) > 0]
  assert sU.chiSquareTestPValue(HIST, SHIFTED) == pytest.approx(stats.chi2_contingency(table).pvalue)

def test_metric_is_registered_and_reads_its_input():
  """
    The metric is in the factory, reads metricType and segmentLength, and runs on (realizations, time) data.
    @ In, None
    @ Out, None
  """
  assert 'StatsTestMetric' in factory.knownTypes()
  metric = factory.returnInstance('StatsTestMetric')
  metric.name = 'm'
  spec = metric.getInputSpecification()()
  import xml.etree.ElementTree as ET
  spec.parseNode(ET.fromstring('<StatsTestMetric name="m"><metricType>segment|ksTest</metricType>'
                               '<segmentLength>24</segmentLength></StatsTestMetric>'))
  metric.handleInput(spec)
  assert (metric.comparison, metric.test, metric.segmentLength) == ('segment', 'ksTest', 24)
  assert metric.isDynamic()
  assert metric.bins == 10                                          # default
  out = metric.run(np.vstack([HIST, HIST]), np.vstack([SHIFTED, SAME]))
  # one p-value per realization: the Bonferroni-adjusted smallest over the 4 segments
  assert out.shape == (2,)
  assert out[0] == pytest.approx(min(1.0, 4 * sU.compareSegments(HIST, SHIFTED, 'ksTest', 24).min()))
  assert out[0] < 0.05 and out[1] > 0.9

def test_bins_input_reaches_the_chi_square_test():
  """
    <bins> sets the chi-square histogram; it is read, passed through, and validated.
    @ In, None
    @ Out, None
  """
  import xml.etree.ElementTree as ET
  def build(xml):
    metric = factory.returnInstance('StatsTestMetric')
    metric.name = 'm'
    spec = metric.getInputSpecification()()
    spec.parseNode(ET.fromstring(xml))
    metric.handleInput(spec)
    return metric
  metric = build('<StatsTestMetric name="m"><metricType>full|chiSquare</metricType><bins>5</bins></StatsTestMetric>')
  assert metric.bins == 5
  assert metric.run(HIST, SHIFTED)[0] == pytest.approx(sU.chiSquareTestPValue(HIST, SHIFTED, bins=5))
  near = HIST + 0.3                     # a small shift, so the p-values are not all ~0 and the bin count shows
  assert sU.chiSquareTestPValue(HIST, near, bins=5) != pytest.approx(sU.chiSquareTestPValue(HIST, near, bins=20), abs=1e-6)
  with pytest.raises(Exception):
    build('<StatsTestMetric name="m"><metricType>full|chiSquare</metricType><bins>1</bins></StatsTestMetric>')

def test_combined_p_value_is_bonferroni_adjusted():
  """
    The raw smallest of k p-values gets small by chance as k grows; min(1, k * min p) does not.
    On 24 segments of two series from the same distribution, the raw minimum is below 0.05 far more often
    than 5 % of the time, the adjusted one is not.
    @ In, None
    @ Out, None
  """
  from ravenframework.Metrics.metrics.StatsTestMetric import StatsTestMetric
  assert StatsTestMetric._combine(np.array([0.2, 0.01, 0.5])) == pytest.approx(0.03)
  assert StatsTestMetric._combine(np.array([0.6])) == pytest.approx(0.6)
  assert StatsTestMetric._combine(np.array([0.5, 0.4])) == pytest.approx(0.8)
  assert StatsTestMetric._combine(np.array([0.9, 0.9])) == 1.0
  rng = np.random.default_rng(3)
  raw = adjusted = 0
  for _ in range(400):
    p = sU.compareSegments(rng.normal(size=96), rng.normal(size=96), 'ksTest', 12)
    raw += p.min() < 0.05
    adjusted += StatsTestMetric._combine(p) < 0.05
  assert raw / 400 > 0.15
  assert adjusted / 400 <= 0.06
