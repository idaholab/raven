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
  Statistical tests comparing a historical and a synthetic time series (e.g. an ARMA ROM's output),
  used by StatsTestMetric. Each test returns p-values: a small p-value is evidence that the two
  series differ. A series can be compared whole, split into consecutive segments, split by stride
  ("interval": every k-th value), or reduced to the sums of its segments.

  Created on 2021 September 12

  @author: Robert Flanagan
"""
import numpy as np
from scipy import stats

def buildSegments(array, segLength):
  """
    Groups an array into consecutive segments of length segLength. If the length is not a multiple of
    segLength, a last segment covering the final segLength values is added; it overlaps the segment
    before it, so every value is used and every segment has the same length.
    @ In, array, np.ndarray, 1-D data
    @ In, segLength, int, length of each segment (>= 1)
    @ Out, segments, np.ndarray, 2-D array of shape (number of segments, segLength)
  """
  array = np.asarray(array, dtype=float).ravel()
  nSegments = len(array) // segLength
  if nSegments == 0:
    raise ValueError(f'a series of length {len(array)} has no segment of length {segLength}')
  segments = array[:nSegments * segLength].reshape(nSegments, segLength)
  if len(array) % segLength:
    segments = np.vstack([segments, array[-segLength:]])
  return segments

def buildIntervalSegs(array, interval):
  """
    Groups an array by stride: segment i holds array[i], array[i + interval], array[i + 2 interval], ...
    (for example interval 24 on hourly data compares each hour of the day across days). Every value is
    used: if the last cycle is incomplete, the offsets it reaches get one more value than the others.
    @ In, array, np.ndarray, 1-D data
    @ In, interval, int, the stride (>= 1)
    @ Out, segments, list(np.ndarray), one 1-D array per offset 0 .. interval-1
  """
  array = np.asarray(array, dtype=float).ravel()
  if len(array) < interval:
    raise ValueError(f'a series of length {len(array)} has no complete interval of {interval}')
  return [array[i::interval] for i in range(interval)]

def sumSegments(segments):
  """
    Sums each segment.
    @ In, segments, np.ndarray, 2-D array, one segment per row
    @ Out, sums, np.ndarray, 1-D array, one sum per segment
  """
  return np.asarray(segments, dtype=float).sum(axis=1)

def fTestPValue(sample1, sample2, **options):
  """
    One-way ANOVA F-test of equal means.
    @ In, sample1, np.ndarray, 1-D historical sample
    @ In, sample2, np.ndarray, 1-D synthetic sample
    @ In, options, dict, optional, not used (accepted so all tests share one call)
    @ Out, pValue, float, p-value
  """
  return float(stats.f_oneway(sample1, sample2).pvalue)

def ksTestPValue(sample1, sample2, **options):
  """
    Two-sample Kolmogorov-Smirnov test of equal distributions.
    @ In, sample1, np.ndarray, 1-D historical sample
    @ In, sample2, np.ndarray, 1-D synthetic sample
    @ In, options, dict, optional, not used (accepted so all tests share one call)
    @ Out, pValue, float, p-value
  """
  return float(stats.ks_2samp(sample1, sample2).pvalue)

def chiSquareTestPValue(sample1, sample2, bins=10, **options):
  """
    Two-sample chi-square test of homogeneity: are the two samples drawn from the same distribution?
    The values are continuous, so both samples are binned on shared, equal-width bin edges and the
    2 x bins table of counts is tested (scipy.stats.chi2_contingency); empty bins in both are dropped.
    @ In, sample1, np.ndarray, 1-D historical sample
    @ In, sample2, np.ndarray, 1-D synthetic sample
    @ In, bins, int, optional, number of bins (>= 2)
    @ In, options, dict, optional, not used
    @ Out, pValue, float, p-value
  """
  sample1 = np.asarray(sample1, dtype=float).ravel()
  sample2 = np.asarray(sample2, dtype=float).ravel()
  edges = np.histogram_bin_edges(np.concatenate([sample1, sample2]), bins=bins)
  counts = np.vstack([np.histogram(sample1, edges)[0], np.histogram(sample2, edges)[0]])
  counts = counts[:, counts.sum(axis=0) > 0]
  if counts.shape[1] < 2:
    return 1.0   # all values in one bin: the two samples cannot be told apart
  return float(stats.chi2_contingency(counts).pvalue)

TESTS = {'fTest': fTestPValue, 'ksTest': ksTestPValue, 'chiSquare': chiSquareTestPValue}

def compareFull(series1, series2, test, length=None, **options):
  """
    Compares two whole series.
    @ In, series1, np.ndarray, 1-D historical series
    @ In, series2, np.ndarray, 1-D synthetic series
    @ In, test, str, one of TESTS
    @ In, length, int, optional, not used
    @ In, options, dict, optional, passed to the test (e.g. bins for chiSquare)
    @ Out, pValues, np.ndarray, one p-value
  """
  return np.array([TESTS[test](np.ravel(series1), np.ravel(series2), **options)])

def compareSegments(series1, series2, test, length, **options):
  """
    Compares two series segment by segment (consecutive segments of the given length).
    @ In, series1, np.ndarray, 1-D historical series
    @ In, series2, np.ndarray, 1-D synthetic series
    @ In, test, str, one of TESTS
    @ In, length, int, segment length
    @ In, options, dict, optional, passed to the test (e.g. bins for chiSquare)
    @ Out, pValues, np.ndarray, one p-value per segment
  """
  seg1, seg2 = buildSegments(series1, length), buildSegments(series2, length)
  _checkSameShape(seg1, seg2)
  return np.array([TESTS[test](a, b, **options) for a, b in zip(seg1, seg2)])

def compareIntervals(series1, series2, test, length, **options):
  """
    Compares two series stride by stride (see buildIntervalSegs).
    @ In, series1, np.ndarray, 1-D historical series
    @ In, series2, np.ndarray, 1-D synthetic series
    @ In, test, str, one of TESTS
    @ In, length, int, the stride
    @ In, options, dict, optional, passed to the test (e.g. bins for chiSquare)
    @ Out, pValues, np.ndarray, one p-value per stride offset
  """
  seg1, seg2 = buildIntervalSegs(series1, length), buildIntervalSegs(series2, length)
  _checkSameShape(np.asarray([len(s) for s in seg1]), np.asarray([len(s) for s in seg2]))
  return np.array([TESTS[test](a, b, **options) for a, b in zip(seg1, seg2)])

def compareSegmentSums(series1, series2, test, length, **options):
  """
    Compares the sums of consecutive segments of two series (e.g. daily totals of hourly data).
    @ In, series1, np.ndarray, 1-D historical series
    @ In, series2, np.ndarray, 1-D synthetic series
    @ In, test, str, one of TESTS
    @ In, length, int, segment length
    @ In, options, dict, optional, passed to the test (e.g. bins for chiSquare)
    @ Out, pValues, np.ndarray, one p-value
  """
  seg1, seg2 = buildSegments(series1, length), buildSegments(series2, length)
  _checkSameShape(seg1, seg2)
  return np.array([TESTS[test](sumSegments(seg1), sumSegments(seg2), **options)])

COMPARISONS = {'full': compareFull, 'segment': compareSegments, 'interval': compareIntervals,
               'segmentSum': compareSegmentSums}

def _checkSameShape(seg1, seg2):
  """
    Both series must give the same segments to be compared pairwise.
    @ In, seg1, np.ndarray, segments of the historical series
    @ In, seg2, np.ndarray, segments of the synthetic series
    @ Out, None
  """
  if seg1.shape != seg2.shape:
    raise ValueError(f'the two series give different segments ({seg1.shape} and {seg2.shape}); '
                     'compare series of the same length')
