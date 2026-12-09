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
  Statistical tests that judge how well a synthetic time series (e.g. an ARMA ROM's output) matches a
  historical one (issue #1861, from Colorado School of Mines work).

  Created on 2021 September 12

  @author: Robert Flanagan
"""
#External Modules------------------------------------------------------------------------------------
import numpy as np
#External Modules End--------------------------------------------------------------------------------

#Internal Modules------------------------------------------------------------------------------------
from .MetricInterface import MetricInterface
from . import StatsTestsUtils
from ...utils import InputData, InputTypes
#Internal Modules End--------------------------------------------------------------------------------

class StatsTestMetric(MetricInterface):
  """
    Compares a historical and a synthetic time series with a statistical test (F-test, chi-square or
    Kolmogorov-Smirnov) and returns the test's p-value. The series are compared whole, segment by
    segment, by stride ("interval"), or through the sums of their segments; for segments and strides the
    smallest p-value over the segments is returned.
  """
  comparisons = tuple(StatsTestsUtils.COMPARISONS)
  tests = tuple(StatsTestsUtils.TESTS)

  @classmethod
  def getInputSpecification(cls):
    """
      Method to get a reference to a class that specifies the input data for class cls.
      @ In, cls, the class for which we are retrieving the specification
      @ Out, inputSpecification, InputData.ParameterInput, class to use for specifying input of cls.
    """
    inputSpecification = super().getInputSpecification()
    inputSpecification.addSub(InputData.parameterInputFactory('metricType', contentType=InputTypes.StringType,
        descr=r"""the comparison and the test, as \xmlString{comparison|test}. The comparison is
        \xmlString{full} (the whole series), \xmlString{segment} (consecutive segments of
        \xmlNode{segmentLength} values), \xmlString{interval} (every \xmlNode{segmentLength}-th value,
        one sample per offset; e.g. 24 on hourly data compares each hour of the day) or
        \xmlString{segmentSum} (the sums of consecutive segments). For \xmlString{segment} and
        \xmlString{interval} the metric is the smallest p-value over the segments. The test is
        \xmlString{fTest} (one-way ANOVA, equal means), \xmlString{ksTest} (two-sample
        Kolmogorov-Smirnov, equal distributions) or \xmlString{chiSquare} (two-sample homogeneity on
        a shared 10-bin histogram, equal distributions)."""),
        quantity=InputData.Quantity.one)
    inputSpecification.addSub(InputData.parameterInputFactory('segmentLength', contentType=InputTypes.IntegerType,
        descr=r"""the number of values in each segment, or the stride for \xmlString{interval}.
        Required for every comparison except \xmlString{full}."""), quantity=InputData.Quantity.zero_to_one)
    inputSpecification.addSub(InputData.parameterInputFactory('bins', contentType=InputTypes.IntegerType,
        descr=r"""the number of histogram bins for \xmlString{chiSquare} (at least 2); not used by the other
        tests.""", default=10), quantity=InputData.Quantity.zero_to_one)
    return inputSpecification

  def __init__(self):
    """
      Constructor
      @ In, None
      @ Out, None
    """
    super().__init__()
    # each realization is a whole time series, compared along time
    self._dynamicHandling = True
    self.comparison = None
    self.test = None
    self.segmentLength = None
    self.bins = 10

  def handleInput(self, paramInput):
    """
      Method that reads the portion of the xml input that belongs to this specialized class
      and initialize internal parameters
      @ In, paramInput, InputData.parameterInput, input specs
      @ Out, None
    """
    for child in paramInput.subparts:
      if child.getName() == 'metricType':
        parts = [part.strip() for part in child.value.split('|')]
        if len(parts) != 2 or parts[0] not in self.comparisons or parts[1] not in self.tests:
          self.raiseAnError(IOError, f'Metric "{self.name}": metricType "{child.value}" is not valid; use comparison|test '
                            f'with comparison in {list(self.comparisons)} and test in {list(self.tests)}')
        self.comparison, self.test = parts
      elif child.getName() == 'segmentLength':
        self.segmentLength = child.value
      elif child.getName() == 'bins':
        self.bins = child.value
    if self.bins < 2:
      self.raiseAnError(IOError, f'Metric "{self.name}": <bins> must be at least 2')
    if self.comparison != 'full':
      if self.segmentLength is None or self.segmentLength < 1:
        self.raiseAnError(IOError, f'Metric "{self.name}": comparison "{self.comparison}" needs <segmentLength> >= 1')

  def run(self, x, y, weights=None, axis=0, **kwargs):
    """
      Compares each historical series in x with the synthetic series in the same row of y, and returns one
      p-value per realization: the test's p-value, or for segment and interval comparisons the
      Bonferroni-adjusted smallest p-value over the k segments, min(1, k * min p). The series match only if
      every segment does; the adjustment keeps that a valid p-value (the raw minimum gets small by chance as
      k grows).
      @ In, x, np.ndarray, historical data, shape (number of realizations, number of time steps), or 1-D
      @ In, y, np.ndarray, synthetic data, same shape as x
      @ In, weights, np.ndarray, optional, not used
      @ In, axis, int, optional, not used
      @ In, kwargs, dict, optional, not used
      @ Out, value, np.ndarray, one p-value per realization
    """
    if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
      self.raiseAnError(IOError, f'Metric "{self.name}": input data must be arrays')
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    if x.shape != y.shape:
      self.raiseAnError(IOError, f'Metric "{self.name}": historical and synthetic data have different shapes, '
                        f'{x.shape} and {y.shape}')
    compare = StatsTestsUtils.COMPARISONS[self.comparison]
    try:
      return np.array([self._combine(compare(hist, synth, self.test, self.segmentLength, bins=self.bins))
                       for hist, synth in zip(x, y)])
    except ValueError as e:
      self.raiseAnError(ValueError, f'Metric "{self.name}": {e}')

  @staticmethod
  def _combine(pValues):
    """
      One p-value from the p-values of k segments: the Bonferroni-adjusted minimum, min(1, k * min p).
      @ In, pValues, np.ndarray, p-values, one per segment (one for full and segmentSum)
      @ Out, pValue, float, combined p-value
    """
    pValues = np.asarray(pValues, dtype=float)
    return float(min(1.0, pValues.size * pValues.min()))
