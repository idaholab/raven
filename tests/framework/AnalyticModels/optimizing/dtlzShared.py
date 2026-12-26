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
  DTLZ1-DTLZ4 (Deb, Thiele, Laumanns and Zitzler 2005) for any number of objectives M, as used by
  Deb and Jain (2014) to benchmark NSGA-III, plus the Pareto-front targets and the IGD metric of that
  paper, so the regression decks can be compared with its Table III.

  The decision vector is x1 ... xn in [0, 1]. M is the number of objective outputs the deck declares
  (f1 ... fM); n = M + k - 1, so k = n - M + 1 (Deb and Jain use k = 5 for DTLZ1, k = 10 otherwise).
  Variables are ordered by their number, so x10 comes after x9.

  Pareto-optimal fronts (minimization):
    DTLZ1: the hyperplane sum(f) = 0.5, f >= 0.
    DTLZ2, DTLZ3, DTLZ4: the unit sphere sum(f^2) = 1, f >= 0.
"""
import math
import re

import numpy as np

_X = re.compile(r'^x(\d+)$', re.IGNORECASE)
_F = re.compile(r'^f(\d+)$', re.IGNORECASE)


def _ordered(names, pattern):
  """
    Names matching `pattern`, ordered by their trailing number.
    @ In, names, iterable, candidate names
    @ In, pattern, re.Pattern, pattern with one integer group
    @ Out, ordered, list, matching names, x2 before x10
  """
  found = [(int(m.group(1)), name) for name in names for m in [pattern.match(name)] if m]
  return [name for _, name in sorted(found)]


def _gRastrigin(tail):
  """
    The multimodal distance function of DTLZ1 and DTLZ3.
    @ In, tail, list, the last k decision variables
    @ Out, g, float, 100 (k + sum((x - 0.5)^2 - cos(20 pi (x - 0.5))))
  """
  return 100.0 * (len(tail) + sum((x - 0.5) ** 2 - math.cos(20.0 * math.pi * (x - 0.5)) for x in tail))


def _gSphere(tail):
  """
    The unimodal distance function of DTLZ2 and DTLZ4.
    @ In, tail, list, the last k decision variables
    @ Out, g, float, sum((x - 0.5)^2)
  """
  return sum((x - 0.5) ** 2 for x in tail)


def _spherical(position, g, numObjectives):
  """
    The spherical front shape of DTLZ2-4: f_m = (1 + g) prod cos(pi/2 x_i) [sin(pi/2 x_{M-m+1})].
    @ In, position, list, the first M - 1 (possibly transformed) decision variables
    @ In, g, float, distance function value
    @ In, numObjectives, int, M
    @ Out, objectives, list, f1 ... fM
  """
  out = []
  for m in range(1, numObjectives + 1):
    value = 1.0 + g
    for i in range(numObjectives - m):
      value *= math.cos(0.5 * math.pi * position[i])
    if m > 1:
      value *= math.sin(0.5 * math.pi * position[numObjectives - m])
    out.append(value)
  return out


def objectives(problem, x, numObjectives):
  """
    Evaluate one decision vector.
    @ In, problem, str, 'DTLZ1' ... 'DTLZ4'
    @ In, x, list, decision variables x1 ... xn in [0, 1]
    @ In, numObjectives, int, M (2 <= M <= n)
    @ Out, objectives, list, f1 ... fM (minimization)
  """
  n = len(x)
  k = n - numObjectives + 1
  if numObjectives < 2 or k < 1:
    raise ValueError(f'{problem} needs at least M = 2 objectives and n >= M variables; got M = {numObjectives}, n = {n}.')
  position, tail = x[:numObjectives - 1], x[numObjectives - 1:]
  if problem == 'DTLZ1':
    g = _gRastrigin(tail)
    out = []
    for m in range(1, numObjectives + 1):
      value = 0.5 * (1.0 + g)
      for i in range(numObjectives - m):
        value *= position[i]
      if m > 1:
        value *= 1.0 - position[numObjectives - m]
      out.append(value)
    return out
  if problem == 'DTLZ2':
    return _spherical(position, _gSphere(tail), numObjectives)
  if problem == 'DTLZ3':
    return _spherical(position, _gRastrigin(tail), numObjectives)
  if problem == 'DTLZ4':
    alpha = 100.0
    return _spherical([p ** alpha for p in position], _gSphere(tail), numObjectives)
  raise ValueError(f'Unknown DTLZ problem "{problem}".')


def run(container, inputs, problem):
  """
    RAVEN ExternalModel body shared by the DTLZ model files: read x1 ... xn, write f1 ... fM where M
    is the number of f-outputs the deck declares (three when it declares none).
    @ In, container, object, RAVEN external-model container
    @ In, inputs, dict, sampled decision variables
    @ In, problem, str, 'DTLZ1' ... 'DTLZ4'
    @ Out, None
  """
  data = inputs or {}
  if not any(_X.match(key) for key in data):
    data = {key: value for key, value in container.__dict__.items() if _X.match(key)}
  xNames = _ordered(data, _X)
  if not xNames:
    raise ValueError(f'{problem} needs decision variables named x1 ... xn.')
  declared = getattr(container, '_dtlzObjectives', None)
  if declared is None:
    declared = _ordered(getattr(container, 'variables', None) or container.__dict__.keys(), _F) or ['f1', 'f2', 'f3']
    container._dtlzObjectives = declared
  x = [float(np.atleast_1d(data[name])[0]) for name in xNames]
  for name, value in zip(declared, objectives(problem, x, len(declared))):
    setattr(container, name, value)


# ------------------------------------------------------------------- Deb & Jain (2014) IGD
def paretoTargets(problem, referenceDirections):
  """
    The targeted Pareto-optimal points Z of Deb and Jain (2014): where each reference direction meets
    the true front.
    @ In, problem, str, 'DTLZ1' ... 'DTLZ4'
    @ In, referenceDirections, np.ndarray, (H, M) reference points on the unit simplex
    @ Out, targets, np.ndarray, (H, M) points on the Pareto-optimal front
  """
  w = np.asarray(referenceDirections, dtype=float)
  if problem == 'DTLZ1':
    return 0.5 * w / w.sum(axis=1, keepdims=True)
  return w / np.linalg.norm(w, axis=1, keepdims=True)


def igd(front, targets):
  """
    Inverted generational distance, Deb and Jain (2014) eq. 6: the mean, over targets z, of the
    Euclidean distance from z to the nearest obtained point.
    @ In, front, np.ndarray, (|A|, M) obtained points
    @ In, targets, np.ndarray, (|Z|, M) targeted Pareto points
    @ Out, igd, float, IGD(A, Z)
  """
  a = np.asarray(front, dtype=float)
  z = np.asarray(targets, dtype=float)
  distances = np.sqrt(((z[:, None, :] - a[None, :, :]) ** 2).sum(axis=2))
  return float(distances.min(axis=1).mean())
