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
  The hierarchical-clustering dendrogram is drawn while RAVEN runs the PostProcessor in a worker thread
  (SharedMemoryRunner). With a GUI matplotlib backend (TkAgg), creating a pyplot figure off the main thread
  crashes the process on macOS (segmentation fault). The dendrogram must render without a GUI backend.

  The drawing runs in a child process, so a crash shows up as a non-zero exit code instead of taking pytest down.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import subprocess
import sys
import textwrap

import pytest

RAVEN = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4))

CHILD = textwrap.dedent("""
  import builtins, os, sys, threading
  builtins.profile = lambda f: f
  sys.path.insert(0, {raven!r})
  import numpy as np
  import scipy.cluster.hierarchy as hierarchy
  from ravenframework import unSupervisedLearning
  # the same call RAVEN makes in _train, on a small linkage, from a worker thread as in SharedMemoryRunner
  rng = np.random.default_rng(0)
  points = np.vstack([rng.normal(c, 0.1, (10, 2)) for c in (0.0, 1.0, 2.0)])
  linkage = hierarchy.linkage(points, method='single')
  engine = unSupervisedLearning.Scipy.__new__(unSupervisedLearning.Scipy)
  engine.initOptionDict = {{'dendFileID': os.path.join({out!r}, 'dendrogram')}}
  errors = []
  def draw():
    try:
      engine.advDendrogram(linkage, p=10, leaf_rotation=90., leaf_font_size=12., truncate_mode='lastp',
                           show_contracted=True, annotate_above=0.1, max_d=0.5)
    except Exception as e:
      errors.append(repr(e))
  worker = threading.Thread(target=draw)
  worker.start()
  worker.join()
  print('errors:', errors)
  sys.exit(1 if errors else 0)
""")

def _drawInWorkerThread(tmpPath, backend):
  """
    Draw a dendrogram from a worker thread in a child process with the given matplotlib backend.
    @ In, tmpPath, pathlib.Path, where the dendrogram is written
    @ In, backend, str, value for MPLBACKEND
    @ Out, result, subprocess.CompletedProcess
  """
  env = dict(os.environ, MPLBACKEND=backend, RAVEN_IGNORE_VERSIONS='1')
  return subprocess.run([sys.executable, '-c', CHILD.format(raven=RAVEN, out=str(tmpPath))],
                        env=env, capture_output=True, text=True, timeout=120)

@pytest.mark.parametrize('backend', ['TkAgg', 'Agg'])
def test_dendrogram_from_worker_thread_does_not_crash(tmp_path, backend):
  """
    Drawing the dendrogram from a worker thread must not crash, whatever backend matplotlib was given,
    and must write the PDF.
    @ In, tmp_path, pathlib.Path, pytest temporary directory
    @ In, backend, str, matplotlib backend
    @ Out, None
  """
  if backend == 'TkAgg':
    pytest.importorskip('tkinter')
  result = _drawInWorkerThread(tmp_path, backend)
  assert result.returncode == 0, f'exit code {result.returncode}\n{result.stdout}\n{result.stderr[-2000:]}'
  assert (tmp_path / 'dendrogram.pdf').is_file()
