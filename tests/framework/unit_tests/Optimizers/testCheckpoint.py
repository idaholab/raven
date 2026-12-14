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
  Unit tests for RavenSampled checkpoint/restart: state round-trip (both the raw dict
  round-trip and a full HDF5 write/restore round-trip) and checkpoint validation failures.
"""
import os
import sys
import json
import tempfile
import importlib
import numpy as np

ravenPath = os.path.abspath(os.path.join(__file__, *['..'] * 5))
print('... located RAVEN at:', ravenPath)
sys.path.append(ravenPath)
from ravenframework.CustomDrivers import DriverUtils
DriverUtils.doSetup()
from ravenframework.Optimizers.GeneticAlgorithm import GeneticAlgorithm
from ravenframework.Optimizers.MultiObjectiveGeneticAlgorithm import MultiObjectiveGeneticAlgorithm
# imported via importlib (not "import ... as"): the Optimizers package __init__ rebinds the
# attribute "RavenSampled" to the class, which would shadow the submodule otherwise
RavenSampledModule = importlib.import_module('ravenframework.Optimizers.RavenSampled')

results = {'pass': 0, 'fail': 0}

def checkSame(comment, value, expected, update=True):
  """
    Compares two values for equality.
    @ In, comment, str, description printed if it fails
    @ In, value, any, the value to compare
    @ In, expected, any, the expected value
    @ In, update, bool, optional, if False then don't update results counter
    @ Out, res, bool, True if same
  """
  res = value == expected
  if update:
    if res:
      results['pass'] += 1
    else:
      print('checking value', comment, '|', value, '!=', expected)
      results['fail'] += 1
  return res

def checkTrue(comment, res, update=True):
  """
    Records whether a boolean condition holds.
    @ In, comment, str, description printed if it fails
    @ In, res, bool, the condition to check
    @ In, update, bool, optional, if False then don't update results counter
    @ Out, res, bool, the same value passed in
  """
  if update:
    if res:
      results['pass'] += 1
    else:
      print('checking bool', comment, '| got False, expected True')
      results['fail'] += 1
  return res

def checkRaises(comment, callable, exceptionType, update=True):
  """
    Confirms that calling `callable` raises an exception of the given type.
    @ In, comment, str, description printed if it fails
    @ In, callable, callable, zero-argument callable to invoke
    @ In, exceptionType, type, expected exception type
    @ In, update, bool, optional, if False then don't update results counter
    @ Out, res, bool, True if the expected exception was raised
  """
  res = False
  try:
    callable()
  except exceptionType:
    res = True
  except Exception as err:
    print('checking raise', comment, '| wrong exception type raised:', type(err), err)
  if update:
    if res:
      results['pass'] += 1
    else:
      print('checking raise', comment, '| no', exceptionType, 'was raised')
      results['fail'] += 1
  return res

def makeGA(name='testOpt'):
  """
    Builds a minimal GeneticAlgorithm instance with just enough state set to exercise
    checkpoint logic directly, bypassing the full XML handleInput path.
    @ In, name, str, optional, name to assign to the optimizer instance
    @ Out, ga, GeneticAlgorithm, minimal instance
  """
  ga = GeneticAlgorithm()
  ga.name = name
  ga.toBeSampled = {'x1': 'dummyDist', 'x2': 'dummyDist'}
  ga._objectiveVar = ['obj1']
  ga._minMax = ['min']
  ga._solutionExport = None
  # normally set by handleInput; GA's checkpoint settings/state include these
  ga._isMultiObjective = False
  ga._populationSize = 4
  return ga

#
# Round-trip via _getCheckpointState/_restoreCheckpointState, through the same JSON
# encode/decode step _writeCheckpoint/_restoreFromCheckpoint use (exercises key-stringification
# handling, e.g. ast.literal_eval of dedup cache keys, without needing an actual HDF5 file).
#
ga = makeGA()
ga.counter = 5
ga.batchId = 2
ga._trajCounter = 1
ga._activeTraj = [0]
ga._cancelledTraj = {}
ga._convergedTraj = {}
ga._rerunsSinceAccept = {0: 3}
ga._stepTracker = {0: {'converge': False}}
ga._optPointHistory = {0: [{'x1': 0.5, 'x2': 0.25}]}
ga._RavenSampled__stepCounter = {0: 4}
ga._submissionQueue.append(({'x1': 0.1, 'x2': 0.2}, {'traj': 0}))
ga._deduplication = True
ga._cacheEvaluatedSubmissionPoints({'x1': np.atleast_1d(0.5), 'x2': np.atleast_1d(0.25), 'obj1': np.atleast_1d(1.0)})
dedupKey = ga._makeSubmissionKey({'x1': np.atleast_1d(0.5), 'x2': np.atleast_1d(0.25)})

state = ga._getCheckpointState()
encoded = json.loads(json.dumps(RavenSampledModule._encodeCheckpointState(state)))
decoded = RavenSampledModule._decodeCheckpointState(encoded)

ga2 = makeGA()
ga2._restoreCheckpointState(decoded)
checkSame('restored counter matches original', ga2.counter, 5)
checkSame('restored batchId matches original', ga2.batchId, 2)
checkSame('restored trajCounter matches original', ga2._trajCounter, 1)
checkSame('restored activeTraj matches original', ga2._activeTraj, [0])
checkSame('restored rerunsSinceAccept matches original', ga2._rerunsSinceAccept, {0: 3})
checkSame('restored stepCounter matches original', ga2._RavenSampled__stepCounter, {0: 4})
checkSame('restored submission queue matches original', list(ga2._submissionQueue), list(ga._submissionQueue))
checkTrue('restored dedup cache retains the cached point', dedupKey in ga2._evaluatedSubmissionData)

#
# Regression test: MultiObjectiveGeneticAlgorithm._populationCache (and multiBestOutputs) were
# never round-tripped through _getCheckpointState/_restoreCheckpointState. On restart that left
# _populationCache as the fresh-instance empty dict, so a surviving parent carried over from
# before the checkpoint had no cached model outputs (e.g. maxPinBU, LHGR_Fq); the very next
# SolutionExport write for that individual then raised a KeyError on whichever such output was
# checked first, crashing the restarted run on its first post-restart generation. Cache keys are
# tuples, which JSON cannot use as dict keys, so the fix stores it as a list of (key, entries)
# pairs rather than a raw dict.
#
def makeMultiGA(name='testMultiOpt'):
  """
    Builds a minimal MultiObjectiveGeneticAlgorithm instance with just enough state set to
    exercise checkpoint logic directly, bypassing the full XML handleInput path.
    @ In, name, str, optional, name to assign to the optimizer instance
    @ Out, moga, MultiObjectiveGeneticAlgorithm, minimal instance
  """
  moga = MultiObjectiveGeneticAlgorithm()
  moga.name = name
  moga.toBeSampled = {'x1': 'dummyDist', 'x2': 'dummyDist'}
  moga._objectiveVar = ['obj1', 'obj2']
  moga._minMax = ['min', 'max']
  moga._solutionExport = None
  moga._isMultiObjective = True
  moga._populationSize = 4
  return moga

moga = makeMultiGA()
chromosomeKey = (0.5, 0.25)
moga._populationCache = {chromosomeKey: [{'maxPinBU': 45.3, 'LHGR_Fq': np.array([1.1, 2.2])}]}
moga.multiBestOutputs = {'maxPinBU': np.array([45.3, 50.1])}

multiState = moga._getCheckpointState()
multiEncoded = json.loads(json.dumps(RavenSampledModule._encodeCheckpointState(multiState)))
multiDecoded = RavenSampledModule._decodeCheckpointState(multiEncoded)

moga2 = makeMultiGA()
moga2._restoreCheckpointState(multiDecoded)
checkTrue('restored populationCache has the original chromosome key',
          chromosomeKey in moga2._populationCache)
checkSame('restored populationCache entry retains maxPinBU',
          moga2._populationCache[chromosomeKey][0]['maxPinBU'], 45.3)
checkTrue('restored multiBestOutputs retains maxPinBU array',
          np.array_equal(moga2.multiBestOutputs['maxPinBU'], np.array([45.3, 50.1])))

#
# Full round-trip through an actual HDF5 checkpoint file via _writeCheckpoint/_restoreFromCheckpoint
#
with tempfile.TemporaryDirectory() as tmpDir:
  checkpointPath = os.path.join(tmpDir, 'test.ravenrst')

  gaWrite = makeGA()
  gaWrite._checkpointFile = checkpointPath
  gaWrite._checkpointInterval = 1
  gaWrite.counter = 9
  gaWrite.batchId = 4
  gaWrite._trajCounter = 3
  gaWrite._activeTraj = []
  gaWrite._deduplication = True
  gaWrite._cacheEvaluatedSubmissionPoints({'x1': np.atleast_1d(0.7), 'x2': np.atleast_1d(0.3), 'obj1': np.atleast_1d(2.0)})
  gaWrite._writeCheckpoint()
  checkTrue('checkpoint file was written to disk', os.path.exists(checkpointPath))

  gaRead = makeGA()
  gaRead._restartFromFile = checkpointPath
  gaRead._restoreFromCheckpoint()
  checkSame('HDF5 round-trip restores counter', gaRead.counter, 9)
  checkSame('HDF5 round-trip restores batchId', gaRead.batchId, 4)
  checkSame('HDF5 round-trip restores trajCounter', gaRead._trajCounter, 3)
  checkTrue('HDF5 round-trip marks checkpoint as restored', gaRead._checkpointRestored)
  restoredKey = gaRead._makeSubmissionKey({'x1': np.atleast_1d(0.7), 'x2': np.atleast_1d(0.3)})
  checkTrue('HDF5 round-trip retains the dedup cache entry', restoredKey in gaRead._evaluatedSubmissionData)

#
# Checkpoint write with a SolutionExport containing a mixed None/string column
# (e.g. 'rejectReason': None for accepted candidates, a string for rejected ones).
# Regression test for a bug where _writeCheckpoint checked only vals[0]'s type to
# decide the string-vs-numeric HDF5 branch, so a column whose FIRST row happened to
# be None (and a LATER row a string) fell into the numeric branch and crashed
# np.array(vals) with "Object dtype dtype('O') has no native HDF5 equivalent" --
# this crashed on an ordinary checkpoint write (any run with >=1 rejected candidate),
# not just on restore. The prior round-trip test above doesn't exercise this at all
# (makeGA() sets _solutionExport = None).
#
class _FakeSolutionExport:
  """Minimal duck-typed stand-in for a RAVEN DataObject, exposing just the
  .asDataset() surface _writeCheckpoint actually reads."""
  def __init__(self, dataset):
    self._dataset = dataset
  def asDataset(self):
    return self._dataset

import xarray as xr  # noqa: E402

mixedColumnDataset = xr.Dataset(
  {
    'rejectReason': ('RAVEN_sample_ID', [None, 'duplicate point']),
    'obj1': ('RAVEN_sample_ID', [1.0, 2.0]),
  },
  coords={'RAVEN_sample_ID': [0, 1]},
)

with tempfile.TemporaryDirectory() as tmpDir:
  checkpointPath = os.path.join(tmpDir, 'test_mixed_column.ravenrst')

  gaWriteMixed = makeGA()
  gaWriteMixed._checkpointFile = checkpointPath
  gaWriteMixed._checkpointInterval = 1
  gaWriteMixed._solutionExport = _FakeSolutionExport(mixedColumnDataset)

  try:
    gaWriteMixed._writeCheckpoint()
    checkTrue('checkpoint write with a mixed None/string SolutionExport column does not raise', True)
  except Exception as err:
    print('checking bool', 'checkpoint write with a mixed None/string SolutionExport column does not raise',
          '| unexpected exception:', err)
    results['fail'] += 1

  checkTrue('checkpoint file was written despite the mixed-type column', os.path.exists(checkpointPath))

  if os.path.exists(checkpointPath):
    import h5py as _h5py
    with _h5py.File(checkpointPath, 'r') as hf:
      rejectReasonVals = [v.decode() if isinstance(v, bytes) else v for v in hf['solutionExport']['rejectReason'][()]]
      checkSame('mixed-type column: None coerced to empty string, string preserved',
                rejectReasonVals, ['', 'duplicate point'])

#
# Checkpoint write with a SolutionExport column containing None mixed with numeric
# (non-string) values -- e.g. a metadata field left unset for some rows. Confirmed
# live: a second, DIFFERENT column than 'rejectReason' hit the identical
# "Object dtype dtype('O') has no native HDF5 equivalent" crash this way, so the
# fix must inspect the array numpy actually infers (arr.dtype.kind == 'O'), not
# special-case strings alone.
#
noneMixedWithFloatsDataset = xr.Dataset(
  {
    'someMetadataField': ('RAVEN_sample_ID', [None, 3.5]),
    'obj1': ('RAVEN_sample_ID', [1.0, 2.0]),
  },
  coords={'RAVEN_sample_ID': [0, 1]},
)

with tempfile.TemporaryDirectory() as tmpDir:
  checkpointPath = os.path.join(tmpDir, 'test_none_float_column.ravenrst')

  gaWriteNoneFloat = makeGA()
  gaWriteNoneFloat._checkpointFile = checkpointPath
  gaWriteNoneFloat._checkpointInterval = 1
  gaWriteNoneFloat._solutionExport = _FakeSolutionExport(noneMixedWithFloatsDataset)

  try:
    gaWriteNoneFloat._writeCheckpoint()
    checkTrue('checkpoint write with a None/float-mixed SolutionExport column does not raise', True)
  except Exception as err:
    print('checking bool', 'checkpoint write with a None/float-mixed SolutionExport column does not raise',
          '| unexpected exception:', err)
    results['fail'] += 1

  checkTrue('checkpoint file was written despite the None/float-mixed column', os.path.exists(checkpointPath))

  if os.path.exists(checkpointPath):
    import h5py as _h5py
    with _h5py.File(checkpointPath, 'r') as hf:
      fieldVals = [v.decode() if isinstance(v, bytes) else v for v in hf['solutionExport']['someMetadataField'][()]]
      checkSame('None/float-mixed column: None coerced to empty string, float stringified',
                fieldVals, ['', '3.5'])

#
# Checkpoint write with a SolutionExport column of UNIFORM strings and no None at
# all (e.g. 'accepted': 'first'/'accepted'/'rejected' for every row). Regression
# test for a mistake in the dtype.kind == 'O' fix above: numpy infers a column of
# uniform-length strings with no None mixed in as dtype '<U...' (fixed-width
# unicode), NOT object dtype -- confirmed live ("TypeError: No conversion path for
# dtype: dtype('<U5')") once the object-dtype-only fix let this case fall through
# to the plain create_dataset(data=arr) branch. Both 'O' and 'U' dtype kinds need
# the string-safe path.
#
uniformStringDataset = xr.Dataset(
  {
    'accepted': ('RAVEN_sample_ID', ['first', 'first']),
    'obj1': ('RAVEN_sample_ID', [1.0, 2.0]),
  },
  coords={'RAVEN_sample_ID': [0, 1]},
)

with tempfile.TemporaryDirectory() as tmpDir:
  checkpointPath = os.path.join(tmpDir, 'test_uniform_string_column.ravenrst')

  gaWriteUniformStr = makeGA()
  gaWriteUniformStr._checkpointFile = checkpointPath
  gaWriteUniformStr._checkpointInterval = 1
  gaWriteUniformStr._solutionExport = _FakeSolutionExport(uniformStringDataset)

  try:
    gaWriteUniformStr._writeCheckpoint()
    checkTrue('checkpoint write with a uniform-string (no None) SolutionExport column does not raise', True)
  except Exception as err:
    print('checking bool', 'checkpoint write with a uniform-string (no None) SolutionExport column does not raise',
          '| unexpected exception:', err)
    results['fail'] += 1

  checkTrue('checkpoint file was written despite the uniform-string column', os.path.exists(checkpointPath))

  if os.path.exists(checkpointPath):
    import h5py as _h5py
    with _h5py.File(checkpointPath, 'r') as hf:
      acceptedVals = [v.decode() if isinstance(v, bytes) else v for v in hf['solutionExport']['accepted'][()]]
      checkSame('uniform-string column round-trips unchanged', acceptedVals, ['first', 'first'])

#
# Validation failures: mismatched optimizer type, mismatched sampled-variable set
#
ga = makeGA()
matchingSettings = {'variables': sorted(ga.toBeSampled.keys()), 'objectiveVars': ga._objectiveVar, 'minMax': ga._minMax,
                    'stateSchemaVersion': ga._checkpointStateSchemaVersion}
mismatchedTypeCheckpoint = {
  'version': RavenSampledModule._CHECKPOINT_VERSION,
  'optimizerType': 'SomeOtherOptimizerClass',
  'optimizerName': ga.name,
  'settings': matchingSettings,
}
checkRaises('validate: mismatched optimizer type is rejected',
            lambda: ga._validateCheckpoint(mismatchedTypeCheckpoint), IOError)

mismatchedVarsCheckpoint = {
  'version': RavenSampledModule._CHECKPOINT_VERSION,
  'optimizerType': ga.__class__.__name__,
  'optimizerName': ga.name,
  'settings': {'variables': ['x1'], 'objectiveVars': ga._objectiveVar, 'minMax': ga._minMax},
}
checkRaises('validate: mismatched sampled-variable set is rejected',
            lambda: ga._validateCheckpoint(mismatchedVarsCheckpoint), IOError)

validCheckpoint = {
  'version': RavenSampledModule._CHECKPOINT_VERSION,
  'optimizerType': ga.__class__.__name__,
  'optimizerName': ga.name,
  'settings': matchingSettings,
}
try:
  ga._validateCheckpoint(validCheckpoint)
  checkTrue('validate: matching checkpoint settings pass validation', True)
except Exception as err:
  print('checking bool', 'validate: matching checkpoint settings pass validation', '| unexpected exception:', err)
  results['fail'] += 1

checkTrue('older-but-supported checkpoint versions are recognized',
          '1.0' in RavenSampledModule._SUPPORTED_CHECKPOINT_VERSIONS)

# the GA state keys changed in 1.2, so a GeneticAlgorithm refuses 1.0 and 1.1 files instead of
# silently restoring an empty population; other optimizers still accept them (see the RavenSampled note)
for oldVersion in ('1.0', '1.1'):
  oldGACheckpoint = {
    'version': oldVersion,
    'optimizerType': ga.__class__.__name__,
    'optimizerName': ga.name,
    'settings': matchingSettings,
  }
  checkRaises(f'validate: GA rejects a version {oldVersion} checkpoint',
              lambda: ga._validateCheckpoint(oldGACheckpoint), IOError)
checkSame('current checkpoint version is 1.2', RavenSampledModule._CHECKPOINT_VERSION, '1.2')

#
# State-schema version: a mismatch here must be a hard error even when the outer file-format
# ``version`` is itself "supported" -- this is the exact real-world failure mode the state-schema
# check was added to catch (see RavenSampled._checkpointStateSchemaVersion's docstring): a
# checkpoint whose file format is nominally fine but whose optimizer-subclass-specific state
# fields (or SolutionExport row contents) have since changed incompatibly.
#
staleStateSchemaCheckpoint = {
  'version': RavenSampledModule._CHECKPOINT_VERSION,
  'optimizerType': ga.__class__.__name__,
  'optimizerName': ga.name,
  'settings': {**matchingSettings, 'stateSchemaVersion': '1.0'},
}
checkTrue('GeneticAlgorithm state-schema version has been bumped past the legacy default',
          ga._checkpointStateSchemaVersion != '1.0')
checkRaises('validate: mismatched state-schema version is rejected even with a supported file-format version',
            lambda: ga._validateCheckpoint(staleStateSchemaCheckpoint), IOError)

# A checkpoint written before this field existed at all (every real checkpoint on disk predating
# this change) must be treated as the implicit legacy default, not silently skipped.
legacyNoStateSchemaFieldCheckpoint = {
  'version': RavenSampledModule._CHECKPOINT_VERSION,
  'optimizerType': ga.__class__.__name__,
  'optimizerName': ga.name,
  'settings': {'variables': sorted(ga.toBeSampled.keys()), 'objectiveVars': ga._objectiveVar, 'minMax': ga._minMax},
}
checkRaises('validate: a checkpoint missing stateSchemaVersion entirely is rejected (legacy-default fallback)',
            lambda: ga._validateCheckpoint(legacyNoStateSchemaFieldCheckpoint), IOError)

#
# TEST-1 (review-panel PR #2667): a checkpoint taken before the first successful
# _collectOptPoint call has multiBestMinObjVals still at its "no prior best" sentinel. Restoring
# that checkpoint and then running the comparison _collectOptPoint performs
# (`currentObj <= np.atleast_1d(self.multiBestMinObjVals)[0]`) must not crash with a
# dict/float TypeError, which it did when multiBestMinObjVals was initialized to {} instead of
# None.
#
ga = makeGA()
checkTrue('multiBestMinObjVals defaults to the None sentinel, not {}', ga.multiBestMinObjVals is None)

state = ga._getCheckpointState()
encoded = json.loads(json.dumps(RavenSampledModule._encodeCheckpointState(state)))
decoded = RavenSampledModule._decodeCheckpointState(encoded)

gaRestoredEarly = makeGA()
gaRestoredEarly._restoreCheckpointState(decoded)
checkTrue('restoring a pre-first-collectOptPoint checkpoint keeps the None sentinel',
          gaRestoredEarly.multiBestMinObjVals is None)

hasPriorBestObj = gaRestoredEarly.multiBestMinObjVals is not None and len(np.atleast_1d(gaRestoredEarly.multiBestMinObjVals)) > 0
try:
  tiesIncumbentObj = hasPriorBestObj and 1.0 <= np.atleast_1d(gaRestoredEarly.multiBestMinObjVals)[0]
  checkTrue('tie-break comparison after early-checkpoint restore does not raise', True)
except TypeError as err:
  print('checking bool', 'tie-break comparison after early-checkpoint restore does not raise',
        '| unexpected exception:', err)
  results['fail'] += 1

#
# TEST-2 (review-panel PR #2667): every fixed SolutionExport metadata key (notably
# 'conv_persistence', a fixed key set in initializeTrajectory but not itself one of
# self._convergenceCriteria) must be registered on a restored checkpoint's SolutionExport
# before any row -- restored or live -- is added, so the collector's width doesn't lock in one
# column short.
#
from ravenframework.utils import mathUtils as _mathUtils  # noqa: E402
from collections import defaultdict as _defaultdict  # noqa: E402

gaMeta = makeGA()
gaMeta._convergenceCriteria = _defaultdict(_mathUtils.giveZero)
gaMeta._convergenceCriteria['objective'] = 1e-6
gaMeta._constraintFunctions = []
gaMeta._impConstraintFunctions = []
fixedMetaKeys = gaMeta._getFixedSolutionExportMeta()
checkTrue("GeneticAlgorithm's fixed SolutionExport metadata always includes 'conv_persistence'",
          'conv_persistence' in fixedMetaKeys)
checkTrue("GeneticAlgorithm's fixed SolutionExport metadata includes one 'conv_{criterion}' per convergence criterion",
          'conv_objective' in fixedMetaKeys)

#
# end
#
print('Results:', results)
sys.exit(results['fail'])
