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
  Unit tests of the optimizer checkpoint journal (utils/checkpointJournal.py) and of the full random
  state capture in randomUtils: exact value encoding, file format, torn last record, corruption,
  format version, refusal of old restart files, atomic promotion, submission comparison, and the
  records of finished batch members (torn member record, a stop between member records, a member
  recorded twice).
"""
import os
import sys
import json
import random
import tempfile
import numpy as np

ravenDir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), *([os.pardir]*4)))
frameworkDir = os.path.join(ravenDir, 'framework')
sys.path.append(ravenDir)
from ravenframework.utils import utils
utils.find_crow(frameworkDir)
from ravenframework.utils import randomUtils
from ravenframework.utils import checkpointJournal as ckpt

results = {'pass': 0, 'fail': 0}

def checkTrue(comment, value):
  """
    Checks that a value is True.
    @ In, comment, str, what is checked
    @ In, value, bool, value
    @ Out, None
  """
  if value:
    results['pass'] += 1
  else:
    print('FAILED:', comment)
    results['fail'] += 1

def checkRaises(comment, errorClass, function, *args, contains=None):
  """
    Checks that a call raises an error of a given class (and, optionally, that its message contains a text).
    @ In, comment, str, what is checked
    @ In, errorClass, type, expected error class
    @ In, function, callable, function to call
    @ In, args, list, arguments
    @ In, contains, str, optional, text expected in the message
    @ Out, None
  """
  try:
    function(*args)
  except errorClass as err:
    checkTrue(f'{comment} (message "{err}")', contains is None or contains in str(err))
    return
  except Exception as err: # pylint: disable=broad-except
    checkTrue(f'{comment}: raised {type(err).__name__} instead of {errorClass.__name__}: {err}', False)
    return
  checkTrue(f'{comment}: no error raised', False)

def sameValue(first, second):
  """
    Exact equality of two (decoded) values: same types, dtypes, shapes and bit patterns.
    @ In, first, object, value
    @ In, second, object, value
    @ Out, same, bool, True if identical
  """
  if type(first) is not type(second):
    return False
  if isinstance(first, np.ndarray):
    if first.dtype != second.dtype or first.shape != second.shape:
      return False
    if first.dtype.kind == 'O':
      return all(sameValue(a, b) for a, b in zip(first.ravel().tolist(), second.ravel().tolist()))
    return first.tobytes() == second.tobytes()
  if isinstance(first, np.generic):
    return first.dtype == second.dtype and first.tobytes() == second.tobytes()
  if isinstance(first, dict):
    return list(first.keys()) == list(second.keys()) and all(sameValue(first[k], second[k]) for k in first)
  if isinstance(first, (list, tuple)):
    return len(first) == len(second) and all(sameValue(a, b) for a, b in zip(first, second))
  if isinstance(first, float):
    return np.float64(first).tobytes() == np.float64(second).tobytes()
  return first == second

def roundTrip(value):
  """
    Encodes, writes as JSON text, reads back and decodes a value.
    @ In, value, object, value
    @ Out, decoded, object, value after the round trip
  """
  return ckpt.decodeValue(json.loads(json.dumps(ckpt.encodeValue(value), allow_nan=True)))

##########################
# 1. exact value encoding #
##########################
specialFloats = np.array([0.0, -0.0, np.nan, np.inf, -np.inf, 5e-324, 2.2250738585072014e-308,
                          np.nextafter(1.0, 2.0), 1.0/3.0, -1.7976931348623157e308])
values = {
  'float64 specials': specialFloats,
  'float32': np.array([1.0/3.0, np.nan, -0.0], dtype=np.float32),
  'int64': np.array([-2**63, 0, 2**63 - 1], dtype=np.int64),
  'uint64': np.array([0, 2**64 - 1], dtype=np.uint64),
  'int32 2-D': np.arange(6, dtype=np.int32).reshape(2, 3),
  'bool': np.array([True, False]),
  'unicode': np.array(['', 'a', 'gen_12', 'é€'], dtype='<U6'),
  'bytes': np.array([b'ab', b'\x00\xff'], dtype='S2'),
  'empty float': np.array([], dtype=float),
  'empty 2-D': np.zeros((0, 3)),
  'complex': np.array([1+2j, -0.0-1j]),
  'datetime': np.array(['2026-12-25T10:00'], dtype='datetime64[m]'),
  'object array of dicts': np.atleast_1d({'time': np.array([0.0, 1.0]), 3: 'x'}),
  'history 2-D': np.linspace(0.0, 1.0, 12).reshape(3, 4),
  'numpy scalars': [np.float64(0.1), np.int64(-3), np.bool_(True), np.str_('s'), np.float32(0.25)],
  'python scalars': [0.1, -0.0, float('nan'), 7, True, None, 'text'],
  'nested containers': {'a': (1, 2.5, 'x'), 7: [np.array([1.5])], (1, 'k'): {'inner': None}, 'set': {1, 2}},
}
for name, value in values.items():
  checkTrue(f'exact round trip: {name}', sameValue(value, roundTrip(value)))

lossy = []
ckpt.encodeValue({'x': np.array([1.0]), 'handle': object()}, lossy, 'evaluation')
checkTrue('an object that cannot be recorded is reported (not dropped silently)', lossy == ['evaluation.handle'])

#################################
# 2. full random state (numpy, crow) #
#################################
for env in ['crow', 'numpy']:
  randomUtils.setStochasticEnv(env)
  randomUtils.randomSeed(42)
  randomUtils.random(7)
  randomUtils.randomNormal(size=(3,))        # an odd count leaves one cached normal in the Box-Muller queue
  np.random.random(3)
  random.random()
  state = json.loads(json.dumps(randomUtils.getFullState()))
  digest = randomUtils.stateDigest()
  checkTrue(f'{env}: Box-Muller queue captured', len(state['boxMuller']) == 1)
  first = (randomUtils.random(5).tolist(), randomUtils.randomNormal(size=(5,)).tolist(), np.random.random(2).tolist(), random.random())
  checkTrue(f'{env}: digest changes after a draw', randomUtils.stateDigest() != digest)
  randomUtils.setFullState(state)
  checkTrue(f'{env}: digest restored', randomUtils.stateDigest() == digest)
  second = (randomUtils.random(5).tolist(), randomUtils.randomNormal(size=(5,)).tolist(), np.random.random(2).tolist(), random.random())
  checkTrue(f'{env}: every stream repeats exactly after restore', first == second)
  randomUtils.setFullState(state)
  randomUtils.boxMullerGen.queue[randomUtils.getEngine()].clear()
  third = (randomUtils.random(5).tolist(), randomUtils.randomNormal(size=(5,)).tolist(), np.random.random(2).tolist(), random.random())
  checkTrue(f'{env}: the Box-Muller queue is part of the state', first != third)
randomUtils.setStochasticEnv('numpy')

randomUtils.randomSeed(3)
tracker = ckpt.RandomStateTracker()
fields = tracker.before()
checkTrue('tracker: no full state stored when nothing drew between sampler calls', 'rngState' not in fields)
randomUtils.random()          # a sampler call
tracker.after()
np.random.random()            # something outside the sampler draws
fields = tracker.before()
checkTrue('tracker: full state stored when something outside the sampler drew', 'rngState' in fields)
expected = randomUtils.random()
randomUtils.random()
checkTrue('tracker: replay restores the stored state', ckpt.RandomStateTracker.replay(fields) and randomUtils.random() == expected)
checkTrue('tracker: replay detects a different state', not ckpt.RandomStateTracker.replay({'rng': 'differentdigest'}))

#########################################
# 3. file format, torn tail, corruption #
#########################################
def writeJournal(path, payloads):
  """
    Writes a promoted journal with the given S payloads.
    @ In, path, str, checkpoint path
    @ In, payloads, list(dict), payloads
    @ Out, None
  """
  writer = ckpt.CheckpointWriter(path, {'step': 'unit', 'note': 'header text'})
  writer.promote()
  for payload in payloads:
    writer.append(b'S', payload)
  writer.close()

with tempfile.TemporaryDirectory() as scratch:
  path = os.path.join(scratch, 'unit.ravenckpt')
  payloads = [{'i': i, 'x': ckpt.encodeValue(np.array([i / 7.0]))} for i in range(4)]
  writeJournal(path, payloads)
  with open(path, 'rb') as handle:
    data = handle.read()
  head = data.split(b'\n\0', 1)[0].decode()
  checkTrue('header is plain text: magic line', head.splitlines()[0] == 'RAVEN-CHECKPOINT 1')
  checkTrue('header is plain text: JSON', json.loads(head.split('\n', 1)[1])['note'] == 'header text')
  reader = ckpt.CheckpointReader(path)
  checkTrue('reader returns every record', len(reader) == 4 and reader.tornBytes == 0)
  checkTrue('records decode exactly', all(reader.record(i) == ('S', payloads[i]) for i in range(4)))
  # torn last record: cut the file at every byte of the last record
  lastStart = len(data) - len(reader.raw(3)[1]) - 13
  tornOk = True
  for cut in range(lastStart + 1, len(data)):
    with open(path, 'wb') as handle:
      handle.write(data[:cut])
    torn = ckpt.CheckpointReader(path)
    tornOk = tornOk and len(torn) == 3 and torn.tornBytes == cut - lastStart
  checkTrue('a torn last record (cut at any byte) is dropped and reported; earlier records kept', tornOk)
  # flipped byte in the last record's payload: torn tail too
  corrupt = bytearray(data)
  corrupt[-1] ^= 0xFF
  with open(path, 'wb') as handle:
    handle.write(bytes(corrupt))
  checkTrue('a CRC mismatch in the last record is a torn tail', len(ckpt.CheckpointReader(path)) == 3)
  # flipped byte in the middle: corruption
  corrupt = bytearray(data)
  corrupt[lastStart - 1] ^= 0xFF
  with open(path, 'wb') as handle:
    handle.write(bytes(corrupt))
  checkRaises('a CRC mismatch before the last record is an error naming the offset',
              ckpt.CheckpointFormatError, ckpt.CheckpointReader, path, contains='byte offset')
  # unknown format major
  with open(path, 'wb') as handle:
    handle.write(data.replace(b'RAVEN-CHECKPOINT 1\n', b'RAVEN-CHECKPOINT 2\n', 1))
  checkRaises('an unknown format major is refused', ckpt.CheckpointFormatError, ckpt.CheckpointReader, path,
              contains='checkpoint format 2, this RAVEN reads format 1')
  # a higher minor version is read
  with open(path, 'wb') as handle:
    current = f'"format": "{ckpt.FORMAT_MAJOR}.{ckpt.FORMAT_MINOR}"'.encode()
    checkTrue('the header records the format version', current in data)
    handle.write(data.replace(current, f'"format": "{ckpt.FORMAT_MAJOR}.{ckpt.FORMAT_MINOR + 8}"'.encode(), 1))
  checkTrue('a higher format minor is accepted', len(ckpt.CheckpointReader(path)) == 4)
  # not a checkpoint
  with open(path, 'wb') as handle:
    handle.write(b'x1,x2\n1,2\n')
  checkRaises('a file that is not a checkpoint is refused', ckpt.CheckpointFormatError, ckpt.CheckpointReader, path,
              contains='not a RAVEN checkpoint')
  # old restart file (HDF5, written by <writeCheckpoint>)
  oldPath = os.path.join(scratch, 'old.ravenrst')
  try:
    import h5py
    with h5py.File(oldPath, 'w') as hf:
      hf.attrs['version'] = '1.2'
  except ImportError:
    with open(oldPath, 'wb') as handle:
      handle.write(ckpt.HDF5_SIGNATURE + b'\0' * 64)
  checkRaises('an old .ravenrst restart file is refused with an explanation', ckpt.CheckpointLegacyError,
              ckpt.CheckpointReader, oldPath, contains='<writeCheckpoint>, which RAVEN no longer reads')

  #######################
  # 4. atomic promotion #
  #######################
  path = os.path.join(scratch, 'promote.ravenckpt')
  writeJournal(path, payloads[:2])
  writer = ckpt.CheckpointWriter(path, {'step': 'second'})
  writer.append(b'S', payloads[2])
  # interrupted before promotion: the checkpoint is the previous, complete one
  checkTrue('before promotion the previous checkpoint is untouched',
            len(ckpt.CheckpointReader(path)) == 2 and os.path.exists(path + '.inprogress'))
  writer.promote()
  writer.append(b'S', payloads[3])
  writer.close()
  checkTrue('after promotion the new journal is the checkpoint',
            len(ckpt.CheckpointReader(path)) == 2 and ckpt.CheckpointReader(path).header['step'] == 'second')
  checkTrue('after promotion the previous checkpoint is kept as .prev',
            ckpt.CheckpointReader(path + '.prev').header['step'] == 'unit' and not os.path.exists(path + '.inprogress'))

#############################
# 5. submission comparisons #
#############################
info = {'prefix': '3', 'batchMode': False, 'batchId': 0, 'SampledVars': {'x': 0.1, 'y': np.float64(2.0)},
        'SampledVarsPb': {'x': 1.0, 'y': 1.0}, 'ProbabilityWeight': 1, 'SamplerType': 'GradientDescent'}
payload = json.loads(json.dumps(ckpt.submissionPayload(info, False)))
checkTrue('an identical regenerated submission matches', ckpt.compareSubmission(payload, info) is None)
changed = dict(info, SampledVars={'x': float(np.nextafter(0.1, 1.0)), 'y': np.float64(2.0)})
difference = ckpt.compareSubmission(payload, changed)
checkTrue('a changed sampled value is named with both values and their bits',
          difference is not None and '"x"' in difference and '0.1 (0x1.999999999999ap-4)' in difference and '0x1.999999999999bp-4' in difference)
checkTrue('a changed prefix is reported', 'prefix' in ckpt.compareSubmission(payload, dict(info, prefix='4')))
checkTrue('changed metadata with equal values is reported',
          'metadata' in ckpt.compareSubmission(payload, dict(info, SampledVarsPb={'x': 0.5, 'y': 1.0})))
batch = {'batchMode': True, 'batchInfo': {'nRuns': 2, 'batchId': 'gen_1',
         'batchRealizations': [dict(info, prefix='1', batchId=1), dict(info, prefix='1', batchId=1, SampledVars={'x': 0.7, 'y': 1.0})]}}
payload = json.loads(json.dumps(ckpt.submissionPayload(batch, False)))
checkTrue('batch: identical submission matches', ckpt.compareSubmission(payload, batch) is None)
checkTrue('batch: members sharing a prefix have different keys',
          ckpt.memberKey(batch['batchInfo']['batchRealizations'][0]) != ckpt.memberKey(batch['batchInfo']['batchRealizations'][1]))
shorter = {'batchMode': True, 'batchInfo': dict(batch['batchInfo'], batchRealizations=batch['batchInfo']['batchRealizations'][:1])}
checkTrue('batch: a different population size is reported', 'number of runs' in ckpt.compareSubmission(payload, shorter))

###################################
# 6. finished members of a batch #
###################################
class FakeJob:
  """
    Minimal finished runner for the member records.
  """
  def __init__(self, member, value, returnCode=0):
    """
      Constructor.
      @ In, member, dict, inputInfo of the run
      @ In, value, float, model output
      @ In, returnCode, int, optional, return code
      @ Out, None
    """
    self.identifier = member['prefix']
    self.groupId = 'gen_1'
    self._metadata = member
    self._evaluation = {'x': np.array([member['SampledVars']['x']]), 'ans': np.array([value])}
    self._returnCode = returnCode

  def getMetadata(self):
    """
      Metadata of the run.
      @ In, None
      @ Out, metadata, dict, metadata
    """
    return self._metadata

  def getEvaluation(self):
    """
      Evaluation of the run.
      @ In, None
      @ Out, evaluation, dict, evaluation
    """
    return self._evaluation

  def getReturnCode(self):
    """
      Return code of the run.
      @ In, None
      @ Out, returnCode, int, return code
    """
    return self._returnCode

members = [dict(info, prefix='1', batchId=1, SampledVars={'x': 0.1 * i, 'y': 1.0}) for i in range(4)]
jobs = [FakeJob(member, 1.0 / (i + 3)) for i, member in enumerate(members)]
finishOrder = [2, 0, 3, 1]
memberPayloads = [json.loads(json.dumps(ckpt.memberPayload(jobs[run], run))) for run in finishOrder]
checkTrue('member record: batch, index in the batch and exact evaluation',
          memberPayloads[0]['group'] == 'gen_1' and memberPayloads[0]['run'] == 2 and
          sameValue(ckpt.decodeValue(memberPayloads[0]['eval']), jobs[2].getEvaluation()))
for job, run in zip([jobs[run] for run in finishOrder], finishOrder):
  job.journalRun = run
collection = json.loads(json.dumps(ckpt.collectionPayload([jobs[run] for run in finishOrder], True)))
checkTrue('batch collection: members in the order received, without their evaluations',
          [job['run'] for job in collection['jobs']] == finishOrder and all('eval' not in job for job in collection['jobs']))
single = ckpt.collectionPayload([jobs[0]], False)
checkTrue('single collection: carries its evaluation', 'eval' in single['jobs'][0] and not single['batch'])
ledger = ckpt.FinishedMembers()
for payload in memberPayloads:
  ledger.add(dict(payload))
checkTrue('all members recorded: collected in the recorded order',
          [member['run'] for member in ledger.collect(collection)] == finishOrder and not ledger.pending())
# a member recorded twice is refused, so no evaluation counts twice
ledger = ckpt.FinishedMembers()
ledger.add(dict(memberPayloads[0]))
checkRaises('a member recorded twice is refused', ckpt.CheckpointDiverged, ledger.add, dict(memberPayloads[0]),
            contains='recorded as finished twice')
# a collection that names a member with no record, or a different return code
ledger = ckpt.FinishedMembers()
for payload in memberPayloads[:3]:
  ledger.add(dict(payload))
checkRaises('a collected member without a member record is refused', ckpt.CheckpointDiverged, ledger.collect, collection,
            contains='no record of having finished')
ledger = ckpt.FinishedMembers()
for payload in memberPayloads:
  ledger.add(dict(payload, rc=1) if payload['run'] == 3 else dict(payload))
checkRaises('a collected member with another return code is refused', ckpt.CheckpointDiverged, ledger.collect, collection,
            contains='return code')

with tempfile.TemporaryDirectory() as scratch:
  path = os.path.join(scratch, 'members.ravenckpt')
  writer = ckpt.CheckpointWriter(path, {'step': 'unit'})
  writer.promote()
  writer.append(b'S', ckpt.submissionPayload({'batchMode': True, 'batchInfo': {'nRuns': 4, 'batchId': 'gen_1',
                                                                              'batchRealizations': members}}, False))
  for payload in memberPayloads[:3]:
    writer.append(b'J', payload)
  writer.close()
  with open(path, 'rb') as handle:
    data = handle.read()
  reader = ckpt.CheckpointReader(path)
  checkTrue('member records are read back', [reader.record(i)[0] for i in range(len(reader))] == ['S', 'J', 'J', 'J'])

  def recordedMembers(journal):
    """
      Replays the member records of a journal into a FinishedMembers ledger.
      @ In, journal, CheckpointReader, journal
      @ Out, pending, dict, pending members per batch
    """
    recorded = ckpt.FinishedMembers()
    for index in range(len(journal)):
      kind, payload = journal.record(index)
      if kind == 'J':
        recorded.add(payload)
    return recorded.pending()

  # a stop between two member records: the members recorded so far are kept, the others run again
  pending = recordedMembers(reader)
  checkTrue('a stop between member records keeps the recorded members, in their order',
            [member['run'] for member in pending['gen_1']] == finishOrder[:3])
  # a torn last member record, cut at every byte: that member is dropped (it runs again), none is doubled
  lastStart = len(data) - len(reader.raw(3)[1]) - 13
  tornOk = True
  for cut in range(lastStart + 1, len(data)):
    with open(path, 'wb') as handle:
      handle.write(data[:cut])
    pending = recordedMembers(ckpt.CheckpointReader(path))
    tornOk = tornOk and [member['run'] for member in pending['gen_1']] == finishOrder[:2]
  checkTrue('a torn last member record (cut at any byte) drops only that member', tornOk)

print(results)
sys.exit(results['fail'])

"""
  <TestInfo>
    <name>framework.utils.checkpointJournal</name>
    <author>Jimmy-INL</author>
    <created>2026-12-25</created>
    <classesTested>utils.checkpointJournal, utils.randomUtils</classesTested>
    <description>
      Unit tests of the optimizer checkpoint journal: exact (bit-for-bit) encoding of evaluations,
      plain-text header, torn last record dropped at any byte, CRC corruption detected with its offset,
      unknown format major refused, old HDF5 restart files refused, atomic promotion keeping the
      previous checkpoint as .prev, comparison of regenerated submissions, the capture and restore
      of the full random state (RAVEN engine, Box-Muller queue, numpy legacy and Python random), and
      the records of finished batch members (torn member record at any byte, a stop between member
      records, a member recorded twice, a collection naming a member without a record).
    </description>
  </TestInfo>
"""
