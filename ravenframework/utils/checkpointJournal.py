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
  Checkpoint journal of a MultiRun step.

  A checkpoint is the history of the step: every submission the optimizer made (S records), every
  finished member of a batch with the evaluation the model returned (J records, written as each member
  finishes, so that an interrupted batch keeps its finished members), every collection of finished runs
  (C records: the evaluations of single runs, the order in which a batch's recorded members were
  collected) and the end of the step (E record). To resume, the step runs the same input again and sends the recorded events
  through the same code as a live run, serving each evaluation from the journal instead of running
  the model, and checks that every regenerated submission equals the recorded one. Nothing about the
  optimizer itself is stored, so every optimizer, operator and plugin is covered without any code of
  its own.

  File layout (format 1.1; the minor version added the J records):
    b'RAVEN-CHECKPOINT 1\n'                  magic and format major version
    header JSON (indented text), b'\n\0'      readable with `head`
    records: [kind:1][length:8 LE][crc32:4 LE][zlib-compressed JSON payload], appended, never rewritten

  An interruption can only leave a torn last record, which the reader drops.
"""
import os
import sys
import json
import zlib
import time
import shutil
import hashlib
import datetime
import subprocess
import numpy as np

from . import randomUtils

MAGIC = b'RAVEN-CHECKPOINT '
FORMAT_MAJOR = 1
FORMAT_MINOR = 1
HEADER_END = b'\n\0'
HDF5_SIGNATURE = b'\x89HDF\r\n\x1a\n'
RECORD_KINDS = (b'S', b'J', b'C', b'E')
_FRAME = 13           # kind (1) + payload length (8) + crc32 (4)
_SYNC_INTERVAL = 1.0  # seconds between fsync calls while running
ABORT_ENV = 'RAVEN_CHECKPOINT_ABORT_AFTER'  # test hook: exit right after this many records are written
ABORT_EXIT_CODE = 75

#
# Errors
#
class CheckpointError(Exception):
  """ Base class of the checkpoint errors. """

class CheckpointFormatError(CheckpointError):
  """ The file is not a readable RAVEN checkpoint (wrong magic, unknown format, corruption). """

class CheckpointLegacyError(CheckpointError):
  """ The file was written by the earlier <writeCheckpoint> system, which can no longer be resumed. """

class CheckpointMismatch(CheckpointError):
  """ The checkpoint was written for a different step or optimizer. """

class CheckpointDiverged(CheckpointError):
  """ Replaying the checkpoint under the current input and code does not reproduce the recorded history. """

class CheckpointIncomplete(CheckpointError):
  """ A recorded evaluation lacks data that an output of the current input needs. """

#
# Value encoding: exact, JSON-based, dtype-tagged
#
def encodeValue(value, lossy=None, path=''):
  """
    Encodes a value as JSON-serializable data that decodeValue turns back into an equal value with the
    same types: numpy arrays keep dtype and shape, float64 values keep their bit pattern (JSON uses the
    shortest repr, which round-trips; NaN and infinities are written as tokens), dicts keep key order
    and key types.
    @ In, value, object, value to encode
    @ In, lossy, list, optional, receives the path of every value that cannot be encoded exactly
    @ In, path, str, optional, location of value (for lossy)
    @ Out, encoded, object, JSON-serializable representation
  """
  if value is None or type(value) in (bool, str, int, float):
    return value
  if isinstance(value, np.ndarray):
    kind = value.dtype.kind
    shape = list(value.shape)
    if kind in 'biuf':
      return {'nd': value.dtype.str, 's': shape, 'v': value.ravel().tolist()}
    if kind == 'U':
      return {'nd': value.dtype.str, 's': shape, 'v': value.ravel().tolist()}
    if kind == 'S':
      return {'nd': value.dtype.str, 's': shape, 'v': [item.decode('latin-1') for item in value.ravel().tolist()]}
    if kind == 'c':
      flat = value.ravel()
      return {'nd': value.dtype.str, 's': shape, 'v': [flat.real.tolist(), flat.imag.tolist()]}
    if kind in 'mM':
      return {'nd': value.dtype.str, 's': shape, 'v': value.view('i8').ravel().tolist()}
    if kind == 'O':
      return {'nd': '|O', 's': shape,
              'v': [encodeValue(item, lossy, f'{path}[{i}]') for i, item in enumerate(value.ravel().tolist())]}
  elif isinstance(value, np.generic):
    return {'np': encodeValue(np.asarray(value), lossy, path)}
  elif isinstance(value, dict):
    return {'d': [[encodeValue(key, lossy, path), encodeValue(val, lossy, f'{path}.{key}')] for key, val in value.items()]}
  elif isinstance(value, list):
    return [encodeValue(item, lossy, f'{path}[{i}]') for i, item in enumerate(value)]
  elif isinstance(value, tuple):
    return {'t': [encodeValue(item, lossy, f'{path}[{i}]') for i, item in enumerate(value)]}
  elif isinstance(value, (set, frozenset)):
    return {'set': [encodeValue(item, lossy, path) for item in value]}
  elif isinstance(value, (bool, str, int, float)):
    return value
  if lossy is not None:
    lossy.append(path)
  return {'x': type(value).__name__}

def decodeValue(obj):
  """
    Inverse of encodeValue.
    @ In, obj, object, encoded value
    @ Out, value, object, decoded value
  """
  if isinstance(obj, list):
    return [decodeValue(item) for item in obj]
  if not isinstance(obj, dict):
    return obj
  if 'nd' in obj:
    dtype = np.dtype(obj['nd'])
    shape = tuple(obj['s'])
    kind = dtype.kind
    if kind in 'biufU':
      return np.array(obj['v'], dtype=dtype).reshape(shape)
    if kind == 'S':
      return np.array([item.encode('latin-1') for item in obj['v']], dtype=dtype).reshape(shape)
    if kind == 'c':
      flat = np.array(obj['v'][0], dtype=float) + 1j * np.array(obj['v'][1], dtype=float)
      return flat.astype(dtype).reshape(shape)
    if kind in 'mM':
      return np.array(obj['v'], dtype='i8').view(dtype).reshape(shape)
    out = np.empty(len(obj['v']), dtype=object)
    for i, item in enumerate(obj['v']):
      out[i] = decodeValue(item)
    return out.reshape(shape)
  if 'np' in obj:
    return decodeValue(obj['np'])[()]
  if 'd' in obj:
    return dict((_hashable(decodeValue(key)), decodeValue(val)) for key, val in obj['d'])
  if 't' in obj:
    return tuple(decodeValue(item) for item in obj['t'])
  if 'set' in obj:
    return set(_hashable(decodeValue(item)) for item in obj['set'])
  if 'x' in obj:
    return f'<not recorded: {obj["x"]}>'
  raise CheckpointFormatError(f'Unknown encoded value: {list(obj.keys())}')

def _hashable(value):
  """
    Makes a decoded dict key or set item hashable again (lists come from encoded lists).
    @ In, value, object, decoded value
    @ Out, value, object, hashable equivalent
  """
  if isinstance(value, list):
    return tuple(_hashable(item) for item in value)
  return value

def describeValue(value):
  """
    Human-readable rendering of a value for divergence messages: repr, plus the exact float bits.
    @ In, value, object, value (decoded)
    @ Out, text, str, description
  """
  arr = np.asarray(value)
  if arr.dtype.kind == 'f' and arr.size == 1:
    val = float(arr.ravel()[0])
    return f'{val!r} ({val.hex()})'
  return repr(value)

#
# Submissions
#
_SUBMISSION_SKIP = ('SampledVars', 'batchInfo', 'prefix')

def submissionMembers(info):
  """
    Lists the individual runs of a submission (one, or the members of a batch).
    @ In, info, dict, sampler inputInfo as passed to the model
    @ Out, members, list(dict), one inputInfo per run
  """
  if info.get('batchMode', False) and 'batchInfo' in info:
    return list(info['batchInfo']['batchRealizations'])
  return [info]

def _canonical(value):
  """
    Order-independent canonical form of a value for digests (dict keys and sets sorted).
    @ In, value, object, value
    @ Out, canonical, object, JSON-serializable canonical form
  """
  if isinstance(value, dict):
    return [[str(key), _canonical(val)] for key, val in sorted(value.items(), key=lambda item: str(item[0]))]
  if isinstance(value, (set, frozenset)):
    return sorted((_canonical(item) for item in value), key=repr)
  if isinstance(value, (list, tuple)):
    return [_canonical(item) for item in value]
  if isinstance(value, np.ndarray):
    if value.dtype.kind == 'O':
      return [value.dtype.str, list(value.shape), [_canonical(item) for item in value.ravel().tolist()]]
    return [value.dtype.str, list(value.shape), encodeValue(value)['v'] if value.dtype.kind in 'biufUS' else repr(value)]
  if isinstance(value, np.generic):
    return _canonical(np.asarray(value))
  if value is None or isinstance(value, (bool, int, float, str)):
    return value
  return type(value).__name__

def _infoDigest(member):
  """
    Digest of the metadata of one submitted run other than its prefix and sampled values.
    @ In, member, dict, inputInfo of one run
    @ Out, digest, str, hexadecimal digest
  """
  rest = dict((key, val) for key, val in member.items() if key not in _SUBMISSION_SKIP)
  text = json.dumps(_canonical(rest), allow_nan=True)
  return hashlib.sha256(text.encode()).hexdigest()[:16]

def memberKey(member):
  """
    Key of one submitted run: its sampled values and metadata. The members of a batch share their
    prefix, so a recorded collection is matched to the submitted runs by prefix and key.
    @ In, member, dict, inputInfo of one run (or the metadata of its finished job)
    @ Out, key, str, hexadecimal key
  """
  text = json.dumps(_canonical(dict(member.get('SampledVars', {}))), allow_nan=True) + _infoDigest(member)
  return hashlib.sha256(text.encode()).hexdigest()[:16]

def varsKey(member):
  """
    Key of the sampled values of one run only. Within a batch of an optimizer the other metadata of a
    run follows from its sampled values, so two members with equal keys are interchangeable.
    @ In, member, dict, inputInfo of one run (or the metadata of its finished job)
    @ Out, key, str, hexadecimal key
  """
  text = json.dumps(_canonical(dict(member.get('SampledVars', {}))), allow_nan=True)
  return hashlib.sha256(text.encode()).hexdigest()[:16]

def submissionPayload(info, restartHit):
  """
    Builds the payload of an S record from the inputInfo the sampler produced.
    @ In, info, dict, sampler inputInfo (as submitted)
    @ In, restartHit, bool, True if the point was found in a <Restart> DataObject
    @ Out, payload, dict, S record payload
  """
  members = []
  for member in submissionMembers(info):
    members.append({'prefix': str(member.get('prefix')),
                    'vars': encodeValue(dict(member.get('SampledVars', {}))),
                    'info': _infoDigest(member)})
  batchId = info['batchInfo']['batchId'] if info.get('batchMode', False) and 'batchInfo' in info else info.get('batchId')
  return {'batch': bool(info.get('batchMode', False)), 'batchId': encodeValue(batchId),
          'restartHit': bool(restartHit), 'members': members}

def compareSubmission(payload, info):
  """
    Compares a regenerated submission with a recorded one.
    @ In, payload, dict, recorded S record payload
    @ In, info, dict, regenerated sampler inputInfo
    @ Out, difference, str or None, description of the first difference, None if identical
  """
  members = submissionMembers(info)
  logged = payload['members']
  if bool(info.get('batchMode', False)) != payload['batch']:
    return f'batch mode: recorded {payload["batch"]}, now {bool(info.get("batchMode", False))}'
  if len(members) != len(logged):
    return f'number of runs in the submission: recorded {len(logged)}, now {len(members)}'
  for i, (member, record) in enumerate(zip(members, logged)):
    prefix = str(member.get('prefix'))
    where = f'run {i} of the submission' if len(members) > 1 else 'the submission'
    if prefix != record['prefix']:
      return f'{where}: prefix recorded "{record["prefix"]}", now "{prefix}"'
    recorded = decodeValue(record['vars'])
    current = dict(member.get('SampledVars', {}))
    for var in sorted(set(recorded) | set(current)):
      if var not in current:
        return f'{where} (prefix "{prefix}"): variable "{var}" was sampled in the recorded run but is not now'
      if var not in recorded:
        return f'{where} (prefix "{prefix}"): variable "{var}" is sampled now but was not in the recorded run'
      if json.dumps(encodeValue(current[var]), allow_nan=True) != json.dumps(encodeValue(recorded[var]), allow_nan=True):
        return (f'{where} (prefix "{prefix}"): variable "{var}" recorded {describeValue(recorded[var])}, '
                f'now {describeValue(current[var])}')
    if _infoDigest(member) != record['info']:
      return (f'{where} (prefix "{prefix}"): the sampled values are equal but the submission metadata '
              '(probability weights, batch or trajectory information) differs')
  return None

#
# Finished runs and collections
#
def _jobEntry(job):
  """
    Recorded form of one finished job: identity, return code and the evaluation the model returned.
    @ In, job, Runner, finished job
    @ Out, entry, dict, JSON-serializable entry
  """
  lossy = []
  metadata = job.getMetadata() or {}
  evaluation = job.getEvaluation() if job.getReturnCode() == 0 else None
  entry = {'id': job.identifier, 'prefix': str(metadata.get('prefix', job.identifier)), 'key': memberKey(metadata),
           'rc': int(job.getReturnCode()), 'eval': encodeValue(evaluation, lossy, 'evaluation')}
  if lossy:
    entry['lossy'] = lossy
  return entry

def memberPayload(job, run):
  """
    Builds the payload of a J record: one finished member of a batch, recorded when the step first
    sees it finished, before its batch is complete.
    @ In, job, Runner, the finished member
    @ In, run, int, index of the member in the batch as the optimizer submitted it
    @ Out, payload, dict, J record payload
  """
  payload = _jobEntry(job)
  payload['group'] = str(job.groupId)
  payload['run'] = int(run)
  return payload

def collectionPayload(jobs, isBatch):
  """
    Builds the payload of a C record from finished jobs, before the step processes them. A single run
    carries its evaluation; the members of a batch carry only their index in the batch, in the order
    the step received them, since their evaluations are in their J records.
    @ In, jobs, list(Runner), finished job(s), in the order the step received them
    @ In, isBatch, bool, True if the jobs are one finished batch (each has its journalRun index)
    @ Out, payload, dict, C record payload (without the cancel list and random state)
  """
  if not isBatch:
    return {'batch': False, 'jobs': [_jobEntry(job) for job in jobs]}
  records = [{'id': job.identifier, 'run': int(job.journalRun), 'rc': int(job.getReturnCode())} for job in jobs]
  return {'batch': True, 'group': str(jobs[0].groupId), 'jobs': records}

class FinishedMembers:
  """
    Replay side of the J records: the finished members of each batch that has not been collected yet,
    in the order they were recorded. A member recorded twice is refused, so no evaluation is counted
    twice; a member whose record was lost (torn last record, or a stop between two member records) is
    simply not here, and the step runs it again.
  """
  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    self._groups = {}  # group -> {run index: J payload}, in recording order

  def add(self, payload):
    """
      Adds one recorded member.
      @ In, payload, dict, J record payload
      @ Out, None
    """
    group = self._groups.setdefault(payload['group'], {})
    if payload['run'] in group:
      raise CheckpointDiverged(f'run {payload["run"]} of batch "{payload["group"]}" is recorded as finished twice')
    group[payload['run']] = payload

  def collect(self, payload):
    """
      Takes the recorded members a C record of a batch collects, in its order.
      @ In, payload, dict, C record payload of a batch
      @ Out, members, list(dict), J payloads in collection order
    """
    group = self._groups.get(payload['group'], {})
    members = []
    for job in payload['jobs']:
      member = group.pop(job['run'], None)
      if member is None:
        raise CheckpointDiverged(f'the recorded collection of batch "{payload["group"]}" includes run {job["run"]}, '
                                 'which has no record of having finished')
      if member['rc'] != job['rc']:
        raise CheckpointDiverged(f'run {job["run"]} of batch "{payload["group"]}" finished with return code '
                                 f'{member["rc"]} but was collected with return code {job["rc"]}')
      members.append(member)
    if not group:
      self._groups.pop(payload['group'], None)
    return members

  def discard(self, group):
    """
      Forgets the recorded members of a batch (for example a cancelled one).
      @ In, group, str, batch id
      @ Out, None
    """
    self._groups.pop(group, None)

  def pending(self):
    """
      The recorded members of batches that were not collected, in recording order.
      @ In, None
      @ Out, pending, dict, {group: [J payload]}
    """
    return dict((group, list(members.values())) for group, members in self._groups.items() if members)

#
# Header information
#
def _gitInfo(path):
  """
    Commit and dirty flag of the git checkout containing path, if any.
    @ In, path, str, a directory
    @ Out, info, dict, {'commit': str or None, 'dirty': bool or None}
  """
  info = {'commit': None, 'dirty': None}
  try:
    out = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10)
    if out.returncode == 0:
      info['commit'] = out.stdout.strip()
      status = subprocess.run(['git', '-C', path, 'status', '--porcelain', '--untracked-files=no'],
                              capture_output=True, text=True, timeout=10)
      if status.returncode == 0:
        info['dirty'] = bool(status.stdout.strip())
  except (OSError, subprocess.SubprocessError):
    pass
  return info

def softwareInfo():
  """
    Versions of the software that wrote a checkpoint (informational, shown in messages).
    @ In, None
    @ Out, info, dict, versions
  """
  import xarray
  ravenDir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
  info = {'raven': _gitInfo(ravenDir),
          'python': sys.version.split()[0],
          'numpy': np.__version__,
          'xarray': xarray.__version__}
  return info

#
# Writer
#
class CheckpointWriter:
  """
    Appends the events of one MultiRun step to a checkpoint file. Records are framed with their kind,
    length and CRC32 and are never rewritten, so an interruption can only leave a torn last record.
    The writer always writes to <path>.inprogress; promote() makes it the checkpoint, keeping the
    previous file as <path>.prev. A new run promotes immediately; a resumed run promotes once the
    replay has consumed the previous checkpoint, so an interruption during the replay leaves the
    previous checkpoint untouched.
  """
  def __init__(self, path, header):
    """
      Creates the in-progress file and writes the header.
      @ In, path, str, checkpoint file path
      @ In, header, dict, JSON-serializable header
      @ Out, None
    """
    self.path = path
    self.inProgressPath = path + '.inprogress'
    self.promoted = False
    self.numRecords = 0
    self._lastSync = time.time()
    abortAfter = os.environ.get(ABORT_ENV, '').strip()
    self._abortAfter = int(abortAfter) if abortAfter else None
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    header = dict(header)
    header['format'] = f'{FORMAT_MAJOR}.{FORMAT_MINOR}'
    self._file = open(self.inProgressPath, 'wb')
    self._file.write(MAGIC + str(FORMAT_MAJOR).encode() + b'\n')
    self._file.write(json.dumps(header, indent=1, allow_nan=True).encode() + HEADER_END)
    self.sync(force=True)

  def append(self, kind, payload):
    """
      Appends one event record.
      @ In, kind, bytes, b'S', b'J', b'C' or b'E'
      @ In, payload, dict, event content (JSON-serializable)
      @ Out, None
    """
    body = zlib.compress(json.dumps(payload, allow_nan=True, separators=(',', ':')).encode(), 6)
    self.appendRaw(kind, body)

  def appendRaw(self, kind, body):
    """
      Appends one record whose payload is already compressed (used to copy replayed records).
      @ In, kind, bytes, record kind
      @ In, body, bytes, compressed payload
      @ Out, None
    """
    assert kind in RECORD_KINDS
    self._file.write(kind + len(body).to_bytes(8, 'little') + zlib.crc32(body).to_bytes(4, 'little') + body)
    self.numRecords += 1
    self._file.flush()
    self.sync()
    if self._abortAfter is not None and self.numRecords >= self._abortAfter:
      self.sync(force=True)
      sys.stdout.write(f'\n{ABORT_ENV}: stopping the process after checkpoint record {self.numRecords} (test hook)\n')
      sys.stdout.flush()
      os._exit(ABORT_EXIT_CODE)

  def sync(self, force=False):
    """
      Flushes the file to disk, at most once per second unless forced.
      @ In, force, bool, optional, sync now
      @ Out, None
    """
    now = time.time()
    if force or now - self._lastSync >= _SYNC_INTERVAL:
      self._file.flush()
      os.fsync(self._file.fileno())
      self._lastSync = now

  def promote(self):
    """
      Makes the in-progress file the checkpoint, keeping the previous checkpoint as <path>.prev.
      @ In, None
      @ Out, None
    """
    if self.promoted:
      return
    self.sync(force=True)
    if os.name == 'nt':
      # an open file cannot be renamed on Windows: close, rename, reopen for appending
      self._file.close()
    if os.path.exists(self.path):
      # keep the previous checkpoint as <path>.prev without ever removing <path>: link (or copy) it
      # first, so that <path> is a complete checkpoint (the old one, then the new one) at every moment
      prevTmp = f'{self.path}.prev.{os.getpid()}.tmp'
      try:
        os.link(self.path, prevTmp)
      except OSError:
        shutil.copyfile(self.path, prevTmp)
      os.replace(prevTmp, self.path + '.prev')
    os.replace(self.inProgressPath, self.path)
    if os.name == 'nt':
      self._file = open(self.path, 'ab')
    self.promoted = True

  def close(self):
    """
      Syncs and closes the file.
      @ In, None
      @ Out, None
    """
    if not self._file.closed:
      self.sync(force=True)
      self._file.close()

#
# Reader
#
class CheckpointReader:
  """
    Reads a checkpoint file: header and framed records. A short or corrupt last record (an
    interrupted write) is dropped and reported; corruption anywhere else is an error.
  """
  def __init__(self, path):
    """
      Reads and checks the file.
      @ In, path, str, checkpoint file path
      @ Out, None
    """
    self.path = path
    with open(path, 'rb') as handle:
      data = handle.read()
    if data.startswith(HDF5_SIGNATURE):
      raise CheckpointLegacyError(
          f'"{path}" was written by <writeCheckpoint>, which RAVEN no longer reads. Start the run again '
          'with <checkpoint>. (Old restart files cannot be converted: they lack the random-number state, '
          'the evaluation history and the state of most optimizers, so no resume from them can equal an '
          'uninterrupted run.)')
    if not data.startswith(MAGIC):
      raise CheckpointFormatError(f'"{path}" is not a RAVEN checkpoint file (missing "{MAGIC.decode().strip()}" signature).')
    lineEnd = data.find(b'\n')
    try:
      major = int(data[len(MAGIC):lineEnd])
    except ValueError as err:
      raise CheckpointFormatError(f'"{path}": unreadable checkpoint format line.') from err
    if major != FORMAT_MAJOR:
      raise CheckpointFormatError(f'"{path}": checkpoint format {major}, this RAVEN reads format {FORMAT_MAJOR}.')
    headerEnd = data.find(HEADER_END, lineEnd)
    if headerEnd < 0:
      raise CheckpointFormatError(f'"{path}": the checkpoint header is incomplete.')
    try:
      self.header = json.loads(data[lineEnd + 1:headerEnd].decode())
    except ValueError as err:
      raise CheckpointFormatError(f'"{path}": the checkpoint header is not valid JSON ({err}).') from err
    self._records = []
    self.tornBytes = 0
    offset = headerEnd + len(HEADER_END)
    size = len(data)
    while offset < size:
      if size - offset < _FRAME:
        self.tornBytes = size - offset
        break
      kind = data[offset:offset + 1]
      length = int.from_bytes(data[offset + 1:offset + 9], 'little')
      crc = int.from_bytes(data[offset + 9:offset + 13], 'little')
      end = offset + _FRAME + length
      if end > size:
        self.tornBytes = size - offset
        break
      body = data[offset + _FRAME:end]
      if zlib.crc32(body) != crc or kind not in RECORD_KINDS:
        if end == size:
          self.tornBytes = size - offset
          break
        raise CheckpointFormatError(f'"{path}": checkpoint record {len(self._records)} at byte offset {offset} is corrupt (CRC mismatch).')
      self._records.append((kind, body))
      offset = end

  def __len__(self):
    """
      Number of complete records.
      @ In, None
      @ Out, len, int, number of records
    """
    return len(self._records)

  def raw(self, index):
    """
      Raw record.
      @ In, index, int, record index
      @ Out, (kind, body), tuple(bytes, bytes), kind and compressed payload
    """
    return self._records[index]

  def record(self, index):
    """
      Decoded record.
      @ In, index, int, record index
      @ Out, (kind, payload), tuple(str, dict), kind and payload
    """
    kind, body = self._records[index]
    return kind.decode(), json.loads(zlib.decompress(body).decode())

#
# Random state tracking
#
class RandomStateTracker:
  """
    Tracks the process-wide random state between sampler calls. Before each recorded sampler call
    the state digest is compared with the one taken after the previous call; if anything else drew
    random numbers in between (an in-process model, a function), the record also stores the full
    state so that the replay can restore it.
  """
  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    self._last = randomUtils.stateDigest()

  def before(self):
    """
      Random-state fields for the record of the sampler call about to happen.
      @ In, None
      @ Out, fields, dict, {'rng': digest} plus {'rngState': full state} if the state changed outside the sampler
    """
    digest = randomUtils.stateDigest()
    fields = {'rng': digest}
    if digest != self._last:
      fields['rngState'] = randomUtils.getFullState()
    return fields

  def after(self):
    """
      Takes the digest after a sampler call.
      @ In, None
      @ Out, None
    """
    self._last = randomUtils.stateDigest()

  @staticmethod
  def replay(payload):
    """
      Sets or checks the random state before a replayed sampler call.
      @ In, payload, dict, record payload
      @ Out, ok, bool, False if the current state differs from the recorded one (and none was stored)
    """
    if 'rngState' in payload:
      randomUtils.setFullState(payload['rngState'])
      return True
    return randomUtils.stateDigest() == payload['rng']

def nowIso():
  """
    Current local time as ISO text.
    @ In, None
    @ Out, now, str, time
  """
  return datetime.datetime.now().isoformat(timespec='seconds')
