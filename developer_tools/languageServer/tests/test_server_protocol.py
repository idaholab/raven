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
  End-to-end tests of the RAVEN language server over the real LSP protocol (JSON-RPC on stdio), the way an
  editor talks to it. Each test opens a small deck and checks one feature's reply.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import queue

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.dirname(HERE)

DECK = """<Simulation verbosity="silent">
  <RunInfo>
    <WorkingDir>.</WorkingDir>
    <Sequence>sample, print</Sequence>
  </RunInfo>
  <Distributions>
    <Uniform name="unif">
      <lowerBound>0</lowerBound>
      <upperBound>1</upperBound>
    </Uniform>
  </Distributions>
  <Samplers>
    <MonteCarlo name="mc">
      <samplerInit>
        <limit>10</limit>
      </samplerInit>
      <variable name="x">
        <distribution>unif</distribution>
      </variable>
    </MonteCarlo>
  </Samplers>
  <Models>
    <ExternalModel name="model" subType="" ModuleToLoad="model.py">
      <variables>x,y</variables>
    </ExternalModel>
  </Models>
  <DataObjects>
    <PointSet name="out">
      <Input>x</Input>
      <Output>y</Output>
    </PointSet>
    <PointSet name="placeholder"/>
  </DataObjects>
  <OutStreams>
    <Print name="dump">
      <type>csv</type>
      <source>out</source>
    </Print>
  </OutStreams>
  <Steps>
    <MultiRun name="sample">
      <Input class="DataObjects" type="PointSet">placeholder</Input>
      <Model class="Models" type="ExternalModel">model</Model>
      <Sampler class="Samplers" type="MonteCarlo">mc</Sampler>
      <Output class="DataObjects" type="PointSet">out</Output>
    </MultiRun>
    <IOStep name="print">
      <Input class="DataObjects" type="PointSet">out</Input>
      <Output class="OutStreams" type="Print">dump</Output>
    </IOStep>
  </Steps>
</Simulation>
"""

class Client:
  """
    Minimal LSP client over the server's stdio.
  """
  def __init__(self):
    env = dict(os.environ, RAVEN_IGNORE_VERSIONS='1')
    self.proc = subprocess.Popen([sys.executable, '-m', 'ravenLanguageServer'], cwd=SERVER_DIR, env=env,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    self.next = 0
    self.replies = {}
    self.notes = queue.Queue()
    self.cv = threading.Condition()
    threading.Thread(target=self._read, daemon=True).start()

  def _read(self):
    out = self.proc.stdout
    while True:
      header = b''
      while not header.endswith(b'\r\n\r\n'):
        ch = out.read(1)
        if not ch:
          return
        header += ch
      length = int([l for l in header.decode().split('\r\n') if l.lower().startswith('content-length')][0].split(':')[1])
      msg = json.loads(out.read(length))
      if 'id' in msg and ('result' in msg or 'error' in msg):
        with self.cv:
          self.replies[msg['id']] = msg
          self.cv.notify_all()
      elif 'method' in msg:
        self.notes.put(msg)

  def _send(self, payload):
    body = json.dumps(payload).encode()
    self.proc.stdin.write(b'Content-Length: %d\r\n\r\n' % len(body) + body)
    self.proc.stdin.flush()

  def request(self, method, params, timeout=180):
    """
      Send a request and wait for its reply.
    """
    self.next += 1
    rid = self.next
    self._send({'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params})
    with self.cv:
      self.cv.wait_for(lambda: rid in self.replies, timeout=timeout)
    msg = self.replies.pop(rid)
    assert 'error' not in msg, msg
    return msg['result']

  def notify(self, method, params):
    """
      Send a notification (no reply).
    """
    self._send({'jsonrpc': '2.0', 'method': method, 'params': params})

  def diagnostics(self, uri, timeout=180):
    """
      The next diagnostics published for a document.
    """
    while True:
      msg = self.notes.get(timeout=timeout)
      if msg['method'] == 'textDocument/publishDiagnostics' and msg['params']['uri'] == uri:
        return msg['params']['diagnostics']

  def close(self):
    """
      Shut the server down.
    """
    try:
      self.request('shutdown', None, timeout=20)
      self.notify('exit', None)
    finally:
      self.proc.kill()

@pytest.fixture(scope='module')
def session():
  """
    A server with one deck open, and the diagnostics it published for it.
  """
  client = Client()
  client.request('initialize', {'processId': None, 'rootUri': None, 'capabilities': {}})
  client.notify('initialized', {})
  folder = tempfile.mkdtemp(prefix='raven_lsp_')
  with open(os.path.join(folder, 'model.py'), 'w') as handle:
    handle.write('def run(self, inputs):\n  self.y = inputs["x"]\n')
  path = os.path.join(folder, 'deck.xml')
  with open(path, 'w') as handle:
    handle.write(DECK)
  uri = 'file://' + path
  client.notify('textDocument/didOpen', {'textDocument': {'uri': uri, 'languageId': 'raven', 'version': 1, 'text': DECK}})
  diagnostics = client.diagnostics(uri)
  yield client, uri, diagnostics
  client.close()

def _pos(text, needle, offset=0):
  """
    LSP position (line, character) of a needle in the deck, plus an offset.
  """
  i = DECK.index(needle) + offset
  line = DECK[:i].count('\n')
  return {'line': line, 'character': i - (DECK[:i].rfind('\n') + 1)}

def test_clean_deck_has_no_errors(session):
  """
    Clean deck has no errors.
  """
  _, _, diagnostics = session
  errors = [d for d in diagnostics if d['severity'] == 1]
  assert errors == [], errors

def test_completion_lists_samplers_including_plugins_registry(session):
  """
    Completion lists samplers including plugins registry.
  """
  client, uri, _ = session
  # cursor right after '<' inside <Samplers>
  edited = DECK.replace('  <Samplers>\n', '  <Samplers>\n    <\n', 1)
  client.notify('textDocument/didChange', {'textDocument': {'uri': uri, 'version': 2}, 'contentChanges': [{'text': edited}]})
  client.diagnostics(uri)
  line = edited[:edited.index('    <\n')].count('\n')
  items = client.request('textDocument/completion', {'textDocument': {'uri': uri}, 'position': {'line': line, 'character': 5}})['items']
  labels = {i['label'] for i in items}
  assert {'MonteCarlo', 'Grid', 'Stratified'} <= labels
  client.notify('textDocument/didChange', {'textDocument': {'uri': uri, 'version': 3}, 'contentChanges': [{'text': DECK}]})
  client.diagnostics(uri)

def test_completion_offers_entity_names_for_a_reference(session):
  """
    Completion offers entity names for a reference.
  """
  client, uri, _ = session
  items = client.request('textDocument/completion', {'textDocument': {'uri': uri}, 'position': _pos(DECK, '>mc</Sampler>', 1)})['items']
  assert 'mc' in {i['label'] for i in items}

def test_hover_shows_spec_description(session):
  """
    Hover shows spec description.
  """
  client, uri, _ = session
  hover = client.request('textDocument/hover', {'textDocument': {'uri': uri}, 'position': _pos(DECK, 'MonteCarlo name', 2)})
  assert hover and 'MonteCarlo' in hover['contents']['value']

def test_definition_of_a_reference(session):
  """
    Definition of a reference.
  """
  client, uri, _ = session
  locations = client.request('textDocument/definition', {'textDocument': {'uri': uri}, 'position': _pos(DECK, '>mc</Sampler>', 1)})
  assert len(locations) == 1
  assert locations[0]['range']['start']['line'] == DECK[:DECK.index('<MonteCarlo name="mc">')].count('\n')

def test_references_of_a_definition(session):
  """
    References of a definition.
  """
  client, uri, _ = session
  refs = client.request('textDocument/references', {'textDocument': {'uri': uri}, 'position': _pos(DECK, 'name="out"', 6),
                                                    'context': {'includeDeclaration': False}})
  # out: Output of sample, Input of print, and the <source> is text not a class reference
  assert len(refs) == 2

def test_rename_updates_definition_and_references(session):
  """
    Rename updates definition and references.
  """
  client, uri, _ = session
  edit = client.request('textDocument/rename', {'textDocument': {'uri': uri}, 'position': _pos(DECK, 'name="mc"', 6), 'newName': 'monte'})
  assert len(edit['changes'][uri]) == 2

def test_outline(session):
  """
    Outline.
  """
  client, uri, _ = session
  symbols = client.request('textDocument/documentSymbol', {'textDocument': {'uri': uri}})
  assert [s['name'] for s in symbols] == ['RunInfo', 'Distributions', 'Samplers', 'Models', 'DataObjects', 'OutStreams', 'Steps']

def test_errors_are_reported_where_they_are(session):
  """
    Errors are reported where they are.
  """
  client, uri, _ = session
  broken = DECK.replace('<limit>10</limit>', '<limit>ten</limit>').replace('>mc</Sampler>', '>nope</Sampler>')
  client.notify('textDocument/didChange', {'textDocument': {'uri': uri, 'version': 9}, 'contentChanges': [{'text': broken}]})
  diagnostics = client.diagnostics(uri)
  errors = [d for d in diagnostics if d['severity'] == 1]
  lines = {d['range']['start']['line'] for d in errors}
  assert broken[:broken.index('ten')].count('\n') in lines            # bad integer
  assert broken[:broken.index('nope')].count('\n') in lines           # unresolved Sampler
  client.notify('textDocument/didChange', {'textDocument': {'uri': uri, 'version': 10}, 'contentChanges': [{'text': DECK}]})
  client.diagnostics(uri)

def test_multirun_input_output_conflict(session):
  """
    Multirun input output conflict.
  """
  client, uri, _ = session
  broken = DECK.replace('<Input class="DataObjects" type="PointSet">placeholder</Input>', '<Input class="DataObjects" type="PointSet">out</Input>')
  client.notify('textDocument/didChange', {'textDocument': {'uri': uri, 'version': 11}, 'contentChanges': [{'text': broken}]})
  diagnostics = client.diagnostics(uri)
  assert any(d.get('code') == 'step-io' for d in diagnostics)
  client.notify('textDocument/didChange', {'textDocument': {'uri': uri, 'version': 12}, 'contentChanges': [{'text': DECK}]})
  client.diagnostics(uri)

def test_hover_uses_the_user_manual_where_the_spec_has_no_text(session):
  """
    Hover uses the user manual where the spec has no text.
  """
  # MonteCarlo, samplerInit and ExternalModel have no spec description; their docs live in doc/user_manual
  client, uri, _ = session
  for needle, expected in (('<MonteCarlo name', 'Monte-Carlo'), ('<samplerInit', '<limit>'), ('<ExternalModel name', 'external model')):
    hover = client.request('textDocument/hover', {'textDocument': {'uri': uri}, 'position': _pos(DECK, needle, 2)})
    text = hover['contents']['value']
    assert expected.lower() in text.lower(), (needle, text[:300])
    assert '\\textbf' not in text and '\\xmlNode' not in text, text[:300]
