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
  Support for rook `tests` spec files (the HIT-like [Tests] format).

  The parameters come from rook itself: every Tester and Differ class found the way rook finds them
  (rook/, scripts/TestHarness/testers/, and a plugin's own testers directory), each declaring its
  parameters in get_valid_params(). So completion and checks follow rook, including plugin testers.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import re
import sys

from lsprotocol import types as lsp

from . import schemaIndex
from .validation import Problem, ERROR, WARNING, INFO
from .xmlPositions import Range

_REGISTRY = None

def pluginLocations(root):
  """
    Plugin folders from plugins/plugin_directory.xml (as RAVEN's PluginManager reads it), or the plugins/ subfolders.
    @ In, root, str, RAVEN root
    @ Out, locations, list(str)
  """
  import xml.etree.ElementTree as ET
  catalogue = os.path.join(root, 'plugins', 'plugin_directory.xml')
  if os.path.exists(catalogue):
    try:
      return [p.findtext('location').strip() for p in ET.parse(catalogue).getroot().findall('plugin') if p.findtext('location')]
    except ET.ParseError:
      pass
  folder = os.path.join(root, 'plugins')
  return [os.path.join(folder, d) for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))] if os.path.isdir(folder) else []

def registry():
  """
    {'testers': {type: {param: (required, default, help)}}, 'differs': {...}} from rook.
    @ In, None
    @ Out, registry, dict
  """
  global _REGISTRY
  if _REGISTRY is not None:
    return _REGISTRY
  root = schemaIndex.ravenRoot()
  rook = os.path.join(root, 'rook')
  if rook not in sys.path:
    sys.path.insert(0, rook)
  saved = sys.stdout
  sys.stdout = sys.stderr
  try:
    # rook/main.py parses the command line when imported, so its discovery loop (get_testers_and_differs) is
    # repeated here with the same rule: every subclass of Tester / Differ defined in a .py file of the folder
    import inspect
    import Tester as rookTester
    def discover(directory):
      found, diffs = {}, {}
      if not os.path.isdir(directory):
        return found, diffs
      if directory not in sys.path:
        sys.path.append(directory)
      for filename in os.listdir(directory):
        if filename.endswith('.py') and not filename.startswith('__') and filename != 'main.py':
          try:
            module = __import__(filename[:-3])
          except Exception:
            continue
          for name, value in module.__dict__.items():
            if inspect.isclass(value) and value is not rookTester.Tester and issubclass(value, rookTester.Tester):
              found[name] = value
            if inspect.isclass(value) and value is not rookTester.Differ and issubclass(value, rookTester.Differ):
              diffs[name] = value
      return found, diffs
    testers, differs = discover(rook)
    dirs = [os.path.join(root, 'scripts', 'TestHarness', 'testers')]
    for location in pluginLocations(root):
      for candidate in ('src/Testers', 'testers', 'src/testers'):
        d = os.path.join(location, candidate)
        if os.path.isdir(d):
          dirs.append(d)
    for d in dirs:
      t, df = discover(d)
      testers.update(t)
      differs.update(df)
  except Exception:                               # rook unavailable: no tests-file support, never a crash
    testers, differs = {}, {}
  finally:
    sys.stdout = saved
  def params(cls):
    store = getattr(cls.get_valid_params(), '_ValidParameters__parameters', {})
    return {name: (p.default is None, p.default, p.help_text) for name, p in store.items()}
  _REGISTRY = {'testers': {k: params(v) for k, v in testers.items()}, 'differs': {k: params(v) for k, v in differs.items()}}
  return _REGISTRY

_CLOSE = re.compile(r'^\s*\[\s*(\.\./)?\s*\]')       # [../] or []
_HEADER = re.compile(r'^\s*\[\s*(\./)?([^\]\s/]+)\s*\]')
_PARAM = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$')

class Block:
  """
    One [./name] ... [../] block.
  """
  def __init__(self, name, line, depth, parent=None):
    """
      Constructor.
      @ In, name, str
      @ In, line, int, header line
      @ In, depth, int
      @ In, parent, Block, optional
      @ Out, None
    """
    self.name = name
    self.line = line
    self.endLine = line
    self.depth = depth
    self.parent = parent
    self.params = {}          # name -> (value, line, valueStartCol)
    self.children = []

class TestsSpec:
  """
    A parsed tests file.
  """
  def __init__(self, text, path=None):
    """
      Parse.
      @ In, text, str
      @ In, path, str, optional, file path (to resolve inputs)
      @ Out, None
    """
    self.text = text
    self.path = path
    self.lines = text.split('\n')
    self.root = Block('Tests', 0, 0)
    self.syntaxProblems = []
    stack = [self.root]
    for i, raw in enumerate(self.lines):
      line = raw.split('#', 1)[0]
      if not line.strip():
        continue
      if _CLOSE.match(line):
        if len(stack) > 1:
          stack[-1].endLine = i
          stack.pop()
        elif line.strip() not in ('[]',):
          self.syntaxProblems.append((i, 'closing [../] without an open block'))
        continue
      h = _HEADER.match(line)
      if h:
        name = h.group(2)
        if name == 'Tests' and h.group(1) is None:
          self.root.line = i
          continue
        block = Block(name, i, len(stack), stack[-1])
        stack[-1].children.append(block)
        stack.append(block)
        continue
      p = _PARAM.match(line)
      if p:
        value = p.group(2).strip()
        col = raw.index('=') + 1
        col += len(raw[col:]) - len(raw[col:].lstrip())
        stack[-1].params[p.group(1)] = (value.strip('\'"'), i, col)
    for open_ in stack[1:]:
      self.syntaxProblems.append((open_.line, 'block [./%s] is not closed with [../]' % open_.name))

  def tests(self):
    """
      Top-level test blocks.
      @ In, None
      @ Out, blocks, list(Block)
    """
    return self.root.children

  def problems(self):
    """
      Spec problems: unknown tester/differ types, unknown or missing parameters, inputs that do not exist.
      @ In, None
      @ Out, problems, list(Problem)
    """
    reg = registry()
    out = [Problem(Range((l, 0), (l, len(self.lines[l]))), ERROR, m, 'tests-syntax') for l, m in self.syntaxProblems]
    if not reg['testers']:
      return out
    folder = os.path.dirname(self.path) if self.path else None
    for test in self.tests():
      out += self._check(test, reg['testers'], 'tester')
      # input is a file followed by optional arguments (e.g. 'deck.xml quiet', 'script.py -r'); Unittest takes a module path
      if folder and 'input' in test.params and test.params.get('type', ('',))[0] not in ('Unittest',):
        value, line, col = test.params['input']
        first = value.split()[0] if value.split() else ''
        # a prerequisite test may create the input (e.g. UQTemplate_create writes UQTemplate/new_uq.xml)
        produced = set()
        for prereq in test.params.get('prereq', ('',))[0].split(','):
          other = next((t for t in self.tests() if t.name == prereq.strip()), None)
          if other is not None:
            produced |= set(other.params.get('output', ('',))[0].split())
            for d in other.children:
              produced |= set(d.params.get('output', ('',))[0].split())
        if first and first not in produced and not os.path.exists(os.path.join(folder, first)):
          skipped = ' (this test is skipped, so rook does not notice)' if 'skip' in test.params else ''
          out.append(Problem(Range((line, col), (line, len(self.lines[line]))), ERROR, 'Input "%s" does not exist in %s%s.' % (first, folder, skipped), 'tests-input'))
      for differ in test.children:
        out += self._check(differ, reg['differs'], 'differ')
    return out

  def _check(self, block, kinds, what):
    """
      Check one tester or differ block against rook's parameters.
      @ In, block, Block
      @ In, kinds, dict, type -> params
      @ In, what, str, 'tester' / 'differ'
      @ Out, problems, list(Problem)
    """
    out = []
    header = Range((block.line, 0), (block.line, len(self.lines[block.line])))
    if 'type' not in block.params:
      out.append(Problem(header, ERROR, 'This %s needs a type = ... (one of: %s).' % (what, ', '.join(sorted(kinds))), 'tests-type'))
      return out
    typ, line, col = block.params['type']
    if typ not in kinds:
      out.append(Problem(Range((line, col), (line, len(self.lines[line]))), ERROR, 'Unknown %s type "%s". Known: %s.' % (what, typ, ', '.join(sorted(kinds))), 'tests-type'))
      return out
    allowed = kinds[typ]
    for name, (value, pline, pcol) in block.params.items():
      if name not in allowed:
        out.append(Problem(Range((pline, 0), (pline, len(self.lines[pline]))), WARNING, '"%s" is not a parameter of %s %s; rook ignores it.' % (name, what, typ), 'tests-param'))
    for name, (required, _, _) in allowed.items():
      if required and name not in block.params:
        out.append(Problem(header, ERROR, '%s %s needs "%s".' % (what.capitalize(), typ, name), 'tests-param'))
    return out

  def blockAt(self, line):
    """
      The innermost block containing a line.
      @ In, line, int
      @ Out, block, Block
    """
    best = self.root
    def walk(b):
      nonlocal best
      for c in b.children:
        if c.line <= line <= c.endLine:
          best = c
          walk(c)
    walk(self.root)
    return best

  def deckAt(self, position):
    """
      The deck an `input = ...` line points at, for go-to-definition.
      @ In, position, tuple(int, int)
      @ Out, path, str or None
    """
    line = position[0]
    block = self.blockAt(line)
    entry = block.params.get('input')
    if entry and entry[1] == line and self.path:
      first = entry[0].split()[0] if entry[0].split() else ''
      full = os.path.join(os.path.dirname(self.path), first)
      return full if os.path.exists(full) else None
    return None

  def symbols(self):
    """
      Outline: each test with its type and its differs.
      @ In, None
      @ Out, symbols, list(lsp.DocumentSymbol)
    """
    def rng(b):
      return lsp.Range(start=lsp.Position(line=b.line, character=0), end=lsp.Position(line=b.endLine, character=0))
    out = []
    for t in self.tests():
      kids = [lsp.DocumentSymbol(name=d.name, detail=d.params.get('type', ('',))[0], kind=lsp.SymbolKind.Field, range=rng(d), selection_range=rng(d))
              for d in t.children]
      out.append(lsp.DocumentSymbol(name=t.name, detail=t.params.get('type', ('',))[0], kind=lsp.SymbolKind.Method,
                                    range=rng(t), selection_range=rng(t), children=kids))
    return out

def complete(text, position, path):
  """
    Completion in a tests file: types, parameter names, and input deck paths.
    @ In, text, str
    @ In, position, tuple(int, int)
    @ In, path, str or None
    @ Out, items, list(lsp.CompletionItem)
  """
  reg = registry()
  spec = TestsSpec(text, path)
  line = spec.lines[position[0]] if position[0] < len(spec.lines) else ''
  before = line[:position[1]]
  block = spec.blockAt(position[0])
  isDiffer = block.depth >= 2
  kinds = reg['differs'] if isDiffer else reg['testers']
  K = lsp.CompletionItemKind
  m = re.match(r'^\s*([A-Za-z_]\w*)\s*=\s*(\S*)$', before)
  if m:
    key = m.group(1)
    if key == 'type':
      return [lsp.CompletionItem(label=k, kind=K.Class) for k in sorted(kinds)]
    if key == 'input' and path:
      folder = os.path.dirname(path)
      decks = []
      for dirpath, _, files in os.walk(folder):
        if '/gold' in dirpath or len(decks) > 400:
          continue
        decks += [os.path.relpath(os.path.join(dirpath, f), folder) for f in files if f.endswith(('.xml', '.py'))]
      return [lsp.CompletionItem(label="'%s'" % d, kind=K.File) for d in sorted(decks)]
    if key in ('heavy', 'skip', 'expected_fail', 'zero_threshold') or key.endswith('_err'):
      return []
    return []
  typ = block.params.get('type', ('',))[0]
  allowed = kinds.get(typ, {})
  if not re.match(r'^\s*\[', before):
    return [lsp.CompletionItem(label=name, kind=K.Property, detail='required' if req else 'default %s' % default,
                               documentation=help_, insert_text='%s = ' % name)
            for name, (req, default, help_) in sorted(allowed.items()) if name not in block.params]
  return []

def formatSpec(text):
  """
    Re-indent a tests file: two spaces per block level, parameters one level inside their block.
    @ In, text, str
    @ Out, formatted, str
  """
  out, depth = [], 0
  for raw in text.split('\n'):
    line = raw.strip()
    if not line:
      out.append('')
      continue
    h = _HEADER.match(line)
    if _CLOSE.match(line):
      depth = max(depth - 1, 0)
      out.append('  ' * depth + line)
      continue
    out.append('  ' * depth + line)
    if h:
      depth += 1
  return '\n'.join(out)
