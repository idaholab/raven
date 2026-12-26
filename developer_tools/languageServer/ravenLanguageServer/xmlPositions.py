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
  A tolerant XML reader that keeps source positions for the language server.

  xml.etree drops line and column information, and stops at the first error. An editor needs both: the
  range of every element, attribute and text node, and a usable tree while the user is still typing.
  This module scans the text itself and returns a tree of Node objects whose positions are 0-based
  (line, character) pairs, as LSP expects. Malformed input gives a partial tree plus a list of problems.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import re

_NAME = r'[A-Za-z_:][-A-Za-z0-9_.:]*'
_TAG_OPEN = re.compile(r'<(%s)' % _NAME)
_ATTR = re.compile(r'\s*(%s)\s*(=\s*("[^"]*"|\'[^\']*\'))?' % _NAME)

class Range:
  """
    A half-open range of text, as 0-based (line, character) pairs.
  """
  __slots__ = ('start', 'end')

  def __init__(self, start, end):
    """
      Constructor.
      @ In, start, tuple(int, int), start position
      @ In, end, tuple(int, int), end position
      @ Out, None
    """
    self.start = start
    self.end = end

  def contains(self, position):
    """
      Whether a position lies inside this range (end inclusive, so the cursor after a word counts).
      @ In, position, tuple(int, int), position
      @ Out, inside, bool
    """
    return self.start <= tuple(position) <= self.end

  def __repr__(self):
    return 'Range(%s, %s)' % (self.start, self.end)

class Attribute:
  """
    One attribute with the ranges of its name and value.
  """
  __slots__ = ('name', 'value', 'nameRange', 'valueRange')

  def __init__(self, name, value, nameRange, valueRange):
    """
      Constructor.
      @ In, name, str, attribute name
      @ In, value, str or None, attribute value (None while the user has not typed one yet)
      @ In, nameRange, Range, range of the name
      @ In, valueRange, Range or None, range of the value inside the quotes
      @ Out, None
    """
    self.name = name
    self.value = value
    self.nameRange = nameRange
    self.valueRange = valueRange

class Node:
  """
    One element with its attributes, children, text, and source ranges.
  """
  def __init__(self, tag, parent=None):
    """
      Constructor.
      @ In, tag, str, element name
      @ In, parent, Node, optional, parent element
      @ Out, None
    """
    self.tag = tag
    self.parent = parent
    self.children = []
    self.attributes = {}
    self.text = ''
    self.textRange = None
    self.range = None            # whole element, from '<' to the end of its closing tag
    self.tagRange = None         # the tag name in the opening tag
    self.openTagRange = None     # the whole opening tag
    self.closed = False          # False while the closing tag has not been typed

  def get(self, name, default=None):
    """
      Attribute value.
      @ In, name, str, attribute name
      @ In, default, any, value when missing
      @ Out, value, str
    """
    attribute = self.attributes.get(name)
    return attribute.value if attribute is not None and attribute.value is not None else default

  def path(self):
    """
      Tags from the root to this node.
      @ In, None
      @ Out, path, list(str)
    """
    out, node = [], self
    while node is not None:
      out.append(node.tag)
      node = node.parent
    return out[::-1]

  def iter(self):
    """
      This node and all its descendants, depth first.
      @ In, None
      @ Out, nodes, generator of Node
    """
    yield self
    for child in self.children:
      yield from child.iter()

  def __repr__(self):
    return 'Node(<%s> %s)' % (self.tag, self.range)

class Document:
  """
    A parsed document: the root node, the problems found, and helpers to turn offsets into positions.
  """
  def __init__(self, text):
    """
      Parse text.
      @ In, text, str, the XML text
      @ Out, None
    """
    self.text = text
    self._lineStarts = [0] + [m.end() for m in re.finditer(r'\n', text)]
    self.root = None
    self.problems = []           # [(Range, message)] for malformed XML
    self._parse()

  def position(self, offset):
    """
      Offset in the text -> (line, character).
      @ In, offset, int, character offset
      @ Out, position, tuple(int, int)
    """
    lo, hi = 0, len(self._lineStarts) - 1
    while lo < hi:
      mid = (lo + hi + 1) // 2
      if self._lineStarts[mid] <= offset:
        lo = mid
      else:
        hi = mid - 1
    return (lo, offset - self._lineStarts[lo])

  def offset(self, position):
    """
      (line, character) -> offset in the text.
      @ In, position, tuple(int, int)
      @ Out, offset, int
    """
    line, character = position
    if line >= len(self._lineStarts):
      return len(self.text)
    return min(self._lineStarts[line] + character, len(self.text))

  def _range(self, start, end):
    """
      Range from two offsets.
      @ In, start, int
      @ In, end, int
      @ Out, range, Range
    """
    return Range(self.position(start), self.position(end))

  def _parse(self):
    """
      Scan the text into nodes. Tolerant: unclosed tags close at the end of the text, and stray closing tags
      are reported and skipped.
      @ In, None
      @ Out, None
    """
    text, i, n = self.text, 0, len(self.text)
    stack = []
    while i < n:
      lt = text.find('<', i)
      if lt < 0:
        self._addText(stack, i, n)
        break
      if lt > i:
        self._addText(stack, i, lt)
      if text.startswith('<!--', lt):
        end = text.find('-->', lt + 4)
        i = n if end < 0 else end + 3
        if end < 0:
          self.problems.append((self._range(lt, n), 'comment is not closed'))
        continue
      if text.startswith('<?', lt) or text.startswith('<!', lt):
        end = text.find('>', lt)
        i = n if end < 0 else end + 1
        continue
      if text.startswith('</', lt):
        end = text.find('>', lt)
        stop = n if end < 0 else end + 1
        name = text[lt + 2:(end if end >= 0 else n)].strip()
        match = next((k for k in range(len(stack) - 1, -1, -1) if stack[k].tag == name), None)
        if match is None:
          self.problems.append((self._range(lt, stop), 'closing tag </%s> has no matching opening tag' % name))
        else:
          for node in stack[match + 1:]:
            self.problems.append((node.tagRange, '<%s> is not closed' % node.tag))
            node.range = Range(node.range.start, self.position(lt))
          node = stack[match]
          node.range = Range(node.range.start, self.position(stop))
          node.closed = True
          del stack[match:]
        i = stop
        continue
      m = _TAG_OPEN.match(text, lt)
      if m is None:
        self.problems.append((self._range(lt, lt + 1), "'<' does not start a tag"))
        i = lt + 1
        continue
      node = Node(m.group(1), stack[-1] if stack else None)
      node.tagRange = self._range(m.start(1), m.end(1))
      j = m.end()
      while j < n:
        am = _ATTR.match(text, j)
        if not am or am.end() == j:
          break
        name = am.group(1)
        if am.group(3) is not None:
          raw = am.group(3)
          vs, ve = am.start(3) + 1, am.end(3) - 1
          node.attributes[name] = Attribute(name, raw[1:-1], self._range(am.start(1), am.end(1)), self._range(vs, ve))
        else:
          node.attributes[name] = Attribute(name, None, self._range(am.start(1), am.end(1)), None)
        j = am.end()
      gt = text.find('>', j)
      if gt < 0:
        node.openTagRange = self._range(lt, n)
        node.range = self._range(lt, n)
        self.problems.append((node.tagRange, 'opening tag <%s> is not finished' % node.tag))
        self._attach(stack, node)
        break
      selfClosing = text[gt - 1] == '/'
      node.openTagRange = self._range(lt, gt + 1)
      node.range = self._range(lt, gt + 1)
      self._attach(stack, node)
      if selfClosing:
        node.closed = True
      else:
        stack.append(node)
      i = gt + 1
    for node in stack:
      self.problems.append((node.tagRange, '<%s> is not closed' % node.tag))
      node.range = Range(node.range.start, self.position(n))

  def _attach(self, stack, node):
    """
      Add a node under the current parent (or as the root).
      @ In, stack, list(Node), open elements
      @ In, node, Node, the new node
      @ Out, None
    """
    if stack:
      stack[-1].children.append(node)
    elif self.root is None:
      self.root = node
    else:
      self.problems.append((node.tagRange, 'only one root element is allowed; found <%s> after <%s>' % (node.tag, self.root.tag)))

  def _addText(self, stack, start, end):
    """
      Record the text content of the current element (first non-blank run, with its range).
      @ In, stack, list(Node), open elements
      @ In, start, int, offset
      @ In, end, int, offset
      @ Out, None
    """
    if not stack:
      return
    chunk = self.text[start:end]
    stripped = chunk.strip()
    if not stripped:
      return
    node = stack[-1]
    lead = len(chunk) - len(chunk.lstrip())
    s, e = start + lead, start + lead + len(stripped)
    if node.textRange is None:
      node.text = stripped
      node.textRange = self._range(s, e)
    else:
      node.text += ' ' + stripped
      node.textRange = Range(node.textRange.start, self.position(e))

  def nodeAt(self, position):
    """
      The innermost element whose range contains a position.
      @ In, position, tuple(int, int)
      @ Out, node, Node or None
    """
    if self.root is None:
      return None
    best = None
    for node in self.root.iter():
      if node.range is not None and node.range.contains(position):
        best = node
    return best

def expandExternalXML(doc, deckDir, maxDepth=10):
  """
    Replace every <ExternalXML node="X" xmlToLoad="file"> with the root <X> of that file, as RAVEN does
    (utils/xmlUtils.expandExternalXML; paths relative to the deck directory, see Driver.py). Included
    nodes keep a .sourceFile attribute so diagnostics inside them are reported against the right file.
    @ In, doc, Document, the parsed deck (modified in place)
    @ In, deckDir, str, directory of the deck
    @ In, maxDepth, int, optional, guard against include cycles
    @ Out, problems, list((Range, str)), include problems, ranged on the <ExternalXML> node
  """
  import os
  problems = []
  def expand(node, baseDir, depth, stack):
    for i, child in enumerate(list(node.children)):
      if child.tag == 'ExternalXML':
        target, name = child.get('xmlToLoad', '').strip(), child.get('node', '').strip()
        where = child.attributes['xmlToLoad'].valueRange if 'xmlToLoad' in child.attributes else child.tagRange
        if not target or not name:
          problems.append((child.tagRange, '<ExternalXML> needs both node="..." and xmlToLoad="..."'))
          continue
        path = os.path.expanduser(target)
        path = path if os.path.isabs(path) else os.path.normpath(os.path.join(baseDir, path))
        if not os.path.exists(path):
          problems.append((where, 'External XML file not found: %s' % path))
          continue
        if path in stack or depth >= maxDepth:
          problems.append((where, 'External XML include cycle through %s' % path))
          continue
        with open(path, encoding='utf-8', errors='replace') as handle:
          sub = Document(handle.read())
        if sub.root is None or sub.root.tag != name:
          problems.append((where, 'Root node of %s is <%s>, not <%s>' % (path, sub.root.tag if sub.root else 'nothing', name)))
          continue
        for n in sub.root.iter():
          n.sourceFile = path
        sub.root.parent = node
        sub.root.includedFrom = child
        node.children[i] = sub.root
        expand(sub.root, baseDir, depth + 1, stack + (path,))
      else:
        expand(child, baseDir, depth, stack)
  if doc.root is not None:
    expand(doc.root, deckDir, 0, ())
  return problems
