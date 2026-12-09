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
  Documentation from the RAVEN user manual (doc/user_manual/*.tex) for hovers, and LaTeX -> Markdown.

  Many entities are documented only in the hand-written manual, not in their InputData spec (MonteCarlo,
  samplerInit, ExternalModel, ...). This module reads each manual section and finds the entity it documents:
    1. \\specBlock{...}{Tag} in the section (the manual's own macro naming the XML block),
    2. else a \\label{...} whose last part is the tag (e.g. subsec:models_externalModel),
    3. else the section title without spaces (e.g. "External Model" -> ExternalModel).
  For each entity it keeps the section's opening prose, the descriptions of the nodes the section lists as
  `\\item \\xmlNode{name}, ...`, and the first XML example.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import glob
import os
import re

_SECTION = re.compile(r'^\\(?:(?:sub)*section|paragraph)\*?\{(.*)\}\s*$')
_LABEL = re.compile(r'\\label\{([^}]*)\}')
_SPEC = re.compile(r'\\specBlock\{[^}]*\}\{([^}]*)\}')
_ITEM_NODE = re.compile(r'\\item\s*\\xmlNode\{([^}]+)\}\s*,?')
_ITEM_ATTR = re.compile(r'\\item\s*\\(?:xmlAttr|textbf)\{([^}]+)\}\s*,?')

def _balanced(text, start):
  """
    The {...} group starting at text[start] == '{', and the index after it.
    @ In, text, str
    @ In, start, int
    @ Out, content, str
    @ Out, end, int
  """
  depth, i = 0, start
  while i < len(text):
    if text[i] == '{':
      depth += 1
    elif text[i] == '}':
      depth -= 1
      if depth == 0:
        return text[start + 1:i], i + 1
    i += 1
  return text[start + 1:], len(text)

def _replaceMacro(text, name, render):
  """
    Replace every \\name{arg} with render(arg), braces balanced.
    @ In, text, str
    @ In, name, str, macro name without the backslash
    @ In, render, callable, arg -> replacement
    @ Out, text, str
  """
  out, i, token = [], 0, '\\' + name + '{'
  while True:
    j = text.find(token, i)
    if j < 0:
      out.append(text[i:])
      return ''.join(out)
    out.append(text[i:j])
    arg, i = _balanced(text, j + len(token) - 1)
    out.append(render(arg))

def toMarkdown(tex):
  """
    Readable Markdown from the LaTeX used in RAVEN's manual and spec descriptions.
    @ In, tex, str
    @ Out, text, str
  """
  if not tex:
    return ''
  maths = []
  def keep(m):
    maths.append(m.group(0))
    return '\x00%d\x00' % (len(maths) - 1)
  text = re.sub(r'(?<!\\)%.*', '', tex)                       # comments
  text = re.sub(r'\$\$.*?\$\$|\$[^$]+\$', keep, text, flags=re.S)  # math is rendered by the editor; protect it
  text = re.sub(r'\\begin\{lstlisting\}.*?\\end\{lstlisting\}', '', text, flags=re.S)
  text = re.sub(r'\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}', '', text, flags=re.S)
  for name, render in (('xmlNode', lambda a: '`<%s>`' % a), ('xmlAttr', lambda a: '`%s`' % a),
                       ('xmlString', lambda a: '`%s`' % a), ('xmlDesc', lambda a: '*%s*' % a),
                       ('texttt', lambda a: '`%s`' % a), ('textbf', lambda a: '**%s**' % a),
                       ('textit', lambda a: '*%s*' % a), ('emph', lambda a: '*%s*' % a),
                       ('default', lambda a: ' *(default: %s)*' % a), ('url', lambda a: a),
                       ('href', lambda a: a), ('ref', lambda a: 'the manual'), ('cite', lambda a: ''),
                       ('footnote', lambda a: ''), ('label', lambda a: ''), ('index', lambda a: '')):
    text = _replaceMacro(text, name, render)
  text = re.sub(r'\\item\s*', '\n- ', text)
  text = re.sub(r'\\(begin|end)\{(itemize|enumerate|description)\}', '', text)
  text = re.sub(r'\\(vspace|hspace)\*?\{[^}]*\}|\\itemsep\S*|\\(newline|noindent|centering|par)\b|\\\\', '\n', text)
  text = text.replace("``", '"').replace("''", '"').replace('~', ' ').replace('\\&', '&').replace('\\_', '_').replace('\\%', '%')
  text = re.sub(r'\\[A-Za-z]+\*?(\[[^\]]*\])?', '', text)       # remaining macros
  text = text.replace('{', '').replace('}', '')
  text = re.sub(r'[ \t]+', ' ', text)
  text = re.sub(r'\n\s*\n+', '\n\n', text)
  text = re.sub(r'\*{3,}([^*]+)\*{3,}', r'**\1**', text)          # \textit{\textbf{x}} -> bold
  text = re.sub(r'\x00(\d+)\x00', lambda m: maths[int(m.group(1))], text)
  return '\n'.join(line.strip() for line in text.split('\n')).strip()

class Section:
  """
    One manual section: its title, label, the entity it documents, its text.
  """
  __slots__ = ('title', 'labels', 'specTag', 'body', 'file')

  def __init__(self, title, file):
    self.title = title
    self.labels = []
    self.specTag = None
    self.body = []
    self.file = file

def _sections(folder):
  """
    All sections of the manual's .tex files.
    @ In, folder, str, doc/user_manual
    @ Out, sections, list(Section)
  """
  out = []
  for path in sorted(glob.glob(os.path.join(folder, '*.tex'))):
    with open(path, encoding='utf-8', errors='replace') as handle:
      lines = handle.read().split('\n')
    current = None
    for line in lines:
      m = _SECTION.match(line.strip())
      if m:
        current = Section(m.group(1), os.path.basename(path))
        out.append(current)
        continue
      if current is None:
        continue
      for label in _LABEL.findall(line):
        current.labels.append(label)
      spec = _SPEC.search(line)
      if spec and current.specTag is None:
        current.specTag = spec.group(1).strip()
      current.body.append(line)
  return out

def _keys(section):
  """
    Lower-case names a section may document.
    @ In, section, Section
    @ Out, keys, list(str)
  """
  keys = []
  if section.specTag:
    keys.append(section.specTag.replace(' ', '').lower())
  for label in section.labels:
    tail = re.split(r'[:_]', label)[-1]
    keys.append(tail.lower())
  title = re.sub(r'[^A-Za-z0-9 ]', '', section.title)
  keys.append(title.replace(' ', '').lower())
  if title.lower().endswith((' distribution', ' sampler', ' model', ' step')):
    keys.append(title.rsplit(' ', 1)[0].replace(' ', '').lower())    # "Uniform Distribution" -> uniform
  return keys

def _intro(body):
  """
    The section's opening prose, up to the first list, example or sub-block.
    @ In, body, list(str)
    @ Out, text, str
  """
  text = '\n'.join(body)
  cut = len(text)
  for marker in ('\\specBlock', '\\begin{itemize}', '\\begin{lstlisting}', '\\attrsIntro', 'Example:'):
    k = text.find(marker)
    if k >= 0:
      cut = min(cut, k)
  return toMarkdown(text[:cut])

def _example(body):
  """
    The section's first XML example.
    @ In, body, list(str)
    @ Out, xml, str or None
  """
  m = re.search(r'\\begin\{lstlisting\}(\[[^\]]*\])?\n(.*?)\\end\{lstlisting\}', '\n'.join(body), re.S)
  return m.group(2).strip('\n') if m else None

def _items(body):
  """
    Descriptions of the nodes and attributes a section lists, keyed by name.
    @ In, body, list(str)
    @ Out, nodes, dict, name -> markdown
    @ Out, attrs, dict, name -> markdown
  """
  text = '\n'.join(body)
  nodes, attrs = {}, {}
  for pattern, target in ((_ITEM_NODE, nodes), (_ITEM_ATTR, attrs)):
    for m in pattern.finditer(text):
      name = m.group(1).strip()
      rest = text[m.end():]
      stop = re.search(r'\\item\b|\\end\{itemize\}|\\begin\{itemize\}|\\(sub)*section', rest)
      chunk = rest[:stop.start()] if stop else rest[:1500]
      desc = toMarkdown(chunk)
      if desc and name not in target:
        target[name] = desc
  return nodes, attrs

class ManualIndex:
  """
    Manual documentation by entity tag (lower-case).
  """
  def __init__(self, folder):
    """
      Read the manual.
      @ In, folder, str, doc/user_manual
      @ Out, None
    """
    self.entities = {}
    if not os.path.isdir(folder):
      return
    for section in _sections(folder):
      intro = _intro(section.body)
      nodes, attrs = _items(section.body)
      entry = {'title': section.title, 'file': section.file, 'intro': intro, 'example': _example(section.body),
               'nodes': nodes, 'attributes': attrs, 'explicit': bool(section.specTag)}
      for key in _keys(section):
        current = self.entities.get(key)
        # a section that names the tag with \\specBlock wins over one that only matches by label or title
        if current is None or (entry['explicit'] and not current['explicit']) or (len(entry['intro']) > len(current['intro']) and entry['explicit'] == current['explicit']):
          self.entities[key] = entry

  def entity(self, tag):
    """
      Manual entry for an entity tag (MonteCarlo, ExternalModel, ...).
      @ In, tag, str
      @ Out, entry, dict or None
    """
    return self.entities.get(tag.replace('.', '').lower())

  def node(self, entityTag, nodeName):
    """
      Manual description of a child node (or attribute) as listed in the entity's section.
      @ In, entityTag, str
      @ In, nodeName, str
      @ Out, text, str or None
    """
    entry = self.entity(entityTag) if entityTag else None
    if entry is None:
      return None
    return entry['nodes'].get(nodeName) or entry['attributes'].get(nodeName)

def load(ravenRoot):
  """
    The manual index for a RAVEN checkout.
    @ In, ravenRoot, str
    @ Out, index, ManualIndex
  """
  return ManualIndex(os.path.join(ravenRoot, 'doc', 'user_manual'))
