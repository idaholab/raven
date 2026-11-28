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
  Completion and hover for RAVEN decks.

  The cursor context is read from the raw text before the cursor, so completion works on half-typed input:
    after '<'                      -> child nodes allowed here (blocks, entity types, spec children)
    inside a tag, between attrs    -> attributes of that node
    inside an attribute value      -> its enum / subType values, or entity names for class/type/name
    in the text of a reference     -> names of entities of the referenced class
    in the text of an enum node    -> its allowed values

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import re

from lsprotocol import types as lsp

from . import crossRefs, manualDocs
from .xmlPositions import Document

_OPEN_TAGS = re.compile(r'<(/?)([A-Za-z_:][-A-Za-z0-9_.:]*)([^<>]*?)(/?)>', re.S)

def _openPath(text):
  """
    Tags still open at the end of text (tolerant: skips comments, self-closing and closing tags).
    @ In, text, str, text before the cursor
    @ Out, stack, list((tag, attributes-dict))
  """
  text = re.sub(r'<!--.*?(-->|$)', '', text, flags=re.S)
  stack = []
  for m in _OPEN_TAGS.finditer(text):
    closing, tag, rest, selfClosing = m.groups()
    if closing:
      for k in range(len(stack) - 1, -1, -1):
        if stack[k][0] == tag:
          del stack[k:]
          break
    elif not selfClosing:
      stack.append((tag, dict(re.findall(r'([A-Za-z_:][-A-Za-z0-9_.:]*)\s*=\s*["\']([^"\']*)["\']', rest))))
  return stack

def _context(text, offset):
  """
    What the cursor is in.
    @ In, text, str
    @ In, offset, int
    @ Out, kind, str, 'tag' / 'attribute' / 'value' / 'text' / None
    @ Out, info, dict, details (open tag, attribute, prefix)
  """
  before = text[:offset]
  lt, gt = before.rfind('<'), before.rfind('>')
  if lt > gt:                                      # inside a tag
    inside = before[lt + 1:]
    if inside.startswith(('!', '?', '/')):
      return None, {}
    m = re.match(r'([A-Za-z_:][-A-Za-z0-9_.:]*)?', inside)
    tag = m.group(1) or ''
    if len(inside) == len(tag):                    # still typing the tag name
      return 'tag', {'prefix': tag, 'stack': _openPath(before[:lt])}
    value = re.search(r'([A-Za-z_:][-A-Za-z0-9_.:]*)\s*=\s*(["\'])([^"\']*)$', inside)
    if value:
      attrs = dict(re.findall(r'([A-Za-z_:][-A-Za-z0-9_.:]*)\s*=\s*["\']([^"\']*)["\']', inside))
      return 'value', {'tag': tag, 'attribute': value.group(1), 'prefix': value.group(3), 'attrs': attrs,
                       'stack': _openPath(before[:lt])}
    attrs = dict(re.findall(r'([A-Za-z_:][-A-Za-z0-9_.:]*)\s*=\s*["\']([^"\']*)["\']', inside))
    word = re.search(r'([A-Za-z_:][-A-Za-z0-9_.:]*)$', inside)
    return 'attribute', {'tag': tag, 'prefix': word.group(1) if word else '', 'attrs': attrs, 'stack': _openPath(before[:lt])}
  stack = _openPath(before)
  word = re.search(r'([^\s<>,]*)$', before)
  return 'text', {'stack': stack, 'prefix': word.group(1) if word else ''}

def _specAt(index, stack):
  """
    Spec of the innermost open element.
    @ In, index, SchemaIndex
    @ In, stack, list((tag, attrs))
    @ Out, node, dict or None
  """
  return index.specForPath([t for t, _ in stack], [a for _, a in stack])

def _item(label, kind, detail='', doc='', insert=None, sort=None):
  """
    A completion item.
    @ In, label, str
    @ In, kind, lsp.CompletionItemKind
    @ In, detail, str, optional
    @ In, doc, str, optional, markdown documentation
    @ In, insert, str, optional, snippet to insert
    @ In, sort, str, optional, sort key
    @ Out, item, lsp.CompletionItem
  """
  return lsp.CompletionItem(label=label, kind=kind, detail=detail or None,
                            documentation=lsp.MarkupContent(kind=lsp.MarkupKind.Markdown, value=doc) if doc else None,
                            insert_text=insert, insert_text_format=lsp.InsertTextFormat.Snippet if insert else None,
                            sort_text=sort)

def _requiredSnippet(tag, spec):
  """
    Snippet that opens a node with its required attributes and closes it.
    @ In, tag, str
    @ In, spec, dict or None
    @ Out, snippet, str
  """
  attrs = [a for a in (spec or {}).get('attributes', []) if a.get('required')]
  parts, k = [], 1
  for a in attrs:
    parts.append(' %s="${%d}"' % (a['name'], k))
    k += 1
  hasBody = bool((spec or {}).get('children')) or ((spec or {}).get('contentType') or {}).get('type') not in (None,)
  return '%s%s>$0</%s>' % (tag, ''.join(parts), tag) if hasBody else '%s%s/>$0' % (tag, ''.join(parts))

def complete(text, position, index):
  """
    Completion items at a position.
    @ In, text, str
    @ In, position, tuple(int, int)
    @ In, index, SchemaIndex
    @ Out, items, list(lsp.CompletionItem)
  """
  doc = Document(text)
  offset = doc.offset(position)
  kind, info = _context(text, offset)
  K = lsp.CompletionItemKind
  if kind == 'tag':
    stack = info['stack']
    path = [t for t, _ in stack]
    if not path:
      return [_item('Simulation', K.Module, 'RAVEN input', insert='Simulation>\n  $0\n</Simulation>')]
    if path == ['Simulation']:
      return [_item(b, K.Module, 'block', index.blocks.get(b, {}).get('description', '')[:500],
                    insert='%s>\n  $0\n</%s>' % (b, b)) for b in index.blockNames()]
    if len(path) == 2:
      block = path[1]
      return [_item(t, K.Class, block, (index.entitySpec(block, t) or {}).get('description', '')[:800],
                    insert=_requiredSnippet(t, index.entitySpec(block, t)), sort=('1' if '.' in t else '0') + t)
              for t in index.entityTypes(block)]
    spec = _specAt(index, stack)
    if spec is None:
      return []
    return [_item(c['name'], K.Field, _occurs(c), c.get('description', '')[:800], insert=_requiredSnippet(c['name'], c))
            for c in spec.get('children', [])]
  if kind == 'attribute':
    stack = info['stack'] + [(info['tag'], info['attrs'])]
    spec = _specAt(index, stack)
    if spec is None:
      return []
    present = set(info['attrs'])
    return [_item(a['name'], K.Property, _attrDetail(a), a.get('description', '')[:800], insert='%s="$1"$0' % a['name'],
                  sort=('0' if a.get('required') else '1') + a['name'])
            for a in spec.get('attributes', []) if a['name'] not in present]
  if kind == 'value':
    stack = info['stack'] + [(info['tag'], info['attrs'])]
    block = stack[1][0] if len(stack) > 1 else None
    attribute = info['attribute']
    if attribute == 'subType' and len(stack) == 3:
      values = index.subTypes(block, info['tag']) or []
      return [_item(v or '(none)', K.EnumMember, 'subType', insert=v) for v in values]
    if attribute == 'class':
      return [_item(b, K.Module, 'block') for b in crossRefs.REFERABLE]
    if attribute == 'type' and 'class' in info['attrs']:
      return [_item(t, K.Class, info['attrs']['class']) for t in index.entityTypes(info['attrs']['class'])]
    spec = _specAt(index, stack)
    attr = next((a for a in (spec or {}).get('attributes', []) if a['name'] == attribute), None)
    if attr and attr.get('enum'):
      return [_item(v, K.EnumMember, attribute) for v in attr['enum']]
    if attr and attr.get('type') == 'BoolType':
      return [_item(v, K.EnumMember, 'bool') for v in ('True', 'False')]
    return []
  if kind == 'text':
    stack = info['stack']
    if not stack:
      return []
    tag, attrs = stack[-1]
    if 'class' in attrs:                         # a reference: offer names of that class (and type)
      links = crossRefs.Links(doc)
      return [_item(d.name, K.Reference, '%s <%s>' % (d.block, d.type))
              for d in links.definitions if d.block == attrs['class'] and (not attrs.get('type') or attrs['type'] in d.type or d.type in attrs['type'])]
    spec = _specAt(index, stack)
    content = (spec or {}).get('contentType') or {}
    if content.get('enum'):
      return [_item(v, K.EnumMember, tag) for v in content['enum']]
    if content.get('type') == 'BoolType':
      return [_item(v, K.EnumMember, 'bool') for v in ('True', 'False')]
    if tag == 'Sequence':
      links = crossRefs.Links(doc)
      return [_item(d.name, K.Event, 'step <%s>' % d.type) for d in links.definitions if d.block == 'Steps']
  return []

def _occurs(spec):
  """
    'required' / 'optional', with the multiplicity.
    @ In, spec, dict
    @ Out, text, str
  """
  lo, hi = spec.get('minOccurs', 0), spec.get('maxOccurs')
  need = 'required' if lo else 'optional'
  return need + ('' if hi == 1 else ', repeatable')

def _attrDetail(attribute):
  """
    One-line attribute summary.
    @ In, attribute, dict
    @ Out, text, str
  """
  parts = [attribute.get('type') or 'string', 'required' if attribute.get('required') else 'optional']
  if attribute.get('default') is not None:
    parts.append('default %s' % attribute['default'])
  return ', '.join(parts)

def _same(a, b):
  """
    Whether two descriptions say the same thing (one contains the other once whitespace is normalised).
    @ In, a, str
    @ In, b, str
    @ Out, same, bool
  """
  norm = lambda t: ' '.join(re.sub(r'[*`"]', '', t).split()).lower()
  x, y = norm(a), norm(b)
  return bool(x) and bool(y) and (x[:200] in y or y[:200] in x)

def _tidy(text):
  """
    Drop a trailing list lead-in ("... the following attributes:") whose list was cut off.
    @ In, text, str
    @ Out, text, str
  """
  text = text.rstrip()
  while text.endswith(':'):
    cut = max(text.rfind('\n\n'), text.rfind('. '))
    if cut <= 0:
      return text[:-1].rstrip()
    text = text[:cut + (1 if text[cut] == '.' else 0)].rstrip()
  return text

def _shorten(text, limit=1400):
  """
    Cut a long description at a paragraph or sentence end.
    @ In, text, str
    @ In, limit, int, optional
    @ Out, text, str
  """
  if len(text) <= limit:
    return text
  cut = max(text.rfind('\n\n', 0, limit), text.rfind('. ', 0, limit))
  return text[:cut + 1 if cut > 0 else limit].rstrip() + ' ...'

def _example(xml, lines=18):
  """
    A manual example, shortened, as an XML code block.
    @ In, xml, str or None
    @ In, lines, int, optional, maximum lines
    @ Out, text, str
  """
  if not xml:
    return ''
  rows = xml.split('\n')
  body = '\n'.join(rows[:lines]) + ('\n  ...' if len(rows) > lines else '')
  return '**Example**\n```xml\n%s\n```' % body

def _markdownSpec(title, spec, extra='', manualText='', manual=None):
  """
    Hover text for a spec node: type and allowed values, then the spec description, then the manual's.
    @ In, title, str
    @ In, spec, dict
    @ In, extra, str, optional
    @ In, manualText, str, optional, the manual's description of this node
    @ In, manual, dict, optional, the manual entry when the node is an entity (intro, example, file)
    @ Out, text, str
  """
  lines = ['**%s**' % title]
  content = (spec.get('contentType') or {})
  facts = []
  if content.get('type'):
    facts.append('content `%s`' % content['type'])
  if spec.get('minOccurs') is not None and spec.get('maxOccurs', 0) is not None:
    facts.append('required' if spec.get('minOccurs') else 'optional')
  if facts:
    lines.append('*' + ', '.join(facts) + '*')
  if content.get('enum'):
    lines.append('*allowed:* ' + ', '.join('`%s`' % v for v in content['enum'][:40]))
  description = _tidy(manualDocs.toMarkdown(spec.get('description', '')))
  if description:
    lines.append(_shorten(description))
  if manualText and not _same(manualText, description):
    text = _tidy(manualText)
    if manualText.rstrip().endswith(':') and spec.get('children'):
      # the manual introduces a list of sub-nodes here; name them from the spec
      text += ' Sub-nodes: ' + ', '.join('`<%s>`' % c['name'] for c in spec['children'][:25]) + '.'
    lines.append(_shorten(text))
  if manual is not None:
    if manual.get('intro') and not _same(manual['intro'], description):
      lines.append(_shorten(_tidy(manual['intro'])))
    if manual.get('example'):
      lines.append(_example(manual['example']))
  if extra:
    lines.append(extra)
  if manual is not None or manualText:
    source = manual or {}
    lines.append('*From the RAVEN user manual%s.*' % ((', %s' % source['file']) if source.get('file') else ''))
  return '\n\n'.join(lines)

def _entityTag(node):
  """
    The entity (element directly under a top-level block) that a node sits in.
    @ In, node, Node
    @ Out, tag, str or None
  """
  chain = _ancestors(node)
  return chain[2].tag if len(chain) > 2 else None

def hoverText(doc, position, index, links, manual=None):
  """
    Markdown for whatever is under the cursor.
    @ In, doc, Document
    @ In, position, tuple(int, int)
    @ In, index, SchemaIndex
    @ In, links, crossRefs.Links
    @ In, manual, manualDocs.ManualIndex, optional, documentation from the user manual
    @ Out, text, str or None
  """
  item = links.at(position)
  if isinstance(item, crossRefs.Reference):
    targets = links.resolve(item)
    if not targets:
      return 'No %s named `%s` in this deck.' % (item.block, item.name)
    d = targets[0]
    return '**%s** `<%s name="%s">` in `<%s>`, line %d' % (d.name, d.type, d.name, d.block, d.node.tagRange.start[0] + 1)
  if isinstance(item, crossRefs.Definition):
    n = len(links.referencesTo(item))
    return '**%s** `<%s>`: referenced %d time%s.' % (item.name, item.type, n, '' if n == 1 else 's')
  node = doc.nodeAt(position)
  if node is None:
    return None
  path = node.path()
  attrs = [{k: a.value for k, a in n.attributes.items()} for n in _ancestors(node)]
  spec = index.specForPath(path, attrs)
  for name, a in node.attributes.items():
    if a.nameRange.contains(position) or (a.valueRange and a.valueRange.contains(position)):
      attr = next((x for x in (spec or {}).get('attributes', []) if x['name'] == name), None)
      if attr:
        extra = ('*allowed:* ' + ', '.join('`%s`' % v for v in attr['enum'][:40])) if attr.get('enum') else ''
        description = manualDocs.toMarkdown(attr.get('description', ''))
        if not description and manual is not None:
          description = manualDocs.toMarkdown(manual.node(node.tag, name) or '')
        return '**%s** (%s)\n\n%s%s' % (name, _attrDetail(attr), _shorten(description), ('\n\n' + extra) if extra else '')
      return None
  if spec is None:
    return None
  if node.tagRange and node.tagRange.contains(position):
    title = '<%s>' % node.tag
    if len(path) == 3 and node.get('subType'):
      title += ' subType="%s"' % node.get('subType')
    entry = manualText = None
    if manual is not None:
      if len(path) == 3:                         # an entity: its manual section
        entry = manual.entity(node.get('subType') or node.tag) or manual.entity(node.tag)
      elif len(path) > 3:                        # a child: its line in the entity's section
        manualText = manual.node(_entityTag(node), node.tag)
      elif len(path) == 2:                       # a top-level block
        entry = manual.entity(node.tag)
    return _markdownSpec(title, spec, manualText=manualText or '', manual=entry)
  return None

def _ancestors(node):
  """
    Nodes from the root to this one.
    @ In, node, Node
    @ Out, nodes, list(Node)
  """
  out = []
  while node is not None:
    out.append(node)
    node = node.parent
  return out[::-1]
