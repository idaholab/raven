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
  Validate a RAVEN deck with RAVEN's own InputData specs, and place every problem in the source.

  Each entity is parsed by the same spec RAVEN uses (errors collected, not raised), so the editor reports
  what RAVEN would reject. Entities that RAVEN reads with hand-written XML code (e.g. Files, GeneralPlot)
  are skipped, because their specs do not describe what RAVEN accepts. Nothing is run.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import importlib
import inspect
import re
import xml.etree.ElementTree as ET

from . import schemaIndex

ERROR, WARNING, INFO = 1, 2, 3

class Problem:
  """
    One diagnostic: where, how bad, and what.
  """
  __slots__ = ('range', 'severity', 'message', 'code')

  def __init__(self, range_, severity, message, code=None):
    """
      Constructor.
      @ In, range_, xmlPositions.Range, where
      @ In, severity, int, ERROR / WARNING / INFO
      @ In, message, str, what is wrong and how to fix it
      @ In, code, str, optional, short identifier (e.g. 'unknown-node')
      @ Out, None
    """
    self.range = range_
    self.severity = severity
    self.message = message
    self.code = code

  def __repr__(self):
    return 'Problem(%s %s: %s)' % (self.range, self.severity, self.message)

def _takesXML(cls):
  """
    Whether the entity's getInputSpecification selects its spec from the XML node.
    @ In, cls, type
    @ Out, takes, bool
  """
  try:
    return 'xml' in inspect.signature(cls.getInputSpecification).parameters
  except (TypeError, ValueError):
    return False

def _usesInputData(cls):
  """
    Whether RAVEN reads this entity through its InputData spec (else by hand-written XML code).
    @ In, cls, type
    @ Out, uses, bool
  """
  for klass in cls.__mro__:
    reader = klass.__dict__.get('_readMoreXML')
    if reader is None:
      continue
    try:
      source = inspect.getsource(reader)
    except (OSError, TypeError):
      return True
    return 'parseXML' in source or 'parseNode' in source or '_readMoreXMLbase' in source
  return True

def _toElement(node):
  """
    xmlPositions.Node -> xml.etree.Element (what InputData parses), keeping a back-map element -> node.
    @ In, node, xmlPositions.Node
    @ Out, element, ET.Element
    @ Out, back, dict, id(element) -> Node
  """
  back = {}
  def convert(n):
    element = ET.Element(n.tag, {k: (a.value if a.value is not None else '') for k, a in n.attributes.items()})
    element.text = n.text or None
    back[id(element)] = n
    for child in n.children:
      element.append(convert(child))
    return element
  return convert(node), back

_QUOTED = re.compile(r'"([^"]+)"')

def _locate(entityNode, message, rootPath):
  """
    The node (and range) an InputData message is about.
    @ In, entityNode, xmlPositions.Node, the entity that was parsed
    @ In, message, str, 'Simulation.Block.Entity.child: text'
    @ In, rootPath, str, dotted path given to parseNode
    @ Out, range, Range
    @ Out, text, str, the message without its path prefix
  """
  where, sep, text = message.partition(': ')
  if not sep or not where.startswith(rootPath):
    return entityNode.tagRange, message
  tags = where[len(rootPath):].strip('.').split('.') if where != rootPath else []
  # walk down by tag; when several children share a tag, keep all candidates
  candidates = [entityNode]
  for tag in tags:
    candidates = [c for n in candidates for c in n.children if c.tag == tag] or candidates
  quoted = _QUOTED.findall(text)
  # attribute problems: point at the attribute (or the tag when it is missing)
  for node in candidates:
    for q in quoted:
      if q in node.attributes:
        attribute = node.attributes[q]
        return (attribute.valueRange or attribute.nameRange), text
  # unknown / disallowed child: point at that child
  for node in candidates:
    for q in quoted:
      for child in node.children:
        if child.tag == q:
          return child.tagRange, text
  # value problems: point at the text
  node = candidates[0]
  if node.textRange is not None and re.search(r'convert|value|type|enum|not in|float|int|bool', text, re.I):
    return node.textRange, text
  return node.tagRange, text

def _specFor(index, block, node):
  """
    InputData spec class for an entity node, or why it cannot be checked.
    @ In, index, SchemaIndex
    @ In, block, str
    @ In, node, xmlPositions.Node
    @ Out, spec, class or None
    @ Out, problem, (str, str) or None, (code, message)
  """
  module = schemaIndex.BLOCKS.get(block)
  if module is None:
    return None, None
  factory = importlib.import_module(module).factory
  if node.tag not in factory.knownTypes():
    return None, ('unknown-entity', 'Unknown %s type <%s>. Valid types: %s' % (block, node.tag, ', '.join(sorted(factory.knownTypes()))))
  cls = factory.returnClass(node.tag)
  if node.tag == 'Plot' and node.get('subType', 'GeneralPlot').strip() == 'GeneralPlot':
    return None, None
  if not _usesInputData(cls):
    return None, None
  subFactory = getattr(cls, 'interfaceFactory', None)
  subType = node.get('subType', getattr(cls, 'defaultInterface', None))
  if subFactory is not None and subType is not None and subType not in subFactory.knownTypes():
    return None, ('unknown-subtype', 'Unknown subType "%s" for <%s>. Valid: %s' % (subType, node.tag, ', '.join(sorted(subFactory.knownTypes()))))
  try:
    spec = cls.getInputSpecification(xml=_toElement(node)[0]) if _takesXML(cls) else cls.getInputSpecification()
  except Exception as err:
    return None, ('spec-error', 'RAVEN could not build the input spec for <%s> (%s: %s), so it is not checked here.' % (node.tag, type(err).__name__, err))
  return spec, None

def validate(doc, index):
  """
    All schema problems of a parsed deck.
    @ In, doc, xmlPositions.Document
    @ In, index, SchemaIndex
    @ Out, problems, list(Problem)
  """
  problems = [Problem(r, ERROR, m, 'xml') for r, m in doc.problems]
  root = doc.root
  if root is None:
    return problems
  if root.tag != 'Simulation':
    problems.append(Problem(root.tagRange, ERROR, 'A RAVEN input starts with <Simulation>.', 'root'))
    return problems
  known = set(index.blockNames())
  for block in root.children:
    if block.tag not in known:
      problems.append(Problem(block.tagRange, ERROR, 'Unknown block <%s>. Allowed under <Simulation>: %s' % (block.tag, ', '.join(sorted(known))), 'unknown-block'))
      continue
    for entity in block.children:
      if entity.tag == 'ExternalXML':
        continue
      spec, problem = _specFor(index, block.tag, entity)
      if problem:
        code, message = problem
        severity = INFO if code == 'spec-error' else ERROR
        where = entity.attributes['subType'].valueRange if code == 'unknown-subtype' and 'subType' in entity.attributes else entity.tagRange
        problems.append(Problem(where, severity, message, code))
        continue
      if spec is None:
        continue
      rootPath = 'Simulation.%s.%s' % (block.tag, entity.tag)
      element, _ = _toElement(entity)
      found = []
      try:
        spec().parseNode(element, errorList=found, parentList=[rootPath])
      except Exception as err:
        found.append('%s: %s: %s' % (rootPath, type(err).__name__, err))
      # InputData reports an unknown child twice ("Childs [x] not allowed ..." and "Unrecognized input node x! Allowed: ...");
      # keep the second, which names the allowed children
      named = {m.group(1) for msg in found for m in [re.search(r'Unrecognized input node "([^"]+)"', msg)] if m}
      found = [msg for msg in found if not (re.search(r'Childs "\[([^\]]+)\]" not allowed', msg) and
                                            set(x.strip() for x in re.search(r'Childs "\[([^\]]+)\]"', msg).group(1).split(',')) <= named)]
      for message in found:
        range_, text = _locate(entity, message, rootPath)
        # an empty value (e.g. a template placeholder <limit></limit>) cannot be converted; say so plainly
        empty = re.search(r"must be a string, a bytes-like object or a real number, not 'NoneType'|could not convert string to float: ''", text)
        if empty:
          problems.append(Problem(range_, WARNING, 'This node is empty but needs a value.', 'empty-value'))
        else:
          problems.append(Problem(range_, ERROR, text, 'schema'))
  return problems
