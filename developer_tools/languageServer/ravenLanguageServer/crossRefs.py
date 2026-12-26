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
  Cross-references in a RAVEN deck: definitions, references, and the checks that follow from them.

  RAVEN links entities by name. A *definition* is an entity under a top-level block,
  <Block><EntityType name="x">. A *reference* is any node with a class attribute,
  <Tag class="Block" type="EntityType">x</Tag> (step Input/Output/Model/Sampler, Optimizer
  TargetEvaluation, Function, Constraint, ...). This is the rule RAVEN's Assembler uses
  (BaseClasses/Assembler.py), so one resolver covers every link.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os

from .validation import Problem, ERROR, WARNING, INFO
HINT = 4

# blocks whose entities are referenced by name
REFERABLE = ('Files', 'Distributions', 'Samplers', 'Optimizers', 'Models', 'Functions', 'Metrics',
             'DataObjects', 'Databases', 'OutStreams', 'Steps', 'VariableGroups')

class Definition:
  """
    An entity defined in the deck.
  """
  __slots__ = ('block', 'type', 'name', 'node')

  def __init__(self, block, type_, name, node):
    """
      Constructor.
      @ In, block, str, top-level block
      @ In, type_, str, element name (entity type)
      @ In, name, str, its name attribute
      @ In, node, xmlPositions.Node
      @ Out, None
    """
    self.block = block
    self.type = type_
    self.name = name
    self.node = node

class Reference:
  """
    A node that points at an entity by name.
  """
  __slots__ = ('block', 'type', 'name', 'node')

  def __init__(self, block, type_, name, node):
    """
      Constructor.
      @ In, block, str, class attribute
      @ In, type_, str, type attribute
      @ In, name, str, the node text
      @ In, node, xmlPositions.Node
      @ Out, None
    """
    self.block = block
    self.type = type_
    self.name = name
    self.node = node

class Links:
  """
    All definitions and references of a deck.
  """
  def __init__(self, doc):
    """
      Collect definitions and references.
      @ In, doc, xmlPositions.Document
      @ Out, None
    """
    self.definitions = []
    self.references = []
    root = doc.root
    if root is None or root.tag != 'Simulation':
      return
    for block in root.children:
      if block.tag in REFERABLE:
        for entity in block.children:
          name = entity.get('name')
          if name:
            self.definitions.append(Definition(block.tag, entity.tag, name, entity))
    for block in root.children:
      if block.tag not in REFERABLE:
        continue   # e.g. <RunInfo><CustomMode class="..."> names a Python class, not a RAVEN entity
      for entity in block.children:
        for node in entity.iter():
          if node is not entity and 'class' in node.attributes:
            self.references.append(Reference(node.get('class', ''), node.get('type', ''), node.text.strip(), node))
          # implicit references a Sampler or Optimizer resolves by name (Samplers/Sampler._readInVariable,
          # _localWhatDoINeed): <variable><distribution> / <function>, and <Distribution><distribution>
          elif block.tag in ('Samplers', 'Optimizers') and node.parent is not None and node.parent.tag in ('variable', 'Distribution') \
               and node.tag in ('distribution', 'function') and not node.children:
            target = 'Distributions' if node.tag == 'distribution' else 'Functions'
            self.references.append(Reference(target, '', node.text.strip(), node))
    self.byName = {}
    for d in self.definitions:
      self.byName.setdefault((d.block, d.name), []).append(d)

  def resolve(self, reference):
    """
      Definitions a reference points at.
      @ In, reference, Reference
      @ Out, definitions, list(Definition)
    """
    return self.byName.get((reference.block, reference.name), [])

  def referencesTo(self, definition):
    """
      References that point at a definition.
      @ In, definition, Definition
      @ Out, references, list(Reference)
    """
    return [r for r in self.references if r.block == definition.block and r.name == definition.name]

  def at(self, position):
    """
      The definition (its name attribute) or reference (its text) under a position.
      @ In, position, tuple(int, int)
      @ Out, item, Definition or Reference or None
    """
    for d in self.definitions:
      attribute = d.node.attributes.get('name')
      if attribute and attribute.valueRange and attribute.valueRange.contains(position):
        return d
    for r in self.references:
      if r.node.textRange and r.node.textRange.contains(position):
        return r
    return None

def reachable(doc, links):
  """
    Entities RAVEN actually assembles: the steps in <RunInfo><Sequence>, and transitively every entity they
    or their references point at (Simulation.generateAllAssemblers only walks what a run step needs).
    @ In, doc, xmlPositions.Document
    @ In, links, Links
    @ Out, reached, set((block, name)) or None when there is no <Sequence> (treat everything as reached)
  """
  root = doc.root
  runInfo = next((b for b in root.children if b.tag == 'RunInfo'), None) if root is not None else None
  sequence = next((c for c in runInfo.children if c.tag == 'Sequence'), None) if runInfo is not None else None
  if sequence is None:
    return None
  frontier = [('Steps', s.strip()) for s in sequence.text.split(',') if s.strip()]
  reached = set()
  owner = {}
  for r in links.references:
    node = r.node
    while node is not None and not (node.parent is not None and node.parent.parent is not None and node.parent.parent.tag == 'Simulation'):
      node = node.parent
    if node is not None and node.get('name'):
      owner.setdefault((node.parent.tag, node.get('name')), []).append(r)
  defined = {(d.block, d.name) for d in links.definitions}
  while frontier:
    key = frontier.pop()
    if key in reached:
      continue
    reached.add(key)
    for r in owner.get(key, []):
      if (r.block, r.name) in defined:
        frontier.append((r.block, r.name))
      else:
        # a broken reference (a typo) meant one of the entities of that class; treat them all as reached, so one typo
        # never makes another entity look dormant and downgrade its own errors to warnings
        frontier.extend((d.block, d.name) for d in links.definitions if d.block == r.block)
  return reached

def _ownerKey(node):
  """
    (block, name) of the entity a node sits in.
    @ In, node, Node
    @ Out, key, tuple or None
  """
  while node is not None and not (node.parent is not None and node.parent.parent is not None and node.parent.parent.tag == 'Simulation'):
    node = node.parent
  return (node.parent.tag, node.get('name')) if node is not None and node.get('name') else None

def check(doc, links):
  """
    Link problems: unresolved references, type mismatches, duplicate names, unused entities.
    @ In, doc, xmlPositions.Document
    @ In, links, Links
    @ Out, problems, list(Problem)
  """
  problems = []
  reached = reachable(doc, links)
  for (block, name), defs in links.byName.items():
    if len(defs) > 1:
      for d in defs[1:]:
        problems.append(Problem(d.node.attributes['name'].valueRange, ERROR,
                                'Duplicate name "%s" in <%s> (also defined on line %d).' % (name, block, defs[0].node.tagRange.start[0] + 1), 'duplicate-name'))
  for r in links.references:
    where = r.node.textRange or r.node.tagRange
    if not r.name:
      problems.append(Problem(r.node.tagRange, ERROR, '<%s class="%s"> needs the name of the entity it refers to.' % (r.node.tag, r.block), 'empty-reference'))
      continue
    if r.block not in REFERABLE:
      problems.append(Problem(r.node.attributes['class'].valueRange, ERROR,
                              'class="%s" is not a RAVEN block. Use one of: %s' % (r.block, ', '.join(REFERABLE)), 'bad-class'))
      continue
    targets = links.resolve(r)
    if not targets:
      candidates = sorted({d.name for d in links.definitions if d.block == r.block})
      hint = (' Defined in <%s>: %s.' % (r.block, ', '.join(candidates))) if candidates else ' <%s> defines nothing.' % r.block
      owner = _ownerKey(r.node)
      if reached is not None and owner is not None and owner not in reached:
        # RAVEN only assembles what a step in <Sequence> needs, so this does not fail today; it will once used
        problems.append(Problem(where, WARNING, 'No %s named "%s".%s %s "%s" is not run by any step in <Sequence>, so RAVEN does not notice yet.'
                                % (r.block, r.name, hint, owner[0][:-1] if owner[0].endswith('s') else owner[0], owner[1]), 'unresolved-dormant'))
      else:
        problems.append(Problem(where, ERROR, 'No %s named "%s".%s' % (r.block, r.name, hint), 'unresolved'))
      continue
    target = targets[0]
    if r.type and r.type != target.type and r.type not in target.type:
      # RAVEN ignores type for step roles (Simulation.py unpacks [role, class, _, name]) and matches it as a
      # substring for assembler nodes, so a mismatch does not stop a run; it is still worth fixing
      problems.append(Problem(r.node.attributes['type'].valueRange, HINT,
                              '"%s" is a <%s> (type="%s" here; RAVEN does not check this).' % (r.name, target.type, r.type), 'type-mismatch'))
  # a sampled variable needs exactly one of <distribution> or <function> (Samplers/Sampler._readInVariable)
  root = doc.root
  for block in (root.children if root is not None else []):
    if block.tag not in ('Samplers', 'Optimizers'):
      continue
    for entity in block.children:
      for variable in (c for c in entity.children if c.tag == 'variable'):
        kinds = [c for c in variable.children if c.tag in ('distribution', 'function')]
        if len(kinds) > 1:
          problems.append(Problem(kinds[1].tagRange, ERROR, 'A sampled variable cannot have both a <distribution> and a <function>.', 'variable-source'))
  used = {(r.block, r.name) for r in links.references}
  defined = {(d.block, d.name) for d in links.definitions}
  # a class that a broken reference points into: one of its entities was meant, so none of them is "unused"
  typoClasses = {r.block for r in links.references if (r.block, r.name) not in defined}
  # Steps run through <RunInfo><Sequence>; everything else must be referenced to matter
  sequence = set()
  root = doc.root
  runInfo = next((b for b in root.children if b.tag == 'RunInfo'), None) if root is not None else None
  sequenceNode = next((c for c in runInfo.children if c.tag == 'Sequence'), None) if runInfo is not None else None
  if sequenceNode is not None:
    sequence = {s.strip() for s in sequenceNode.text.split(',') if s.strip()}
    for step in sequence:
      if ('Steps', step) not in links.byName:
        problems.append(Problem(sequenceNode.textRange, ERROR, 'Step "%s" in <Sequence> is not defined in <Steps>.' % step, 'unknown-step'))
  for d in links.definitions:
    if d.block == 'Steps':
      if sequence and d.name not in sequence:
        problems.append(Problem(d.node.attributes['name'].valueRange, WARNING, 'Step "%s" is not in <RunInfo><Sequence>, so it never runs.' % d.name, 'unused'))
    # Files and OutStreams are also used by name in places not modelled here (Code inputs, OutStream file
    # names), so an "unused" hint there would often be wrong; only blocks whose links are all class references
    # (or the sampler variable references above) get it
    elif d.block not in ('VariableGroups', 'Files', 'OutStreams') and d.block not in typoClasses and (d.block, d.name) not in used:
      problems.append(Problem(d.node.attributes['name'].valueRange, INFO, '%s "%s" is never referenced.' % (d.block[:-1] if d.block.endswith('s') else d.block, d.name), 'unused'))
  return problems

# Step rules RAVEN enforces in code (the Step input spec itself allows every role on every step):
#   Steps/SingleRun._localInputAndCheckParam (also used by MultiRun and PostProcess)
#     - exactly one <Model>; not both <Sampler> and <Optimizer>
#     - SingleRun: the Model must be a Code, and no Sampler / Optimizer / SolutionExport
#   Steps/MultiRun._localInitializeStep
#     - the same DataObject must not be both an <Input> and an <Output>
#   Steps/RomTrainer._localInputAndCheckParam
#     - exactly one <Input>, at least one <Output>, every <Output> is a ROM
#   Steps/IOStep: as many <Output> as <Input> when it has outputs
RUN_STEPS = ('SingleRun', 'MultiRun', 'PostProcess')

def checkSteps(doc, links):
  """
    Step rules RAVEN enforces in its step code (see the table above; each line cites where).
    @ In, doc, xmlPositions.Document
    @ In, links, Links
    @ Out, problems, list(Problem)
  """
  problems = []
  for d in links.definitions:
    if d.block != 'Steps':
      continue
    roles = [c for c in d.node.children if 'class' in c.attributes]
    byRole = {}
    for c in roles:
      byRole.setdefault(c.tag, []).append(c)
    if d.type in RUN_STEPS:
      models = byRole.get('Model', [])
      if not models:
        problems.append(Problem(d.node.tagRange, ERROR, 'No <Model> in step "%s"; a %s step needs exactly one.' % (d.name, d.type), 'step-model'))
      for extra in models[1:]:
        problems.append(Problem(extra.tagRange, ERROR, 'Only one <Model> is allowed in step "%s".' % d.name, 'step-model'))
      if byRole.get('Sampler') and byRole.get('Optimizer'):
        problems.append(Problem(byRole['Optimizer'][0].tagRange, ERROR, 'Use a <Sampler> or an <Optimizer>, not both, in step "%s".' % d.name, 'step-driver'))
    if d.type == 'SingleRun':
      for role in ('Sampler', 'Optimizer', 'SolutionExport'):
        for c in byRole.get(role, []):
          problems.append(Problem(c.tagRange, ERROR, '<SingleRun> does not allow <%s>; use a <MultiRun> step.' % role, 'step-role'))
      for c in byRole.get('Model', [])[:1]:
        if c.get('type') and c.get('type') != 'Code':
          problems.append(Problem(c.attributes['type'].valueRange, ERROR, '<SingleRun> only runs Code models (got type="%s"); use a <MultiRun> with a Custom sampler.' % c.get('type'), 'step-role'))
    if d.type == 'MultiRun':
      if not (byRole.get('Sampler') or byRole.get('Optimizer')):
        problems.append(Problem(d.node.tagRange, ERROR, 'A <MultiRun> step needs a <Sampler> or an <Optimizer>.', 'step-driver'))
      inputs = {(c.get('class'), c.text.strip()) for c in byRole.get('Input', []) if c.get('class') == 'DataObjects'}
      for c in byRole.get('Output', []):
        if c.get('class') == 'DataObjects' and (c.get('class'), c.text.strip()) in inputs:
          problems.append(Problem(c.textRange or c.tagRange, ERROR, 'DataObject "%s" is both an <Input> and an <Output> of MultiRun "%s"; RAVEN does not allow that.' % (c.text.strip(), d.name), 'step-io'))
    if d.type == 'RomTrainer':
      ins, outs = byRole.get('Input', []), byRole.get('Output', [])
      if len(ins) != 1:
        problems.append(Problem(d.node.tagRange, ERROR, 'A <RomTrainer> step takes exactly one <Input> (found %d).' % len(ins), 'step-io'))
      if not outs:
        problems.append(Problem(d.node.tagRange, ERROR, 'A <RomTrainer> step needs at least one <Output> ROM.', 'step-io'))
      for c in outs:
        if c.get('type') and c.get('type') != 'ROM':
          problems.append(Problem(c.attributes['type'].valueRange, ERROR, 'Every <Output> of a <RomTrainer> must be a ROM (got type="%s").' % c.get('type'), 'step-io'))
    if d.type == 'IOStep':
      ins, outs = byRole.get('Input', []), [c for c in byRole.get('Output', []) if c.get('class') != 'OutStreams']
      if outs and len(ins) != len(outs):
        problems.append(Problem(d.node.tagRange, ERROR, 'An <IOStep> with outputs needs one <Output> per <Input> (%d inputs, %d non-OutStream outputs).' % (len(ins), len(outs)), 'step-io'))
  return problems

def checkPaths(doc, links, deckDir, inner=None):
  """
    File checks: ModuleToLoad and <Files><Input> paths that do not exist (relative to the working directory, as RAVEN resolves them).
    @ In, doc, xmlPositions.Document
    @ In, links, Links
    @ In, deckDir, str or None, directory of the deck file (None: skip)
    @ In, inner, str or None, optional, outer deck that runs this one (RAVEN-runs-RAVEN); its run folder decides paths
    @ Out, problems, list(Problem)
  """
  problems = []
  root = doc.root
  if deckDir is None or root is None:
    return problems
  runInfo = next((b for b in root.children if b.tag == 'RunInfo'), None)
  workingDir = next((c.text.strip() for c in runInfo.children if c.tag == 'WorkingDir'), '.') if runInfo is not None else '.'
  base = os.path.normpath(os.path.join(deckDir, workingDir))
  for node in root.iter():
    attribute = node.attributes.get('ModuleToLoad')
    if attribute is not None and attribute.value:
      # same order as utils.identifyIfExternalModelExists: <WorkingDir>/module.py, else module.py relative to the
      # directory RAVEN is launched from (taken as the deck's), which RAVEN accepts with a warning
      target = attribute.value if attribute.value.endswith('.py') else attribute.value + '.py'
      target = os.path.expanduser(target)
      inWorking = os.path.normpath(os.path.join(base, target))
      inDeckDir = os.path.normpath(os.path.join(deckDir, target))
      if os.path.isabs(target):
        if not os.path.exists(target):
          problems.append(Problem(attribute.valueRange, ERROR, 'ModuleToLoad "%s" does not exist.' % attribute.value, 'missing-file'))
      elif os.path.exists(inWorking):
        pass
      elif os.path.exists(inDeckDir):
        problems.append(Problem(attribute.valueRange, WARNING, 'ModuleToLoad "%s" is found relative to the deck, not to <WorkingDir> (%s). RAVEN accepts this with a warning; write it relative to the working directory.' % (attribute.value, base), 'module-path'))
      elif inner:
        problems.append(Problem(attribute.valueRange, WARNING, 'ModuleToLoad "%s" is not next to this deck; it is resolved when %s runs it.' % (attribute.value, os.path.basename(inner)), 'missing-file'))
      else:
        problems.append(Problem(attribute.valueRange, ERROR, 'ModuleToLoad "%s" not found in the working directory (%s) or next to the deck.' % (attribute.value, base), 'missing-file'))
  files = next((b for b in root.children if b.tag == 'Files'), None)
  if files is not None:
    for f in files.children:
      if f.text:
        full = os.path.normpath(os.path.join(base, f.text.strip()))
        if not os.path.exists(full):
          problems.append(Problem(f.textRange, WARNING, 'File "%s" not found at %s (it may be created by an earlier step).' % (f.text.strip(), full), 'missing-file'))
  return problems

_OUTER_CACHE = {}

def outerDeckFor(path, levels=3):
  """
    The outer RAVEN deck that runs this deck (RAVEN-runs-RAVEN), if any: a deck in this folder or up to
    `levels` parents that lists this file as <Files><Input type="raven">.
    @ In, path, str, deck path
    @ In, levels, int, optional, parent folders to search
    @ Out, outer, str or None
  """
  if path is None:
    return None
  name = os.path.basename(path)
  folder = os.path.dirname(os.path.abspath(path))
  key = (folder, name)
  if key in _OUTER_CACHE:
    return _OUTER_CACHE[key]
  found = None
  import re
  pattern = re.compile(r'<Input\b[^>]*type\s*=\s*["\']raven["\'][^>]*>\s*([^<]*?%s)\s*<' % re.escape(name), re.I)
  for _ in range(levels):
    try:
      candidates = [f for f in os.listdir(folder) if f.endswith('.xml')]
    except OSError:
      break
    for f in candidates:
      full = os.path.join(folder, f)
      if full == os.path.abspath(path):
        continue
      try:
        with open(full, encoding='utf-8', errors='replace') as handle:
          if pattern.search(handle.read()):
            found = full
            break
      except OSError:
        continue
    if found:
      break
    folder = os.path.dirname(folder)
  _OUTER_CACHE[key] = found
  return found

def fileTarget(node, position, deckDir, doc):
  """
    The file a node points at, for go-to-definition: ModuleToLoad, <Files><Input>, ExternalXML xmlToLoad.
    @ In, node, Node, node under the cursor
    @ In, position, tuple(int, int)
    @ In, deckDir, str
    @ In, doc, Document
    @ Out, path, str or None, an existing file
  """
  root = doc.root
  runInfo = next((b for b in root.children if b.tag == 'RunInfo'), None) if root is not None else None
  workingDir = next((c.text.strip() for c in runInfo.children if c.tag == 'WorkingDir'), '.') if runInfo is not None else '.'
  base = os.path.normpath(os.path.join(deckDir, workingDir))
  for attr in ('ModuleToLoad', 'xmlToLoad', 'file'):
    a = node.attributes.get(attr)
    if a is not None and a.value and a.valueRange and a.valueRange.contains(position):
      value = a.value if (attr != 'ModuleToLoad' or a.value.endswith('.py')) else a.value + '.py'
      for candidate in ((base, deckDir) if attr == 'ModuleToLoad' else (deckDir, base)):
        full = os.path.normpath(os.path.join(candidate, os.path.expanduser(value)))
        if os.path.exists(full):
          return full
  if node.parent is not None and node.parent.tag == 'Files' and node.textRange and node.textRange.contains(position):
    for candidate in (base, deckDir):
      full = os.path.normpath(os.path.join(candidate, node.text.strip()))
      if os.path.exists(full):
        return full
  return None
