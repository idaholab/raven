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
  The RAVEN input schema, read from the running RAVEN (core and every installed plugin).

  The schema comes from the same InputData specs RAVEN parses decks with, so the editor and RAVEN can
  not disagree. Plugins listed in plugins/plugin_directory.xml are loaded eagerly (RAVEN itself loads
  them only when a deck first uses one), so their entities are offered from the first keystroke.

  Building takes ~10 s; the result is cached as JSON keyed by the RAVEN commit and the plugin set, so
  later starts load in well under a second.

  Schema layout (JSON-serialisable):
    {'root': 'Simulation', 'blocks': {block: {'description', 'node', 'entities': {type: node}}},
     'subTypes': {'Models.ROM': {subType: node}, ...}, 'externalModelPlugins': [name, ...], 'errors': [...]}
  A node is {name, description, contentType{type, xmlType, enum}, attributes[...], children[...],
             strict, ordered, minOccurs, maxOccurs}.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import builtins
import hashlib
import importlib
import json
import os
import subprocess
import sys

builtins.profile = getattr(builtins, 'profile', lambda f: f)

# top-level <Simulation> blocks whose entities come from a factory
BLOCKS = {
  'RunInfo': None,
  'Files': 'ravenframework.Files',
  'Distributions': 'ravenframework.Distributions',
  'Samplers': 'ravenframework.Samplers',
  'Optimizers': 'ravenframework.Optimizers',
  'Models': 'ravenframework.Models',
  'Functions': 'ravenframework.Functions',
  'Metrics': 'ravenframework.Metrics',
  'DataObjects': 'ravenframework.DataObjects',
  'Databases': 'ravenframework.Databases',
  'OutStreams': 'ravenframework.OutStreams',
  'Steps': 'ravenframework.Steps',
}
# entities that choose their spec by a subType attribute
SUBTYPE_FACTORIES = {
  ('Models', 'ROM'): 'ravenframework.SupervisedLearning',
  ('Models', 'PostProcessor'): 'ravenframework.Models.PostProcessors',
  ('Models', 'Code'): 'ravenframework.CodeInterfaceClasses',
  ('OutStreams', 'Plot'): 'ravenframework.OutStreams.PlotInterfaces',
}
# blocks that are not entity factories but may appear under <Simulation>
EXTRA_BLOCKS = ('TestInfo', 'VariableGroups', 'ExternalXML')
_QUANTITY = {'zero_to_one': (0, 1), 'zero_to_infinity': (0, None), 'one': (1, 1), 'one_to_infinity': (1, None)}

def ravenRoot():
  """
    The RAVEN checkout this package lives in (developer_tools/languageServer/ravenLanguageServer/..).
    @ In, None
    @ Out, root, str
  """
  return os.environ.get('RAVEN_ROOT') or os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

def _typeInfo(inputType):
  """
    JSON description of an InputTypes class.
    @ In, inputType, InputTypes.InputType subclass or None
    @ Out, info, dict
  """
  if inputType is None:
    return {'type': None, 'xmlType': None, 'enum': None}
  enum = list(getattr(inputType, 'enumList', []) or []) or None
  return {'type': inputType.getName(), 'xmlType': inputType.getXMLType(), 'enum': enum}

def _description(text):
  """
    Whitespace-normalised spec description.
    @ In, text, str or None
    @ Out, text, str
  """
  if not text or str(text).startswith('-- no description'):
    return ''
  return ' '.join(str(text).split())

def describeNode(spec, depth=0, maxDepth=40, seen=()):
  """
    JSON description of an InputData.ParameterInput class and its children.
    @ In, spec, InputData.ParameterInput subclass
    @ In, depth, int, optional, current depth
    @ In, maxDepth, int, optional, recursion guard
    @ In, seen, tuple, optional, ancestors (cycle guard)
    @ Out, node, dict
  """
  node = {'name': spec.getName(), 'description': _description(getattr(spec, 'description', '')),
          'contentType': _typeInfo(spec.contentType), 'strict': bool(spec.strictMode),
          'ordered': spec.subOrder is not None, 'attributes': [], 'children': []}
  for name, data in spec.parameters.items():
    attribute = {'name': name, 'required': bool(data.get('required', False)),
                 'description': _description(data.get('description', ''))}
    attribute.update(_typeInfo(data.get('type')))
    default = data.get('default', 'no-default')
    attribute['default'] = None if default == 'no-default' else str(default)
    node['attributes'].append(attribute)
  if depth >= maxDepth or spec in seen:
    node['truncated'] = True
    return node
  quantities = {sub: q for sub, q in (spec.subOrder or [])}
  for sub in spec.subs:
    child = describeNode(sub, depth + 1, maxDepth, seen + (spec,))
    q = quantities.get(sub)
    child['minOccurs'], child['maxOccurs'] = _QUANTITY.get(getattr(q, 'name', 'zero_to_infinity'), (0, None))
    node['children'].append(child)
  return node

def loadAllPlugins():
  """
    Finish loading every plugin RAVEN found in plugins/plugin_directory.xml, so their entities are registered.
    @ In, None
    @ Out, loaded, list(str), plugin names loaded
  """
  from ravenframework import PluginManager
  loaded = []
  for name in list(getattr(PluginManager, '_delayedPlugins', {})):
    if PluginManager.finishLoadPlugin(name):
      loaded.append(name)
  return loaded

def buildSchema():
  """
    Build the schema from the running RAVEN.
    @ In, None
    @ Out, schema, dict
  """
  import ravenframework.Simulation as simulationModule
  plugins = loadAllPlugins()
  simulation = simulationModule.Simulation.getInputSpecification()
  topLevel = {sub.getName(): sub for sub in simulation.subs}
  schema = {'root': 'Simulation', 'blocks': {}, 'subTypes': {}, 'plugins': plugins, 'errors': [],
            'rootNode': describeNode(simulation, maxDepth=1)}
  for block, module in BLOCKS.items():
    entry = {'description': '', 'entities': {}}
    if block in topLevel:
      described = describeNode(topLevel[block])
      entry['description'] = described['description']
      entry['node'] = described
    if module is not None:
      factory = importlib.import_module(module).factory
      for entityType in sorted(factory.knownTypes()):
        try:
          entry['entities'][entityType] = describeNode(factory.returnClass(entityType).getInputSpecification())
        except Exception as err:      # reported to the user, never hidden
          schema['errors'].append({'block': block, 'entity': entityType, 'error': '%s: %s' % (type(err).__name__, err)})
          entry['entities'][entityType] = {'name': entityType, 'description': '', 'attributes': [], 'children': [],
                                           'contentType': _typeInfo(None), 'strict': False, 'ordered': False, 'unknownSpec': True}
    schema['blocks'][block] = entry
  for (block, entityType), module in SUBTYPE_FACTORIES.items():
    factory = importlib.import_module(module).factory
    subs = {}
    for subType in sorted(factory.knownTypes()):
      try:
        subs[subType] = describeNode(factory.returnClass(subType).getInputSpecification())
      except Exception as err:
        schema['errors'].append({'block': block, 'entity': '%s/%s' % (entityType, subType), 'error': '%s: %s' % (type(err).__name__, err)})
    schema['subTypes']['%s.%s' % (block, entityType)] = subs
  # ExternalModel plugins are chosen with <ExternalModel subType="Plugin.Class">; they have no spec factory
  from ravenframework import PluginManager
  schema['externalModelPlugins'] = sorted(PluginManager.getEntities('ExternalModel'))
  return schema

def _cacheKey(root):
  """
    Key for the schema cache: RAVEN commit, dirty-file hash of ravenframework/, and the plugin catalogue.
    @ In, root, str, RAVEN root
    @ Out, key, str
  """
  digest = hashlib.sha1()
  try:
    digest.update(subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL))
    digest.update(subprocess.check_output(['git', '-C', root, 'diff', '--stat', '--', 'ravenframework'], stderr=subprocess.DEVNULL))
  except Exception:
    digest.update(str(os.path.getmtime(os.path.join(root, 'ravenframework'))).encode())
  catalogue = os.path.join(root, 'plugins', 'plugin_directory.xml')
  if os.path.exists(catalogue):
    with open(catalogue, 'rb') as handle:
      digest.update(handle.read())
  return digest.hexdigest()[:16]

def cachePath(root=None):
  """
    Where the schema cache for this RAVEN lives.
    @ In, root, str, optional, RAVEN root
    @ Out, path, str
  """
  root = root or ravenRoot()
  base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
  return os.path.join(base, 'raven-language-server', 'schema-%s.json' % _cacheKey(root))

def loadSchema(rebuild=False, log=None):
  """
    The schema, from the cache when it is current, otherwise built and cached.
    @ In, rebuild, bool, optional, ignore the cache
    @ In, log, callable, optional, progress messages
    @ Out, schema, dict
  """
  root = ravenRoot()
  if root not in sys.path:
    sys.path.insert(0, root)
  path = cachePath(root)
  if not rebuild and os.path.exists(path):
    try:
      with open(path, encoding='utf-8') as handle:
        return json.load(handle)
    except (ValueError, OSError):
      # unreadable cache (e.g. written by an older version, or a disk problem): rebuild instead of failing
      if log:
        log('The cached RAVEN schema at %s could not be read; rebuilding it.' % path)
  if log:
    log('Building the RAVEN schema from %s (plugins included); this takes ~10 s once per RAVEN version.' % root)
  # RAVEN prints while importing; keep stdout clean (it is the LSP channel)
  saved = sys.stdout
  sys.stdout = sys.stderr
  try:
    schema = buildSchema()
  finally:
    sys.stdout = saved
  # Write to a temporary file in the same folder, then rename it into place. A rename is atomic, so a second
  # server starting at the same time (one per VS Code window) sees either no cache or a complete one, never a
  # half-written file.
  import tempfile
  folder = os.path.dirname(path)
  os.makedirs(folder, exist_ok=True)
  fd, tmp = tempfile.mkstemp(prefix='.schema-', suffix='.tmp', dir=folder)
  try:
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
      json.dump(schema, handle)
    os.replace(tmp, path)
  except Exception:
    if os.path.exists(tmp):
      os.unlink(tmp)
    raise
  return schema

class SchemaIndex:
  """
    Lookups over the schema for completion, hover and validation.
  """
  def __init__(self, schema):
    """
      Constructor.
      @ In, schema, dict, from loadSchema
      @ Out, None
    """
    self.schema = schema
    self.blocks = schema['blocks']

  def blockNames(self):
    """
      Top-level blocks allowed under <Simulation>.
      @ In, None
      @ Out, names, list(str)
    """
    return sorted(set(self.blocks) | set(EXTRA_BLOCKS))

  def entityTypes(self, block):
    """
      Entity types registered for a block (core and plugins).
      @ In, block, str
      @ Out, types, list(str)
    """
    return sorted(self.blocks.get(block, {}).get('entities', {}))

  def entitySpec(self, block, entityType, subType=None):
    """
      The spec of an entity, merged with its subType spec when it has one.
      @ In, block, str
      @ In, entityType, str, element name (e.g. MonteCarlo, ROM)
      @ In, subType, str, optional, subType attribute value
      @ Out, node, dict or None
    """
    base = self.blocks.get(block, {}).get('entities', {}).get(entityType)
    if base is None:
      return None
    group = self.schema['subTypes'].get('%s.%s' % (block, entityType))
    if not group or not subType or subType not in group:
      return base
    sub = group[subType]
    merged = dict(base)
    names = {a['name'] for a in base['attributes']}
    merged['attributes'] = base['attributes'] + [a for a in sub['attributes'] if a['name'] not in names]
    kids = {c['name'] for c in base['children']}
    merged['children'] = base['children'] + [c for c in sub['children'] if c['name'] not in kids]
    merged['description'] = sub.get('description') or base.get('description', '')
    return merged

  def subTypes(self, block, entityType):
    """
      Allowed subType values for an entity, or None if it has no subType factory.
      @ In, block, str
      @ In, entityType, str
      @ Out, values, list(str) or None
    """
    if (block, entityType) == ('Models', 'ExternalModel'):
      return [''] + self.schema.get('externalModelPlugins', [])
    group = self.schema['subTypes'].get('%s.%s' % (block, entityType))
    return sorted(group) if group is not None else None

  def specForPath(self, path, attributes):
    """
      Spec of the node at a path of tags, e.g. ['Simulation', 'Samplers', 'MonteCarlo', 'samplerInit'].
      @ In, path, list(str), tags from the root
      @ In, attributes, list(dict), attributes of each node on the path (for subType)
      @ Out, node, dict or None
    """
    if not path or path[0] != 'Simulation':
      return None
    if len(path) == 1:
      return self.schema.get('rootNode')
    block = path[1]
    if len(path) == 2:
      return self.blocks.get(block, {}).get('node')
    node = self.entitySpec(block, path[2], (attributes[2] or {}).get('subType'))
    for tag in path[3:]:
      if node is None:
        return None
      node = next((c for c in node['children'] if c['name'] == tag), None)
    return node
