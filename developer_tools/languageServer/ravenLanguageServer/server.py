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
  The RAVEN language server (LSP over stdio).

  Run:  python -m ravenLanguageServer            (from developer_tools/languageServer, in the RAVEN env)
  or:   raven_framework --language-server

  Features, for RAVEN decks (*.xml with a <Simulation> root):
    completion   blocks, entity types (core + plugins), child nodes, attributes, enum/subType values,
                 entity names for references (by class)
    hover        spec description, type, default, allowed values; the definition behind a reference
    diagnostics  RAVEN's own InputData validation, links, step rules, file and module paths
    definition / references / rename   for entity names
    symbols      document outline: blocks, entities, steps
    formatting   consistent XML indentation
  and for RAVEN `tests` specs: completion, outline, and go-to the deck a test runs.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import contextlib
import os
import sys

# A language server never draws; a GUI matplotlib backend (TkAgg/MacOSX) imported by RAVEN would try to open a
# window, which on macOS aborts the process when it is not the main thread. Force the non-GUI backend first.
os.environ['MPLBACKEND'] = 'Agg'
import threading
from urllib.parse import unquote, urlparse

from lsprotocol import types as lsp
from pygls.server import LanguageServer

from . import crossRefs, formatting, schemaIndex, testsSpec, validation
from .xmlPositions import Document, expandExternalXML

SEVERITY = {validation.ERROR: lsp.DiagnosticSeverity.Error, validation.WARNING: lsp.DiagnosticSeverity.Warning,
            validation.INFO: lsp.DiagnosticSeverity.Information, crossRefs.HINT: lsp.DiagnosticSeverity.Hint}

@contextlib.contextmanager
def _quietStdout():
  """
    RAVEN prints while building specs; stdout is the LSP channel, so send it to stderr meanwhile.
    @ In, None
    @ Out, None
  """
  saved = sys.stdout
  sys.stdout = sys.stderr
  try:
    yield
  finally:
    sys.stdout = saved

def _path(uri):
  """
    file:// URI -> filesystem path.
    @ In, uri, str
    @ Out, path, str or None
  """
  parsed = urlparse(uri)
  return unquote(parsed.path) if parsed.scheme == 'file' else None

def _lspRange(r):
  """
    xmlPositions.Range -> lsp.Range.
    @ In, r, Range
    @ Out, range, lsp.Range
  """
  return lsp.Range(start=lsp.Position(line=r.start[0], character=r.start[1]),
                   end=lsp.Position(line=r.end[0], character=r.end[1]))

class RavenLanguageServer(LanguageServer):
  """
    pygls server holding the schema index and the parsed documents.
  """
  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    super().__init__('raven-language-server', 'v0.1')
    self.index = None
    self.manual = None
    self._ready = threading.Event()
    self.parsed = {}

  def loadSchema(self, rebuild=False):
    """
      Load (or rebuild) the schema; RAVEN and its plugins are imported once.
      @ In, rebuild, bool, optional
      @ Out, None
    """
    with _quietStdout():
      root = schemaIndex.ravenRoot()
      if root not in sys.path:
        sys.path.insert(0, root)
      schema = schemaIndex.loadSchema(rebuild=rebuild, log=lambda m: print(m, file=sys.stderr))
      schemaIndex.loadAllPlugins()          # validation imports the live factories too
    self.index = schemaIndex.SchemaIndex(schema)
    from . import manualDocs
    self.manual = manualDocs.load(schemaIndex.ravenRoot())   # ~30 ms; read each start so manual edits show up
    self._ready.set()

  def reportSchema(self):
    """
      Log what the schema contains, including spec errors RAVEN raised (never hidden).
      @ In, None
      @ Out, None
    """
    schema = self.index.schema if self.index else {}
    errors = schema.get('errors', [])
    self.show_message_log('RAVEN schema ready: %d blocks, plugins %s, %d spec errors%s' % (
      len(schema.get('blocks', {})), schema.get('plugins'), len(errors), ''.join('\n  %s/%s: %s' % (e['block'], e['entity'], e['error']) for e in errors)))

server = RavenLanguageServer()

def _isTestsSpec(uri):
  """
    Whether a document is a rook `tests` spec.
    @ In, uri, str
    @ Out, isSpec, bool
  """
  return os.path.basename(_path(uri) or '') == 'tests'

def _analyse(ls, uri, text):
  """
    Parse a deck, expand ExternalXML, and gather every diagnostic.
    @ In, ls, RavenLanguageServer
    @ In, uri, str
    @ In, text, str
    @ Out, doc, Document
    @ Out, diagnostics, list(lsp.Diagnostic)
  """
  path = _path(uri)
  deckDir = os.path.dirname(path) if path else None
  doc = Document(text)
  problems = []
  if doc.root is not None and doc.root.tag == 'Simulation' and deckDir:
    inner = crossRefs.outerDeckFor(path)
    for range_, message in expandExternalXML(doc, deckDir):
      severity = validation.WARNING if inner else validation.ERROR
      if inner:
        message += ' (this deck is run by %s, which resolves it in its run folder)' % os.path.basename(inner)
      problems.append(validation.Problem(range_, severity, message, 'external-xml'))
  ls._ready.wait()
  if doc.root is not None and doc.root.tag == 'Simulation':
    with _quietStdout():
      problems += validation.validate(doc, ls.index)
    links = crossRefs.Links(doc)
    problems += crossRefs.check(doc, links) + crossRefs.checkSteps(doc, links)
    problems += crossRefs.checkPaths(doc, links, deckDir, inner=crossRefs.outerDeckFor(path) if path else None)
  elif doc.root is not None:
    problems += [validation.Problem(r, validation.ERROR, m, 'xml') for r, m in doc.problems]
  diagnostics = []
  for p in problems:
    node = _nodeOf(doc, p.range)
    source = getattr(node, 'sourceFile', None) if node is not None else None
    if source and source != path:
      host = _includeHost(node)
      if host is None:
        continue
      diagnostics.append(lsp.Diagnostic(range=_lspRange(host.tagRange), severity=SEVERITY.get(p.severity, lsp.DiagnosticSeverity.Error),
                                        message='In %s: %s' % (os.path.basename(source), p.message), source='raven', code=p.code))
      continue
    diagnostics.append(lsp.Diagnostic(range=_lspRange(p.range), severity=SEVERITY.get(p.severity, lsp.DiagnosticSeverity.Error),
                                      message=p.message, source='raven', code=p.code,
                                      tags=[lsp.DiagnosticTag.Unnecessary] if p.code == 'unused' else None))
  return doc, diagnostics

def _nodeOf(doc, range_):
  """
    The node a diagnostic range belongs to (to tell included content from the deck's own).
    @ In, doc, Document
    @ In, range_, Range
    @ Out, node, Node or None
  """
  if doc.root is None or range_ is None:
    return None
  for node in doc.root.iter():
    for r in (node.tagRange, node.textRange) + tuple(a.valueRange for a in node.attributes.values()) + tuple(a.nameRange for a in node.attributes.values()):
      if r is range_:
        return node
  return None

def _includeHost(node):
  """
    The <ExternalXML> node of the deck through which an included node was loaded.
    @ In, node, Node
    @ Out, host, Node or None
  """
  while node is not None:
    if hasattr(node, 'includedFrom') and not hasattr(node.includedFrom, 'sourceFile'):
      return node.includedFrom
    node = node.parent
  return None

def _publish(ls, uri, text):
  """
    Analyse and publish diagnostics for a document.
    @ In, ls, RavenLanguageServer
    @ In, uri, str
    @ In, text, str
    @ Out, None
  """
  if _isTestsSpec(uri):
    spec = testsSpec.TestsSpec(text, _path(uri))
    ls.parsed[uri] = spec
    ls.publish_diagnostics(uri, [lsp.Diagnostic(range=_lspRange(p.range), severity=SEVERITY[p.severity], message=p.message, source='raven', code=p.code)
                                 for p in spec.problems()])
    return
  doc, diagnostics = _analyse(ls, uri, text)
  ls.parsed[uri] = doc
  ls.publish_diagnostics(uri, diagnostics)

@server.feature(lsp.INITIALIZED)
def initialized(ls, params):
  """
    Report the schema status (it was loaded on the main thread before the server started).
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.InitializedParams
    @ Out, None
  """
  ls.reportSchema()

@server.feature(lsp.TEXT_DOCUMENT_DID_OPEN)
def didOpen(ls, params):
  """
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.DidOpenTextDocumentParams
    @ Out, None
  """
  _publish(ls, params.text_document.uri, params.text_document.text)

@server.feature(lsp.TEXT_DOCUMENT_DID_CHANGE)
def didChange(ls, params):
  """
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.DidChangeTextDocumentParams
    @ Out, None
  """
  document = ls.workspace.get_text_document(params.text_document.uri)
  _publish(ls, params.text_document.uri, document.source)

@server.feature(lsp.TEXT_DOCUMENT_DID_SAVE)
def didSave(ls, params):
  """
    Re-check on save (paths may have appeared on disk).
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.DidSaveTextDocumentParams
    @ Out, None
  """
  document = ls.workspace.get_text_document(params.text_document.uri)
  _publish(ls, params.text_document.uri, document.source)

def _doc(ls, uri):
  """
    Freshly parsed document for a uri.
    @ In, ls, RavenLanguageServer
    @ In, uri, str
    @ Out, doc, Document
  """
  document = ls.workspace.get_text_document(uri)
  doc = Document(document.source)
  path = _path(uri)
  if path and doc.root is not None and doc.root.tag == 'Simulation':
    expandExternalXML(doc, os.path.dirname(path))
  return doc

@server.feature(lsp.TEXT_DOCUMENT_COMPLETION, lsp.CompletionOptions(trigger_characters=['<', ' ', '"', ',', '=']))
def completion(ls, params):
  """
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.CompletionParams
    @ Out, list, lsp.CompletionList
  """
  from . import completion as completionModule
  uri = params.text_document.uri
  document = ls.workspace.get_text_document(uri)
  if _isTestsSpec(uri):
    items = testsSpec.complete(document.source, (params.position.line, params.position.character), _path(uri))
  else:
    ls._ready.wait()
    items = completionModule.complete(document.source, (params.position.line, params.position.character), ls.index)
  return lsp.CompletionList(is_incomplete=False, items=items)

@server.feature(lsp.TEXT_DOCUMENT_HOVER)
def hover(ls, params):
  """
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.HoverParams
    @ Out, hover, lsp.Hover or None
  """
  from . import completion as completionModule
  if _isTestsSpec(params.text_document.uri):
    return None
  ls._ready.wait()
  doc = _doc(ls, params.text_document.uri)
  text = completionModule.hoverText(doc, (params.position.line, params.position.character), ls.index, crossRefs.Links(doc), ls.manual)
  return lsp.Hover(contents=lsp.MarkupContent(kind=lsp.MarkupKind.Markdown, value=text)) if text else None

def _location(uri, node, range_):
  """
    Location of a node, in its own file when it came from an ExternalXML include.
    @ In, uri, str, the open document
    @ In, node, Node
    @ In, range_, Range
    @ Out, location, lsp.Location
  """
  source = getattr(node, 'sourceFile', None)
  return lsp.Location(uri=('file://' + source) if source else uri, range=_lspRange(range_))

@server.feature(lsp.TEXT_DOCUMENT_DEFINITION)
def definition(ls, params):
  """
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.DefinitionParams
    @ Out, locations, list(lsp.Location)
  """
  uri = params.text_document.uri
  pos = (params.position.line, params.position.character)
  if _isTestsSpec(uri):
    target = testsSpec.TestsSpec(ls.workspace.get_text_document(uri).source, _path(uri)).deckAt(pos)
    return [lsp.Location(uri='file://' + target, range=lsp.Range(start=lsp.Position(line=0, character=0), end=lsp.Position(line=0, character=0)))] if target else []
  doc = _doc(ls, uri)
  links = crossRefs.Links(doc)
  item = links.at(pos)
  if isinstance(item, crossRefs.Reference):
    return [_location(uri, d.node, d.node.attributes['name'].valueRange) for d in links.resolve(item)]
  path = _path(uri)
  node = doc.nodeAt(pos)
  if node is not None and path:
    target = crossRefs.fileTarget(node, pos, os.path.dirname(path), doc)
    if target:
      return [lsp.Location(uri='file://' + target, range=lsp.Range(start=lsp.Position(line=0, character=0), end=lsp.Position(line=0, character=0)))]
  return []

@server.feature(lsp.TEXT_DOCUMENT_REFERENCES)
def references(ls, params):
  """
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.ReferenceParams
    @ Out, locations, list(lsp.Location)
  """
  uri = params.text_document.uri
  doc = _doc(ls, uri)
  links = crossRefs.Links(doc)
  item = links.at((params.position.line, params.position.character))
  definition_ = links.resolve(item)[0] if isinstance(item, crossRefs.Reference) and links.resolve(item) else item
  if not isinstance(definition_, crossRefs.Definition):
    return []
  out = [_location(uri, r.node, r.node.textRange) for r in links.referencesTo(definition_)]
  if params.context.include_declaration:
    out.insert(0, _location(uri, definition_.node, definition_.node.attributes['name'].valueRange))
  return out

@server.feature(lsp.TEXT_DOCUMENT_RENAME)
def rename(ls, params):
  """
    Rename an entity and every reference to it (in this file; included files are not edited).
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.RenameParams
    @ Out, edit, lsp.WorkspaceEdit or None
  """
  uri = params.text_document.uri
  doc = _doc(ls, uri)
  links = crossRefs.Links(doc)
  item = links.at((params.position.line, params.position.character))
  definition_ = links.resolve(item)[0] if isinstance(item, crossRefs.Reference) and links.resolve(item) else item
  if not isinstance(definition_, crossRefs.Definition):
    return None
  edits = []
  if not hasattr(definition_.node, 'sourceFile'):
    edits.append(lsp.TextEdit(range=_lspRange(definition_.node.attributes['name'].valueRange), new_text=params.new_name))
  for r in links.referencesTo(definition_):
    if not hasattr(r.node, 'sourceFile'):
      edits.append(lsp.TextEdit(range=_lspRange(r.node.textRange), new_text=params.new_name))
  return lsp.WorkspaceEdit(changes={uri: edits})

@server.feature(lsp.TEXT_DOCUMENT_DOCUMENT_SYMBOL)
def symbols(ls, params):
  """
    Outline: blocks, then entities (type and name), then step roles.
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.DocumentSymbolParams
    @ Out, symbols, list(lsp.DocumentSymbol)
  """
  uri = params.text_document.uri
  source = ls.workspace.get_text_document(uri).source
  if _isTestsSpec(uri):
    return testsSpec.TestsSpec(source, _path(uri)).symbols()
  doc = Document(source)
  if doc.root is None:
    return []
  out = []
  for block in doc.root.children:
    children = []
    for entity in block.children:
      name = entity.get('name')
      roles = [lsp.DocumentSymbol(name='%s: %s' % (c.tag, c.text.strip()), detail=c.get('type', ''), kind=lsp.SymbolKind.Field,
                                  range=_lspRange(c.range), selection_range=_lspRange(c.tagRange))
               for c in entity.children if 'class' in c.attributes] if block.tag == 'Steps' else None
      children.append(lsp.DocumentSymbol(name=name or entity.tag, detail=entity.tag if name else '', kind=lsp.SymbolKind.Object,
                                         range=_lspRange(entity.range), selection_range=_lspRange(entity.tagRange), children=roles))
    out.append(lsp.DocumentSymbol(name=block.tag, kind=lsp.SymbolKind.Module, range=_lspRange(block.range),
                                  selection_range=_lspRange(block.tagRange), children=children))
  return out

@server.feature(lsp.TEXT_DOCUMENT_FORMATTING)
def format_(ls, params):
  """
    @ In, ls, RavenLanguageServer
    @ In, params, lsp.DocumentFormattingParams
    @ Out, edits, list(lsp.TextEdit)
  """
  document = ls.workspace.get_text_document(params.text_document.uri)
  formatted = formatting.formatXML(document.source, indent=' ' * (params.options.tab_size or 2)) if not _isTestsSpec(params.text_document.uri) \
    else testsSpec.formatSpec(document.source)
  if formatted is None or formatted == document.source:
    return []
  lines = document.source.split('\n')
  return [lsp.TextEdit(range=lsp.Range(start=lsp.Position(line=0, character=0), end=lsp.Position(line=len(lines), character=0)), new_text=formatted)]

@server.command('raven.server.rebuildSchema')
def rebuildSchema(ls, *args):
  """
    Rebuild the schema (after changing RAVEN or installing a plugin).
    @ In, ls, RavenLanguageServer
    @ Out, None
  """
  ls.loadSchema(rebuild=True)
  for uri in list(ls.parsed):
    _publish(ls, uri, ls.workspace.get_text_document(uri).source)

def main():
  """
    Load RAVEN and the schema on the main thread, then serve LSP on stdio.
    @ In, None
    @ Out, None
  """
  server.loadSchema()
  server.start_io()
