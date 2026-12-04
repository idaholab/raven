const vscode = require('vscode');
const assert = require('assert');
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }
exports.run = async function () {
  const uri = vscode.Uri.file(process.env.RAVEN_TEST_DECK);
  const doc = await vscode.workspace.openTextDocument(uri);
  await vscode.window.showTextDocument(doc);
  for (let i = 0; i < 120 && vscode.window.activeTextEditor.document.languageId !== 'raven'; i++) { await sleep(500); }
  const lang = vscode.window.activeTextEditor.document.languageId;
  console.log('RESULT languageId', lang);
  assert.strictEqual(lang, 'raven');
  let diags = [];
  for (let i = 0; i < 240; i++) { diags = vscode.languages.getDiagnostics(uri); if (diags.length) break; await sleep(500); }
  console.log('RESULT diagnostics', JSON.stringify(diags.map(d => [d.range.start.line + 1, d.severity, d.message.slice(0, 90)])));
  const text = vscode.window.activeTextEditor.document.getText();
  const pos = vscode.window.activeTextEditor.document.positionAt(text.indexOf('>mc</Sampler>') + 2);
  const comp = await vscode.commands.executeCommand('vscode.executeCompletionItemProvider', uri, pos);
  const labels = comp.items.map(i => typeof i.label === 'string' ? i.label : i.label.label);
  console.log('RESULT completion', JSON.stringify(labels.slice(0, 10)));
  const defs = await vscode.commands.executeCommand('vscode.executeDefinitionProvider', uri, pos);
  console.log('RESULT definition', JSON.stringify(defs.map(d => (d.range || d.targetRange).start.line + 1)));
  const hover = await vscode.commands.executeCommand('vscode.executeHoverProvider', uri, pos);
  console.log('RESULT hover', JSON.stringify(hover.map(h => h.contents.map(c => (c.value || c).slice(0, 80)))));
  assert.ok(labels.includes('mc'), 'completion should offer the Sampler name');
  assert.ok(defs.length === 1, 'definition should resolve');
  assert.ok(diags.some(d => d.message.includes('nope')), 'the unresolved reference should be reported');
};
