// Copyright 2017 Battelle Energy Alliance, LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// VS Code client for the RAVEN language server (developer_tools/languageServer in RAVEN).
// It finds the RAVEN checkout and the Python of RAVEN's environment, starts the server with
// `python -m ravenLanguageServer`, and marks .xml files whose root is <Simulation> as RAVEN decks.

import * as cp from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as vscode from 'vscode';
import { LanguageClient, LanguageClientOptions, ServerOptions, State } from 'vscode-languageclient/node';

let client: LanguageClient | undefined;
let output: vscode.OutputChannel;

/** Folders upward from `start`, the start included. */
function upward(start: string): string[] {
  const out: string[] = [];
  let dir = path.resolve(start);
  for (;;) {
    out.push(dir);
    const parent = path.dirname(dir);
    if (parent === dir) { return out; }
    dir = parent;
  }
}

/** A RAVEN checkout: has raven_framework and the language server package. */
function isRavenRoot(dir: string): boolean {
  return fs.existsSync(path.join(dir, 'raven_framework')) &&
         fs.existsSync(path.join(dir, 'developer_tools', 'languageServer', 'ravenLanguageServer'));
}

/** RAVEN root from the setting, else the workspace folders, the open file, and their parents. */
function findRavenRoot(): string | undefined {
  const configured = vscode.workspace.getConfiguration('raven').get<string>('ravenRoot');
  if (configured) {
    const resolved = configured.replace(/^~(?=$|\/)/, os.homedir());
    return isRavenRoot(resolved) ? resolved : undefined;
  }
  const starts: string[] = [];
  for (const folder of vscode.workspace.workspaceFolders ?? []) { starts.push(folder.uri.fsPath); }
  const active = vscode.window.activeTextEditor?.document.uri;
  if (active?.scheme === 'file') { starts.push(path.dirname(active.fsPath)); }
  for (const start of starts) {
    for (const dir of upward(start)) {
      if (isRavenRoot(dir)) { return dir; }
      // a plugin checkout lives in raven/plugins/<name>
      if (path.basename(path.dirname(dir)) === 'plugins' && isRavenRoot(path.dirname(path.dirname(dir)))) {
        return path.dirname(path.dirname(dir));
      }
    }
  }
  return undefined;
}

/** Python of RAVEN's conda environment, found the way RAVEN's own scripts find it. */
function findPython(ravenRoot: string): string | undefined {
  const config = vscode.workspace.getConfiguration('raven');
  const explicit = config.get<string>('pythonPath');
  if (explicit) { return explicit; }
  const envName = config.get<string>('condaEnv') || process.env.RAVEN_LIBS_NAME || 'raven_libraries';
  const roots = [process.env.CONDA_PREFIX ? path.dirname(path.dirname(process.env.CONDA_PREFIX)) : '',
                 path.join(os.homedir(), 'miniconda3'), path.join(os.homedir(), 'mambaforge'),
                 path.join(os.homedir(), 'miniforge3'), path.join(os.homedir(), 'anaconda3'),
                 '/opt/conda', '/opt/miniconda3'].filter(Boolean);
  for (const base of roots) {
    const exe = process.platform === 'win32' ? path.join(base, 'envs', envName, 'python.exe')
                                             : path.join(base, 'envs', envName, 'bin', 'python');
    if (fs.existsSync(exe)) { return exe; }
  }
  // the env RAVEN's establish_conda_env.sh would load
  try {
    const script = path.join(ravenRoot, 'scripts', 'establish_conda_env.sh');
    if (fs.existsSync(script) && process.platform !== 'win32') {
      const found = cp.execSync(`bash -c 'source "${script}" --load --quiet >/dev/null 2>&1; command -v python'`,
                                { cwd: ravenRoot, encoding: 'utf8', timeout: 60000 }).trim();
      if (found) { return found; }
    }
  } catch { /* fall through */ }
  return undefined;
}

/** True when an .xml document's root element is <Simulation>. */
function isRavenDeck(doc: vscode.TextDocument): boolean {
  if (doc.uri.scheme !== 'file' || !doc.fileName.endsWith('.xml')) { return false; }
  const head = doc.getText(new vscode.Range(0, 0, Math.min(doc.lineCount, 400), 0));
  const noComments = head.replace(/<!--[\s\S]*?-->/g, '').replace(/<\?[\s\S]*?\?>/g, '');
  return /^\s*<Simulation\b/.test(noComments);
}

/** Switch RAVEN decks opened as plain XML to the RAVEN language, so the server sees them. */
async function claimDeck(doc: vscode.TextDocument): Promise<void> {
  if (!vscode.workspace.getConfiguration('raven').get<boolean>('validateAllXml')) { return; }
  if (doc.languageId === 'xml' && isRavenDeck(doc)) {
    await vscode.languages.setTextDocumentLanguage(doc, 'raven');
  }
}

async function startClient(context: vscode.ExtensionContext): Promise<void> {
  const ravenRoot = findRavenRoot();
  if (!ravenRoot) {
    output.appendLine('No RAVEN checkout found. Open a folder inside RAVEN (or a plugin) or set "raven.ravenRoot".');
    vscode.window.showWarningMessage('RAVEN language support: no RAVEN checkout found. Set "raven.ravenRoot".', 'Open settings')
      .then(choice => { if (choice) { vscode.commands.executeCommand('workbench.action.openSettings', 'raven.ravenRoot'); } });
    return;
  }
  const serverDir = path.join(ravenRoot, 'developer_tools', 'languageServer');
  const config = vscode.workspace.getConfiguration('raven');
  const baseEnv: NodeJS.ProcessEnv = { ...process.env, RAVEN_ROOT: ravenRoot, RAVEN_IGNORE_VERSIONS: '1', MPLBACKEND: 'Agg' };
  if (config.get<string>('condaEnv')) { baseEnv.RAVEN_LIBS_NAME = config.get<string>('condaEnv'); }
  let serverOptions: ServerOptions;
  const launcher = path.join(ravenRoot, 'raven_framework');
  if (!config.get<string>('pythonPath') && process.platform !== 'win32' && fs.existsSync(launcher)) {
    // like MOOSE's `app --language-server`: RAVEN activates its own environment
    output.appendLine(`RAVEN: ${ravenRoot}\nLaunching: raven_framework --language-server`);
    serverOptions = { command: launcher, args: ['--language-server'], options: { cwd: ravenRoot, env: baseEnv } };
  } else {
    const python = findPython(ravenRoot);
    if (!python) {
      vscode.window.showErrorMessage('RAVEN language support: no Python for RAVEN found. Set "raven.pythonPath" or "raven.condaEnv".');
      return;
    }
    output.appendLine(`RAVEN: ${ravenRoot}\nPython: ${python}`);
    const env = { ...baseEnv, PYTHONPATH: [serverDir, ravenRoot, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) };
    serverOptions = { command: python, args: ['-m', 'ravenLanguageServer'], options: { cwd: serverDir, env } };
  }
  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: 'file', language: 'raven' }, { scheme: 'file', language: 'raven-tests' }],
    outputChannel: output,
    traceOutputChannel: output,
  };
  // preflight: the server command with --check exits 3 when pygls is missing from RAVEN's environment
  const check = serverOptions as { command: string; args?: string[]; options?: cp.SpawnOptions };
  const pre = cp.spawnSync(check.command, [...(check.args ?? []), '--check'], { ...(check.options ?? {}), encoding: 'utf8', timeout: 120000 });
  if (pre.status === 3) {
    const text = (pre.stderr || '').trim();
    output.appendLine(text);
    const fix = (text.match(/^\s+(\S+ -m pip install "pygls[^"]*")/m) || [])[1];
    const choice = await vscode.window.showErrorMessage(
      'RAVEN language support needs the Python package "pygls" in the RAVEN environment.', ...(fix ? ['Copy install command'] : []), 'Show log');
    if (choice === 'Copy install command' && fix) { await vscode.env.clipboard.writeText(fix); }
    if (choice === 'Show log') { output.show(); }
    return;
  }
  client = new LanguageClient('raven', 'RAVEN Language Server', serverOptions, clientOptions);
  client.onDidChangeState(e => {
    if (e.newState === State.Running) { output.appendLine('Language server running.'); }
  });
  await client.start();
}

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  output = vscode.window.createOutputChannel('RAVEN');
  context.subscriptions.push(output);
  context.subscriptions.push(vscode.workspace.onDidOpenTextDocument(claimDeck));
  for (const doc of vscode.workspace.textDocuments) { await claimDeck(doc); }
  context.subscriptions.push(
    vscode.commands.registerCommand('raven.rebuildSchema', async () => {
      if (client) { await client.sendRequest('workspace/executeCommand', { command: 'raven.server.rebuildSchema', arguments: [] }); }
    }),
    vscode.commands.registerCommand('raven.restartServer', async () => {
      if (client) { await client.stop(); client = undefined; }
      await startClient(context);
    }),
    vscode.commands.registerCommand('raven.showOutput', () => output.show()),
  );
  await startClient(context);
}

export async function deactivate(): Promise<void> {
  if (client) { await client.stop(); }
}
