// Launch a real VS Code with only this extension, open RAVEN decks, and check the server answers.
const path = require('path');
const { runTests } = require('@vscode/test-electron');
(async () => {
  try {
    await runTests({
      vscodeExecutablePath: process.env.VSCODE_EXECUTABLE || undefined,
      extensionDevelopmentPath: path.resolve(__dirname, '..'),
      extensionTestsPath: path.resolve(__dirname, 'suite.js'),
      // macOS caps Unix socket paths at 104 chars; keep VS Code's user-data dir short
      launchArgs: [process.env.RAVEN_TEST_WORKSPACE, '--disable-extensions', '--user-data-dir', '/tmp/rvlsp-ud', '--extensions-dir', '/tmp/rvlsp-ext'],
      extensionTestsEnv: { RAVEN_TEST_DECK: process.env.RAVEN_TEST_DECK },
    });
  } catch (err) { console.error(err); process.exit(1); }
})();
