# RAVEN language server

Editor support for RAVEN input decks and rook `tests` specs, over the Language Server Protocol (LSP), so it
works in VS Code, Neovim, Emacs and any LSP editor. The schema is RAVEN's own `InputData` specs read from the
RAVEN you run, with every installed plugin, so the editor and RAVEN agree.

- `ravenLanguageServer/`: the server (Python, `pygls`).
- `vscode/`: the VS Code extension (`npm install && npm run package` builds the `.vsix`).
- `tests/`: protocol tests and a check against every RAVEN regression deck (registered with rook).

## Run

```
raven_framework --language-server          # LSP on stdin/stdout, in RAVEN's conda env
```

The server needs `pygls` in the RAVEN environment: `pip install "pygls>=1.3,<2"`.

## What it does

| | |
|---|---|
| Completion | blocks, entity types (core and plugins), child nodes, attributes, enum and `subType` values, entity names in references, step names in `<Sequence>` |
| Hover | manual text, type, default, allowed values; for a reference, where it is defined |
| Diagnostics | RAVEN's own `InputData` validation; unresolved, duplicate and unused entities; step rules RAVEN enforces in code; `ModuleToLoad`, `<Files>` and `<ExternalXML>` paths |
| Navigation | go to definition, find references, rename; go to the file behind `ModuleToLoad`, `<Files>`, `ExternalXML` |
| Outline, formatting | blocks / entities / step roles; re-indentation that never changes the parsed deck |
| rook `tests` files | tester and differ types and parameters (from rook, plugin testers included), missing inputs, outline, go to the deck |

The schema is cached per RAVEN commit and plugin set (`~/.cache/raven-language-server`); after changing RAVEN or
installing a plugin, run **RAVEN: Rebuild schema** in the editor.
