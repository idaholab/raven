# RAVEN Language Support

![RAVEN Language Support in action: hover documentation, completion, live validation, go to definition](https://raw.githubusercontent.com/Jimmy-INL/raven/raven_language_server/developer_tools/languageServer/vscode/images/demo.gif)

Editor support for [RAVEN](https://github.com/idaholab/raven) input files and rook `tests` specs, for RAVEN
and every installed RAVEN plugin. The schema comes from the RAVEN you run (its own InputData specs), so the
editor and RAVEN agree, and a newly installed plugin shows up after **RAVEN: Rebuild schema**.

## Features

- **Completion** of blocks, entity types (core and plugins), child nodes, attributes, enum and `subType`
  values, entity names in references (`<Model class="Models" ...>`), and step names in `<Sequence>`.
- **Hover** with the manual text, type, default and allowed values; on a reference, where it is defined.
- **Live validation** with RAVEN's own parser: unknown nodes and attributes, wrong value types, missing
  required nodes, plus links (unresolved, duplicate, unused), step rules RAVEN enforces (one Model, Sampler
  or Optimizer, no DataObject both Input and Output of a MultiRun, ...), `ModuleToLoad` and file paths,
  and `<ExternalXML>` includes.
- **Go to definition, find references, rename** for entity names; go to the file behind `ModuleToLoad`,
  `<Files>` entries and `ExternalXML`.
- **Outline** of blocks, entities and step roles; **formatting** that only changes indentation.
- **rook `tests` files**: tester and differ types and parameters (read from rook, plugin testers included),
  missing inputs, outline, and go to the deck a test runs.

## Requirements

A RAVEN checkout with its conda environment (`scripts/establish_conda_env.sh --install`). The extension
finds RAVEN from the open folder (or set `raven.ravenRoot`) and RAVEN's Python (or set `raven.pythonPath`).
The server needs `pygls` in that environment: `pip install "pygls>=1.3,<2"`.

## Install

`code --install-extension raven-language-support-<version>.vsix`, or **Extensions: Install from VSIX...**

## Author

Mohammad Abdo ([@Jimmy-INL](https://github.com/Jimmy-INL)), Idaho National Laboratory.
