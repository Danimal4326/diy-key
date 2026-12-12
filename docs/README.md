# Documentation

The files stay flat in this repository because the settings generator, tests, deploy
examples and code comments reference their current paths. This index is the file map.

## How-to

- [Docker](docker.md): run the key on Linux x86-64 with Compose, including Intel GPU and NPU.
- [Linux with systemd](linux.md): install and run the key on an Orange Pi or another Linux host.
- [macOS with launchd](macos.md): build, configure and run the key on Apple Silicon.
- [Upgrading to 2.0](upgrade-v2.md): move an existing install to the v2 layout and state paths.
- [Local web console](webui.md): use the console, its settings and its access token.
- [Orchestrator](orchestrator.md): report to a diy-orchestrator and accept its commands.

## Reference

- [Features](features.md): what each Protect feature does, the model or setting it needs, and known issues.
- [Models](models.md): model files, exports, licence plates and Deep Analysis search.
- [Settings](settings.md): every `diykey.env` setting, generated from the settings schema.
- [Specification](spec.md): repository rules, processes, protocol summary, state and testing.

## Explanation

- [Web console design](design.md): rules, theme, components and page conventions.
- [Future backlog](future-backlog.md): longer-term accuracy, summary, throughput and packaging work.
- [Memory and speed notes](notes/memory-speed-2026-11.md): dated measurements on Apple Silicon.
- [Web console mockup assessment](notes/webui-console-mockup.md): the console design review and its outcome.
