# Development

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'
ruff check .
python -m pytest tests
```

`pytest tests` runs the unit tests and an end-to-end `vf-run` run against the fake drumsd and the mock policy: single
environments, fork groups, invalid children that are dropped, a mid-episode environment failure, the reuse guard,
quarantine. Nothing in `tests/` talks to a real drumsd. CI ([ci.yml](../.github/workflows/ci.yml)) runs exactly these
three commands on Ubuntu with Python 3.11 and 3.12.

The task factory's generator pins `pillow==11.0.0` (drumsd's checker venv), which conflicts with prime-rl's renderers,
so it lives in its own venv; the factory tests also need the checker venv's parsers:

```bash
python3 -m venv .venv-factory
.venv-factory/bin/pip install -r t6/requirements-factory.txt pymupdf==1.28.2 pypdf==6.20.1 pandas==2.2.3 pytest pytest-asyncio
.venv-factory/bin/pip install -e . --no-deps
.venv-factory/bin/python -m pytest tests/test_factory.py
```

Validation on a live host (`drums_tasks.validate`), the acceptance run on a fresh host with a real model
(`acceptance/`), the replication pipeline (`t6/`) and the GPU setup for prime-rl (`gpu/`) need a Drums host; their
scripts document their own inputs.

## Status

Beta. Tested against verifiers `60290d43` (the commit prime-rl `a566e5d8` pins), drumsd v0.2.0, and drums-sdk 0.3.0
and 0.4.0 (`drums-sdk>=0.3.0,<0.5`).

- Stable: the taskset and environment configuration, the drop rules, the record format, the three tool styles.
- Working, may change: the task factory's families and checker kinds (`GENERATOR_VERSION` changes when a build's bytes
  change), the verl and SkyRL adapters.
- Not verified: running this package through the Drums Cloud gateway rather than against a drumsd host directly.

## Vendored code: SCALE-CUA

`src/drums_verifiers/scalecua.py` carries the ScaleCUA OSWorld agent format (system prompt, the single `computer`
tool, tool call to pyautogui), copied from
[THUDM/SCALE-CUA](https://github.com/THUDM/SCALE-CUA) at commit `3929e2fe` (`osworld_eval/mm_agents/scalecua-osworld/utils.py`
and `main.py`), Apache License 2.0, Copyright the SCALE-CUA authors. One modification, recorded in the file as section
4(b) of the licence requires: the system prompt no longer gives the model the image's sudo password. In a Drums
environment the desktop user has no privilege escalation and an agent is never handed a credential.
