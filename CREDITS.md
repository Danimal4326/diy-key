<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Credits

The AI Key emulator's protocol code is original to this project. The shared
plumbing imported from the sibling **pi-port** project (also by hutchx86) is:

| File | Origin |
|---|---|
| `diykey/core/config.py` | derived from `piport/config.py` |
| `diykey/targets/systemd.py` (the instance manager) | derived from `piport/instance_manager.py` |
| `diykey/protocol/discovery.py` | rewritten on `piport/discovery.py` |
| `diykey/protocol/adopt_http.py` | state/TLS handling from `piport/http_api.py` |
| `diykey/protocol/ucp4/client.py`, `wire.py` | framing/reconnect handling from `piport/ucp4_client.py` |
| `diykey/run_all.py` | supervision policy from `piport/run_all.py` |
| `diykey/tests/*` | adapted from `piport/tests/*` |

Those files carry `SPDX-License-Identifier: AGPL-3.0-or-later` and
`Copyright (C) 2026 hutchx86`. The repository as a whole is licensed
AGPL-3.0-or-later (see `LICENSE`); no vendor code or binaries are redistributed.

## Web console design

The five-view local console (Activity, Services, Modules, Models and Settings), its module
cards and settings layout, the compact task counters and the service and endpoint views are
based on a prototype by **redalert11** ([GitHub](https://github.com/redalert11)), shared as a
Claude artifact. The prototype used example data and did not reach a real key; the
implementation in `diykey/webui/` is original to this project.

## Third-party code

Third-party code under its own licence:

| File | Origin | Licence |
|---|---|---|
| `diykey/ai/clip_tokenizer.py` | `SimpleTokenizer` from open_clip 4.2.2 (`open_clip/tokenizer.py`), itself from OpenAI's CLIP; trimmed to encoding, numpy output, ftfy/regex optional | MIT, Copyright (c) 2021 OpenAI and (c) 2012-2021 Gabriel Ilharco et al.; notice kept in the file |

`_build()` in `diykey/ai/reid_model.py` re-implements the OSNet-AIN x1.0 network of
**torchreid** (KaiyangZhou/deep-person-reid, `torchreid/models/osnet_ain.py`), with the same
module names so its published checkpoints load unchanged. torchreid is under the MIT licence:

```
MIT License

Copyright (c) 2018 Kaiyang Zhou

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The OSNet-AIN MSMT17 weights (Hugging Face `kaiyangzhou/osnet`, MIT) are downloaded by the user
or by `tools/model_export/export_osnet.py`; no weights are in this repository.
