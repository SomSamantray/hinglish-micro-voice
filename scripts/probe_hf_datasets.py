"""Probe HuggingFace commercial-permissive Indian English & Hindi datasets on Colab VM."""

from __future__ import annotations

import os
from huggingface_hub import HfApi
from datasets import get_dataset_config_names, load_dataset

CANDIDATES = [
    ("ai4bharat/Rasa", None),
    ("ai4bharat/IndicVoices-R", None),
    ("ai4bharat/IndicVoices", None),
    ("SPRINGLab/IndicTTS-Hindi", None),
    ("SPRINGLab/IndicTTS-English", None),
    ("SPRINGLab/IndicTTS_Hindi", None),
    ("SPRINGLab/IndicTTS_English", None),
    ("google/fleurs", "hi_in"),
    ("google/fleurs", "en_us"),
    ("openslr/librispeech_asr", "clean"),
    ("ylacombe/expresso", None),
    ("parler-tts/mls_eng_10k", None),
]


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    who = api.whoami()
    print(f"HF authenticated as: {who.get('name') or who.get('email')}", flush=True)

    for repo, cfg in CANDIDATES:
        try:
            cfgs = [cfg] if cfg else get_dataset_config_names(repo, token=token)
            use_cfg = cfgs[0] if cfgs else None
            ds = load_dataset(repo, use_cfg, split="train", streaming=True, token=token, trust_remote_code=True)
            row = next(iter(ds))
            keys = list(row.keys())
            print(f"OK  | {repo:30s} | configs={cfgs[:6]} | keys={keys[:8]}", flush=True)
        except Exception as exc:
            msg = str(exc).splitlines()[0][:110]
            print(f"NO  | {repo:30s} | {msg}", flush=True)


if __name__ == "__main__":
    main()
