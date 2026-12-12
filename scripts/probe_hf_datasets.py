"""Verify exact splits, columns, and sample rates for the 100h studio Indian TTS mix."""

from __future__ import annotations

from datasets import get_dataset_split_names, load_dataset

TARGETS = [
    ("SPRINGLab/IndicTTS-Hindi", None),
    ("SPRINGLab/IndicTTS-English", None),
    ("ViuAI/ViuAI_Hindi_TTS_50h", None),
    ("SayantanJoker/SYSPIN_Hindi_Female_TTS", None),
    ("SayantanJoker/SYSPIN_Hindi_Male_TTS", None),
    ("openslr/librispeech_asr", "clean"),
]


def main() -> None:
    for repo, cfg in TARGETS:
        try:
            splits = get_dataset_split_names(repo, cfg)
            sp = "train.100" if "train.100" in splits else ("train" if "train" in splits else splits[0])
            ds = load_dataset(repo, cfg, split=sp, streaming=True)
            row = next(iter(ds))
            aud = row.get("audio")
            sr = aud["sampling_rate"] if isinstance(aud, dict) else type(aud).__name__
            txt_keys = {k: str(v)[:50] for k, v in row.items() if k != "audio"}
            print(f"OK | {repo:38s} | split={sp:10s} | sr={sr} | fields={txt_keys}", flush=True)
        except Exception as exc:
            print(f"NO | {repo:38s} | {str(exc).splitlines()[0][:110]}", flush=True)


if __name__ == "__main__":
    main()
