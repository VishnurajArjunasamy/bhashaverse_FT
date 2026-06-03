from fairseq_tokenizer import FairseqTokenizer
from datasets import Dataset as HFDataset
from torch.utils.data import Dataset

LANGUAGE_MAPPING = {
    "asm": "asm_Beng", "ben": "ben_Beng", "ban": "ben_Beng",
    "brx": "brx_Deva", "doi": "doi_Deva", "gom": "gom_Deva",
    "guj": "guj_Gujr", "hin": "hin_Deva", "kan": "kan_Knda",
    "kas_arab": "kas_Arab", "kas": "kas_Arab", "kas_deva": "kas_Deva",
    "mai": "mai_Deva", "mal": "mal_Mlym", "mar": "mar_Deva",
    "mni_beng": "mni_Beng", "mni": "mni_Beng", "mni_mtei": "mni_Mtei",
    "npi": "npi_Deva", "ory": "ory_Orya", "ori": "ory_Orya",
    "odi": "ory_Orya", "pan": "pan_Guru", "pun": "pan_Guru",
    "san": "san_Deva", "sat": "sat_Olck", "snd_arab": "snd_Arab",
    "snd_deva": "snd_Deva", "snd": "snd_Arab", "tam": "tam_Taml",
    "tel": "tel_Telu", "urd_arab": "urd_Arab", "urd": "urd_Arab",
    "eng": "eng_Latn",
}

_FLORES_CODES = set(LANGUAGE_MAPPING.values())


def _resolve_lang(code: str, idx: int, field: str) -> str:
    """
    Accept either short code ("pan") or full FLORES code ("pan_Guru").
    Returns the FLORES code.
    """
    if code in LANGUAGE_MAPPING:
        return LANGUAGE_MAPPING[code]       # e.g. "eng" → "eng_Latn"
    if code in _FLORES_CODES:
        return code                         # already a FLORES code
    raise ValueError(
        f"Unknown {field} '{code}' at index {idx}. "
        f"Use a short code (e.g. 'eng', 'tel') or a FLORES code (e.g. 'eng_Latn')."
    )


class MultilingualDataset(Dataset):
    """
    Wraps a HuggingFace dataset loaded from JSON.

    Expected fields per record:
        source      : source text
        target      : target text
        source_lang : short language code  e.g. "eng", "hin"
        target_lang : short language code  e.g. "tel", "tam"

    The language tag is built per-example so a single dataset can contain
    multiple language pairs — full multilingual training.
    """

    def __init__(
        self,
        hf_dataset : HFDataset,
        tokenizer  : FairseqTokenizer,
        max_len    : int = 512,
    ):
        self.data    = hf_dataset
        self.tok     = tokenizer
        self.max_len = max_len

        # ── Validate required fields ──────────────────────────────────────
        required = {"source", "target", "source_lang", "target_lang"}
        missing  = required - set(hf_dataset.column_names)
        if missing:
            raise ValueError(
                f"Dataset missing required fields: {missing}\n"
                f"Found: {hf_dataset.column_names}\n"
                f"Each record must have: source, target, source_lang, target_lang"
            )

        # ── Show language pair distribution ───────────────────────────────
        from collections import Counter
        pairs = Counter(
            f"{r['source_lang']}→{r['target_lang']}" for r in hf_dataset
        )
        print(f"    {len(hf_dataset):,} examples  |  "
              f"language pairs: {dict(pairs)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]

        src_flores = _resolve_lang(row["source_lang"], idx, "source_lang")
        tgt_flores = _resolve_lang(row["target_lang"], idx, "target_lang")

        # FIX 1: was row["src"] — field is named "source"
        # FIX 2: pass self.max_len directly; encode_src/encode_tgt already
        #        handle the EOS slot internally via ids[:max_len] + [EOS]
        src_ids = self.tok.encode_src(
            row["source"], src_flores, tgt_flores, self.max_len
        )
        tgt_ids = self.tok.encode_tgt(
            row["target"], self.max_len
        )

        return {
            "input_ids":      src_ids,
            "attention_mask": [1] * len(src_ids),
            "labels":         tgt_ids,
        }