import torch
import json
import sentencepiece as spm_lib


class FairseqTokenizer:
    """
    SPM + fairseq dict tokenizer.

    Must be used for encoding — the HF PreTrainedTokenizerFast
    re-segments some subwords differently (e.g. 'Telu' → wrong IDs),
    causing the model to look up wrong embeddings.

    Also implements .pad() so DataCollatorForSeq2Seq works without
    a HF tokenizer.
    """

    def __init__(self, spm_path: str, dict_path: str):
        self.sp = spm_lib.SentencePieceProcessor(model_file=spm_path)

        with open(dict_path, encoding="utf-8") as f:
            d = json.load(f)

        self.src_sym2id = d["src"]
        self.tgt_sym2id = d["tgt"]
        self.tgt_id2sym = {v: k for k, v in d["tgt"].items()}

        sp       = d["special"]
        self.BOS = sp["bos"]   # 0
        self.PAD = sp["pad"]   # 1
        self.EOS = sp["eos"]   # 2
        self.UNK = sp["unk"]   # 3

        # Attributes DataCollatorForSeq2Seq checks
        self.pad_token_id     = self.PAD
        self.eos_token_id     = self.EOS
        self.bos_token_id     = self.BOS
        self.padding_side     = "right"
        self.model_max_length = 512

    def encode_src(self, text: str, src_flores: str, tgt_flores: str,
                   max_len: int = 511) -> list:
        tagged = f"###{src_flores}-to-{tgt_flores}### {text}"
        pieces = self.sp.encode(tagged, out_type=str)
        ids    = [self.src_sym2id.get(p, self.UNK) for p in pieces]
        return ids[:max_len] + [self.EOS]

    def encode_tgt(self, text: str, max_len: int = 511) -> list:
        pieces = self.sp.encode(text, out_type=str)
        ids    = [self.tgt_sym2id.get(p, self.UNK) for p in pieces]
        return ids[:max_len] + [self.EOS]

    def decode(self, ids: list, skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            ids = [t for t in ids
                   if t not in (self.BOS, self.PAD, self.EOS)]
        pieces = [self.tgt_id2sym.get(t, "") for t in ids]
        return self.sp.decode(pieces).strip()
    
    def save_pretrained(self, save_directory: str, **kwargs):
        """
        Called by Seq2SeqTrainer._save() at every checkpoint.
        We don't need to save the tokenizer state — the SPM model and
        fairseq dict are loaded from HF Hub at runtime — so this is
        intentionally a no-op. Without this method the Trainer crashes
        with AttributeError during checkpoint saving.
        """
        pass

    def pad(self, features, padding=True, max_length=None,
            pad_to_multiple_of=None, return_tensors=None):
        """Minimal pad() shim for DataCollatorForSeq2Seq."""
        input_ids  = [f["input_ids"]      for f in features]
        attn_masks = [f["attention_mask"] for f in features]
        has_labels = "labels" in features[0]
        labels     = [f["labels"] for f in features] if has_labels else None

        def _round(n):
            if not pad_to_multiple_of:
                return n
            return ((n + pad_to_multiple_of - 1)
                    // pad_to_multiple_of * pad_to_multiple_of)

        max_src = _round(max(len(x) for x in input_ids))

        padded_ids  = torch.full((len(features), max_src),
                                  self.PAD, dtype=torch.long)
        padded_mask = torch.zeros(len(features), max_src, dtype=torch.long)

        for i, (ids, mask) in enumerate(zip(input_ids, attn_masks)):
            padded_ids[i,  :len(ids)]  = torch.tensor(ids,  dtype=torch.long)
            padded_mask[i, :len(mask)] = torch.tensor(mask, dtype=torch.long)

        batch = {
            "input_ids":      padded_ids,
            "attention_mask": padded_mask,
        }

        if has_labels:
            max_tgt = _round(max(len(x) for x in labels))

            padded_labels = torch.full((len(features), max_tgt),
                                       -100, dtype=torch.long)
            for i, lbl in enumerate(labels):
                padded_labels[i, :len(lbl)] = torch.tensor(lbl, dtype=torch.long)

            # decoder_input_ids: [EOS, lbl[0], lbl[1], …]  (teacher forcing)
            dec_input       = torch.full_like(padded_labels, self.PAD)
            dec_input[:, 0] = self.EOS
            for i, lbl in enumerate(labels):
                real   = [t for t in lbl if t != -100 and t != self.EOS]
                length = min(len(real), max_tgt - 1)
                dec_input[i, 1:length + 1] = torch.tensor(
                    real[:length], dtype=torch.long)

            batch["labels"]            = padded_labels
            batch["decoder_input_ids"] = dec_input

        return batch