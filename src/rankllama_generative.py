import torch
import torch.nn.functional as F
import pyterrier as pt

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from peft import PeftModel, PeftConfig

from pyterrier.model import add_ranks
import os

class GenerativeRankLlama(pt.Transformer):

    def __init__(
        self,
        peft_model_name,
        tokenizer_name="Llama-2-7b-hf",
        base_model_name=None,          # if None, resolved from the LoRA adapter's config
        device="cuda",
        q_max_len=512, p_max_len=512,
        true_token="true", false_token="false",
        query_prefix="query:", passage_prefix="document:", relevant_prefix="relevant:",
        append_eos_token=False,        # match whatever the checkpoint was trained with
        attn_implementation="flash_attention_2",
    ):
        super().__init__()

        self.device = torch.device(device)
        self.q_max_len = q_max_len
        self.p_max_len = p_max_len
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.relevant_prefix = relevant_prefix
        self.append_eos_token = append_eos_token

        # ============================================================
        # 1. Read the LoRA configuration
        # ============================================================
        peft_config = PeftConfig.from_pretrained(peft_model_name)

        resolved_base = (
            base_model_name
            if base_model_name is not None
            else peft_config.base_model_name_or_path
        )

        print(f"[GenerativeRankLlama] PEFT adapter: {peft_model_name}")
        print(f"[GenerativeRankLlama] Base model:   {resolved_base}")

        # ============================================================
        # 2. Load tokenizer
        #
        # Prefer tokenizer saved together with the adapter.
        # This is important because training may have modified the
        # tokenizer by adding pad/special tokens.
        # ============================================================
        adapter_tokenizer_files = [
            "tokenizer.json",
            "tokenizer_config.json",
        ]

        adapter_has_tokenizer = all(
            os.path.exists(os.path.join(peft_model_name, f))
            for f in adapter_tokenizer_files
        )

        if adapter_has_tokenizer:
            tokenizer_path = peft_model_name
            print(
                "[GenerativeRankLlama] Loading tokenizer from adapter directory: "
                f"{tokenizer_path}"
            )
        elif tokenizer_name is not None:
            tokenizer_path = tokenizer_name
            print(
                "[GenerativeRankLlama] Loading tokenizer from explicit path: "
                f"{tokenizer_path}"
            )
        else:
            tokenizer_path = resolved_base
            print(
                "[GenerativeRankLlama] Loading tokenizer from base model: "
                f"{tokenizer_path}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

        # ============================================================
        # 3. Load base model
        #
        # IMPORTANT:
        # We modify the base model's vocabulary BEFORE loading PEFT.
        # ============================================================
        base_model = AutoModelForCausalLM.from_pretrained(
            resolved_base,
            torch_dtype=torch.float16,
            attn_implementation=attn_implementation,
        )

        print(
            "[GenerativeRankLlama] Base model embedding size BEFORE "
            f"resize: {base_model.get_input_embeddings().weight.shape}"
        )

        print(
            "[GenerativeRankLlama] Tokenizer length BEFORE modifications: "
            f"{len(self.tokenizer)}"
        )

        # ============================================================
        # 4. Reproduce training tokenizer setup
        # ============================================================

        # Training code:
        #
        # if tokenizer.pad_token_id is None:
        #     tokenizer.pad_token_id = tokenizer.unk_token_id
        #     # or eos_token_id
        #
        # if tokenizer.pad_token_id == tokenizer.eos_token_id:
        #     tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
        #     base_model.resize_token_embeddings(len(tokenizer))
        #
        # We reproduce that here.
        # ============================================================

        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.unk_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.unk_token
            else:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.tokenizer.pad_token_id == self.tokenizer.eos_token_id:
            self.tokenizer.add_special_tokens(
                {"pad_token": "<|pad|>"}
            )

        
        # ============================================================
        # 6. Make model vocabulary match tokenizer
        # ============================================================
        tokenizer_vocab_size = len(self.tokenizer)
        model_vocab_size = base_model.get_input_embeddings().weight.shape[0]

        print(
            "[GenerativeRankLlama] Model vocab:     "
            f"{model_vocab_size}"
        )
        print(
            "[GenerativeRankLlama] Tokenizer vocab:  "
            f"{tokenizer_vocab_size}"
        )

        if tokenizer_vocab_size != model_vocab_size:
            print(
                "[GenerativeRankLlama] Resizing model embeddings: "
                f"{model_vocab_size} -> {tokenizer_vocab_size}"
            )

            base_model.resize_token_embeddings(tokenizer_vocab_size)

        print(
            "[GenerativeRankLlama] Base model embedding size AFTER "
            f"resize: {base_model.get_input_embeddings().weight.shape}"
        )

        # ============================================================
        # 7. NOW load the LoRA adapter
        #
        # This must happen AFTER vocabulary resizing.
        # ============================================================
        print("[GenerativeRankLlama] Loading PEFT adapter...")

        self.model = PeftModel.from_pretrained(
            base_model,
            peft_model_name,
            local_files_only=True,
        )

        # ============================================================
        # 8. Merge LoRA into the base model
        # ============================================================
        print("[GenerativeRankLlama] Merging LoRA adapter...")

        self.model = self.model.merge_and_unload()

        # ============================================================
        # 9. Final tokenizer configuration
        # ============================================================
        self.tokenizer.padding_side = "left"

        self.model.config.pad_token_id = self.tokenizer.pad_token_id

        # Move model to GPU only after loading/merging.
        self.model.to(self.device)
        self.model.eval()

        # ============================================================
        # 10. Verify vocabulary consistency
        # ============================================================
        final_model_vocab = (
            self.model.get_input_embeddings()
            .weight.shape[0]
        )

        final_tokenizer_vocab = len(self.tokenizer)

        print(
            "[GenerativeRankLlama] Final model vocab:     "
            f"{final_model_vocab}"
        )
        print(
            "[GenerativeRankLlama] Final tokenizer vocab:  "
            f"{final_tokenizer_vocab}"
        )

        if final_model_vocab != final_tokenizer_vocab:
            raise RuntimeError(
                "Model/tokenizer vocabulary mismatch after loading adapter: "
                f"model={final_model_vocab}, "
                f"tokenizer={final_tokenizer_vocab}"
            )

        # ============================================================
        # 11. Resolve true/false token IDs
        # ============================================================
        true_ids = self.tokenizer.encode(
            true_token,
            add_special_tokens=False,
        )

        false_ids = self.tokenizer.encode(
            false_token,
            add_special_tokens=False,
        )

        if len(true_ids) != 1 or len(false_ids) != 1:
            raise ValueError(
                "true_token/false_token must each map to exactly one token: "
                f"{true_token!r} -> {true_ids}, "
                f"{false_token!r} -> {false_ids}"
            )

        self.true_token_id = true_ids[0]
        self.false_token_id = false_ids[0]

        print(
            f"[GenerativeRankLlama] true_token={true_token!r} "
            f"-> id {self.true_token_id}"
        )
        print(
            f"[GenerativeRankLlama] false_token={false_token!r} "
            f"-> id {self.false_token_id}"
        )

        # ============================================================
        # 12. Encode relevant prefix once
        # ============================================================
        self.relevant_ids = (
            self.tokenizer.encode(
                f" {self.relevant_prefix}",
                add_special_tokens=False,
            )
            if self.relevant_prefix
            else []
        )

        print(
            "[GenerativeRankLlama] relevant_ids:",
            self.relevant_ids,
        )

    def calculate_score(self, query, title, text):

        title = (title or "").replace("-", " ").strip()
        text = text or ""

        query_text = f"{self.query_prefix} {query}"
        doc_text = (
            f"{self.passage_prefix} {title} {text}"
        ).strip()

        # ------------------------------------------------------------
        # Query
        # ------------------------------------------------------------
        q_ids = self.tokenizer.encode(
            query_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.q_max_len,
        )

        # ------------------------------------------------------------
        # Document
        # ------------------------------------------------------------
        d_ids = self.tokenizer.encode(
            doc_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.p_max_len,
        )

        # ------------------------------------------------------------
        # Construct sequence
        # ------------------------------------------------------------
        ids = []

        if self.tokenizer.bos_token_id is not None:
            ids.append(self.tokenizer.bos_token_id)

        ids.extend(q_ids)
        ids.extend(d_ids)
        ids.extend(self.relevant_ids)

        if self.append_eos_token:
            ids.append(self.tokenizer.eos_token_id)

        # ------------------------------------------------------------
        # Pad
        #
        # Padding is LEFT, so the final position is the real last
        # token of the sequence.
        # ------------------------------------------------------------
        inputs = self.tokenizer.pad(
            {"input_ids": [ids]},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        # ------------------------------------------------------------
        # Forward
        # ------------------------------------------------------------
        with torch.no_grad():

            out = self.model(
                **inputs,
                return_dict=True,
            )

            # Because padding_side == "left", the final position
            # corresponds to the final real token.
            last_logits = out.logits[:, -1, :]

            true_logit = last_logits[
                0,
                self.true_token_id,
            ]

            false_logit = last_logits[
                0,
                self.false_token_id,
            ]

            pair_logits = torch.stack(
                [
                    true_logit,
                    false_logit,
                ],
                dim=-1,
            )

            # Same scoring function used during training:
            #
            # log P(true | {true,false})
            score = F.log_softmax(
                pair_logits,
                dim=-1,
            )[0]

            return score.float().cpu().item()

    def transform(self, run):

        if "title" not in run.columns:
            run = run.copy()
            run["title"] = ""

        run = run.copy()

        run["score"] = [
            self.calculate_score(
                query=row["query"],
                title=row["title"],
                text=row["text"],
            )
            for _, row in run.iterrows()
        ]

        if "rank" in run.columns:
            run = run.drop(columns=["rank"])

        return add_ranks(run)
