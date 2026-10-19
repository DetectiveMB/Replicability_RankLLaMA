import os
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn, Tensor
from transformers import AutoModelForSequenceClassification, PreTrainedModel
from transformers import AutoModelForCausalLM
from transformers.file_utils import ModelOutput
from transformers import TrainingArguments, AutoTokenizer
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, PromptTuningConfig, PromptTuningInit


from tevatron.reranker.arguments import ModelArguments

import logging

logger = logging.getLogger(__name__)


@dataclass
class RerankerOutput(ModelOutput):
    loss: Optional[Tensor] = None
    scores: Optional[Tensor] = None

class RerankerModel(nn.Module):
    TRANSFORMER_CLS = AutoModelForSequenceClassification
    GENERATIVE_TRANSFORMER_CLS = AutoModelForCausalLM

    # def __init__(self, hf_model: PreTrainedModel, train_batch_size: int = None):
    #     super().__init__()
    #     self.config = hf_model.config
    #     self.hf_model = hf_model
    #     self.train_batch_size = train_batch_size
    #     self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')
    #     if train_batch_size:
    #         self.register_buffer(
    #             'target_label',
    #             torch.zeros(self.train_batch_size, dtype=torch.long, device=self.hf_model.device)
    #         )
    #     for name, param in self.hf_model.named_parameters():
    #         # for some reason, ds zero 3 left some weights empty
    #         if 'modules_to_save' in name and param.numel() == 0:
    #             logger.warning(f'parameter {name}, shape {param.shape} is empty')
    #             param.data = nn.Linear(self.hf_model.config.hidden_size, 1).weight.data
    #             logger.warning('{} data: {}'.format(name, param.data.cpu().numpy()))

    def __init__(self, hf_model: PreTrainedModel, train_batch_size: int = None,
             generative: bool = False, true_token_id: int = None, false_token_id: int = None):
        super().__init__()
        self.config = hf_model.config
        self.hf_model = hf_model
        self.train_batch_size = train_batch_size
        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

        self.generative = generative
        self.true_token_id = true_token_id
        self.false_token_id = false_token_id
        if self.generative:
            assert self.true_token_id is not None and self.false_token_id is not None, \
                "generative=True requires true_token_id/false_token_id"

        if train_batch_size:
            self.register_buffer(
                'target_label',
                torch.zeros(self.train_batch_size, dtype=torch.long, device=self.hf_model.device)
            )
        for name, param in self.hf_model.named_parameters():
            if 'modules_to_save' in name and param.numel() == 0:
                logger.warning(f'parameter {name}, shape {param.shape} is empty')
                param.data = nn.Linear(self.hf_model.config.hidden_size, 1).weight.data
                logger.warning('{} data: {}'.format(name, param.data.cpu().numpy()))

    # def forward(self, pair: Dict[str, Tensor] = None):
    #     ranker_logits = self.hf_model(**pair, return_dict=True).logits
    #     if self.train_batch_size:
    #         grouped_logits = ranker_logits.view(self.train_batch_size, -1)
    #         loss = self.cross_entropy(grouped_logits, self.target_label)
    #         return RerankerOutput(
    #             loss = loss,
    #             scores = ranker_logits
    #         )

    #     return RerankerOutput(
    #         loss = None,
    #         scores = ranker_logits
    #     )

    def forward(self, pair: Dict[str, Tensor] = None):
        if self.generative:
            ranker_logits = self._generative_scores(pair)  # shape (batch,)
        else:
            ranker_logits = self.hf_model(**pair, return_dict=True).logits  # shape (batch, 1)

        if self.train_batch_size:
            grouped_logits = ranker_logits.view(self.train_batch_size, -1)
            loss = self.cross_entropy(grouped_logits, self.target_label)
            return RerankerOutput(loss=loss, scores=ranker_logits)

        return RerankerOutput(loss=None, scores=ranker_logits)
    
    # def gradient_checkpointing_enable(self, **kwargs):
    #     self.hf_model.base_model.model.gradient_checkpointing_enable(**kwargs)

    def _generative_scores(self, pair: Dict[str, Tensor]):
        out = self.hf_model(**pair, return_dict=True)
        last_logits = out.logits[:, -1, :]  # (batch, vocab) — next-token prediction logits
        true_logit = last_logits[:, self.true_token_id]
        false_logit = last_logits[:, self.false_token_id]
        # raw, unbounded logit difference — NOT log_softmax. Ranking order is the
        # same either way (softplus is monotonic), but this avoids stacking two
        # saturating nonlinearities in series with the group-level cross_entropy
        # softmax below, which was crushing gradients to near-zero.
        return true_logit - false_logit

   

    def gradient_checkpointing_enable(self, **kwargs):
        if isinstance(self.hf_model, PeftModel):
            self.hf_model.base_model.model.gradient_checkpointing_enable(**kwargs)
        else:
            self.hf_model.gradient_checkpointing_enable(**kwargs)

    # @classmethod
    # def build(
    #         cls,
    #         model_args: ModelArguments,
    #         train_args: TrainingArguments,
    #         **hf_kwargs,
    # ):
    #     base_model = cls.TRANSFORMER_CLS.from_pretrained(
    #         model_args.model_name_or_path,
    #         num_labels=1,
    #         torch_dtype=torch.bfloat16 if train_args.bf16 else torch.float32,
    #         attn_implementation="flash_attention_2",
    #         **hf_kwargs,
    #     )
    #     if base_model.config.pad_token_id is None:
    #         base_model.config.pad_token_id = 0
    #     if model_args.lora or model_args.lora_name_or_path:
    #         if train_args.gradient_checkpointing:
    #             base_model.enable_input_require_grads()
    #         if model_args.lora_name_or_path:
    #             lora_config = LoraConfig.from_pretrained(model_args.lora_name_or_path, **hf_kwargs)
    #             lora_model = PeftModel.from_pretrained(base_model, model_args.lora_name_or_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    #         else:
    #             lora_config = LoraConfig(
    #                 base_model_name_or_path=model_args.model_name_or_path,
    #                 task_type=TaskType.SEQ_CLS,
    #                 r=model_args.lora_r,
    #                 lora_alpha=model_args.lora_alpha,
    #                 lora_dropout=model_args.lora_dropout,
    #                 target_modules=model_args.lora_target_modules.split(','),
    #                 inference_mode=False,
    #             )
    #             lora_model = get_peft_model(base_model, lora_config)
    #         model = cls(
    #             hf_model=lora_model,
    #             train_batch_size=train_args.per_device_train_batch_size,
    #         )
    #     else:
    #         model = cls(
    #             hf_model=base_model,
    #             train_batch_size=train_args.per_device_train_batch_size,
    #         )
    #     return model

    SPECIAL_TOKEN_ATTR_MAP = {
        "pad": "pad_token_id",
        "eos": "eos_token_id",
        "bos": "bos_token_id",
        "unk": "unk_token_id",
    }

    @staticmethod
    def _build_embedding_grad_mask(tokenizer, vocab_size, tokens_str, special_tokens_str=None):
        mask = torch.zeros(vocab_size)
        ids = set()

        if tokens_str:
            for w in [w.strip() for w in tokens_str.split(",") if w.strip()]:
                for variant in (w, " " + w):
                    ids.update(tokenizer.encode(variant, add_special_tokens=False))

        if special_tokens_str:
            requested = {s.strip().lower() for s in special_tokens_str.split(",") if s.strip()}
            invalid = requested - set(RerankerModel.SPECIAL_TOKEN_ATTR_MAP)
            if invalid:
                raise ValueError(
                    f"Unknown special token name(s) {invalid}; choose from {list(RerankerModel.SPECIAL_TOKEN_ATTR_MAP)}"
                )
            for name in requested:
                tid = getattr(tokenizer, RerankerModel.SPECIAL_TOKEN_ATTR_MAP[name])
                if tid is not None:
                    ids.add(tid)

        for tid in ids:
            if tid < vocab_size:
                mask[tid] = 1.0
        return mask

    @staticmethod
    def _maybe_add_special_score_token(model_args, base_model, tokenizer):
        if not model_args.special_score_token:
            return None
        num_added = tokenizer.add_special_tokens(
            {"additional_special_tokens": [model_args.special_score_token]}
        )
        if num_added > 0:
            base_model.resize_token_embeddings(len(tokenizer))
            logger.info(
                f"Added special score token {model_args.special_score_token!r} to vocab "
                f"(vocab size now {len(tokenizer)})."
            )
        return tokenizer.convert_tokens_to_ids(model_args.special_score_token)

    # @classmethod
    # def build(
    #         cls,
    #         model_args: ModelArguments,
    #         train_args: TrainingArguments,
    #         **hf_kwargs,
    # ):
    #     base_model = cls.TRANSFORMER_CLS.from_pretrained(
    #         model_args.model_name_or_path,
    #         num_labels=1,
    #         torch_dtype=torch.bfloat16 if train_args.bf16 else torch.float32,
    #         attn_implementation="flash_attention_2",
    #         **hf_kwargs,
    #     )
    #     if base_model.config.pad_token_id is None:
    #         base_model.config.pad_token_id = 0

    #     if model_args.lora or model_args.lora_name_or_path:
    #         if train_args.gradient_checkpointing:
    #             base_model.enable_input_require_grads()
    #         if model_args.lora_name_or_path:
    #             lora_config = LoraConfig.from_pretrained(model_args.lora_name_or_path, **hf_kwargs)
    #             lora_model = PeftModel.from_pretrained(base_model, model_args.lora_name_or_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    #         else:
    #             lora_config = LoraConfig(
    #                 base_model_name_or_path=model_args.model_name_or_path,
    #                 task_type=TaskType.SEQ_CLS,
    #                 r=model_args.lora_r,
    #                 lora_alpha=model_args.lora_alpha,
    #                 lora_dropout=model_args.lora_dropout,
    #                 target_modules=model_args.lora_target_modules.split(','),
    #                 inference_mode=False,
    #             )
    #             lora_model = get_peft_model(base_model, lora_config)
    #         model = cls(
    #             hf_model=lora_model,
    #             train_batch_size=train_args.per_device_train_batch_size,
    #         )

    #     elif model_args.prompt_tuning or model_args.prompt_tuning_name_or_path:
    #         if train_args.gradient_checkpointing:
    #             base_model.enable_input_require_grads()
    #         if model_args.prompt_tuning_name_or_path:
    #             pt_config = PromptTuningConfig.from_pretrained(model_args.prompt_tuning_name_or_path, **hf_kwargs)
    #             pt_model = PeftModel.from_pretrained(base_model, model_args.prompt_tuning_name_or_path, torch_dtype=torch.bfloat16)
    #         else:
    #             pt_config = PromptTuningConfig(
    #                 base_model_name_or_path=model_args.model_name_or_path,
    #                 task_type=TaskType.SEQ_CLS,
    #                 num_virtual_tokens=model_args.num_virtual_tokens,
    #                 prompt_tuning_init=(
    #                     PromptTuningInit.TEXT if model_args.prompt_tuning_init == "TEXT" else PromptTuningInit.RANDOM
    #                 ),
    #                 prompt_tuning_init_text=model_args.prompt_tuning_init_text,
    #                 tokenizer_name_or_path=model_args.model_name_or_path,
    #             )
    #             pt_model = get_peft_model(base_model, pt_config)
    #         pt_model.print_trainable_parameters()
    #         model = cls(
    #             hf_model=pt_model,
    #             train_batch_size=train_args.per_device_train_batch_size,
    #         )
        
    #     elif model_args.embedding_tuning:
    #         #assert tokenizer is not None, "embedding_tuning requires a tokenizer to be passed to build()"
    #         tokenizer=AutoTokenizer.from_pretrained('/leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf')

    #         # freeze everything
    #         for p in base_model.parameters():
    #             p.requires_grad = False

    #         # keep the classification head trainable — it's randomly initialized on
    #         # top of a frozen backbone, so it must learn regardless of PEFT method
    #         head = getattr(base_model, "score", None) or getattr(base_model, "classifier", None)
    #         if head is not None:
    #             for p in head.parameters():
    #                 p.requires_grad = True

    #         embed_layer = base_model.get_input_embeddings()
    #         embed_layer.weight.requires_grad = True
    #         grad_mask = cls._build_embedding_grad_mask(
    #         tokenizer,
    #         embed_layer.weight.shape[0],
    #         model_args.embedding_tuning_tokens,
    #         special_tokens_str=model_args.embedding_tuning_special_tokens,
    #         ).to(embed_layer.weight.device, embed_layer.weight.dtype)
            
    #         base_model.register_buffer("_embedding_tuning_grad_mask", grad_mask, persistent=False)

    #         def _mask_grad_hook(grad):
    #             # look up the buffer at call time (not captured as a fixed default arg),
    #             # and move to grad.device as a defensive fallback in case buffer
    #             # placement and grad placement ever diverge
    #             mask = base_model._embedding_tuning_grad_mask.to(grad.device)
    #             return grad * mask.unsqueeze(-1)

    #         embed_layer.weight.register_hook(_mask_grad_hook)
    #         #embed_layer.weight.register_hook(lambda grad, mask=grad_mask: grad * mask.unsqueeze(-1))

    #         model = cls(
    #             hf_model=base_model,
    #             train_batch_size=train_args.per_device_train_batch_size,
    #         )

    #     else:
    #         model = cls(
    #             hf_model=base_model,
    #             train_batch_size=train_args.per_device_train_batch_size,
    #         )
    #     return model

    @classmethod
    def build(
            cls,
            model_args: ModelArguments,
            train_args: TrainingArguments,
            tokenizer: AutoTokenizer = None,
            **hf_kwargs,
    ):
        transformer_cls = cls.GENERATIVE_TRANSFORMER_CLS if model_args.generative else cls.TRANSFORMER_CLS
        extra_kwargs = {} if model_args.generative else {"num_labels": 1}

        base_model = transformer_cls.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=torch.bfloat16 if train_args.bf16 else torch.float32,
            attn_implementation="flash_attention_2",
            **extra_kwargs,
            **hf_kwargs,
        )
        if base_model.config.pad_token_id is None:
            base_model.config.pad_token_id = 0

        # needed for embedding_tuning (always) and for resolving true/false/special
        # token ids when generative — load once here rather than the hardcoded path
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path
            )

        # MUST happen before any embedding-shape-dependent code (masks, true/false
        # id resolution against vocab size, etc.) — resizing changes vocab_size
        score_token_id = cls._maybe_add_special_score_token(model_args, base_model, tokenizer)

        true_token_id = false_token_id = None
        if model_args.generative:
            true_ids = tokenizer.encode(model_args.true_token, add_special_tokens=False)
            false_ids = tokenizer.encode(model_args.false_token, add_special_tokens=False)
            assert len(true_ids) == 1 and len(false_ids) == 1, (
                f"true_token/false_token must map to a single token id "
                f"(got {model_args.true_token!r}->{true_ids}, {model_args.false_token!r}->{false_ids})"
            )
            true_token_id, false_token_id = true_ids[0], false_ids[0]

        peft_task_type = TaskType.CAUSAL_LM if model_args.generative else TaskType.SEQ_CLS

        if model_args.lora or model_args.lora_name_or_path:
            if train_args.gradient_checkpointing:
                base_model.enable_input_require_grads()
            if model_args.lora_name_or_path:
                lora_config = LoraConfig.from_pretrained(model_args.lora_name_or_path, **hf_kwargs)
                lora_model = PeftModel.from_pretrained(base_model, model_args.lora_name_or_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
            else:
                lora_config = LoraConfig(
                    base_model_name_or_path=model_args.model_name_or_path,
                    task_type=peft_task_type,
                    r=model_args.lora_r,
                    lora_alpha=model_args.lora_alpha,
                    lora_dropout=model_args.lora_dropout,
                    target_modules=model_args.lora_target_modules.split(','),
                    inference_mode=False,
                )
                lora_model = get_peft_model(base_model, lora_config)
            model = cls(
                hf_model=lora_model,
                train_batch_size=train_args.per_device_train_batch_size,
                generative=model_args.generative, true_token_id=true_token_id, false_token_id=false_token_id,
            )

        elif model_args.prompt_tuning or model_args.prompt_tuning_name_or_path:
            if train_args.gradient_checkpointing:
                base_model.enable_input_require_grads()
            if model_args.prompt_tuning_name_or_path:
                pt_config = PromptTuningConfig.from_pretrained(model_args.prompt_tuning_name_or_path, **hf_kwargs)
                pt_model = PeftModel.from_pretrained(base_model, model_args.prompt_tuning_name_or_path, torch_dtype=torch.bfloat16)
            else:
                pt_config = PromptTuningConfig(
                    base_model_name_or_path=model_args.model_name_or_path,
                    task_type=peft_task_type,
                    num_virtual_tokens=model_args.num_virtual_tokens,
                    prompt_tuning_init=(
                        PromptTuningInit.TEXT if model_args.prompt_tuning_init == "TEXT" else PromptTuningInit.RANDOM
                    ),
                    prompt_tuning_init_text=model_args.prompt_tuning_init_text,
                    tokenizer_name_or_path=model_args.model_name_or_path,
                )
                pt_model = get_peft_model(base_model, pt_config)
            pt_model.print_trainable_parameters()
            model = cls(
                hf_model=pt_model,
                train_batch_size=train_args.per_device_train_batch_size,
                generative=model_args.generative, true_token_id=true_token_id, false_token_id=false_token_id,
            )

        elif model_args.embedding_tuning:
            for p in base_model.parameters():
                p.requires_grad = False

            if not model_args.generative:
                head = getattr(base_model, "score", None) or getattr(base_model, "classifier", None)
                if head is not None:
                    for p in head.parameters():
                        p.requires_grad = True

            input_embed_layer = base_model.get_input_embeddings()
            input_embed_layer.weight.requires_grad = True
            grad_mask = cls._build_embedding_grad_mask(
                tokenizer,
                input_embed_layer.weight.shape[0],
                model_args.embedding_tuning_tokens,
                special_tokens_str=model_args.embedding_tuning_special_tokens,
            ).to(input_embed_layer.weight.device, input_embed_layer.weight.dtype)
            base_model.register_buffer("_embedding_tuning_grad_mask_in", grad_mask, persistent=False)

            def _mask_grad_hook_in(grad, _base_model=base_model):
                mask = _base_model._embedding_tuning_grad_mask_in.to(grad.device)
                return grad * mask.unsqueeze(-1)
            input_embed_layer.weight.register_hook(_mask_grad_hook_in)

            if model_args.generative and not getattr(base_model.config, "tie_word_embeddings", False):
                output_embed_layer = base_model.get_output_embeddings()
                if output_embed_layer is not None and output_embed_layer.weight is not input_embed_layer.weight:
                    output_embed_layer.weight.requires_grad = True

                    out_grad_mask = cls._build_embedding_grad_mask(
                        tokenizer,
                        output_embed_layer.weight.shape[0],
                        model_args.embedding_tuning_output_tokens,
                        special_tokens_str=None,
                    ).to(output_embed_layer.weight.device, output_embed_layer.weight.dtype)

                    base_model.register_buffer("_embedding_tuning_grad_mask_out", out_grad_mask, persistent=False)

                    def _mask_grad_hook_out(grad, _base_model=base_model):
                        mask = _base_model._embedding_tuning_grad_mask_out.to(grad.device)
                        return grad * mask.unsqueeze(-1)
                    output_embed_layer.weight.register_hook(_mask_grad_hook_out)

                    n_out_rows = int(out_grad_mask.sum().item())
                    logger.info(
                        f"generative embedding_tuning: unfroze {n_out_rows} row(s) in lm_head.weight "
                        f"(from embedding_tuning_output_tokens={model_args.embedding_tuning_output_tokens!r})"
                    )

            model = cls(
                hf_model=base_model,
                train_batch_size=train_args.per_device_train_batch_size,
                generative=model_args.generative, true_token_id=true_token_id, false_token_id=false_token_id,
            )

        elif model_args.full_finetune:
            for p in base_model.parameters():
                p.requires_grad = True
            model = cls(
                hf_model=base_model,
                train_batch_size=train_args.per_device_train_batch_size,
                generative=model_args.generative, true_token_id=true_token_id, false_token_id=false_token_id,
            )

        else:
            model = cls(
                hf_model=base_model,
                train_batch_size=train_args.per_device_train_batch_size,
                generative=model_args.generative, true_token_id=true_token_id, false_token_id=false_token_id,
            )
        return model

    # @classmethod
    # def load(cls,
    #          model_name_or_path: str,
    #          lora_name_or_path: str = None,
    #          **hf_kwargs):
    #     base_model = cls.TRANSFORMER_CLS.from_pretrained(model_name_or_path, num_labels=1, **hf_kwargs, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    #     if base_model.config.pad_token_id is None:
    #         base_model.config.pad_token_id = 0
    #     if lora_name_or_path:
    #         lora_config = LoraConfig.from_pretrained(lora_name_or_path, **hf_kwargs)
    #         lora_model = PeftModel.from_pretrained(base_model, lora_name_or_path, config=lora_config, local_files_only=True)
    #         lora_model = lora_model.merge_and_unload()
    #         model = cls(
    #             hf_model=lora_model,
    #         )
    #     else:
    #         model = cls(
    #             hf_model=base_model,
    #         )
    #     return model


    # @classmethod
    # def load(cls,
    #         model_name_or_path: str,
    #         lora_name_or_path: str = None,
    #         prompt_tuning_name_or_path: str = None,
    #         **hf_kwargs):
    #     base_model = cls.TRANSFORMER_CLS.from_pretrained(model_name_or_path, num_labels=1, **hf_kwargs, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    #     if base_model.config.pad_token_id is None:
    #         base_model.config.pad_token_id = 0

    #     if lora_name_or_path:
    #         lora_config = LoraConfig.from_pretrained(lora_name_or_path, **hf_kwargs)
    #         lora_model = PeftModel.from_pretrained(base_model, lora_name_or_path, config=lora_config, local_files_only=True)
    #         lora_model = lora_model.merge_and_unload()
    #         model = cls(
    #             hf_model=lora_model,
    #         )
    #     elif prompt_tuning_name_or_path:
    #         pt_config = PromptTuningConfig.from_pretrained(prompt_tuning_name_or_path, **hf_kwargs)
    #         pt_model = PeftModel.from_pretrained(base_model, prompt_tuning_name_or_path, config=pt_config, local_files_only=True)
    #         # no merge_and_unload() — soft prompt embeddings can't be folded into base weights,
    #         # keep the PeftModel wrapper for inference
    #         model = cls(
    #             hf_model=pt_model,
    #         )
    #     else:
    #         model = cls(
    #             hf_model=base_model,
    #         )
    #     return model
    
    def save(self, output_dir: str):
        self.hf_model.save_pretrained(output_dir)

    @classmethod
    def load(cls,
            model_name_or_path: str,
            lora_name_or_path: str = None,
            prompt_tuning_name_or_path: str = None,
            generative: bool = False,
            true_token: str = "true",
            false_token: str = "false",
            tokenizer: AutoTokenizer = None,
            **hf_kwargs):
        transformer_cls = cls.GENERATIVE_TRANSFORMER_CLS if generative else cls.TRANSFORMER_CLS
        extra_kwargs = {} if generative else {"num_labels": 1}

        base_model = transformer_cls.from_pretrained(
            model_name_or_path, **extra_kwargs, **hf_kwargs,
            torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2",
        )
        if base_model.config.pad_token_id is None:
            base_model.config.pad_token_id = 0

        true_token_id = false_token_id = None
        if generative:
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            true_token_id = tokenizer.encode(true_token, add_special_tokens=False)[0]
            false_token_id = tokenizer.encode(false_token, add_special_tokens=False)[0]

        if lora_name_or_path:
            lora_config = LoraConfig.from_pretrained(lora_name_or_path, **hf_kwargs)
            lora_model = PeftModel.from_pretrained(base_model, lora_name_or_path, config=lora_config, local_files_only=True)
            lora_model = lora_model.merge_and_unload()
            model = cls(hf_model=lora_model, generative=generative, true_token_id=true_token_id, false_token_id=false_token_id)
        elif prompt_tuning_name_or_path:
            pt_config = PromptTuningConfig.from_pretrained(prompt_tuning_name_or_path, **hf_kwargs)
            pt_model = PeftModel.from_pretrained(base_model, prompt_tuning_name_or_path, config=pt_config, local_files_only=True)
            model = cls(hf_model=pt_model, generative=generative, true_token_id=true_token_id, false_token_id=false_token_id)
        else:
            model = cls(hf_model=base_model, generative=generative, true_token_id=true_token_id, false_token_id=false_token_id)
        return model
