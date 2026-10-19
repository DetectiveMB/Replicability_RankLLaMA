import logging
import os
import sys

from tqdm import tqdm

import torch

from transformers import AutoTokenizer
from transformers import (
    HfArgumentParser,
)
from transformers import TrainingArguments
from tevatron.reranker.arguments import ModelArguments, DataArguments

from tevatron.reranker.modeling import RerankerModel

logger = logging.getLogger(__name__)

def count_parameters(hf_model, embedding_grad_mask=None):
    """
    Returns (trainable_raw, trainable_effective, total).

    trainable_raw: sum of numel() over params with requires_grad=True
                   (what the optimizer/PyTorch sees — correct for LoRA,
                   misleading for masked embedding_tuning)
    trainable_effective: same, but for embedding_tuning, only counts the
                   masked rows (what actually receives nonzero gradient)
    total: total parameter count in the model
    """
    total = sum(p.numel() for p in hf_model.parameters())
    trainable_raw = sum(p.numel() for p in hf_model.parameters() if p.requires_grad)
    print([p for p in hf_model.parameters() if p.requires_grad])

    if embedding_grad_mask is None:
        return trainable_raw, trainable_raw, total

    embed_layer = hf_model.get_input_embeddings()
    hidden_size = embed_layer.weight.shape[1]
    full_embedding_params = embed_layer.weight.numel()
    n_unfrozen_rows = int(embedding_grad_mask.sum().item())
    effective_embedding_params = n_unfrozen_rows * hidden_size

    # trainable_raw currently counts the WHOLE embedding matrix as trainable;
    # replace that with just the masked-row count
    trainable_effective = trainable_raw - full_embedding_params + effective_embedding_params
    return trainable_raw, trainable_effective, total



def main():
    parser = HfArgumentParser((ModelArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, training_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        training_args: TrainingArguments

    if training_args.local_rank > 0 or training_args.n_gpu > 1:
        raise NotImplementedError('Multi-GPU encoding is not supported.')

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0
    #tokenizer.padding_side = 'right'
    if model_args.generative:
        tokenizer.padding_side = 'left'
    else:
        tokenizer.padding_side = 'right'

    model = RerankerModel.load(
        model_args.model_name_or_path,
        lora_name_or_path=model_args.lora_name_or_path,
        generative=model_args.generative,
        true_token=model_args.true_token,
        false_token=model_args.false_token,
        tokenizer=tokenizer,
        cache_dir=model_args.cache_dir,
        )

    # LoRA (no mask — requires_grad is already exact)
    raw, effective, total = count_parameters(model.hf_model)
    print(f"LoRA — trainable: {raw:,} / total: {total:,} ({100*raw/total:.4f}%)")

    # embedding_tuning (mask required for an honest count)
    mask = model.hf_model._embedding_tuning_grad_mask  # the buffer you registered earlier
    raw, effective, total = count_parameters(model.hf_model, embedding_grad_mask=mask)
    print(f"embedding_tuning — raw trainable (optimizer's view): {raw:,}")
    print(f"embedding_tuning — effective trainable (rows actually updated): {effective:,} ({100*effective/total:.6f}%)")



if __name__ == "__main__":
    main()