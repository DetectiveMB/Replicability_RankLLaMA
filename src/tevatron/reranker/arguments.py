from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Where do you want to store the pretrained models downloaded from s3"}
    )

    # for lora
    lora: bool = field(default=False,
        metadata={"help": "do parameter-efficient fine-tuning with lora"}
    )

    lora_name_or_path: Optional[str] = field(
        default=None, metadata={"help": "Path to pretrained lora model or model identifier from huggingface.co/models"}
    )

    lora_r: int = field(
        default=8,
        metadata={"help": "lora r"}
    )

    lora_alpha: int = field(
        default=64,
        metadata={"help": "lora alpha"}
    )

    lora_dropout: float = field(
        default=0.1,
        metadata={"help": "lora dropout"}
    )

    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj",
        metadata={"help": "lora target modules"}
    )

    prompt_tuning: bool = field(
        default=False, metadata={"help": "Use PEFT prompt tuning"}
        )
    prompt_tuning_name_or_path: str = field(
        default=None, metadata={"help": "Path to a previously trained prompt-tuning adapter"}
        )
    num_virtual_tokens: int = field(
        default=20, metadata={"help": "Number of trainable virtual/soft prompt tokens"}
    )
    prompt_tuning_init: str = field(
        default="RANDOM", metadata={"help": "RANDOM or TEXT"}
    )
    prompt_tuning_init_text: str = field(
        default=None, metadata={"help": "Init text, used only if prompt_tuning_init=TEXT"}
    )

    embedding_tuning: bool = field(
        default=False,
        metadata={"help": "Freeze the whole backbone except the classification head and a chosen subset of input-embedding rows."}
    )
    embedding_tuning_tokens: str = field(
        default=None,
        metadata={"help": "Comma-separated words whose embeddings stay trainable, e.g. 'query,document,relevant'. Everything else in the embedding table is frozen via a gradient mask."}
    )
    embedding_tuning_special_tokens: str = field(
    default=None,
    metadata={
        "help": "Comma-separated list of special tokens to keep trainable alongside "
                "embedding_tuning_tokens. Choose any combination of: pad,eos,bos,unk "
                "(e.g. 'pad,eos'). Leave unset to train no special-token embeddings."
    }
    )

    embedding_tuning_output_tokens: str = field(
        default=None,
        metadata={"help": "Comma-separated words whose embeddings are used to compute the output logits. Everything else in the embedding table is frozen via a gradient mask."}
    )

    generative: bool = field(
        default=False, metadata={"help": "Score via true/false token generation instead of a classification head."}
        )
    true_token: str = field(
        default="true", metadata={"help": "Word the model should generate for a relevant document."}
        )
    false_token: str = field(
        default="false", metadata={"help": "Word the model should generate for a non-relevant document."}
    )

    special_score_token: Optional[str] = field(
    default=None,
    metadata={"help": "New special token appended after the document (e.g. '<score>'). Added to the tokenizer vocab and resized into the model if set."}
)

    full_finetune: bool = field(
    default=False,
    metadata={"help": "Train all model parameters (no LoRA/prompt-tuning/embedding restriction)."}
)

    



@dataclass
class DataArguments:
    dataset_name: str = field(
        default='json', metadata={"help": "huggingface dataset name"}
    )

    dataset_config: str = field(
        default=None, metadata={"help": "huggingface dataset config, useful for datasets with sub-datasets"}
    )

    dataset_path: str = field(
        default=None, metadata={"help": "Path to local data files or directory"}
    )

    dataset_split: str = field(
        default='train', metadata={"help": "dataset split"}
    )

    dataset_cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Where do you want to store the data downloaded from huggingface"}
    )

    dataset_number_of_shards: int = field(
        default=1, metadata={"help": "number of shards to split the dataset into"}
    )

    dataset_shard_index: int = field(
        default=0, metadata={"help": "shard index to use, to be used with dataset_number_of_shards"}
    )

    train_group_size: int = field(
        default=8, metadata={"help": "number of passages used to train for each query"}
    )

    positive_passage_no_shuffle: bool = field(
        default=False, metadata={"help": "always use the first positive passage for training"})
    negative_passage_no_shuffle: bool = field(
        default=False, metadata={"help": "always use the first n negative passages for training"})

    rerank_output_path: str = field(default=None, metadata={"help": "where to save the rerank output"})

    rerank_max_len: Optional[int] = field(
        default=512,
        metadata={
            "help": "The maximum total input sequence length after tokenization for query. Sequences longer "
                    "than this will be truncated, sequences shorter will be padded."
        },
    )

    query_prefix: str = field(
        default='', metadata={"help": "prefix or instruction for query"}
    )

    passage_prefix: str = field(
        default='', metadata={"help": "prefix or instruction for passage"}
    )

    relevant_prefix: Optional[str] = field(
            default=None, metadata={"help": "Prefix to append to the end of relevant passages, used for generative scoring."}
        )

    append_eos_token: bool = field(
        default=False, metadata={"help": "append eos token to query and passage, this is currently used for repllama"}
    )

    pad_to_multiple_of: Optional[int] = field(
        default=16,
        metadata={
            "help": "If set will pad the sequence to a multiple of the provided value. This is especially useful to "
                    "enable the use of Tensor Cores on NVIDIA hardware with compute capability >= 7.5 (Volta)."
        },
    )
