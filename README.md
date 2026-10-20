# Improved Relevance Estimation for LLM Rerankers: A Replicability Study of RankLLaMA

This is the virtual appendix for the RankLLaMA replicability paper currently under review.

This repository allows the replication of all results reported in the paper. In particular, it provides:

- Results files for all result tables in the paper
- Scripts to produce the training over MSMARCO
- Scripts to produce the evaluation over MSMARCO Dev (small), DL 19 and 20, BEIR

This project builds upon and extends components from Tevatron and PyTerrier. We sincerely thank the authors for their open-source contributions, which greatly facilitated our work.

## Prerequisites 

This guide make us of: 

- [PyTerrier](https://github.com/terrier-org/pyterrier) using [pyterrier_dr plugin](https://github.com/terrierteam/pyterrier_dr) for dense indexing
- [SuiteEval](https://github.com/Parry-Parry/suiteeval) for evaluation
- [Tevatron](https://github.com/texttron/tevatron/tree/main) for training RankLLaMA, RankMistral, RankQwen and their generative variants

## Structures 

The folder are as follows: 

- *reproduced_results* contains all the reproduces logs and performance on MS MARCO Dev, DL 19 and 20, BEIR of RankLLaMA (public, replicated and generative)), RankMistral (scoring and generative) and RankQwen (scoring and generative).
- *src* contains the codes to reproduce all out training and evaluations.

## 0. Install the required environment 

We use Torch version 2.2.1 and Transformers version 4.51.0

The ./requirements.txt file lists the core dependencies.

Our experiments are conducted on a computing cluster containing NVIDIA A100 GPUs and Intel Xeon Platinum CPUs.

## 1. Generate the RepLLaMA negative examples (i.e. the training dataset)

To replicate the dataset used for training RankLLaMA, we randomly select 15 top-200 negatives documents retrieved by RepLLaMA. To replicate the dataset, run the command:

```
python src/tevatron/create_dataset.py
```

To train RankLLaMA with BM25-negatives, as reported in our paper, we rely on the public version the dataset: [Tevatron/msmarco-passage-aug](https://huggingface.co/datasets/Tevatron/msmarco-passage-aug))

## 2. Train RankLLaMA, RankMistral RankQwen

We train the models on 8 NVIDIA A100 GPUs (2 nodes with 4 GPUs for each node). Each training takes 20 hours.
To train RankLLaMA, RankMistral and RankQwen, run the following command: 

```
srun --ntasks=$SLURM_JOB_NUM_NODES \
     --ntasks-per-node=1 \
     bash -c "
torchrun \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --nproc_per_node=4 \
    --node_rank=\$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    src/tevatron/reranker/driver/train.py \
    --output_dir $OUTPUT_DIR \
    --model_name_or_path $MODEL_PATH \
    --relevant_prefix 'relevant:' \
    --lora \
    --lora_r 32 \
    --lora_target_modules q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj \
    --train_group_size 16 \
    --dataset_path $DATA_PATH \
    --query_prefix 'query:' \
    --passage_prefix 'document:' \
    --gradient_checkpointing \
    --save_steps 15000 \
    --bf16 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --warmup_ratio 0.1 \
    --report_to none \
    --save_only_model \
    --rerank_max_len 196 \
    --ddp_find_unused_parameters False \
    --dataloader_drop_last True \
    --dataloader_num_workers 4 \
    --logging_steps 100 \
    "
```

Each trainining takes about 20 hours on eight GPUs, for a total of 160 GPU hours overall. 

### Configure the first analysis of our reproducibility paper - training dataset, i.e. choice of negative example

Our repository supports the use of different training datasets. The name of the training dataset can be modified in the running code with the variable:
- ```DATA_PATH``` is the path to the jsonl training file created at step 1. Change this value to ```Tevatron/msmarco-passage-aug``` if the aim is to train RankLLaMA with BM25-negatives

### Configure the first analysis of our reproducibility paper - LLM backbone

Our repository supports the use of different initial LLMs. The name of the initial LLM can be modified in the running code with the variable:
- ```MODEL_PATH``` is the huggingface path to the model that you want to train, such as [LLaMA-2](https://huggingface.co/meta-llama/Llama-2-7b-hf)

## 3. Train the Generative versions of RankLLaMA, RankMistral RankQwen

To train the **generative** RankLLaMA, RankMistral and RankQwen, run the following command: 

```
srun --ntasks=$SLURM_JOB_NUM_NODES \
     --ntasks-per-node=1 \
     bash -c "
torchrun \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --nproc_per_node=4 \
    --node_rank=\$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    src/tevatron/reranker/driver/train.py \
    --output_dir $OUTPUT_DIR \
    --model_name_or_path $MODEL_PATH \
    --relevant_prefix 'relevant:' \
    --lora \
    --lora_r 32 \
    --lora_target_modules q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj \
    --train_group_size 16 \
    --dataset_path $DATA_PATH \
    --query_prefix 'query:' \
    --passage_prefix 'document:' \
    --relevant_prefix 'relevant:'
    --generative True \
    --true_token 'true' \
    --false_token 'false' \
    --gradient_checkpointing \
    --save_steps 15000 \
    --bf16 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --warmup_ratio 0.1 \
    --report_to none \
    --save_only_model \
    --rerank_max_len 196 \
    --ddp_find_unused_parameters False \
    --dataloader_drop_last True \
    --dataloader_num_workers 4 \
    --logging_steps 100 \
    "
```
Different from the approaches based on a scoring linear head, for the generative approach we have to further: 
- add the relevant instruction to the prompt ```relevant_prefix 'relevant:'```
- specify the tokens to generate, in our approach they are ```true_token 'true'``` and ```false_token 'false'```

## 4. Run inference: evaluate the trained models

To evaluate the model on DL 19, DL 20 and Dev.small, run the following: 

- for the scoring approach: 
```
python ./src/tevatron/reranker/driver/rerank.py \
--output_dir=temp \
--model_name_or_path $MODEL_PATH\
--lora_name_or_path &PEFT_PATH \
--tokenizer_name $MODEL_PATH \
--per_device_eval_batch_size 64 \
--rerank_max_len 196 \
--append_eos_token \
--dataset_name json \
--query_prefix "query:" \
--passage_prefix "document:" \
--rerank_output_path ./run.rankllama_classifier.psg.dev.txt
```

- for the generative relevance estimation approach: 
```
python ./src/tevatron/reranker/driver/rerank.py \
--output_dir=temp \
--model_name_or_path $MODEL_PATH\
--lora_name_or_path &PEFT_PATH \
--tokenizer_name $MODEL_PATH \
--per_device_eval_batch_size 64 \
--rerank_max_len 196 \
--append_eos_token \
--dataset_name json \
--query_prefix "query:" \
--passage_prefix "document:" \
--generative True \
--true_token 'true' \
--false_token 'false' \
--relevant_prefix "relevant:" \
--rerank_output_path ./run.rankllama_generative.psg.dev.txt
```


where:
- ```MODEL_PATH``` is the Huggingface path to the model that you want to train, such as [LLaMA-2](https://huggingface.co/meta-llama/Llama-2-7b-hf)
- ```PEFT_PATH``` is the trained model to evaluate, e.g. ```model_rankllama_classifier``` from our [Anonymous Huggingface](https://anonymous-hf.com/a/wyz3nvfwmf1u/)

To replicate the results on BEIR, run: 

```
python src/beir_repllama.py --model meta-llama/Llama-2-7b-hf --peft_model model_rankllama_classifier --relevance scoring
```

The function receives three different input:
- ```model``` is the backbone model to evaluate
- ```peft_model``` is the trained model to evaluate, e.g. ```model_rankllama_classifier``` from our [Anonymous Huggingface](https://anonymous-hf.com/a/wyz3nvfwmf1u/)
- ```relevance``` is the relevance estimation methods to be applied
